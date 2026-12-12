"""Small fictional exchanges test the route, not the quality of a language model."""
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3

import pytest

from backend.mcp.brief_dialogue import BriefDialogue
from backend.mcp.active_dialogue import ActiveDialogue
from backend.mcp.delivery import DeliveryScope
from backend.mcp.everyday_recall import EverydayRecall, MAX_TEXT
from backend.mcp.readonly_server import ReadonlyGateway
from backend.mcp.semantic_notice import ReviewedExchanges
from backend.memory import reviewed_topics as topics
from backend.memory import semantic_incremental as vectors
from backend.memory import semantic_shadow
from backend.memory.semantic_passages import PassageSearch
from backend.memory.semantic_topic_clues import _pick, compare_titles
from backend.memory.identity import register_agent, set_owner
from backend.memory.records_v1 import _connect_readonly, import_record_package
from scripts import topic_notice_replay as replay
from test_semantic_shadow import FakeEncoder
from test_summary_window_trial import add_row


MEMORY = "突然想起咱们逛展时纠结怎么收好照片那回。"
NAME = "湖畔摄影集"
LITERAL = "我又看到湖畔摄影集了。"
BODIES = ("湖畔摄影集那些照片放哪儿呀？", "我来找位置。", "折叠内容。",
          "湖畔摄影集放在书桌上。" + "一页。" * 76 + "蓝色封面", "去公园走走？", "好，沿河散步。")


class Encoder(FakeEncoder):
    def __init__(self):
        self.calls = []
        self.queries = 0
        self.scores = {t: [0., 1.] if i >= 4 else [1., 0.] for i, t in enumerate(BODIES)}

    def documents(self, texts):
        self.calls.extend(texts)
        return [self.scores[t] for t in texts]

    def query(self, text):
        self.queries += 1
        return [1., 0.]


def _catalog(db, index):
    data = json.dumps(index, ensure_ascii=False).encode()
    path = db.parent / f"reviewed-topics-{hashlib.sha256(data).hexdigest()}.json"
    path.write_bytes(data)
    return ReadonlyGateway(str(db), "agt-owner", reviewed_topic_index=str(path))


@pytest.fixture
def shelf(tmp_path):
    return make_shelf(tmp_path, BODIES)


def make_shelf(tmp_path, bodies):
    db = tmp_path / "archive.db"
    register_agent("agt-owner", "Owner", actor="test", db_path=str(db))
    register_agent("agt-peer", "Peer", actor="test", db_path=str(db))
    for i, text in enumerate(bodies):
        add_row(db, i, text, role="user" if i in (0, 4) else "assistant",
                phase="thoughts" if i == 2 else "final_answer")
    with closing(_connect_readonly(str(db))) as conn:
        scope = ("fiction-branch", "fiction-room", "chatgpt-official-export-v1")
        digest = topics.branch_fingerprint(conn, scope)
    spans = [[i, 0, len(text)] for i, text in enumerate(bodies)]
    size = len(bodies[3])
    first = spans[:3] + [[3, start, min(240, size - start)] for start in range(0, size, 240)]
    events = [dict(topic=NAME, spans=first), dict(topic="重复标题", spans=first),
              dict(topic="沿河散步", spans=spans[4:])]
    window = dict(branch=scope[0], room=scope[1], source=scope[2], start=0, count=len(bodies),
                  members=[[f"fiction-{i}", hashlib.sha256(s.encode()).hexdigest()] for i, s in enumerate(bodies)],
                  events=events, branch_sha256=digest)
    return _catalog(db, dict(windows=[window], principal="agt-owner", schema=topics.SCHEMA))


def listen(chat, text=MEMORY, turn=1, room="room", branch="branch"):
    return chat.listen(text, room=room, branch=branch, turn=turn)


@pytest.fixture
def split_shelf(tmp_path, request):
    # The reply crosses a vector chunk, but is fully cited in consecutive spans.
    budget = getattr(request, "param", MAX_TEXT + 1)
    size = budget - len(BODIES[0]) - len(BODIES[1])
    ending = "照片" + "一" * (size - 8) + "已放进相册里"
    assert len(ending) == size
    bodies = (*BODIES[:3], ending, *BODIES[4:])
    gateway = make_shelf(tmp_path, bodies)
    enc = Encoder()
    for start, end in semantic_shadow.chunks(ending, enc):
        enc.scores[ending[start:end]] = [1., 0.]
    return gateway, ReviewedExchanges(gateway, enc), bodies


@pytest.mark.parametrize("split_shelf", [MAX_TEXT], indirect=True)
def test_vector_chunk_size_never_truncates_a_fitting_exchange(split_shelf):
    gateway, semantic, bodies = split_shelf
    reader = EverydayRecall(gateway, semantic=semantic)
    result = reader.turn(MEMORY, room="home", branch="a", turn=1)
    assert result["reason"] == "semantic_exchange"
    assert sum(len(q["text"]) for q in result["quotes"]) == MAX_TEXT
    assert result["quotes"][-1]["text"] == bodies[3]


@pytest.mark.parametrize("split_shelf", [MAX_TEXT + 1, 1200], indirect=True)
def test_oversize_exchange_is_only_a_manual_reading_list(split_shelf):
    gateway, semantic, bodies = split_shelf
    assert semantic.counts()["reading_only"] == 1
    assert not listen(BriefDialogue(gateway, semantic=semantic))
    reader = EverydayRecall(gateway, semantic=semantic)
    host = ActiveDialogue(reader, rehearsal=True)
    result = host.prepare(MEMORY, room="home", branch="a", turn=1)
    assert not result["quotes"] and "receipt" not in result
    cards = result["reading_candidates"]
    assert [c["role"] for c in cards] == ["user", "assistant", "assistant"]
    assert all(set(c["expand"]) == {"record_id", "expected_content_sha256"} for c in cards)
    assert all(c["via"] == "long_exchange" and c["status"] == "unverified_lead" for c in cards)
    assert bodies[3] not in str(result)
    assert not host.prepare("就那回呀", room="home", branch="a", turn=2)["quotes"]
    assert [gateway.expand(c["expand"])["content"] for c in cards] == [bodies[i] for i in (0, 1, 3)]
    assert [r["content"] for r in reader.open_turn(cards[-1]["expand"])] == list(bodies[:4])
    set_owner("fiction-3", "agt-peer", actor="test", db_path=gateway.db_path)
    with pytest.raises(ValueError):
        reader.open_turn(cards[-1]["expand"])
    assert "reading_candidates" not in host.prepare(MEMORY, room="home", branch="a", turn=3)


def test_long_exchange_leads_do_not_override_ranking_or_reach_restricted_hosts(split_shelf, monkeypatch):
    gateway, semantic, _ = split_shelf
    policy = DeliveryScope.bind(gateway, room="home", branch="a", sources=[("other", "other", "other")])
    reader = EverydayRecall(gateway, semantic=semantic)
    reference = reader.turn(MEMORY, room="home", branch="a", turn=1)["reading_candidates"][0]["expand"]
    assert EverydayRecall(gateway, delivery=policy).open_turn(reference) is None
    with monkeypatch.context() as m:
        m.setattr("backend.mcp.everyday_recall._fits_brief", lambda p: len(p.get("reading_candidates", [])) < 3)
        assert "reading_candidates" not in reader.turn(MEMORY, room="home", branch="a", turn=2)
    for opts in ({"delivery": policy}, {"reviewer": lambda *_: pytest.fail("no reviewer")}):
        reader = EverydayRecall(gateway, semantic=semantic, **opts)
        result = reader.turn(MEMORY, room="home", branch="a", turn=1)
        assert not result["quotes"] and "reading_candidates" not in result
    reader = EverydayRecall(gateway, semantic=semantic)
    # A winning ordinary result carries the verified passage, not just a pointer.
    passage = dict(text="咱们逛展时纠结怎么收好照片。", expand={"record_id": "other"})
    for ordinary in (dict(reason="ambiguous", quotes=[], audit={}),
                     dict(reason="lexical_and_vector", quotes=[passage], audit={})):
        monkeypatch.setattr(reader, "_find", lambda *a, **kw: ordinary)
        assert reader.turn(MEMORY, room="home", branch="a", turn=1) == ordinary


def test_shadow_titles_require_cited_original_and_current_permissions(shelf):
    import numpy as np
    encoder = FakeEncoder()
    query = "那次湖畔摄影集的照片到底放到了哪里呀"
    q = np.asarray([encoder.query(query)])
    path = shelf.reviewed_topic_index
    with closing(_connect_readonly(shelf.db_path)) as conn:
        def find(text, covered):
            return compare_titles(conn, shelf.agent_id, path, encoder, q, text, covered)

        found, = find(query, set())
        point, = found["pointers"]
        assert NAME in shelf.expand(point)["content"]
        assert NAME not in str(found) and query not in str(found)
        assert not find(query, {point["record_id"]})
        assert not find("我喜欢吃烤肉火锅", set())
        assert not find("折叠内容是什么东西", set())
    set_owner("fiction-5", "agt-peer", actor="test", db_path=shelf.db_path)
    with closing(_connect_readonly(shelf.db_path)) as conn:
        with pytest.raises(ValueError, match="unavailable"):
            find(query, set())


def test_offline_title_failure_keeps_the_original_search(shelf, tmp_path):
    encoder, path = FakeEncoder(), tmp_path / "vectors"
    vectors.build(shelf.db_path, shelf.agent_id, path, encoder)
    runner = PassageSearch(shelf.db_path, shelf.agent_id, path, encoder)
    question = "咱们那回在湖畔拍的照片后来放到哪儿了呀"
    old = runner.compare(question)
    result = runner.compare_many(question, [], reviewed_index=tmp_path / "absent")
    assert result["topics"] == "unavailable" and result["original"] == old["passages"]
    assert result["original"] and not result["extra"]
    direct = runner.compare_many(question, [], reviewed_index=shelf.reviewed_topic_index)
    assert direct["topics"] == "checked" and direct["original"] == result["original"]
    assert not direct["extra"]


def test_disjunction_prefers_the_cited_comparison_not_the_nearby_echo(monkeypatch):
    texts = ["去海边拍婚礼照片那天我们穿的是白色礼服。", "白色是样衣，拿走的是蓝色。"]
    monkeypatch.setattr(topics, "_checked_passage",
                        lambda conn, agent, scope, p: (texts[p[0]], "user"))
    window = dict(branch="a", room="r", source="s", start=0, members=[("x", "a"), ("y", "b")])
    event = dict(spans=[[i, 0, len(s)] for i, s in enumerate(texts)])
    q = "去海边拍婚礼照片那天我们穿的是白色还是蓝色呀"
    assert _pick(None, "owner", window, event, q, set())["record_id"] == "y"
    assert _pick(None, "owner", window, event, q, {"y"})["record_id"] == "x"


def test_both_voices_full_reply_no_duplicate_title_or_fold(shelf):
    enc = Encoder()
    index = ReviewedExchanges(shelf, enc)
    assert index.counts() == {"records": 5, "pieces": 5, "exchanges": 2}
    assert sorted(enc.calls) == sorted(BODIES[i] for i in (0, 1, 3, 4, 5))
    assert not listen(BriefDialogue(shelf))
    chat = BriefDialogue(shelf, semantic=index)
    notice = listen(chat)
    assert notice["reason"] == "semantic_exchange" and notice["use"] == "prior_words_only"
    assert NAME not in str(notice) and MEMORY not in str(notice)
    assert [p["role"] for p in notice["originals"]] == ["user", "assistant", "assistant"]
    assert [shelf.expand(p["expand"])["content"] for p in notice["originals"]] == [
        BODIES[0], BODIES[1], BODIES[3]]
    assert not listen(chat, "嗯", 2)
    again = listen(chat, "就刚才那个", 3)
    assert again["originals"] == notice["originals"] and again["intervening_asides"] == 1
    assert enc.queries == 1


def test_ordinary_lookup_wins_and_semantics_never_supplies_a_query_premise(shelf):
    enc = Encoder()
    chat = BriefDialogue(shelf, semantic=ReviewedExchanges(shelf, enc))
    direct = listen(BriefDialogue(shelf), LITERAL)
    assert direct and listen(chat, LITERAL) == direct and enc.queries == 0
    assert listen(chat, turn=3) and listen(chat, LITERAL, turn=4) == direct
    assert listen(chat, turn=7)
    assert chat.ask("就刚才那个", room="room", branch="branch", turn=8) == shelf.recall(
        dict(query="就刚才那个", detail="brief", limit=5))
    assert enc.queries == 2


def test_silence_for_constrained_turns_and_discontinuities(shelf):
    enc = Encoder()
    chat = BriefDialogue(shelf, semantic=ReviewedExchanges(shelf, enc))
    for x in ("我刚买了个相框。", "抱抱你", "别翻以前的照片。", "想起昨天的相册。", "想起那次不是去逛展。",
              "我想起上个房间的展览。", "第一次想起这件事。", "我想起要挑3张照片。"):
        assert listen(chat, x) is None
    assert enc.queries == 0
    for kwargs in (dict(room="another", turn=2), dict(branch="next", turn=2), dict(turn=3)):
        assert listen(chat)
        assert not listen(chat, "就刚才那个", **kwargs)
    assert listen(chat) and not listen(chat, turn=2)


def test_spoken_paragraphs_are_eligible_but_cannot_split_a_veto(shelf):
    enc = Encoder()
    chat = BriefDialogue(shelf, semantic=ReviewedExchanges(shelf, enc))
    assert listen(chat, "老公，\r\n" + MEMORY)["reason"] == "semantic_exchange"
    for prefix in ("别\n翻", "换个\n话题。", "第\n一次", "上\t次"):
        assert not listen(chat, prefix + MEMORY)
    assert enc.queries == 1


@pytest.mark.parametrize("scores", [{4: [1., 0.]}, {5: [1., .1]}, {0: [.5, 1.]},
                                    {1: [0., 1.], 3: [0., 1.], 5: [1., 0.]}])
def test_tie_near_tie_weak_or_mismatched_speakers_stay_quiet(shelf, scores):
    enc = Encoder()
    enc.scores.update({BODIES[i]: value for i, value in scores.items()})
    assert not listen(BriefDialogue(shelf, semantic=ReviewedExchanges(shelf, enc)))
    assert enc.queries == 1


def test_reply_only_word_or_strong_opening_with_unrelated_ending_is_not_enough(shelf):
    enc = Encoder()
    chat = BriefDialogue(shelf, semantic=ReviewedExchanges(shelf, enc))
    assert not listen(chat, "我想起以前去商场挑蓝色封面的笔记本了。")
    assert enc.queries == 1
    enc.scores[BODIES[3]] = [0., 1.]
    assert not listen(BriefDialogue(shelf, semantic=ReviewedExchanges(shelf, enc)))


@pytest.mark.parametrize("damage", ["gap", "window", "change", "pending", "competition"])
def test_incomplete_or_disputed_review_suppresses_the_pair(shelf, damage):
    catalog = json.loads(Path(shelf.reviewed_topic_index).read_bytes())
    w = catalog["windows"][0]
    if damage == "gap":
        for event in w["events"][:2]:
            event["spans"].pop()
    elif damage == "window":
        w.update(count=2, members=w["members"][:2], events=[dict(topic=NAME, spans=w["events"][0]["spans"][:2])])
    elif damage == "change":
        w["events"][1]["change"] = dict(target=2)
    elif damage == "pending":
        w["events"][1]["followup"] = dict(span=[4, 0, 2])
    else:
        w["events"][2]["topic"] = "收好照片"
    gateway = _catalog(Path(shelf.db_path), catalog)
    enc = Encoder()
    index = ReviewedExchanges(gateway, enc)
    if damage == "window":
        assert index.counts()["exchanges"] == 0
    assert not listen(BriefDialogue(gateway, semantic=index))
    if damage == "competition":
        assert enc.queries == 0


def test_failure_or_access_change_during_encoding_returns_nothing(shelf, monkeypatch):
    enc = Encoder()
    index = ReviewedExchanges(shelf, enc)
    chat = BriefDialogue(shelf, semantic=index)
    assert not index.suggest(shelf, {"windows": []}, MEMORY)

    def offline(_):
        raise RuntimeError("model offline")

    monkeypatch.setattr(enc, "query", offline)
    assert not listen(chat)
    assert listen(chat, LITERAL)

    def change(_):
        set_owner("fiction-3", "agt-peer", actor="test", db_path=shelf.db_path)
        return [1., 0.]

    monkeypatch.setattr(enc, "query", change)
    assert not listen(chat, turn=5)
    assert not listen(chat, LITERAL, turn=6)


def test_hidden_boundary_is_not_proof_that_a_reply_ended(shelf):
    catalog = json.loads(Path(shelf.reviewed_topic_index).read_bytes())
    w = catalog["windows"][0]
    w.update(count=4, members=w["members"][:4], events=w["events"][:1])
    gateway = _catalog(Path(shelf.db_path), catalog)
    assert ReviewedExchanges(gateway, Encoder()).counts()["exchanges"] == 1
    set_owner("fiction-4", "agt-peer", actor="test", db_path=shelf.db_path)
    assert ReviewedExchanges(gateway, Encoder()).counts()["exchanges"] == 0


def test_correction_in_supplement_withholds_both_ends(shelf):
    catalog = json.loads(Path(shelf.reviewed_topic_index).read_bytes())
    w = catalog["windows"][0]
    review = {k: w[k] for k in ("source", "branch", "room", "branch_sha256")}
    review["pairs"] = [[[i, *w["members"][i], 0, 2] for i in (1, 5)]]
    gateway = _catalog(Path(shelf.db_path), dict(catalog, corrections=review))
    assert ReviewedExchanges(gateway, Encoder()).counts()["exchanges"] == 0


def test_only_same_completed_generation_can_supply_checked_pieces(shelf, tmp_path):
    path = tmp_path / "vectors.db"
    enc = Encoder()
    vectors.build(shelf.db_path, shelf.agent_id, path, enc, batch_size=1, max_batches=1)
    with pytest.raises(ValueError, match="incomplete"):
        ReviewedExchanges(shelf, enc, complete_index=path)
    vectors.build(shelf.db_path, shelf.agent_id, path, enc)
    enc.calls.clear()
    index = ReviewedExchanges(shelf, enc, complete_index=path)
    assert not enc.calls and listen(BriefDialogue(shelf, semantic=index))
    enc.fingerprint = "different"
    with pytest.raises(ValueError, match="mismatch"):
        ReviewedExchanges(shelf, enc, complete_index=path)
    assert not listen(BriefDialogue(shelf, semantic=index))
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("UPDATE vectors SET checksum=zeroblob(32)")
        conn.commit()
    with pytest.raises(ValueError, match="invalid_previous_vector"):
        ReviewedExchanges(shelf, Encoder(), complete_index=path)


def test_paired_replay_counts_new_and_preserved_hints_without_leaking_text(shelf, tmp_path, monkeypatch, capsys):
    rows = [dict(record_id=f"next-{i}", source_kind="chatgpt-official-export-v1",
                 source_ref=f"fixture://next/{i}", conversation_id="later", role="user",
                 message_id=f"next-m{i}", created_at=f"2040-04-08T05:0{i}:00Z",
                 verified=False, authority="synthetic", content=body,
                 source_cutoff_at="2040-04-09T00:00:00Z", conflict_group_id=None,
                 branch_memberships=[dict(branch_id=b, position=i) for b in ("a", "b")])
            for i, body in enumerate([MEMORY, LITERAL])]
    package = tmp_path / "later.json"
    package.write_text(json.dumps(dict(schema_version="echo-pact-records-v2", records=rows)), encoding="utf-8")
    import_record_package(str(package), db_path=shelf.db_path, owner_agent_id=shelf.agent_id, actor="test")
    monkeypatch.setenv("ECHO_PACT_MCP_AGENT_ID", shelf.agent_id)
    monkeypatch.setenv("ECHO_PACT_MCP_DB_PATH", shelf.db_path)
    monkeypatch.setattr(semantic_shadow, "LocalEncoder", lambda path: Encoder())
    assert replay.main(["--index", shelf.reviewed_topic_index, "--model-directory", str(tmp_path)]) == 0
    output = capsys.readouterr().out
    assert NAME not in output and "fiction-" not in output and MEMORY not in output
    results = json.loads(output)
    assert results["semantic_comparisons"] == 2
    assert results["changed_baseline_notices"] == 0 and results["baseline_branch_notices"] == 2
    assert results["added_branch_notices"] == 2 and results["messages_with_added_notice"] == 1
    assert results["checked_pointers"] == 10
    enc = Encoder()
    monkeypatch.setattr(semantic_shadow, "LocalEncoder", lambda path: enc)
    monkeypatch.setattr(enc, "query", lambda _: [float("nan"), 1.])
    assert replay.main(["--index", shelf.reviewed_topic_index, "--model-directory", str(tmp_path)]) == 1
    assert not capsys.readouterr().out
