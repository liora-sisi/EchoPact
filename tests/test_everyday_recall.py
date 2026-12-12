import json
from pathlib import Path

import pytest

from backend.mcp.everyday_recall import EverydayRecall
from backend.mcp.active_dialogue import ActiveDialogue
from backend.mcp.delivery import DeliveryScope
from backend.mcp.readonly_server import StdioMcpServer
from backend.memory.identity import set_owner
from scripts.everyday_recall import read_lines
from test_brief_dialogue import pair, pilot
from test_summary_window_trial import add_row, correction_trial


TEXT = "我又想起蓝莓花店那把折叠雨伞了。"
ORIGINAL = "蓝莓花店那把折叠雨伞放进柜子里了。"


class Search:
    def __init__(self, gateway, *ids):
        self.points = []
        for rid in ids:
            page = gateway.expand(dict(record_id=rid))
            self.points.append(dict(record_id=rid, expected_content_sha256=page["content_sha256"],
                                    offset=0, length=page["content_chars"]))

    def compare_many(self, text, variants, limit, **kwargs):
        return dict(lanes=1, topics="off", original=[dict(pointers=self.points, anchor=0)], extra=[], focus=None)


def send(chat, text=TEXT, turn=1, room="A", branch="one"):
    return chat.turn(text, room=room, branch=branch, turn=turn)


@pytest.fixture
def stack(pilot):
    gateway = pilot[0]
    add_row(Path(gateway.db_path), 5, ORIGINAL, role="user")
    return EverydayRecall(gateway, search=Search(gateway, "fiction-5"))


def test_reviewed_update_keeps_both_sides_and_skips_search(pair, monkeypatch):
    gateway = pair[0]
    chat = EverydayRecall(gateway, reviewer=lambda _: pytest.fail("do not split a reviewed change"))
    monkeypatch.setattr(type(gateway), "recall", lambda *a: pytest.fail("unnecessary full search"))
    result = send(chat, "我又路过展厅了，突然想起那两本相册。")
    assert result["audit"]["relation"] == "updates"
    assert [q["text"] for q in result["quotes"]] == [
        "展厅的两本相册都放在书架上了。", "先把相册放进纸箱吧。", "已经移进纸箱了。"]
    assert not send(chat, "嗯嗯", 2)["quotes"]
    assert send(chat, "那后来呢？", 3)["quotes"] == result["quotes"]


def test_original_reopens_and_keeps_author_and_offsets(stack):
    original = send(stack)
    assert original["reason"] == "lexical_and_vector"
    quote, = original["quotes"]
    assert quote["role"] == "user" and quote["text"] == ORIGINAL
    assert stack.gateway.expand(quote["expand"])["content"] == ORIGINAL
    assert send(stack, "嘿嘿", 2)["reason"] == "quiet"
    assert send(stack, "就那个呀", 3)["quotes"] == [quote]
    assert not send(stack, "就那个呀", 4)["quotes"]


@pytest.mark.parametrize("mode", ["local", "review", "host"])
def test_do_not_carry_a_proposal_after_assent_was_withdrawn(tmp_path, mode):
    from test_speaker_trace import exchange, gateway
    rows = exchange()
    g = gateway(tmp_path, rows)
    delivery = DeliveryScope.bind(g, room="A", branch="one",
                                  sources=[(rows[0]["source_kind"], "A", "main")]) if mode == "host" else None
    reviewer = (lambda _: pytest.fail("must not forward a revoked proposal")) if mode == "review" else None
    chat = EverydayRecall(g, search=Search(g, rows[3]["record_id"]), reviewer=reviewer, delivery=delivery)
    host = ActiveDialogue(chat, rehearsal=delivery is None)
    result = host.prepare("我又想起海风画册的封面换成浅蓝色了。", room="A", branch="one", turn=1)
    assert not result["quotes"] and "receipt" not in result
    assert result["audit"]["reason_for_hold"] == "reply_needs_review"
    assert all(row["content"] not in str(result) for row in rows)
    assert not host.prepare("就那个呀", room="A", branch="one", turn=2)["quotes"]
    if mode == "local":
        cards = result["reading_candidates"]
        assert [g.expand(p["expand"])["content"] for p in cards] == [
            rows[i]["content"] for i in (3, 7, 8)]
    else:
        assert "reading_candidates" not in result


@pytest.mark.parametrize("closing,offer", [
    (None, True),
    ("她说‘我收回那句话’。", True),
    ("我收回刚才那句“好呀”，这版先别做。", False),
])
def test_completed_reply_distinguishes_own_withdrawal_from_someone_elses_words(tmp_path, closing, offer):
    from test_speaker_trace import exchange, gateway
    rows = exchange()
    if closing:
        rows[8]["content"] = closing
    else:
        rows.pop()
    g = gateway(tmp_path, rows)
    reader = EverydayRecall(g, search=Search(g, rows[3]["record_id"]))
    result = send(reader, "我又想起海风画册的封面换成浅蓝色了。")
    assert bool(result["quotes"]) is offer
    assert bool(send(reader, "就那个呀", 2)["quotes"]) is offer


@pytest.mark.parametrize("what,offer", [("海风画册的封面换成浅蓝色", False), ("另外的书换成白色", True)])
def test_cited_withdrawal_can_reach_a_non_proposal_in_a_split_answer(tmp_path, what, offer):
    from test_speaker_trace import exchange, gateway
    rows = exchange()[:8]
    rows[3]["content"] = "这次海风画册的封面换成浅蓝色。"
    rows[7]["content"] = f"我撤回对“{what}”的同意。"
    g = gateway(tmp_path, rows)
    reader = EverydayRecall(g, search=Search(g, rows[3]["record_id"]))
    result = send(reader, "我又想起海风画册的封面换成浅蓝色了。")
    assert bool(result["quotes"]) is offer
    if not offer:
        assert result["audit"]["reason_for_hold"] == "reply_needs_review"
        assert [p["expand"]["record_id"] for p in result["reading_candidates"]] == [
            rows[3]["record_id"], rows[7]["record_id"]]


@pytest.mark.parametrize("route", ["joint", "reviewed", "continued"])
@pytest.mark.parametrize("old_word,held", [("浅蓝色", True), ("柠檬黄", False)])
def test_replacement_must_match_the_actual_words_across_a_split_reply(tmp_path, monkeypatch, route, old_word, held):
    from test_speaker_trace import exchange, gateway
    rows = exchange()[:-1]
    rows[3]["content"] = "之前海风画册的封面换成浅蓝色了。"
    rows[7]["content"] = f"哈哈，不是{old_word}，是深绿色。"
    g = gateway(tmp_path, rows)
    reader = EverydayRecall(g, search=Search(g, rows[3]["record_id"]))
    prompt = "我又想起海风画册的封面换成浅蓝色了。"
    if route == "reviewed":
        notice = dict(reason="reviewed_mention", originals=[dict(role="assistant", expand=reader.search.points[0])])
        monkeypatch.setattr(reader.chat, "listen", lambda *a, **k: notice)
    if route == "continued":
        # A prior offer cannot authorize an unchecked re-use.
        with monkeypatch.context() as patch:
            patch.setattr(reader, "_check_replies", lambda x: x)
            assert send(reader, prompt)["quotes"]
        result = send(reader, "就那个呀", 2)
    else:
        result = send(reader, prompt)
    assert bool(result["quotes"]) is not held
    if held:
        assert result["audit"]["reason_for_hold"] == "reply_needs_review"
        assert [p["expand"]["record_id"] for p in result["reading_candidates"]] == [
            rows[3]["record_id"], rows[7]["record_id"]]


@pytest.mark.parametrize("kw", [dict(room="other"), dict(branch="other"), dict(turn=4)])
def test_carry_is_never_cross_room_or_gap(stack, kw):
    assert send(stack)["quotes"]
    assert not send(stack, "就那个呀", **{"turn": 2, **kw})["quotes"]


@pytest.mark.parametrize("line", ["老公抱抱我", "我不想再翻以前蓝莓花店的事", "别\n查蓝莓花店的雨伞",
                                 "第一次说起蓝莓花店的雨伞是什么时候", "还记得2026年3月1日吗",
                                 "我又想起蓝莓花店了" * 45, "以前说过 sk-fake"])
def test_no_full_search_when_unsafe_or_unnecessary(stack, line, monkeypatch):
    monkeypatch.setattr(type(stack.gateway), "recall", lambda *a: pytest.fail("unwanted search"))
    assert not send(stack, line)["quotes"]


@pytest.mark.parametrize("decline", ["不需要再找", "不需\n要你再帮我查", "无需翻", "无须检索", "不准召回"])
def test_declining_lookup_stops_even_private_positions_and_clears_focus(stack, monkeypatch, decline):
    assert send(stack)["quotes"]

    def unexpected(*a, **kw):
        pytest.fail("lookup after opt-out")

    monkeypatch.setattr(stack.search, "compare_many", unexpected)
    monkeypatch.setattr(type(stack.gateway), "recall", unexpected)
    query = f"{decline}以前说过的蓝莓花店和折叠雨伞了。"
    with monkeypatch.context() as patch:
        patch.setattr(stack.chat, "listen", unexpected)
        result = send(stack, query, 2)
    assert result["reason"] == "quiet" and not result["quotes"]
    assert "reading_candidates" not in result and "original" not in result
    assert not send(stack, "就那个呀", 3)["quotes"]
    result = stack.ask(query, room="A", branch="one", turn=4)
    assert result["reason"] == "quiet" and "original" not in result and not result["quotes"]


def test_unrelated_no_need_is_not_a_request_to_stop(stack):
    result = send(stack, "不用急。还记得蓝莓花店那把折叠雨伞吗？")
    assert result.get("reading_candidates")


def test_default_stream_never_prints_private_payload_and_resets(stack):
    out = list(read_lines(stack, [TEXT, "", "就那个呀"]))
    assert [item["count"] for item in out] == [1, 0]
    assert "蓝莓" not in json.dumps(out, ensure_ascii=False) and "fiction-5" not in json.dumps(out)


def test_ambiguous_sources_do_not_choose_by_rank(stack):
    add_row(Path(stack.gateway.db_path), 6, ORIGINAL + "但是没有找到。", role="user")
    chat = EverydayRecall(stack.gateway, search=Search(stack.gateway, "fiction-5", "fiction-6"))
    assert send(chat)["reason"] == "ambiguous"


def test_literal_retry_reopens_one_witness_for_the_full_utterance(stack, monkeypatch):
    gateway = stack.gateway
    raw = gateway.recall(dict(query="折叠雨伞", detail="brief", limit=10), manual=False)
    calls = []

    def recall(self, request, *, manual):
        calls.append(request["query"])
        assert manual is False
        return raw if '"' in request["query"] else {"memories": []}

    monkeypatch.setattr(type(gateway), "recall", recall)
    query = "还记得蓝莓花店吗，那把折叠雨伞。"
    result = send(stack, query)
    assert len(calls) == 2 and result["audit"]["literal_count"]
    assert [q["text"] for q in result["quotes"]] == [ORIGINAL]
    assert not send(stack, query + "还有玻璃风铃。", turn=2)["quotes"]
    # A closer lexical lookup cannot route around a correction.
    for item in raw["memories"]:
        item["possible_corrections"] = [{"record_id": "updated"}]
    assert send(stack, query, turn=3)["audit"]["reason_for_hold"] == "literal_needs_review"


@pytest.mark.parametrize("retry", [False, True])
@pytest.mark.parametrize("detail", ["墨绿色的", "绿色的", "亚麻布的"])
def test_unwitnessed_detail_in_one_clause_is_only_a_position(stack, monkeypatch, retry, detail):
    if retry:
        raw = stack.gateway.recall(dict(query="折叠雨伞", detail="brief", limit=10), manual=False)
        monkeypatch.setattr(type(stack.gateway), "recall", lambda self, request, *, manual:
                            raw if '"' in request["query"] else {"memories": []})
    host = ActiveDialogue(stack, rehearsal=True)
    query = f"还记得蓝莓花店的{detail}折叠雨伞吗？"
    held = host.prepare(query, room="A", branch="one", turn=1)
    assert ("literal_count" in held["audit"]) == retry
    assert held["audit"]["reason_for_hold"] == "missing_detail"
    assert not held["quotes"] and "receipt" not in held and ORIGINAL not in str(held)
    card, = held["reading_candidates"]
    assert card["via"] == "partial_context" and "preview" not in card
    assert stack.gateway.expand(card["expand"])["content"] == ORIGINAL
    assert not host.prepare("就那个呀", room="A", branch="one", turn=2)["quotes"]
    supported = host.prepare("还记得蓝莓花店的折叠雨伞吗？", room="A", branch="one", turn=3)
    assert [q["text"] for q in supported["quotes"]] == [ORIGINAL]
    assert host.finish(supported["receipt"], delivered=True)
    assert host.prepare("就那个呀", room="A", branch="one", turn=4)["quotes"] == supported["quotes"]


def test_qualifiers_need_the_same_witness_and_actions_can_move(stack, monkeypatch):
    from backend.mcp.everyday_recall import _covers_details
    query = "还记得蓝莓花店那把墨绿色折叠雨伞吗？"
    assert not _covers_details(query, [{"text": "蓝莓花店那把绿色折叠雨伞在柜子里。"},
                                       {"text": "码头收了一把墨绿色折叠雨伞。"}])
    assert _covers_details(query, [{"text": "蓝莓花店那把墨绿色折叠雨伞在柜子里。"}])
    assert _covers_details("我记得写字要坐在窗前。", [{"text": "要坐在窗前写。"}])
    assert not _covers_details("我记得写字要坐在窗前。", [{"text": "要坐在窗前读。"}])
    assert not _covers_details("我记得写字要坐在窗前。", [{"text": "要坐在窗前写信。"}])
    pointer = stack.search.points[0]
    notice = dict(reason="reviewed_mention", originals=[dict(expand=pointer, role="user")])
    monkeypatch.setattr(stack.chat, "listen", lambda *args, **kwargs: notice)
    assert send(stack, query)["audit"]["reason_for_hold"] == "reviewed_missing_detail"


def test_naming_a_reviewed_title_does_not_certify_extra_details(pair):
    chat = EverydayRecall(pair[0])
    original = send(chat, "我又想起雨伞挂在门口了。")
    assert [q["text"] for q in original["quotes"]] == ["雨伞挂在门口了。"]
    assert "topic" not in original and "topic_span" not in original
    chat.clear()
    changed = send(chat, "我又想起墨绿色的雨伞挂在门口了。", turn=2)
    assert changed["audit"]["reason_for_hold"] == "reviewed_missing_detail"
    assert not changed["quotes"] and not send(chat, "就那个呀", turn=3)["quotes"]


def test_partial_reviewed_mention_cannot_seed_a_followup(stack, monkeypatch):
    pointer = stack.search.points[0]
    notice = dict(reason="reviewed_mention", originals=[dict(expand=pointer, role="user")])
    monkeypatch.setattr(stack.chat, "listen", lambda *args, **kwargs: notice)
    result = send(stack, "我想起蓝莓花店，还有隔壁的红砖书店。")
    assert not result["quotes"] and result["audit"]["reason_for_hold"] == "reviewed_missing_detail"
    monkeypatch.undo()
    assert not send(stack, "就那个呀", turn=2)["quotes"]


def test_a_single_related_clause_is_a_reading_link_not_an_answer(stack):
    host = ActiveDialogue(stack, rehearsal=True)
    text = TEXT + "还有隔壁的红砖书店。"
    held = host.prepare(text, room="A", branch="one", turn=1)
    assert held["audit"]["reason_for_hold"] == "missing_detail"
    assert not held["quotes"] and "receipt" not in held
    card, = held["reading_candidates"]
    assert card["via"] == "partial_context" and "preview" not in card
    assert stack.gateway.expand(card["expand"])["content"] == ORIGINAL
    assert not host.prepare("就那个呀", room="A", branch="one", turn=2)["quotes"]
    # A social remark and a memory cue aren't separate subject matter.
    assert host.prepare("嘿嘿，蓝莓花店那把折叠雨伞，都忘了。", room="A",
                        branch="one", turn=3)["receipt"]


@pytest.mark.parametrize("query", ["我记得蓝莓花店那把折叠雨伞，是不是送人了？",
                                   "我记得那把折叠雨伞，你说要放在哪儿？",
                                   "第一次说起蓝莓花店那把折叠雨伞是上次吗？"])
def test_constraints_guide_unmodified_local_reading_only(stack, monkeypatch, query):
    compare = stack.search.compare_many
    calls = []

    def inspect(text, variants, limit, **kwargs):
        calls.append((text, variants))
        return compare(text, variants, limit, **kwargs)

    monkeypatch.setattr(stack.search, "compare_many", inspect)
    host = ActiveDialogue(stack, rehearsal=True)
    result = host.prepare(query, room="A", branch="a", turn=1)
    assert calls == [(query, ())]
    assert result["reason"] == "open_originals" and result["audit"]["constraints"]
    assert not result["quotes"] and "receipt" not in result and ORIGINAL not in str(result)
    card, = result["reading_candidates"]
    assert card["status"] == "unverified_lead" and "preview" not in card
    assert stack.gateway.expand(card["expand"])["content"] == ORIGINAL
    assert not host.prepare("就那个呀", room="A", branch="a", turn=2)["quotes"]
    set_owner("fiction-5", "agt-peer", actor="test", db_path=stack.gateway.db_path)
    assert "reading_candidates" not in host.prepare(query, room="A", branch="a", turn=3)


def test_long_turn_keeps_full_query_and_only_adds_a_verified_reading_position(stack, monkeypatch):
    gateway = stack.gateway
    body = "画画用的那只纸风车在这儿。"
    add_row(Path(gateway.db_path), 6, body, role="user")
    add_row(Path(gateway.db_path), 7, "那只纸风车在这儿。", role="user")
    clause = "上次画画时转动纸风车"
    text = f"整理书桌翻出来一盒水彩笔，{clause}，窗外的树叶也在跟着转。"
    extra = Search(gateway, "fiction-6").compare_many("", (), 3)["original"]
    calls = []

    def compare(query, hints, limit):
        calls.append((query, hints))
        return dict(original=[], extra=extra if hints else [])

    monkeypatch.setattr(stack.search, "compare_many", compare)
    host = ActiveDialogue(stack, rehearsal=True)
    decision = host.prepare(text, room="A", branch="one", turn=1)
    assert calls == [(text, (clause,))]
    assert not decision["quotes"] and "receipt" not in decision and body not in str(decision)
    link, = decision["reading_candidates"]
    assert link["via"] == "clause_match" and gateway.expand(link["expand"])["content"] == body
    assert not host.prepare("就那个呀", room="A", branch="one", turn=2)["quotes"]
    # The isolated covering phrase cannot absorb an independent constraint.
    for i, prefix in enumerate(("其实我没去，", "你说过，", "还有上次的另一件事，"), 3):
        assert "reading_candidates" not in host.prepare(prefix + text, room="A", branch="one", turn=i)
        assert calls[-1] == (prefix + text, ())
    extra[:] = Search(gateway, "fiction-7").compare_many("", (), 3)["original"]
    assert "reading_candidates" not in send(stack, text, turn=7)
    extra[:] = Search(gateway, "fiction-6").compare_many("", (), 3)["original"]
    set_owner("fiction-6", "agt-peer", actor="test", db_path=gateway.db_path)
    assert "reading_candidates" not in send(stack, text, turn=8)


def test_long_turn_never_spends_a_primary_slot_or_counts_one_continuous_phrase_twice(stack, monkeypatch):
    gateway = stack.gateway
    add_row(Path(gateway.db_path), 6, "北岸公园里，风筝挂在树上。", role="user")
    extra = Search(gateway, "fiction-6").compare_many("", (), 3)["original"]
    first = stack.search.compare_many("", (), 3)["original"]
    query = "小城漫长的雨季结束了，上次路过北岸公园放风筝，蓝莓花店那边也是好天气。"
    calls = []

    def compare(text, hints, limit):
        calls.append(hints)
        if hints and len(calls) > 1:
            raise ValueError("optional lane unavailable")
        return dict(original=first, extra=extra)

    monkeypatch.setattr(stack.search, "compare_many", compare)
    for turn in (1, 2):
        link, = send(stack, query, turn)["reading_candidates"]
        assert link["via"] == "wording_match" and link["expand"]["record_id"] == "fiction-5"
    assert calls == [("上次路过北岸公园放风筝",)] * 2 + [()]
    monkeypatch.setattr(stack.search, "compare_many", lambda *args: dict(original=[], extra=extra))
    assert "reading_candidates" not in send(stack, query.replace("放风筝", "去散步"), turn=3)


def test_constrained_reading_does_not_cross_model_or_host_boundary(stack, monkeypatch):
    def blocked(*args, **kwargs):
        pytest.fail("a reading lead cannot open a new delivery route")

    monkeypatch.setattr(stack.search, "compare_many", blocked)
    query = "我记得蓝莓花店那把折叠雨伞，是不是送人了？"
    policy = DeliveryScope.bind(stack.gateway, room="A", branch="one", sources=[("demo", "test", "a")])
    for options in (dict(reviewer=blocked), dict(delivery=policy)):
        held = send(EverydayRecall(stack.gateway, search=stack.search, **options), query)
        assert "reading_candidates" not in held and not held["quotes"]
    for text in ("不要再翻以前蓝莓花店是不是送人了", "别\n查蓝莓花店那把折叠雨伞",
                 "我记得上间房蓝莓花店那把折叠雨伞，是不是送人了？", "我记得昨天在蓝莓花店。"):
        assert "reading_candidates" not in send(stack, text)


def test_reading_link_supplement_preserves_mcp_brief_and_holds_back_unrelated_hits(stack, monkeypatch):
    gateway = stack.gateway
    monkeypatch.setenv("ECHO_PACT_MCP_PASSAGE_INDEX", "fixture")
    monkeypatch.setenv("ECHO_PACT_MCP_MODEL_DIRECTORY", "fixture")
    server = StdioMcpServer(gateway)
    server.reading_index.search = stack.search
    add_row(Path(gateway.db_path), 6, "关于蓝莓花店那把折叠雨伞，颜色还没定。", role="user")
    args = dict(query="我记得蓝莓花店那把折叠雨伞颜色没定。", detail="brief", limit=1)
    baseline = gateway.recall(args)
    included = {m["record_id"] for m in baseline["memories"]}
    assert len(included) == 1
    server.reading_index.search = Search(gateway, "fiction-5", "fiction-6")
    packet = server.handle(dict(id=1, method="tools/call", params=dict(
        name="recall_context", arguments=args)))["result"]["structuredContent"]
    link, = packet.pop("reading_candidates")
    assert packet == baseline and link["expand"]["record_id"] not in included
    assert "preview" not in link and "蓝莓花店" in gateway.expand(link["expand"])["content"]
    assert "reading_candidates" not in send(stack, "我记得海边的绿色木船，是不是送人了？")


def test_common_wording_alone_is_weak_but_its_combination_can_be_specific(stack):
    db = Path(stack.gateway.db_path)
    for i in range(6, 9):
        add_row(db, i, f"蓝莓花店在第{i}条路。", role="user")
        add_row(db, i + 3, f"折叠雨伞还有{i}把。", role="user")
    for text in ("我记得蓝莓花店，是不是换了地址？", "我记得折叠雨伞，是不是送人了？"):
        held = send(stack, text)
        assert held["audit"]["reason_for_hold"] == "scoped_question"
        assert "reading_candidates" not in held
    # One old record contains both. Other owners' copies must not tip the scale.
    query = "我记得蓝莓花店，折叠雨伞是不是送人了？"
    for i in range(12, 16):
        add_row(db, i, f"蓝莓花店，折叠雨伞，编号{i}。", role="user")
        set_owner(f"fiction-{i}", "agt-peer", actor="test", db_path=str(db))
    link, = send(stack, query)["reading_candidates"]
    assert link["expand"]["record_id"] == "fiction-5"
    for i in range(12, 16):
        set_owner(f"fiction-{i}", "agt-owner", actor="test", db_path=str(db))
    assert "reading_candidates" not in send(stack, query)


@pytest.mark.parametrize("query", ["别 查，蓝莓花店那把折叠雨伞。", "蓝莓花店", "2040年4月7日做了什么？"])
def test_manual_supplement_skips_model_for_opt_out_short_or_dated_request(stack, monkeypatch, query):
    from backend.mcp.everyday_recall import ManualReadingIndex

    reader = ManualReadingIndex(stack.gateway, "fixture", "fixture")
    monkeypatch.setattr(reader, "_search", lambda: pytest.fail("model should stay unloaded"))
    packet = {"memories": []}
    reader.supplement(packet, dict(query=query))
    assert packet == {"memories": []}


def test_held_title_uses_only_its_checked_references_and_never_splits_an_update(pair, monkeypatch):
    gateway = pair[0]
    search = Search(gateway, "fiction-5")
    monkeypatch.setattr(search, "compare_many", lambda *a: pytest.fail("do not guess a different subject"))
    reader = EverydayRecall(gateway, search=search)
    monkeypatch.setattr(reader.chat, "listen", lambda *a, **k: None)
    held = send(reader, "我还记得雨伞挂在门口了。")
    assert not held["quotes"]
    link, = held["reading_candidates"]
    assert link["via"] == "reviewed_reference" and "preview" not in link
    assert gateway.expand(link["expand"])["content"] == "雨伞挂在门口了。"
    for query in ("记得展厅的两本相册。", "我记得已经移进纸箱了。"):
        assert "reading_candidates" not in send(reader, query, turn=2)
    set_owner("fiction-8", "agt-peer", actor="test", db_path=gateway.db_path)
    assert "reading_candidates" not in send(reader, "我还记得雨伞挂在门口了。", turn=3)


def test_local_brief_can_reopen_the_same_question_without_filling_a_located_topic(pair, monkeypatch):
    gateway = pair[0]
    with monkeypatch.context() as m:
        m.delenv("ECHO_PACT_MCP_PASSAGE_INDEX", raising=False)
        plain = StdioMcpServer(gateway)
    monkeypatch.setenv("ECHO_PACT_MCP_PASSAGE_INDEX", "fixture")
    monkeypatch.setenv("ECHO_PACT_MCP_MODEL_DIRECTORY", "fixture")
    server = StdioMcpServer(gateway)
    calls = []
    search = Search(gateway, "fiction-3")
    monkeypatch.setattr(server.reading_index, "_search", lambda: calls.append(True) or search)

    def fields(server):
        tools = server.handle(dict(id=1, method="tools/list"))["result"]["tools"]
        return next(t for t in tools if t["name"] == "recall_context")["inputSchema"]["properties"]

    def call(server, **kwargs):
        return server.handle(dict(id=1, method="tools/call", params=dict(
            name="recall_context", arguments=kwargs)))["result"]

    assert "include_related" in fields(server) and "include_related" not in fields(plain)
    args = dict(query="突然想起雨伞挂在门口。", detail="brief", limit=1)
    original = gateway.recall(args)
    assert original["reviewed_topic"]["originals"]
    assert call(server, **args)["structuredContent"] == original and not calls
    second = call(server, include_related=True, **args)["structuredContent"]
    assert second.pop("reading_candidates")[0]["expand"]["record_id"] == "fiction-3"
    assert second == original and len(calls) == 1
    calls.clear()
    extra = dict(args, query="突然想起雨伞挂在门口，码头的木箱呢？")
    assert call(server, include_related=False, **extra)["structuredContent"] == gateway.recall(extra)
    assert not calls
    assert call(server, **extra)["structuredContent"]["reading_candidates"] and len(calls) == 1
    calls.clear()
    for opts in (dict(include_projection=False), dict(query="2040年4月7日我们聊了哪些事情？"),
                 dict(query="别 查之前挂在门口的雨伞了。"), dict(as_of="2040-04-06T00:00:00Z")):
        request = {**args, **opts}
        assert call(server, include_related=True, **request)["structuredContent"] == gateway.recall(request)
    assert not calls
    assert call(plain, include_related=True, **args)["isError"]
    assert call(server, **dict(args, detail="full"), include_related=True)["isError"]
    for value in (1, "false", None):
        assert call(server, include_related=value, **args)["isError"]


def test_bad_digest_or_unavailable_vector_preserves_baseline(stack, monkeypatch):
    stack.search.points[0]["expected_content_sha256"] = "0" * 64
    rejected = send(stack)
    assert not rejected["quotes"] and rejected["audit"]["shared_records"] == 1
    assert rejected["audit"]["reason_for_hold"] == "no_qualifying_excerpt"
    stack.search.points.clear()
    disjoint = send(stack, turn=2)
    assert not disjoint["quotes"] and disjoint["audit"]["shared_records"] == 0
    assert disjoint["audit"]["reason_for_hold"] == "no_shared_record"
    def broken(*args, **kwargs):
        raise ValueError("stale")
    monkeypatch.setattr(stack.search, "compare_many", broken)
    assert send(stack, turn=3)["audit"]["reason_for_hold"] == "no_vector_lane"
    assert stack.gateway.recall(dict(query=TEXT, detail="brief"))["memories"]


def test_disjoint_routes_reuse_checked_positions_without_an_offer(stack, monkeypatch):
    # Neither the first lexical query nor its literal retry returned this record.
    monkeypatch.setattr(type(stack.gateway), "recall", lambda *a, **kw: {"memories": []})
    calls = []
    compare = stack.search.compare_many

    def trace(*args, **kwargs):
        calls.append(args)
        return compare(*args, **kwargs)

    monkeypatch.setattr(stack.search, "compare_many", trace)
    host = ActiveDialogue(stack, rehearsal=True)
    result = host.prepare(TEXT, room="A", branch="one", turn=1)
    assert calls == [(TEXT, (), 5)]
    assert result["audit"]["reason_for_hold"] == "no_shared_record"
    assert not result["quotes"] and "receipt" not in result and ORIGINAL not in str(result)
    link, = result["reading_candidates"]
    assert link["via"] == "wording_match" and "preview" not in link
    assert stack.gateway.expand(link["expand"])["content"] == ORIGINAL
    assert not host.prepare("就那个呀", room="A", branch="one", turn=2)["quotes"]
    # Re-open with current permissions even when the same search result is returned.
    set_owner("fiction-5", "agt-peer", actor="test", db_path=stack.gateway.db_path)
    assert "reading_candidates" not in host.prepare(TEXT, room="A", branch="one", turn=3)


def test_disjoint_routes_do_not_forward_or_promote_a_weak_match(stack, monkeypatch):
    monkeypatch.setattr(type(stack.gateway), "recall", lambda *a, **kw: {"memories": []})
    scope = DeliveryScope.bind(stack.gateway, room="A", branch="one", sources=[("demo", "test", "a")])
    for options in (dict(reviewer=lambda _: pytest.fail("no review")), dict(delivery=scope)):
        result = send(EverydayRecall(stack.gateway, search=stack.search, **options))
        assert "reading_candidates" not in result and not result["quotes"]
    assert "reading_candidates" not in send(stack, "我又想起海边的玻璃灯塔了。")
    stack.search.points[0]["expected_content_sha256"] = "0" * 64
    assert "reading_candidates" not in send(stack, turn=2)


def test_lost_access_stops_repeat(stack):
    assert send(stack)["quotes"]
    set_owner("fiction-5", "agt-peer", actor="test", db_path=stack.gateway.db_path)
    assert not send(stack, "就那个呀", 2)["quotes"]


def test_ask_adds_only_fresh_reopened_evidence_without_changing_the_original_packet(stack, monkeypatch):
    gateway = stack.gateway
    add_row(Path(gateway.db_path), 6, "蓝莓花店的雨伞借给小鹿了。")
    chat = EverydayRecall(gateway, search=Search(gateway, "fiction-6"))
    original = gateway.recall(dict(query=TEXT, detail="brief", limit=1))
    assert original["memories"][0]["record_id"] == "fiction-5"
    monkeypatch.setattr(type(gateway), "recall", lambda *args: original)
    result = chat.ask(TEXT, room="here", branch="main", turn=1, limit=1)
    assert result["original"] is original and result["use"] == "context_only"
    extra, = result["quotes"]
    assert extra["via"] == "vector" and extra["text"] == "蓝莓花店的雨伞借给小鹿了。"
    assert not stack.ask(TEXT, room="here", branch="main", turn=2)["quotes"]
    assert "蓝莓" not in json.dumps(list(read_lines(chat, [TEXT], ask=True)), ensure_ascii=False)
    chat.search.points[0]["expected_content_sha256"] = "f" * 64
    result = chat.ask(TEXT, room="here", branch="main", turn=3)
    assert result["original"] is original and not result["quotes"]


def test_deliberate_question_with_dates_keeps_ordinary_recall(stack, monkeypatch):
    monkeypatch.setattr(stack.search, "compare_many", lambda *a, **k: pytest.fail("date bypass"))
    result = stack.ask("2040年4月7日我们干了什么？", room="A", branch="B", turn=1)
    assert "original" in result and not result["quotes"]
    assert stack.ask("不用查那把折叠雨伞", room="A", branch="B", turn=2)["reason"] == "quiet"


def test_mcp_reading_candidates_keep_prompt_and_expand_original(stack, monkeypatch):
    gateway = stack.gateway
    add_row(Path(gateway.db_path), 6, "颜色另选，折好再放进架子里。")
    search = Search(gateway, "fiction-5", "fiction-6")
    monkeypatch.setattr(search, "compare_many", lambda *a, **kw: dict(original=[
        dict(pointers=search.points, anchor=1)]))
    monkeypatch.setenv("ECHO_PACT_MCP_PASSAGE_INDEX", "fixture")
    monkeypatch.setenv("ECHO_PACT_MCP_MODEL_DIRECTORY", "fixture")
    server = StdioMcpServer(gateway)
    server.reading_index.search = search

    def call(name, args):
        res = server.handle(dict(jsonrpc="2.0", id=1, method="tools/call",
                                 params=dict(name=name, arguments=args)))["result"]
        assert not res.get("isError")
        return res["structuredContent"]

    args = dict(query="以前聊过庭院遮阳的装备。", detail="brief")
    baseline = gateway.recall(args)
    packet = call("recall_context", args)
    cards = packet.pop("reading_candidates")
    assert packet == baseline
    assert [(c["via"], c["role"]) for c in cards] == [("vector", "assistant"), ("nearby_prompt", "user")]
    assert {c["group_rank"] for c in cards} == {1}
    for c in cards:
        assert c["status"] == "unverified_lead"
        assert call("expand_record", c["expand"])["content"].startswith(c["preview"])
    assert "reading_candidates" not in call("recall_context", dict(args, query="第一次借给谁？"))
    assert "reading_candidates" not in call("recall_context", dict(args, detail="full"))
    set_owner("fiction-5", "agt-peer", actor="test", db_path=gateway.db_path)
    assert all(c["role"] != "user" for c in call("recall_context", args).get("reading_candidates", []))
    server.reading_index.search = None  # Configured model directory does not exist.
    assert call("recall_context", args) == gateway.recall(args)


def test_vector_reply_correction_follows_preview_and_holds_review(stack, monkeypatch):
    gateway = stack.gateway
    add_row(Path(gateway.db_path), 6, "石桥旁边的红木长椅刚刷过漆。")
    add_row(Path(gateway.db_path), 7, "哈哈，不是红木，是松木。", role="user")
    stack.search = Search(gateway, "fiction-6")
    monkeypatch.setenv("ECHO_PACT_MCP_PASSAGE_INDEX", "fixture")
    monkeypatch.setenv("ECHO_PACT_MCP_MODEL_DIRECTORY", "fixture")
    server = StdioMcpServer(gateway)
    server.reading_index.search = stack.search
    args = dict(query="河边休息时坐的那条凳子", detail="brief")
    response = server.handle(dict(id=1, method="tools/call", params=dict(name="recall_context", arguments=args)))
    card, = response["result"]["structuredContent"]["reading_candidates"]
    assert gateway.expand(card["possible_correction"])["content"] == "哈哈，不是红木，是松木。"

    monkeypatch.setattr(stack.chat, "ask", lambda *a, **kw: {"memories": []})
    query = "石桥旁边刷过漆的长椅"
    quote, = stack.ask(query, room="A", branch="one", turn=1)["quotes"]
    assert quote["possible_correction"] == card["possible_correction"]
    stack.reviewer = lambda _: pytest.fail("do not review a disputed line alone")
    assert not stack.ask(query, room="A", branch="one", turn=2)["quotes"]


def test_manual_day_contrast_is_a_partial_lead_only(stack, monkeypatch):
    gateway = stack.gateway
    db = Path(gateway.db_path)
    change = "搬新家不是前天吗？昨天去图书馆还书了。"
    add_row(db, 6, change, role="user")
    add_row(db, 7, "搬家不是昨天吗？昨天才办完手续。", role="user")
    add_row(db, 8, "搬家不是昨天吗？今天才去还书。")
    add_row(db, 10, "搬家是不是昨天？今天还是明天？", role="user")
    add_row(db, 11, "搬家不是昨天吗？" + "暂时" * 50 + "今天去了公园。", role="user")
    monkeypatch.setenv("ECHO_PACT_MCP_PASSAGE_INDEX", "fixture")
    monkeypatch.setenv("ECHO_PACT_MCP_MODEL_DIRECTORY", "fixture")
    server = StdioMcpServer(gateway)
    query = "上回你把搬家那天和借书那天弄混了，我后来怎么解释的？"

    def ask(text, **options):
        args = dict(query=text, detail="brief", limit=1, **options)
        result = server.handle(dict(id=1, method="tools/call",
                                    params=dict(name="recall_context", arguments=args)))["result"]
        assert not result.get("isError")
        packet = result["structuredContent"]
        leads = packet.pop("reading_candidates", [])
        if text == query:
            assert packet == gateway.recall(args)
        return leads

    card, = ask(query)
    assert card["status"] == "unverified_lead" and card["via"] == "day_contrast"
    assert card["matched_phrases"] == ["搬新家"] and card["unmatched_activities"] == ["借书"]
    assert gateway.expand(card["expand"])["content"] == change
    result = stack.ask(query, room="A", branch="one", turn=1, limit=1)
    assert result["reading_candidates"] == [card] and not result["quotes"]
    assert not ask(query, include_projection=False)
    assert not ask(query, as_of="2040-04-07T09:00:00Z")
    for suffix in ("只查上周", "查最早一次", "先别查", "只查云端", "只查五月三日"):
        assert not ask(query + suffix)
    add_row(db, 9, "搬家不是昨天吗？今天才去游乐园。", role="user")
    assert not ask(query)
    set_owner("fiction-9", "agt-peer", actor="test", db_path=gateway.db_path)
    assert ask(query) == [card]
    set_owner("fiction-6", "agt-peer", actor="test", db_path=gateway.db_path)
    assert not ask(query)


def test_vector_only_reviewed_change_is_an_atomic_reading_pair(correction_trial, monkeypatch):
    from dataclasses import replace
    from scripts import summary_correction_review as cr

    gateway, directory, queue, path, decision = correction_trial
    reviewed = cr.publish(directory, cr.build(gateway, directory, queue, [decision]), path)
    gateway = replace(gateway, reviewed_topic_index=str(reviewed))
    monkeypatch.setenv("ECHO_PACT_MCP_PASSAGE_INDEX", "fixture")
    monkeypatch.setenv("ECHO_PACT_MCP_MODEL_DIRECTORY", "fixture")
    server = StdioMcpServer(gateway)
    server.reading_index.search = Search(gateway, "fiction-5")
    request = dict(jsonrpc="2.0", id=1, method="tools/call", params=dict(
        name="recall_context", arguments=dict(query="以前收纳照明用品的地方。", detail="brief")))

    def read():
        result = server.handle(request)["result"]
        assert not result.get("isError")
        return result["structuredContent"].get("reading_candidates", [])

    old, later = read()
    assert [(old["role"], old["via"]), (later["role"], later["via"])] == [
        ("assistant", "before_change"), ("user", "later_statement")]
    assert "蓝色纸盒" in old["preview"] and "绿色布袋" in later["preview"]
    for card in (old, later):
        assert card["preview"] in gateway.expand(card["expand"])["content"]
    with monkeypatch.context() as m:
        m.setattr("backend.mcp.everyday_recall._fits_brief",
                  lambda p: len(p.get("reading_candidates", [])) < 2)
        assert read() == []
    set_owner("fiction-6", "agt-peer", actor="test", db_path=gateway.db_path)
    assert read() == []


def test_read_only_expansion_from_spoken_body_includes_interleaved_text(pilot):
    gateway = pilot[0]
    db = Path(gateway.db_path)
    add_row(db, 5, "上次那件事怎么样了？", role="user")
    add_row(db, 6, "现在还只是在考虑。", phase="thoughts")
    add_row(db, 7, ORIGINAL)
    search = Search(gateway, "fiction-7")
    chat = EverydayRecall(gateway, search=search)
    assert [r["record_id"] for r in chat.open_turn(search.points[0])] == ["fiction-5", "fiction-6", "fiction-7"]


def verdict(quote="", relation="context"):
    return dict(judgments=[dict(candidate_id="c1", relation=relation, quote=quote)],
                sufficiency="sufficient" if quote else "insufficient", gap="none" if quote else "missing_answer")


def test_review_is_question_specific_and_does_not_carry_a_rejected_lead(stack):
    calls = []

    def review(request):
        calls.append(request)
        return verdict("放进柜子里了", "answers") if len(calls) == 1 else verdict()

    chat = EverydayRecall(stack.gateway, search=stack.search, reviewer=review)
    first = send(chat)
    q, = first["quotes"]
    assert first["use"] == "context_only" and first["audit"]["review"] == "sufficient"
    assert q["text"] == ORIGINAL
    span = q["support"]
    assert ORIGINAL[span["offset"]:span["offset"] + span["length"]] == "放进柜子里了"
    assert calls == [dict(question=TEXT, candidates=[dict(candidate_id="c1", role="user",
                     source_kind=q["source"], text=ORIGINAL, excerpt_incomplete=False)])]
    assert send(chat, turn=2)["reason"] == "quiet"
    held = send(chat, "我又想起蓝莓花店那把折叠雨伞的颜色了。", 3)
    assert not held["quotes"] and held["audit"]["gap"] == "missing_answer"
    assert not send(chat, "就那个呀", 4)["quotes"]
    assert len(calls) == 2


@pytest.mark.parametrize("failure", ["invented", "error", "revoked", "omitted", "partial"])
def test_review_failures_do_not_publish_or_expose_private_errors(stack, failure):
    def review(request):
        if failure == "error":
            raise RuntimeError("private source")
        if failure == "revoked":
            set_owner("fiction-5", "agt-peer", actor="test", db_path=stack.gateway.db_path)
        if failure == "omitted":
            return dict(verdict(), judgments=[])
        if failure == "partial":
            return dict(verdict(ORIGINAL, "answers"), sufficiency="partial", gap="missing_answer")
        request["candidates"][0]["text"] = "private source"
        return verdict("private source" if failure == "invented" else ORIGINAL, "answers")

    stack.reviewer = review
    held = send(stack)
    assert not held["quotes"] and held["reason"] == "open_originals"
    assert held["audit"]["review"] == ("partial" if failure == "partial" else "unavailable")
    assert "private source" not in json.dumps(held)
    assert not send(stack, "就那个呀", 2)["quotes"]


def test_explicit_review_preserves_original_and_selects_in_source_order(stack, monkeypatch):
    gateway = stack.gateway
    original = gateway.recall(dict(query=TEXT, detail="brief", limit=1))
    monkeypatch.setattr(type(gateway), "recall", lambda *args: original)
    for n in (6, 7):
        add_row(Path(gateway.db_path), n, f"蓝莓花店的雨伞在第{n}个柜子。")
    search = Search(gateway, "fiction-6", "fiction-7")
    monkeypatch.setattr(search, "compare_many", lambda *a, **kw: dict(
        lanes=1, topics="off", original=[dict(pointers=[p], anchor=0) for p in search.points], extra=[], focus=None))
    def review(request):
        assert len(request["candidates"]) == 2
        return dict(judgments=[dict(candidate_id="c2", relation="answers", quote="第7个柜子"),
                               dict(candidate_id="c1", relation="context", quote="")],
                    sufficiency="sufficient", gap="none")
    chat = EverydayRecall(gateway, search=search, reviewer=review)
    result = chat.ask(TEXT, room="room", branch="main", turn=1)
    assert result["original"] is original and result["audit"]["relations"] == ["context", "answers"]
    assert [q["expand"]["record_id"] for q in result["quotes"]] == ["fiction-7"]
    chat.reviewer = lambda _: None
    failed = chat.ask(TEXT, room="room", branch="main", turn=2)
    assert failed["original"] is original and not failed["quotes"]


def test_private_links_and_asides_never_reach_review(stack):
    stack.reviewer = lambda _: pytest.fail("unexpected review")
    assert not send(stack, "嘿嘿")["quotes"]
    assert not send(stack, TEXT + " https://example.org", 2)["quotes"]
    add_row(Path(stack.gateway.db_path), 6, ORIGINAL + " https://example.org", role="user")
    stack.search = Search(stack.gateway, "fiction-6")
    assert send(stack, turn=3)["audit"]["review"] == "unavailable"


@pytest.mark.parametrize("phrase", ["明确说", "明确地说", "明说", "亲口说", "明确写", "明确提到"])
def test_explicit_attribution_requires_originals_even_if_the_topic_matches(stack, phrase):
    stack.reviewer = lambda _: pytest.fail("inference cannot establish explicit attribution")
    question = f"还记得她{phrase}蓝莓花店那把折叠雨伞是借的还是买的吗？"
    assert send(stack, question)["audit"]["reason_for_hold"] == "scoped_question"
    packet = stack.ask(question, room="A", branch="one", turn=2)
    assert "original" in packet and not packet["quotes"]
