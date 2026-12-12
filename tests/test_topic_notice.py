"""Host-side, unsolicited pointers must stay narrower than a deliberate search."""
import hashlib
import json
from pathlib import Path

import pytest

from backend.mcp import brief_dialogue as dialogue
from backend.mcp import topic_notice
from backend.memory.identity import set_owner
from backend.memory import reviewed_topics as topics
from backend.memory.records_v1 import import_record_package
from scripts import topic_notice_replay as replay
from test_brief_dialogue import pair, pilot, ordinary
from test_summary_window_trial import add_row


MENTION = "我又路过展厅了，突然想起那两本相册。"


def listen(chat, text=MENTION, turn=1, room="home", branch="a"):
    return chat.listen(text, turn=turn, room=room, branch=branch)


def test_no_question_no_search_and_reviewed_update_included(pair, monkeypatch):
    gateway, _ = pair
    chat = dialogue.BriefDialogue(gateway)
    monkeypatch.setattr(type(gateway), "recall", lambda *a: pytest.fail("no whole-library search"))
    hint = listen(chat)
    assert hint["reason"] == "reviewed_mention" and hint["relation"] == "updates"
    assert hint["use"] == "prior_words_only" and "topic" not in hint
    assert "纸箱" not in json.dumps(hint, ensure_ascii=False)
    assert [gateway.expand(p["expand"])["content"] for p in hint["originals"]] == [
        "展厅的两本相册都放在书架上了。", "先把相册放进纸箱吧。", "已经移进纸箱了。"]
    assert listen(chat, "嗯嗯！", 2) is None
    assert listen(chat, MENTION, 3) is None
    assert listen(chat, "哈哈哈哈！", 4) is None
    back = listen(chat, "就那个呀。", 5)
    assert back["originals"] == hint["originals"] and back["intervening_asides"] == 1
    change = listen(chat, "那后来呢？", 6)
    assert change["relation"] == "updates" and change["originals"] == hint["originals"]
    assert listen(chat, "那后来呢？", 7) is None


def test_explicit_followup_keeps_ordinary_ranking(pair):
    gateway, _ = pair
    chat = dialogue.BriefDialogue(gateway)
    assert listen(chat)
    packet = chat.ask("后来呢？", room="home", branch="a", turn=2)
    assert packet.pop("reviewed_topic")["relation"] == "updates"
    assert packet == ordinary(gateway, "后来呢？")


def test_no_forced_lookup_for_ambiguous_or_off_limits_turns(pair, monkeypatch):
    chat = dialogue.BriefDialogue(pair[0])
    with monkeypatch.context() as m:
        m.setattr(topic_notice, "_connect_readonly", lambda *a: pytest.fail("unexpected archive read"))
        for n, text in enumerate(("老公，亲亲你。", "我下班了。", "相册", "晚安啦。",
                                  "不用查展厅的两本相册。", "我不想再提展厅的两本相册了。",
                                  "昨天展厅的两本相册", "找原话：“昨天展厅的两本相册”", "我说错了，展厅的两本相册",
                                  "展厅的两本相册和雨伞挂在门口", "展厅的两本相册" * 64,
                                  "上一间房展厅的两本相册", "第一次展厅的两本相册")):
            assert listen(chat, text, n) is None


def test_no_mismatched_or_repeated_context(pair):
    gateway, _ = pair
    chat = dialogue.BriefDialogue(gateway)
    for override in ({"room": "other"}, {"branch": "other"}, {"turn": 4}, {"text": "那几杯茶后来呢？"}):
        chat.clear()
        assert listen(chat)
        assert listen(chat, **dict({"turn": 2, "text": "后来呢？"}, **override)) is None
    for interrupt in ("先别翻旧话。", "我出去开会了。", "先到这里。"):
        assert listen(chat)
        assert listen(chat, interrupt, 2) is None
        assert listen(chat, "后来呢？", 3) is None
    assert listen(chat)
    for n in range(2, 6):
        assert listen(chat, "嘿嘿", n) is None
    assert listen(chat, "刚才那个", 6) is None


@pytest.mark.parametrize("damage", ["branch", "identity", "index", "budget"])
def test_never_revive_stale_sources_after_notice(pair, damage, monkeypatch):
    gateway, _ = pair
    chat = dialogue.BriefDialogue(gateway)
    assert listen(chat)
    if damage == "identity":
        set_owner("fiction-8", "agt-peer", actor="test", db_path=gateway.db_path)
    elif damage == "branch":
        add_row(Path(gateway.db_path), 9, "另有安排。")
    elif damage == "index":
        Path(gateway.reviewed_topic_index).write_text("{}", encoding="utf-8")
    else:
        monkeypatch.setattr(dialogue, "_fits_brief", lambda *a: False)
    assert listen(chat, "刚刚那个呀", 2) is None
    assert listen(chat, turn=3) is None


def test_prior_words_and_reply_are_both_grounded(pair, monkeypatch):
    gateway, _ = pair
    db = Path(gateway.db_path)
    add_row(db, 9, "那幅溪边水彩画你还喜欢吗？", role="user")
    add_row(db, 10, "中间是工具记录。", phase="commentary")
    add_row(db, 11, "喜欢那幅溪边水彩画。")
    room = json.loads(Path(gateway.reviewed_topic_index).read_bytes())["windows"][0]
    scope = (room["branch"], room["room"], room["source"])
    conn = topic_notice._connect_readonly(str(db))
    try:
        room["branch_sha256"] = topics.branch_fingerprint(conn, scope)
        rows = conn.execute("SELECT record_id,content FROM records_v1 WHERE id > 0 ORDER BY id").fetchall()[-3:]
    finally:
        conn.close()
    room["members"] = [[rid, hashlib.sha256(body.encode()).hexdigest()] for rid, body in rows]
    room.update(start=9, count=3, events=[dict(topic="溪边水彩画", spans=[[i, 0, len(row[1])] for i, row in enumerate(rows)])])
    index = dict(windows=[room], principal=gateway.agent_id)
    monkeypatch.setattr(topics, "load_index", lambda *a, **k: index)
    chat = dialogue.BriefDialogue(gateway)
    hint = listen(chat, "又看见那幅溪边水彩画了。")
    assert [point["role"] for point in hint["originals"]] == ["user", "assistant"]
    assert [gateway.expand(p["expand"])["content"] for p in hint["originals"]] == [rows[0][1], rows[2][1]]
    # Removing the actual source overlap must also remove the hint.
    room["events"][0]["spans"] = [[1, 0, len(rows[1][1])]]
    assert listen(dialogue.BriefDialogue(gateway), "又看见那幅溪边水彩画了。") is None


def test_shared_phrases_are_counted_per_original_not_per_window(pair, monkeypatch):
    gateway, _ = pair
    sample = dict(windows=[dict(events=[dict(topic="随口说说展厅门口")])] * 2)
    rows = [dict(record_id=str(n)) for n in range(4)]
    monkeypatch.setattr(topics, "_checked_window", lambda *a: (rows, ["随口说说展厅门口"] + ["随口说说"] * 3))
    cache = topic_notice.CommonClues()
    assert cache.filter(None, gateway, sample, {"随口", "展厅", "门口"}) == {"展厅", "门口"}
    assert "展厅" not in repr(cache._frequent)


def test_reviewed_correction_overlap_is_never_sent_alone():
    point = dict(record_id="r", offset=50, length=10)
    index = {"corrections": {"pairs": [([1, "r", "sha", 59, 5], [2, "r2", "sha2", 0, 3])]}}
    assert not topic_notice.qualifies(index, [point])
    assert topic_notice.qualifies(index, [{**point, "length": 9}])


def test_chronological_replay_keeps_forks_separate_and_prints_counts_only(pair, monkeypatch, capsys):
    gateway, _ = pair
    rows = []
    for i, (text, position, branches) in enumerate([
        (MENTION, 0, ["a", "b"]), ("换个话题吧。", 1, ["a"]),
        ("后来呢？", 1, ["b"]), ("后来呢？", 2, ["a"]),
    ]):
        rows.append(dict(record_id=f"later-{i}", source_kind="chatgpt-official-export-v1",
                         source_ref=f"fixture://later/{i}", conversation_id="later-room", role="user",
                         message_id=f"later-m{i}", created_at=f"2040-04-08T05:0{i}:00Z",
                         verified=False, authority="synthetic", content=text,
                         source_cutoff_at="2040-04-09T00:00:00Z", conflict_group_id=None,
                         branch_memberships=[dict(branch_id=b, position=position) for b in branches]))
    package = Path(gateway.db_path).parent / "later.json"
    package.write_text(json.dumps(dict(schema_version="echo-pact-records-v2", records=rows)), encoding="utf-8")
    import_record_package(str(package), db_path=gateway.db_path, owner_agent_id=gateway.agent_id, actor="test")
    monkeypatch.setenv("ECHO_PACT_MCP_AGENT_ID", gateway.agent_id)
    monkeypatch.setenv("ECHO_PACT_MCP_DB_PATH", gateway.db_path)
    before = hashlib.sha256(Path(gateway.db_path).read_bytes()).digest()
    assert replay.main(["--index", gateway.reviewed_topic_index]) == 0
    counts = json.loads(capsys.readouterr().out)
    assert all(type(v) in (int, bool) for v in counts.values())
    assert counts["messages"] == 4 and not counts["truncated"]
    assert counts["rooms"] == 1 and counts["branches"] == 2
    assert counts["branch_visits"] == 5 and counts["shared_messages"] == 1
    assert counts["branch_notices"] == 3 and counts["messages_with_notice"] == 2
    assert counts["checked_pointers"] == 9
    assert replay.replay(gateway, maximum=1)["truncated"]
    assert hashlib.sha256(Path(gateway.db_path).read_bytes()).digest() == before
    set_owner("fiction-8", "agt-peer", actor="test", db_path=gateway.db_path)
    assert replay.main(["--index", gateway.reviewed_topic_index]) == 1
    assert not capsys.readouterr().out
