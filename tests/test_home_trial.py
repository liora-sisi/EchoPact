"""Use only new conversations, an isolated SQLite store, and an offline client."""
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

import pytest

from backend.memory.home_trial import build, recall, record
from backend.memory.identity import register_agent, set_owner
from backend.memory.records_v1 import _connect_readonly
from backend.memory.reviewed_topics import branch_fingerprint
from scripts import home_trial_recall as bridge
from scripts.pickup_handoff_demo import archive, utterance
from scripts.prepare_home_trial import OFFICIAL, publish, snapshot


def original(root):
    db = root / "synthetic.sqlite3"
    register_agent("owner", "Sample", actor="test", db_path=str(db))
    register_agent("another", "Sample", actor="test", db_path=str(db))
    rows = []
    for index, (room, role, phase, content) in enumerate([
        ("pinned", "user", "", "陶瓷胸针先放在抽屉。"),
        ("pinned", "user", "", "我刚才说错了，是在蓝色布袋。"),
        ("pinned", "assistant", "thoughts", "折叠部分甲"),
        ("pinned", "assistant", "reasoning_recap", "折叠部分乙"),
        ("pinned", "assistant", "final_answer", "彩色玻璃风铃在窗边。"),
        ("pinned", "tool", "", "工具的报告"),
        ("other-room", "user", "", "另一个人的帆布包在门后。"),
    ]):
        row = utterance(room, index, content, f"2026-11-01T00:0{index}:00+08:00", role=role)
        row.update(source_kind=OFFICIAL, source_ref="test://archive/content?type=text" +
                   ("&phase=" + phase if phase else ""))
        rows.append(row)
    archive(root, str(db), rows, owner="owner")
    with closing(_connect_readonly(str(db))) as conn:
        digest = branch_fingerprint(conn, ("main", "pinned", OFFICIAL))
    plan = dict(schema="echo-room-summary-trial-v1", branch="main", room="pinned", source=OFFICIAL,
                records=6, principal="owner", branch_sha256=digest)
    return db, plan


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def test_body_only_new_identity_replay_and_no_fallback_to_source(tmp_path, monkeypatch):
    source, plan = original(tmp_path)
    before = digest(source)
    target = tmp_path / "trial"
    monkeypatch.setattr(bridge, "PRIVATE", target)
    records = snapshot(source, plan)
    assert [r["record_id"] for r in records] == ["m1", "m2", "m5"]
    published = publish(target, records)
    assert published["body_records"] == 3
    db = bridge.private_db()
    after = digest(db)
    assert all(text.encode() not in db.read_bytes() for text in
               ("折叠部分甲", "折叠部分乙", "另一个人的帆布包", "工具的报告", "test://archive/content"))
    packet = bridge.dispatch("--private", {"query": "上次陶瓷胸针放在哪儿了？"})
    assert set(packet) == {"ok", "mode", "action", "evidence"}
    assert packet["mode"] == "private" and packet["action"] == "recall"
    assert [item["ref"] for item in packet["evidence"]] == ["m1", "m2"]
    assert all(set(item) == {"ref", "role", "date", "quote"} and item["date"] == "2026-11-01"
               for item in packet["evidence"])
    assert bridge.dispatch("--private", {"query": "帆布包在哪儿？"})["evidence"] == []
    assert bridge.dispatch("--private", {"query": "玻璃风铃放哪了？"})["evidence"][0]["role"] == "assistant"
    assert before == digest(source) and after == digest(db)
    with pytest.raises(ValueError):
        publish(target, records)
    assert digest(db) == after
    with db.open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="unverified"):
        bridge.dispatch("--private", {"query": "陶瓷胸针"})


def test_snapshot_requires_exact_visible_room(tmp_path):
    db, plan = original(tmp_path)
    for change in ({"principal": "another"}, {"branch": "new"}, {"records": 3},
                   {"room": "other-room"}, {"selection": {}}, {"source": "other"}):
        with pytest.raises(ValueError):
            snapshot(db, {**plan, **change})
    set_owner("pinned-main-2", "another", actor="test", db_path=str(db))
    with pytest.raises(ValueError, match="not available"):
        snapshot(db, plan)


def test_no_private_mode_fallback_or_client_selected_path(tmp_path, monkeypatch):
    monkeypatch.setattr(bridge, "PRIVATE", tmp_path / "absent")
    with pytest.raises(FileNotFoundError):
        bridge.dispatch("--private", {"query": "陶瓷胸针"})
    db = bridge.demo_db(tmp_path)
    for bad in [{"db": str(db), "query": "陶瓷胸针"}, {"mode": "private", "query": "陶瓷胸针"},
                {"query": "问" * 501}, {"previous": "问" * 501, "query": "新问题"}, {"query": ""},
                {"query": ["原话"]}, {"query": "ok", "previous": False}]:
        with pytest.raises(ValueError):
            recall(db, bad, mode="demo")


def test_original_retrieval_and_natural_followup_return_only_matching_quotes(tmp_path):
    db = bridge.demo_db(tmp_path)
    before = digest(db)
    query = "后来到底放哪儿了？"
    assert recall(db, dict(query=query), mode="demo")["action"] == "clarify"
    result = recall(db, dict(query=query, previous="我还挂念那枚陶瓷胸针。"), mode="demo")
    assert [r["quote"] for r in result["evidence"]] == [bridge.DEMO[1][1], bridge.DEMO[2][1]]
    for q, action in (("老公，先抱一会儿。", "skip"), ("不用查记忆，我只是觉得陶瓷胸针好看。", "skip"),
                      ("之前的牙医约了哪一天？", "miss")):
        assert recall(db, dict(query=q), mode="demo") == dict(ok=True, mode="demo", action=action, evidence=[])
    assert digest(db) == before


def test_bounded_excerpt_keeps_long_message_tail(tmp_path):
    rows = [record(i, "user", "一段无关的铺垫。" * 70 + f"纸雕灯塔搬去了第{i}个展厅。",
                   f"2026-11-05T01:0{i}:00+08:00") for i in range(6)]
    db = build(tmp_path / "copy", rows)
    result = recall(db, {"query": "纸雕灯塔去了哪个展厅？"}, mode="demo")
    assert len(result["evidence"]) == 3
    for item in result["evidence"]:
        assert item["quote"] in rows[int(item["ref"][1:]) - 1]["content"]
        assert len(item["quote"]) <= 300 and "纸雕灯塔" in item["quote"]
    assert sum(len(item["quote"]) for item in result["evidence"]) <= 900


def test_question_words_and_chengdu_signature_alone_are_not_a_match(tmp_path):
    rows = [record(i, "assistant", "2026-11-01 15:00（成都）\n" + text, "2026-11-01T15:00:00+08:00")
            for i, text in enumerate(["我就是想出去走一走。", "我想不起来钥匙放哪儿了。",
                                      "我上次聊过别的主题。", "手账用方格纸。"])]
    db = build(tmp_path / "trial", rows)
    for q, action in [("嘿嘿，抱抱。😘", "skip"), ("我就是想你啦", "skip"),
                      ("别查 Echo，陪我说说话。", "skip"), ("上回蒸汽飞艇的登机牌放哪儿了？", "miss"),
                      ("你还记得成都吗？", "miss")]:
        p = recall(db, {"query": q}, mode="demo")
        assert p["action"] == action and not p["evidence"]
    answer = recall(db, {"query": "上次我们聊过手账的什么事呀？"}, mode="demo")
    assert [r["quote"] for r in answer["evidence"]] == ["手账用方格纸。"]


def test_day_scope_is_not_widened_by_more_specific_search(tmp_path):
    db = bridge.demo_db(tmp_path)
    for q in ("2026年12月2日陶瓷胸针放哪儿了？", "2026年12月2日我们在做什么？"):
        assert recall(db, {"query": q}, mode="demo")["evidence"] == []
    for q in ("2026年12月1日陶瓷胸针放哪？", "你还记得蓝色布袋吗？"):
        assert [r["ref"] for r in recall(db, {"query": q}, mode="demo")["evidence"]] == ["m2", "m3"]
    rows = [record(0, "user", "陶瓷胸针放在抽屉。", "2026-12-01T23:59:30+08:00"),
            record(1, "user", "不对，在蓝色布袋。", "2026-12-02T00:00:00+08:00")]
    db = build(tmp_path / "boundary", rows)
    res = recall(db, {"query": "2026年12月1日陶瓷胸针放哪？"}, mode="demo")
    assert [r["ref"] for r in res["evidence"]] == ["m1"]


def test_too_many_consecutive_corrections_do_not_send_an_obsolete_answer(tmp_path):
    rows = [record(i, "user", text, f"2026-11-04T12:0{i}:00+08:00") for i, text in enumerate([
        "陶瓷胸针放在抽屉。", "不对，在衣柜。", "我说错了，在蓝色布袋。", "更正一下，在红色布袋。"])]
    db = build(tmp_path / "chain", rows)
    for query in ("陶瓷胸针放哪儿了？", "你还记得红色布袋吗？"):
        assert recall(db, {"query": query}, mode="demo")["evidence"] == []


def test_desktop_protocol_does_not_echo_invalid_input():
    for request, ok in [({"query": "上次陶瓷胸针放在哪儿了？"}, True),
                        ({"query": "不要回显这行", "path": "not-allowed"}, False)]:
        p = subprocess.run([sys.executable, "-I", "-B", str(Path(bridge.__file__)), "--demo"],
                           input=json.dumps(request, ensure_ascii=False).encode(), capture_output=True, check=True)
        assert not p.stderr
        result = json.loads(p.stdout)
        if ok:
            assert result["mode"] == "demo" and len(result["evidence"]) == 2
        else:
            assert result == {"ok": False, "error": "unavailable"}
