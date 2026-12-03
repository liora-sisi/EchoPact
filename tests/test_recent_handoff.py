"""Natural, source-grounded cross-room recall with no topic catalogue supplied."""

import json
import sqlite3

import pytest

from backend.memory.identity import register_agent, set_owner
from backend.memory.projection import claim_provenance
from backend.memory.recent_handoff import MAX_ROOMS, RecentRoom
from scripts.pickup_handoff_demo import BRANCH, OWNER, SOURCE, archive, utterance
from scripts.recent_handoff_demo import run


@pytest.fixture
def db(tmp_path):
    path = str(tmp_path / "local.sqlite3")
    register_agent(OWNER, "Synthetic", actor="test", db_path=path)
    return path


def chat(tmp_path, db, name, lines, incoming=None, owner=OWNER, branch=BRANCH):
    rows = []
    for i, line in enumerate(lines):
        role, text = line if isinstance(line, tuple) else ("user", line)
        rows.append(utterance(name, i, text, f"2026-12-03T11:{i:02d}:00+08:00", role=role, branch=branch))
    archive(tmp_path, db, rows, owner=owner)
    return RecentRoom(db, owner, SOURCE, name, branch, incoming), [r["record_id"] for r in rows]


def test_nine_originals_no_topic_list_and_an_implicit_correction(tmp_path):
    results = [result for _, result in run(tmp_path)]
    assert [r["trace"]["action"] for r in results] == [
        "skip", "recall", "recall", "skip", "recall", "recall", "recall", "recall"]
    assert [[x["record_id"] for x in r["evidence"]] for r in results] == [
        [], ["old-main-3"], ["old-main-4"], [], ["old-main-5", "old-main-6"],
        ["old-main-7"], ["old-main-8"], ["old-main-9"]]
    assert all(r["receipt"] is None for r in (results[0], results[3]))
    hit = results[4]
    saved = claim_provenance(hit["receipt"], OWNER, db_path=str(tmp_path / "recent.sqlite3"))
    assert json.loads(saved["claim"]["content"]) == hit["trace"]
    assert {r["record_id"] for r in saved["evidence"]} == {
        "old-main-5", "old-main-6", "new-main-4", "new-main-5"}


@pytest.mark.parametrize("subject", ["纸雕灯塔", "海盐面包", "山雀贴纸", "云杉木盒"])
def test_replace_subject_and_reopen_without_registration(db, tmp_path, subject):
    text = f"{subject}放在窗台上。"
    old, ids = chat(tmp_path, db, "old", [text, "我刚才说错了，是衣柜里。"])
    handle = old.leave(ids[-1])
    assert old.leave(ids[-1]) == handle
    saved = claim_provenance(handle, OWNER, db_path=db)
    assert subject not in saved["claim"]["content"]
    new, questions = chat(tmp_path, db, "new", [f"我还惦记那件{subject}。", "后来到底放哪儿了？"], handle)
    result = new.receive(questions[-1])
    assert [x["quote"] for x in result["evidence"]] == [text, "我刚才说错了，是衣柜里。"]
    assert result == new.receive(questions[-1])
    assert all(x["role"] == "user" and x["source_ref"].startswith("synthetic://old/") for x in result["evidence"])


def test_cutoff_role_scope_and_question_are_not_answers(db, tmp_path):
    old, ids = chat(tmp_path, db, "old", [
        ("assistant", "露天电影定在明天。"), ("tool", "露天电影已取消。"),
        "露天电影是哪天？", "她说“露天电影在周六”。", "我把折叠雨伞带回来了。",
        "露天电影定在周五。"])
    chat(tmp_path, db, "old", ["露天电影在周一。"], branch="alternate")
    handle = old.leave(ids[-2])
    new, questions = chat(tmp_path, db, "new", ["上次露天电影定在哪天？"], handle)
    assert new.receive(questions[0])["trace"]["action"] == "miss"
    later = RecentRoom(db, OWNER, SOURCE, "new", BRANCH, old.leave(ids[-1]))
    assert later.receive(questions[0])["trace"]["evidence"] == ids[-1:]
    with pytest.raises(ValueError, match="本房"):
        RecentRoom(db, OWNER, SOURCE, "old", BRANCH, handle).leave(ids[2])


def test_no_old_quotes_on_hug_missing_topic_or_unresolved_collision(db, tmp_path, monkeypatch):
    old, ids = chat(tmp_path, db, "old", ["蓝色帆布包在车上。", "红色帆布包在桌上。"])
    new, q = chat(tmp_path, db, "new", [
        "后来到底放哪儿了？", "帆布包真可爱。", "先抱一会儿。", "后来到底放哪儿了？",
        "上次帆布包放在哪里？", "原来的法语课几点上呀？"], old.leave(ids[-1]))
    read = RecentRoom._read_body

    def check(self, conn, row):
        assert row["record_id"] in q
        return read(self, conn, row)

    monkeypatch.setattr(RecentRoom, "_read_body", check)
    answers = [new.receive(rid) for rid in q]
    assert [r["trace"]["action"] for r in answers] == ["clarify", "skip", "skip", "miss", "clarify", "miss"]
    assert all(not r["evidence"] and not r["receipt"] for r in answers)


def test_new_subject_beats_previous_and_generic_phrasing_does_not_match(db, tmp_path):
    old, ids = chat(tmp_path, db, "old", [
        "我把陶瓷胸针放好了。", "周四去取画册。", "那家桂花米糕我喜欢少糖的。"])
    new, q = chat(tmp_path, db, "new", [
        "说起陶瓷胸针。", "后来哪天去取画册？", "我又忘了，那家苹果派我喜欢哪种？"], old.leave(ids[-1]))
    assert new.receive(q[1])["trace"]["evidence"] == [ids[1]]
    assert new.receive(q[2])["evidence"] == []


def test_later_mentions_and_long_correction_chains_cannot_be_silently_cut(db, tmp_path):
    old, ids = chat(tmp_path, db, "old", [
        "我们去南门花市碰头。", "陶瓷胸针放在抽屉。", "说错了，在衣柜。",
        "我刚才说错了，在车里。", "更正一下，是袋子里。"])
    middle, when = chat(tmp_path, db, "middle", ["南门花市临时关门，我们改去北门。"], old.leave(ids[-1]))
    new, q = chat(tmp_path, db, "new", [
        "上次我们去南门花市在哪里碰头？", "你还记得陶瓷胸针放哪了吗？"], middle.leave(when[0]))
    for rid, expected in zip(q, ["clarify", "miss"]):
        answer = new.receive(rid)
        assert answer["trace"]["action"] == expected and not answer["evidence"]


def test_access_is_checked_again_after_handoff(db, tmp_path):
    old, ids = chat(tmp_path, db, "old", ["纸雕灯塔放在窗台。"])
    key = old.leave(ids[0])
    register_agent("other", "Other", actor="test", db_path=db)
    new, questions = chat(tmp_path, db, "new", ["上次纸雕灯塔放在哪？"], key)
    other, their = chat(tmp_path, db, "other", ["上次纸雕灯塔放在哪？"], key, owner="other")
    with pytest.raises(ValueError, match="不能用|不可用"):
        other.receive(their[0])
    assert new.receive(questions[0])["evidence"]
    set_owner(ids[0], "other", actor="test", db_path=db)
    with pytest.raises(ValueError, match="不可用"):
        new.receive(questions[0])


def test_immutable_originals_and_late_import_before_cutoff(db, tmp_path):
    rows = [utterance("old", i, text, f"2026-12-03T10:0{i}:00+08:00") for i, text in enumerate(
        ["蓝莓酸奶放冰箱里了。", "这句话后来补进来了。", "不对，是冷藏柜。"])]
    archive(tmp_path, db, [rows[0], rows[2]])
    old = RecentRoom(db, OWNER, SOURCE, "old", BRANCH)
    key = old.leave(rows[-1]["record_id"])
    room, qs = chat(tmp_path, db, "next", ["上次蓝莓酸奶放哪了？"], key)
    with sqlite3.connect(db) as conn, pytest.raises(sqlite3.IntegrityError, match="immutable"):
        conn.execute("UPDATE records_v1 SET content='换了个说法' WHERE record_id=?", (rows[2]["record_id"],))
    archive(tmp_path, db, [rows[1]])
    with pytest.raises(ValueError, match="顺序"):
        room.receive(qs[0])


def test_recent_room_horizon_does_not_delete_originals_or_old_snapshots(db, tmp_path):
    first, ids = chat(tmp_path, db, "first", ["我把纸雕灯塔放在客厅。"])
    key = original = first.leave(ids[0])
    for index in range(MAX_ROOMS):
        old, turns = chat(tmp_path, db, f"later-{index}", [f"这次是散步第{index}天。"], key)
        key = old.leave(turns[-1])
    new, qs = chat(tmp_path, db, "fresh", ["上次纸雕灯塔放哪里？"], key)
    assert new.receive(qs[0])["trace"]["action"] == "miss"
    original_view = RecentRoom(db, OWNER, SOURCE, "fresh", BRANCH, original)
    assert original_view.receive(qs[0])["trace"]["evidence"] == ids


def test_acknowledgement_keeps_focus_but_a_topic_change_does_not(db, tmp_path):
    old, ids = chat(tmp_path, db, "old", ["玻璃风铃挂在阳台。"])
    room, qs = chat(tmp_path, db, "next", [
        "我还惦记玻璃风铃。", ("assistant", "嗯，我听着呢。"), "后来挂哪儿了？",
        "我还惦记玻璃风铃。", ("assistant", "对了，门口那个包裹呢？"), "后来放哪儿了？",
    ], old.leave(ids[-1]))
    answer = room.receive(qs[2])
    assert answer["trace"]["evidence"] == ids
    assert answer["trace"]["acknowledgement"] == qs[1]
    receipt = claim_provenance(answer["receipt"], OWNER, db_path=db)
    assert {r["record_id"] for r in receipt["evidence"]} == {*ids, *qs[:3]}
    assert room.receive(qs[-1])["trace"]["action"] == "clarify"


def test_same_topic_keeps_both_speakers_separate(db, tmp_path):
    old, ids = chat(tmp_path, db, "old", [
        "合唱排练我想选周四。", ("assistant", "合唱排练我建议选周三。"),
        ("assistant", "不对，应该是周二。")])
    room, qs = chat(tmp_path, db, "next", [
        "你上次建议合唱排练选哪天？", "上次我说合唱排练想选哪天？",
        "你上次说的和我说的合唱排练分别是几号？",
    ], old.leave(ids[-1]))
    assert room.receive(qs[0])["trace"]["evidence"] == ids[1:]
    assert room.receive(qs[1])["trace"]["evidence"] == ids[:1]
    assert room.receive(qs[2])["trace"]["action"] == "clarify"


def test_current_and_old_room_can_both_pass_thirty_two_turns(db, tmp_path):
    old, ids = chat(tmp_path, db, "old", ["起初说的桂花蛋糕。"] + ["随口聊几句。"] * 44 +
                    ["陶瓷胸针放在包里了。", "陶瓷胸针掉在门口了。"])
    room, qs = chat(tmp_path, db, "next", ["我在听。"] * 42 +
                    ["上次陶瓷胸针放哪了？", "上次说的桂花蛋糕呢？"], old.leave(ids[-2]))
    assert room.receive(qs[-2])["trace"]["evidence"] == [ids[-2]]
    assert room.receive(qs[-1])["trace"]["action"] == "miss"
    with sqlite3.connect(db) as conn:
        assert conn.execute("SELECT count(*) FROM records_v1").fetchone()[0] == len(ids) + len(qs)
