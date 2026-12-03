"""Same local pickup story, with changes to evidence rather than to the expected route."""

import json
import sqlite3

import pytest

from backend.memory.claim_conflicts import record_decision, register_conflict
from backend.memory.identity import register_agent, set_owner
from backend.memory.pickup_handoff import PickupRoom
from backend.memory.projection import claim_provenance
from scripts.pickup_handoff_demo import BRANCH, OWNER, SOURCE, archive, run, utterance


def seed(directory, first="周五去书店取书。", second="因为书店盘点，取书改到周六。"):
    db = str(directory / "records.sqlite3")
    register_agent(OWNER, "Synthetic", actor="test", db_path=db)
    a = utterance("A", 0, first, "2026-12-01T10:00:00+08:00")
    b = utterance("A", 1, second, "2026-12-01T11:00:00+08:00")
    archive(directory, db, [a, b])
    old = PickupRoom(db, OWNER, SOURCE, "A", BRANCH)
    return db, old, old.receive(b["record_id"])["handoff"]


def test_three_rooms_with_restart_and_persisted_reason(tmp_path):
    result = run(tmp_path)
    note = result["opening"]
    assert (note["original_day"], note["current_day"], note["status"]) == ("周五", "周六", "待取")
    assert result["ordinary_mention"]["evidence"] == []
    trace = result["saved_recall_reason"]
    assert trace["action"] == "recall" and "上一句" in trace["reason"]
    assert trace["antecedent"] == "B-main-1" and trace["turn"] == "B-main-2"
    assert trace["evidence"] == ["A-main-1", "A-main-2"]
    done = result["after_reopen"]
    assert done["status"] == "已办完" and done["evidence"]["done"]["quote"] == "书拿回来了。"
    assert done["evidence"]["original"] == note["evidence"]["original"]
    assert result["read_back"] == [note["evidence"]["original"], note["evidence"]["change"]]
    db = str(tmp_path / "records.sqlite3")
    stored = claim_provenance(result["receipt_id"], OWNER, db_path=db)
    assert json.loads(stored["claim"]["content"]) == trace
    assert {r["record_id"] for r in stored["evidence"]} == {"A-main-1", "A-main-2", "B-main-1", "B-main-2"}
    # Every displayed quote and pointer can be independently re-opened in the archive.
    with sqlite3.connect(db) as conn:
        for item in done["evidence"].values():
            row = conn.execute("SELECT content,source_ref FROM records_v1 WHERE record_id=?",
                               (item["record_id"],)).fetchone()
            assert row == (item["quote"], item["source_ref"])


def test_replacing_raw_words_changes_item_dates_and_readback(tmp_path):
    db, old, handle = seed(tmp_path, "星期三去领取包裹。", "领取包裹改到星期天。")
    assert old.receive("A-main-2")["handoff"] == handle
    room = PickupRoom(db, OWNER, SOURCE, "B", BRANCH, handle)
    note = room.opening_note()
    assert (note["item"], note["original_day"], note["current_day"]) == ("包裹", "周三", "周日")
    question = utterance("B", 0, "那个包裹为什么改期呀？", "2026-12-02T11:00:00+08:00")
    archive(tmp_path, db, [question])
    response = room.receive(question["record_id"])
    assert response["trace"]["action"] == "recall"
    assert [r["quote"] for r in response["evidence"]] == ["星期三去领取包裹。", "领取包裹改到星期天。"]
    assert "盘点" not in json.dumps(response, ensure_ascii=False)


def test_only_the_triggered_turn_reads_old_room_bodies(tmp_path, monkeypatch):
    db, _, handle = seed(tmp_path)
    room = PickupRoom(db, OWNER, SOURCE, "B", BRANCH, handle)
    rows = [utterance("B", 0, "我给那本书留了个位置。", "2026-12-04T09:00:00+08:00"),
            utterance("B", 1, "那我明天顺路去拿。", "2026-12-04T09:01:00+08:00")]
    archive(tmp_path, db, rows)
    bodies = []
    read = PickupRoom._read_body

    def observed(self, conn, row):
        bodies.append(row["record_id"])
        return read(self, conn, row)

    monkeypatch.setattr(PickupRoom, "_read_body", observed)
    assert room.receive(rows[0]["record_id"])["evidence"] == []
    assert bodies == ["B-main-1"]
    bodies.clear()
    room.receive(rows[1]["record_id"])
    assert bodies == ["B-main-1", "B-main-2", "A-main-1", "A-main-2"]


def test_only_confirmed_change_or_completion_updates_the_handoff(tmp_path):
    db, old, handle = seed(tmp_path)
    # An earlier turn cannot see a change already archived later in the same branch.
    earlier = old.receive("A-main-1")["handoff"]
    assert PickupRoom(db, OWNER, SOURCE, "B", BRANCH, earlier).opening_note()["current_day"] == "周五"
    room = PickupRoom(db, OWNER, SOURCE, "B", BRANCH, handle)
    lines = [
        ("书拿回来了。", "assistant"), ("书拿回来了？", "user"), ("书还没拿回来。", "user"),
        ("她说“书拿回来了”。", "user"), ("那本书也许改到周日。", "user"),
        ("取书改到周一。", "user"), ("书拿回来了。", "user"),
    ]
    rows = [utterance("B", i, text, f"2026-12-04T12:{i:02d}:00+08:00", role=role)
            for i, (text, role) in enumerate(lines)]
    archive(tmp_path, db, rows)
    for row, status, day in zip(rows, ["待取"] * 4 + ["待确认", "待取", "已办完"], ["周六"] * 5 + ["周一"] * 2):
        new_handle = room.receive(row["record_id"])["handoff"]
        note = PickupRoom(db, OWNER, SOURCE, "C", BRANCH, new_handle).opening_note()
        assert (note["status"], note["current_day"]) == (status, day)
    assert room.receive(rows[-1]["record_id"])["handoff"] == new_handle
    assert room.opening_note()["status"] == "待取"  # the original handoff still opens


def test_subject_gap_different_object_and_room_scope(tmp_path):
    db, _, handle = seed(tmp_path)
    room = PickupRoom(db, OWNER, SOURCE, "B", BRANCH, handle)
    lines = ["我给那本书留了个位置。", "那个包裹我明天顺路去拿。", "那我明天顺路去拿。",
             "那本书和快递，我明天去拿。", "书店改到周日开门。", "快递拿回来了。"]
    rows = [utterance("B", i, text, f"2026-12-04T12:{i:02d}:00+08:00") for i, text in enumerate(lines)]
    other = utterance("B", 0, "取书改到周日。", "2026-12-04T11:00:00+08:00", branch="alternate")
    archive(tmp_path, db, [*rows, other])
    for row in rows:
        response = room.receive(row["record_id"])
        assert response["receipt"] is None and response["handoff"] == handle and response["evidence"] == []
    assert room.receive(rows[2]["record_id"])["trace"]["action"] == "clarify"
    assert room.receive(rows[3]["record_id"])["trace"]["action"] == "clarify"
    with pytest.raises(ValueError):
        room.receive(other["record_id"])
    register_agent("another-family", "Other synthetic household", actor="test", db_path=db)
    with pytest.raises(ValueError):
        PickupRoom(db, "another-family", SOURCE, "B", BRANCH, handle).opening_note()
    set_owner("A-main-2", "another-family", actor="test", db_path=db)
    with pytest.raises(ValueError):
        room.opening_note()  # a previously readable handle no longer reveals its note


def test_implicit_change_and_reason_use_the_adjacent_turn(tmp_path):
    db, _, handle = seed(tmp_path, "周五去取书。", "因为周五要加班，那就改周日。")
    room = PickupRoom(db, OWNER, SOURCE, "B", BRANCH, handle)
    assert room.opening_note()["current_day"] == "周日"
    done = utterance("B", 0, "书拿回来了。", "2026-12-06T12:00:00+08:00")
    why = utterance("B", 1, "当时为什么改期来着？", "2026-12-06T12:01:00+08:00")
    archive(tmp_path, db, [done, why])
    result = room.receive(why["record_id"])
    assert result["trace"]["antecedent"] == done["record_id"]
    assert result["reminder"]["status"] == "已办完"
    assert [r["quote"] for r in result["evidence"]] == ["周五去取书。", "因为周五要加班，那就改周日。"]


def test_corrected_completion_survives_new_rooms_and_can_be_finished_again(tmp_path):
    db, _, planned = seed(tmp_path)
    finished = utterance("B", 0, "书拿回来了。", "2026-12-05T10:00:00+08:00")
    correction = utterance("C", 0, "我刚才说错了，那本书其实还没拿回来。", "2026-12-05T10:05:00+08:00")
    why = utterance("D", 0, "那本书当时为什么改期呀？", "2026-12-05T11:00:00+08:00")
    status = utterance("D", 1, "那本书我拿回来了吗？", "2026-12-05T11:01:00+08:00")
    collected = utterance("D", 2, "我已经把那本书取回来了。", "2026-12-05T15:00:00+08:00")
    archive(tmp_path, db, [finished, correction, why, status, collected])

    def room(name, handle):
        return PickupRoom(db, OWNER, SOURCE, name, BRANCH, handle)

    done = room("B", planned).receive(finished["record_id"])["handoff"]
    corrected = room("C", done).receive(correction["record_id"])
    assert corrected["trace"]["action"] == "update"
    assert [e["quote"] for e in corrected["evidence"]] == [finished["content"], correction["content"]]
    reopened = corrected["handoff"]
    current = room("D", reopened)
    opening = current.opening_note()
    assert (opening["status"], opening["current_day"]) == ("待取", "周六")
    assert "done" not in opening["evidence"]
    assert opening["evidence"]["retracted_done"]["record_id"] == finished["record_id"]
    assert opening["evidence"]["completion_correction"]["record_id"] == correction["record_id"]
    assert current.receive(why["record_id"])["trace"]["evidence"] == ["A-main-1", "A-main-2"]
    answer = current.receive(status["record_id"])
    assert answer["reminder"]["status"] == "待取"
    assert correction["record_id"] in answer["trace"]["evidence"]

    latest = current.receive(collected["record_id"])["handoff"]
    final = room("E", latest).opening_note()
    assert final["status"] == "已办完"
    assert final["evidence"]["done"]["quote"] == collected["content"]
    assert final["evidence"]["completion_correction"] == opening["evidence"]["completion_correction"]
    assert room("C", done).receive(correction["record_id"])["handoff"] == reopened
    assert room("C", done).opening_note()["evidence"]["done"]["quote"] == finished["content"]

    register_agent("other", "Other", actor="test", db_path=db)
    set_owner(correction["record_id"], "other", actor="test", db_path=db)
    with pytest.raises(ValueError, match="便笺不可用"):
        room("E", latest).opening_note()
    assert room("C", done).opening_note()["status"] == "已办完"


def test_only_a_present_personal_denial_can_reopen_the_named_item(tmp_path):
    db, _, planned = seed(tmp_path, "周五去取包裹。", "取包裹改到周六。")
    done = utterance("B", 0, "包裹取到了。", "2026-12-05T10:00:00+08:00")
    archive(tmp_path, db, [done])
    handle = PickupRoom(db, OWNER, SOURCE, "B", BRANCH, planned).receive(done["record_id"])["handoff"]
    controls = [
        ("我还没把那个包裹拿回来。", "assistant"),
        ("你说那个包裹还没拿回来吗？", "user"),
        ("她说那个包裹还没拿回来。", "user"),
        ("我当时说的是“那个包裹还没拿回来”。", "user"),
        ("昨天那个包裹还没拿回来。", "user"),
        ("如果那个包裹还没拿回来，就打电话。", "user"),
        ("我没拿包裹。", "user"),
        ("我没去取包裹。", "user"),
        ("我刚才说错了，那本书其实还没拿回来。", "user"),
        ("包裹拿回来了，书还没拿回来。", "user"),
    ]
    rows = [utterance("C", i, text, f"2026-12-06T10:{i:02d}:00+08:00", role=role)
            for i, (text, role) in enumerate(controls)]
    denial = utterance("C", len(rows), "我还没把那个包裹拿回来。", "2026-12-06T10:10:00+08:00")
    archive(tmp_path, db, [*rows, denial])
    current = PickupRoom(db, OWNER, SOURCE, "C", BRANCH, handle)
    for row in rows:
        assert current.receive(row["record_id"])["handoff"] == handle
    result = current.receive(denial["record_id"])
    assert result["trace"]["evidence"] == [done["record_id"], denial["record_id"]]
    assert PickupRoom(db, OWNER, SOURCE, "D", BRANCH, result["handoff"]).opening_note()["status"] == "待取"


def test_correcting_a_completion_does_not_confirm_a_tentative_day(tmp_path):
    db, _, handle = seed(tmp_path, "周五去取书。", "那本书也许改到周日。")
    rows = [
        utterance("B", 0, "书拿回来了。", "2026-12-05T10:00:00+08:00"),
        utterance("B", 1, "刚才我说错了我其实还没拿到那本书", "2026-12-05T10:05:00+08:00"),
    ]
    archive(tmp_path, db, rows)
    current = PickupRoom(db, OWNER, SOURCE, "B", BRANCH, handle)
    # Receiving only the final turn must also work when nothing saved an intermediate handoff.
    changed = current.receive(rows[1]["record_id"])
    note = PickupRoom(db, OWNER, SOURCE, "C", BRANCH, changed["handoff"]).opening_note()
    assert (note["status"], note["current_day"]) == ("待确认", "周五")
    assert note["evidence"]["uncertain"]["quote"] == "那本书也许改到周日。"
    assert note["evidence"]["completion_correction"]["record_id"] == rows[1]["record_id"]


@pytest.mark.parametrize("report", ["周五没取书。", "周六尚未拿书。"])
def test_a_denial_with_a_weekday_does_not_create_a_pickup(tmp_path, report):
    _, _, handle = seed(tmp_path, first=report, second="好。")
    assert handle is None


def test_formally_disputed_handoff_obeys_existing_decision(tmp_path):
    db, old, handle = seed(tmp_path)
    early = old.receive("A-main-1")["handoff"]
    refs = [{"claim_id": early}, {"claim_id": handle}]
    dispute = register_conflict("synthetic-pickup-day", refs, agent_id=OWNER, db_path=db)["conflict_id"]
    room = PickupRoom(db, OWNER, SOURCE, "B", BRANCH, handle)
    with pytest.raises(ValueError, match="有争议"):
        room.opening_note()
    record_decision(dispute, "confirm_claim", target_claim=refs[1], agent_id=OWNER, db_path=db)
    assert room.opening_note()["current_day"] == "周六"
    with pytest.raises(ValueError, match="有争议"):
        PickupRoom(db, OWNER, SOURCE, "B", BRANCH, early).opening_note()


def test_two_private_histories_answer_the_same_question_from_their_own_evidence(tmp_path):
    db = str(tmp_path / "two-homes.sqlite3")
    agreements = {"青禾": ("周六", "书店盘点"), "白果": ("周日", "书还在路上")}
    handles, receipts = {}, {}
    for owner, (day, cause) in agreements.items():
        register_agent(owner, owner, actor="test", db_path=db)
        room_id = owner + "-old"
        schedule = utterance(room_id, 0, "我约好了周五去取书。", "2026-12-01T10:00:00+08:00")
        revision = utterance(room_id, 1, f"因为{cause}，取书改到{day}。", "2026-12-02T10:00:00+08:00")
        archive(tmp_path, db, [schedule, revision], owner=owner)
        handles[owner] = PickupRoom(db, owner, SOURCE, room_id, BRANCH).receive(revision["record_id"])["handoff"]

    for owner, (day, cause) in agreements.items():
        other = next(name for name in agreements if name != owner)
        room_id = owner + "-new"
        room = PickupRoom(db, owner, SOURCE, room_id, BRANCH, handles[owner])
        for pos, prefix in enumerate(("", f"今天叫我{other}。")):
            question = utterance(room_id, pos, prefix + "那本书后来为什么改期呀？",
                                 f"2026-12-04T12:0{pos}:00+08:00")
            archive(tmp_path, db, [question], owner=owner)
            result = room.receive(question["record_id"])
            assert result["reminder"]["current_day"] == day
            assert result["evidence"][1]["quote"] == f"因为{cause}，取书改到{day}。"
            assert result["trace"]["evidence"] == [owner + "-old-main-1", owner + "-old-main-2"]
        receipts[owner] = result["receipt"]
        with pytest.raises(ValueError, match="便笺不可用"):
            PickupRoom(db, owner, SOURCE, room_id, BRANCH, handles[other]).opening_note()

    for owner, receipt in receipts.items():
        other = next(name for name in agreements if name != owner)
        assert claim_provenance(receipt, other, db_path=db) is None
        own = claim_provenance(receipt, owner, db_path=db)
        assert {e["record_id"] for e in own["evidence"]} == {
            owner + "-new-main-2", owner + "-old-main-1", owner + "-old-main-2",
        }
