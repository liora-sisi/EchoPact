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
