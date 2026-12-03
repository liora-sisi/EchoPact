"""Two arrangements travel together; only the chosen one's quotes are opened."""

import json

import pytest

from backend.memory.claim_conflicts import register_conflict
from backend.memory.identity import register_agent, set_owner
from backend.memory.pickup_handoff import PickupRoom
from backend.memory.projection import claim_provenance
from scripts.pickup_handoff_demo import BRANCH, OWNER, SOURCE, archive, utterance


def conversation(root, db, name, lines):
    rows = [utterance(name, i, text, f"2026-12-04T09:{i:02d}:00+08:00", role=role)
            for i, (role, text) in enumerate(lines)]
    archive(root, db, rows)
    return [row["record_id"] for row in rows]


def two_pickups(root, *, items=("书", "快递")):
    book, parcel = items
    db = str(root / "two.sqlite3")
    register_agent(OWNER, "Synthetic", actor="test", db_path=db)
    turns = conversation(root, db, "old", [
        ("user", f"我约好了周五去取{book}。"), ("user", f"因为店里盘点，取{book}改到周六。"),
        ("user", f"我周日去取{parcel}。"),
    ])
    old = PickupRoom(db, OWNER, SOURCE, "old", BRANCH)
    return db, old.receive(turns[-1])["handoff"]


@pytest.mark.parametrize("items", [("书", "快递"), ("画册", "外套")])
def test_only_the_focused_pickup_spends_quote_budget(tmp_path, monkeypatch, items):
    book, parcel = items
    db, handle = two_pickups(tmp_path, items=items)
    room = PickupRoom(db, OWNER, SOURCE, "new", BRANCH, handle)
    old_reads = []
    read = PickupRoom._read_body

    def observed(self, conn, row):
        if row["record_id"].startswith("old-"):
            old_reads.append(row["record_id"])
        return read(self, conn, row)

    monkeypatch.setattr(PickupRoom, "_read_body", observed)
    menu = room.opening_note()["items"]
    assert [(n["item"], n["current_day"]) for n in menu] == [(book, "周六"), (parcel, "周日")]
    assert old_reads == []
    ids = conversation(tmp_path, db, "new", [
        ("user", f"我给那本{book}留了个位置。"), ("user", "那我明天顺路去拿。"),
        ("user", f"那个{parcel}我也腾好地方了。"), ("user", "那我明天顺路去拿。"),
        ("user", "先抱一会儿。"), ("user", "那我明天顺路去拿。"),
    ])
    assert room.receive(ids[0])["trace"]["action"] == "skip"
    assert old_reads == []
    for pos, name, day, expected in (
        (1, book, "周六", ["old-main-1", "old-main-2"]), (3, parcel, "周日", ["old-main-3"]),
    ):
        old_reads.clear()
        response = room.receive(ids[pos])
        assert (response["reminder"]["item"], response["reminder"]["current_day"]) == (name, day)
        assert old_reads == response["trace"]["evidence"] == expected
        assert response["trace"]["antecedent"] == ids[pos - 1]
        assert response["handoff"] == handle
    old_reads.clear()
    ambiguous = room.receive(ids[-1])
    assert ambiguous["trace"]["action"] == "clarify" and old_reads == []
    assert all(name in ambiguous["trace"]["reason"] for name in items)
    assert ambiguous["receipt"] is None and ambiguous["evidence"] == []


def test_clarification_uses_the_original_question_and_only_the_chosen_sources(tmp_path):
    db, handle = two_pickups(tmp_path)
    room = PickupRoom(db, OWNER, SOURCE, "new", BRANCH, handle)
    ids = conversation(tmp_path, db, "new", [
        ("user", "当时为什么改期来着？"), ("assistant", "你说的是书还是快递？"),
        ("user", "我说的是书。"), ("user", "书和快递我都惦记着。"),
        ("user", "那我明天顺路去拿。"), ("user", "快递。"),
    ])
    assert room.receive(ids[0])["trace"]["action"] == "clarify"
    for position, question, item, evidence in (
        (2, 0, "书", ["old-main-1", "old-main-2"]),
        (5, 4, "快递", ["old-main-3"]),
    ):
        answer = room.receive(ids[position])
        assert answer["reminder"]["item"] == item
        assert answer["trace"]["evidence"] == evidence
        assert answer["trace"]["antecedent"] == ids[question]
        stored = claim_provenance(answer["receipt"], OWNER, db_path=db)
        assert json.loads(stored["claim"]["content"]) == answer["trace"]
        assert {e["record_id"] for e in stored["evidence"]} == {*evidence, ids[position], ids[question]}
    assert room.receive(ids[4])["trace"]["choices"] == ["书", "快递"]


def test_correction_reschedule_and_completion_stay_with_one_item(tmp_path):
    db, handle = two_pickups(tmp_path)
    room = PickupRoom(db, OWNER, SOURCE, "new", BRANCH, handle)
    ids = conversation(tmp_path, db, "new", [
        ("user", "改到周一。"), ("user", "快递。"), ("user", "书拿回来了。"),
        ("user", "我刚才说错了，那本书其实还没拿回来。"),
    ])
    pending = room.receive(ids[0])
    assert pending["trace"]["action"] == "clarify" and pending["handoff"] == handle
    result = room.receive(ids[-1])
    later = PickupRoom(db, OWNER, SOURCE, "later", BRANCH, result["handoff"])
    book, parcel = later.opening_note("书"), later.opening_note("快递")
    assert (book["status"], book["current_day"]) == ("待取", "周六")
    assert (parcel["status"], parcel["current_day"]) == ("待取", "周一")
    assert {q["record_id"] for q in parcel["evidence"].values()} == {"old-main-3", ids[0], ids[1]}
    assert {q["record_id"] for q in book["evidence"].values()} == {"old-main-1", "old-main-2", *ids[2:]}
    assert room.opening_note("快递")["current_day"] == "周日"
    assert room.receive(ids[-1])["handoff"] == result["handoff"]


def test_a_bundle_cannot_hide_member_access_or_a_dispute(tmp_path):
    db, handle = two_pickups(tmp_path)
    old = PickupRoom(db, OWNER, SOURCE, "old", BRANCH)
    original = old.receive("old-main-1")["handoff"]
    revised = old.receive("old-main-2")["handoff"]
    register_agent("other", "Other", actor="test", db_path=db)
    with pytest.raises(ValueError, match="便笺不可用"):
        PickupRoom(db, "other", SOURCE, "new", BRANCH, handle).opening_note()
    room = PickupRoom(db, OWNER, SOURCE, "new", BRANCH, handle)
    register_conflict("pickup-day", [{"claim_id": original}, {"claim_id": revised}], agent_id=OWNER, db_path=db)
    with pytest.raises(ValueError, match="有争议"):
        room.opening_note("书")
    set_owner("old-main-3", "other", actor="test", db_path=db)
    with pytest.raises(ValueError, match="便笺不可用"):
        room.opening_note()


def test_an_unrelated_subject_or_an_interrupted_question_cannot_move_a_pickup(tmp_path):
    db, handle = two_pickups(tmp_path)
    room = PickupRoom(db, OWNER, SOURCE, "new", BRANCH, handle)
    ids = conversation(tmp_path, db, "new", [
        ("user", "我给那本书留了个位置，牙医预约改到周一。"),
        ("user", "改到周三。"), ("assistant", "你说的是书还是快递在打折？"), ("user", "书。"),
        ("user", "先抱一会儿。"), ("user", "改到周二。"), ("user", "先吃饭吧。"), ("user", "快递。"),
        ("user", "周四去取画册。"), ("user", "书和快递都改到周三。"),
    ])
    for rid in ids:
        assert room.receive(rid)["handoff"] == handle
    assert room.receive(ids[8])["trace"]["action"] == "skip"
    assert "两件" in room.receive(ids[8])["trace"]["reason"]
    assert room.receive(ids[9])["trace"]["action"] == "clarify"


def test_existing_single_handoff_promotes_without_changing_the_old_one(tmp_path):
    db, _ = two_pickups(tmp_path)
    single = PickupRoom(db, OWNER, SOURCE, "old", BRANCH).receive("old-main-2")["handoff"]
    old = PickupRoom(db, OWNER, SOURCE, "new", BRANCH, single)
    ids = conversation(tmp_path, db, "new", [
        ("user", "周三去取外套。"), ("user", "外套要改到周一，书还是周六。"),
    ])
    first = old.receive(ids[0])
    assert first["trace"]["item"] == "外套"
    later = PickupRoom(db, OWNER, SOURCE, "later", BRANCH, old.receive(ids[1])["handoff"])
    assert later.opening_note("外套")["current_day"] == "周一"
    assert later.opening_note("书")["current_day"] == old.opening_note()["current_day"] == "周六"


def test_only_the_actual_clarification_can_complete_a_pending_change(tmp_path):
    db, handle = two_pickups(tmp_path)
    current = PickupRoom(db, OWNER, SOURCE, "new", BRANCH, handle)
    ids = conversation(tmp_path, db, "new", [
        ("user", "那本书我给它留了位置。"), ("user", "因为那个快递，改到周一。"),
    ])
    unresolved = current.receive(ids[-1])
    assert unresolved["trace"]["choices"] == ["书", "快递"]
    assert unresolved["handoff"] == handle
    prompt = utterance("new", 2, unresolved["trace"]["reason"], "2026-12-04T09:02:00+08:00", role="assistant")
    selected = utterance("new", 3, "那本书。", "2026-12-04T09:03:00+08:00")
    archive(tmp_path, db, [prompt, selected])
    updated = current.receive(selected["record_id"])
    assert updated["trace"]["action"] == "update"
    assert updated["trace"]["evidence"] == [ids[-1], selected["record_id"]]
    later = PickupRoom(db, OWNER, SOURCE, "later", BRANCH, updated["handoff"])
    assert later.opening_note("书")["current_day"] == "周一"
    assert later.opening_note("快递")["current_day"] == "周日"
