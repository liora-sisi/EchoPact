"""Next-day previews with an empty model history and a real, synthetic archive."""
import json
import sqlite3

import pytest

from backend.memory.identity import grant_access, register_agent, set_owner
from backend.memory.pickup_continuity import PickupContinuity
from backend.memory.recent_handoff import RecentRoom
from scripts.next_day_demo import EXAMPLE, replay
from scripts.pickup_handoff_demo import BRANCH, OWNER, SOURCE, archive, utterance


ASK = EXAMPLE[2][1]
WHY = EXAMPLE[-1][1]


def setup_room(path, lines=EXAMPLE[:2]):
    db = str(path / "test.sqlite")
    register_agent(OWNER, "Synthetic", actor="test", db_path=db)
    rows = [utterance("here", i, line, at) for i, (at, line) in enumerate(lines)]
    archive(path, db, rows)
    return PickupContinuity(db, OWNER, SOURCE, "here", BRANCH), rows


def test_next_day_chain_without_history(tmp_path):
    _, friday, completion, sunday = replay(tmp_path)
    assert friday["action"] == "recall"
    assert friday["event"] == dict(item="书", original_day="2026-12-11", day="2026-12-12",
                                   days_from_today=1, status="待取")
    assert [e["quote"] for e in friday["evidence"]] == [x[1] for x in EXAMPLE[:2]]
    assert completion["action"] == "skip" and not completion["evidence"]
    assert sunday["action"] == "recall" and sunday["event"]["status"] == "已办完"
    assert sunday["event"]["days_from_today"] == -1
    assert [e["kind"] for e in sunday["evidence"]] == ["计划", "更正", "完成"]
    assert sunday["evidence"][:2] == friday["evidence"]
    with sqlite3.connect(tmp_path / "next-day.sqlite") as conn:
        for entry in sunday["evidence"]:
            assert conn.execute("SELECT content,source_ref,role,created_at FROM records_v1 WHERE record_id=?",
                                (entry["record_id"],)).fetchone() == tuple(
                entry[k] for k in ("quote", "source_ref", "role", "created_at"))
        assert conn.execute("SELECT count(*) FROM records_v1").fetchone()[0] == len(EXAMPLE)
        assert not conn.execute("SELECT count(*) FROM projection_claims").fetchone()[0]


def test_replacing_only_the_words_changes_calendar_and_all_sources(tmp_path):
    story = [
        ("2026-12-30T16:03:00Z", "明天去领相册。"),
        ("2026-12-30T16:04:00Z", "因为印刷延期，领相册改到下周一。"),
        ("2027-01-03T16:00:00Z", "我今天能去取吗？"),
        ("2027-01-04T10:00:00+08:00", "领到了！"),
        ("2027-01-05T08:00:00+08:00", "那当时为什么改期？"),
    ]
    _, question, _, last = replay(tmp_path, story)
    assert question["event"] == dict(item="相册", original_day="2027-01-01", day="2027-01-04",
                                     status="待取", days_from_today=0)
    assert last["event"]["status"] == "已办完"
    assert "印刷延期" in last["evidence"][1]["quote"]
    assert "书店" not in json.dumps(last, ensure_ascii=False)


@pytest.mark.parametrize("line,expected,status", [
    ("要不取书改到周六？", "clarify", "待确认"),
    ("取书可能改到周六。", "clarify", "待确认"),
    ("取消了。", "recall", "已取消"),
    ("取书取消了。", "recall", "已取消"),
    ("取书改到周六了。", "recall", "待取"),
    ("我周日还要去拿信封。", "clarify", None),
    ("周日去取包裹。", "clarify", None),
    ("取书改到周日。哦，改回周六。", "clarify", None),
    ("取书没有改到周六。", "clarify", None),
    ("她说取书改到周六。", "clarify", None),
    ("修表改到周六。", "clarify", None),
])
def test_no_unearned_certainty(tmp_path, line, expected, status):
    result = replay(tmp_path, [EXAMPLE[0], (EXAMPLE[1][0], line), EXAMPLE[2]])[-1]
    assert result["action"] == expected
    if status:
        assert result["event"]["status"] == status
        assert result["evidence"][-1]["quote"] == line
        if status == "待确认":
            assert result["event"]["day"] == "2026-12-11"  # last confirmed, not the suggestion
    else:
        assert result["event"] is None and not result["evidence"]


@pytest.mark.parametrize("line", [
    "我拿回来的是另一本书。", "她说书拿回来了。", "拿回来了？", "我梦见拿回来了。",
    "书已经买到了。", "我去拿了快递。", "我还没拿回来。", "刚刚在看电视。", "拿回来了，不过不是书。",
])
def test_never_close_the_wrong_pickup(tmp_path, line):
    result = replay(tmp_path, [*EXAMPLE[:3], (EXAMPLE[3][0], line), EXAMPLE[-1]])[-1]
    assert not result["event"] or result["event"]["status"] != "已办完"
    assert not any(e["kind"] == "完成" for e in result["evidence"])


def test_done_then_reopened_and_cancel_then_rebooked(tmp_path):
    later = ("2026-12-12T15:00:00+08:00", "我刚才说错了，其实还没拿回来。")
    result = replay(tmp_path, [*EXAMPLE[:4], later, EXAMPLE[4]])[-1]
    assert result["action"] == "recall" and result["event"]["status"] == "待取"
    assert [e["kind"] for e in result["evidence"]] == ["计划", "更正", "完成", "更正"]
    assert result["evidence"][-1]["quote"] == later[1]
    other = tmp_path / "another"
    other.mkdir()
    result = replay(other, [*EXAMPLE[:2], (EXAMPLE[2][0], "取书取消了。"),
                            (EXAMPLE[3][0], "取书改到周日。"), EXAMPLE[4]])[-1]
    assert result["event"]["status"] == "待取" and result["event"]["day"] == "2026-12-13"
    assert [e["kind"] for e in result["evidence"]] == ["计划", "更正", "取消", "更正"]


def test_read_only_drafts_retries_and_late_import(tmp_path):
    room, rows = setup_room(tmp_path)
    through = rows[-1]["record_id"]
    at = EXAMPLE[3][0]
    before = room.follow(ASK, through=through, as_of=at)
    assert room.follow("拿回来了。", through=through, as_of=at)["action"] == "skip"
    assert room.follow("天气很好。", through=through, as_of=at)["action"] == "skip"
    archive(tmp_path, room.db_path, rows)
    assert before == room.follow(ASK, through=through, as_of=at)
    assert before["event"]["status"] == "待取"
    new = utterance("here", 2, "拿回来了。", at)
    with pytest.raises(ValueError, match="对齐"):
        room.follow(WHY, through=new["record_id"], as_of=at)
    archive(tmp_path, room.db_path, [new])
    with pytest.raises(ValueError, match="对齐"):
        room.follow(WHY, through=through, as_of=at)
    after = room.follow(WHY, through=new["record_id"], as_of=at)
    assert after["event"]["status"] == "已办完"
    assert len(after["evidence"]) == 3


def test_no_implicit_carry_no_foreign_room_or_model_decision(tmp_path):
    room, rows = setup_room(tmp_path)
    archive(tmp_path, room.db_path, [
        utterance("here", 2, "取书改到周日。", EXAMPLE[2][0], role="assistant"),
        utterance("here", 0, "取书改到周日。", EXAMPLE[2][0], branch="other"),
        utterance("other", 0, "取书改到周日。", EXAMPLE[2][0]),
    ])
    through = "here-main-3"
    at = EXAMPLE[2][0]
    result = room.follow(ASK, through=through, as_of=at)
    assert [e["record_id"] for e in result["evidence"]] == [r["record_id"] for r in rows]
    blank = PickupContinuity(room.db_path, OWNER, SOURCE, "empty", BRANCH)
    assert not blank.follow(ASK, through=None, as_of=at)["evidence"]
    handle = RecentRoom(room.db_path, OWNER, SOURCE, "here", BRANCH).leave(through)
    carried = PickupContinuity(room.db_path, OWNER, SOURCE, "empty", BRANCH, handle)
    assert carried.follow(ASK, through=None, as_of=at) == result
    register_agent("other", "Other", actor="test", db_path=room.db_path)
    other = PickupContinuity(room.db_path, "other", SOURCE, "empty", BRANCH, handle)
    with pytest.raises(ValueError):
        other.follow(ASK, through=None, as_of=at)
    set_owner(rows[1]["record_id"], "other", actor="test", db_path=room.db_path)
    for obj, last in [(room, through), (carried, None)]:
        with pytest.raises(ValueError):
            obj.follow(ASK, through=last, as_of=at)


def test_short_bound_no_partial_quote_forgery_or_future(tmp_path, monkeypatch):
    room, rows = setup_room(tmp_path, [EXAMPLE[0], (EXAMPLE[1][0], "因为" + "雨" * 165 + "，取书改到周六。")])
    through = rows[-1]["record_id"]
    with pytest.raises(ValueError):
        room.follow(ASK, through=through, as_of=EXAMPLE[0][0])
    with pytest.raises(ValueError):
        room.follow(ASK, through=through, as_of="2026-12-11T10:00")
    result = room.follow(ASK, through=through, as_of=EXAMPLE[2][0])
    assert result["action"] == "clarify" and not result["evidence"]
    with pytest.raises(sqlite3.IntegrityError, match="immutable"), sqlite3.connect(room.db_path) as conn:
        conn.execute("UPDATE records_v1 SET content='取书改到周二。' WHERE record_id=?", (through,))
    monkeypatch.setattr("backend.memory.room_evidence._sha256_text", lambda _: "bad digest")
    with pytest.raises(ValueError, match="指纹"):
        room.follow(ASK, through=through, as_of=EXAMPLE[2][0])


# These two dialogues were held out until the first pass (1/4). They are
# regression cases from then on, never re-counted as independent acceptance.
BOOTS = [
    ("2026-11-16T09:26:00+08:00", "我周二去修鞋铺拿那双短靴。"),
    ("2026-11-16T15:12:00+08:00", "师傅说鞋底的胶还得多晾一天，改成周三去拿了。"),
    ("2026-11-16T17:20:00+08:00", "阳台那盆薄荷又冒新芽了。"),
    ("2026-11-17T08:45:00+08:00", "我最后定的是周几去拿来着？"),
    ("2026-11-18T16:38:00+08:00", "办完啦，短靴已经拿回来了。"),
    ("2026-11-19T09:52:00+08:00", "我当时怎么没按原来约好的日子去拿呀？"),
]
TWO_STOPS = [
    ("2026-11-23T10:17:00+08:00", "我周三去花店取花束。"),
    ("2026-11-23T14:49:00+08:00", "我周五去照相馆取照片。"),
    ("2026-11-23T20:05:00+08:00", "今天这锅栗子煮得真香。"),
    ("2026-11-24T09:04:00+08:00", "我说的是周几去取来着？"),
]


def test_new_phrasing_closing_reason_and_no_distracting_aside(tmp_path):
    _, quiet, schedule, _, explanation = replay(tmp_path, BOOTS)
    assert quiet["action"] == "skip" and not quiet["evidence"]
    for result, status, ids in [(schedule, "待取", [1, 2]), (explanation, "已办完", [1, 2, 5])]:
        assert result["action"] == "recall" and result["event"]["status"] == status
        assert result["event"]["day"] == "2026-11-18"
        assert [e["record_id"] for e in result["evidence"]] == [f"demo-main-{i}" for i in ids]


def test_two_stops_need_one_short_clarification(tmp_path):
    result = replay(tmp_path, TWO_STOPS)[-1]
    assert result["action"] == "clarify" and not result["evidence"]


def test_a_read_grant_is_not_authorship(tmp_path):
    room, rows = setup_room(tmp_path)
    register_agent("neighbour", "Other", actor="test", db_path=room.db_path)
    for row in rows:
        grant_access(row["record_id"], "neighbour", actor="test", db_path=room.db_path)
    other = PickupContinuity(room.db_path, "neighbour", SOURCE, "here", BRANCH)
    with pytest.raises(ValueError, match="共享材料"):
        other.follow(ASK, through=rows[-1]["record_id"], as_of=EXAMPLE[2][0])


def test_interleaved_appointments_and_older_scenes(tmp_path):
    room, rows = setup_room(tmp_path)
    archive(tmp_path, room.db_path, [utterance("here", 2, "我周五约了去理发。", EXAMPLE[2][0])])
    assert room.follow(WHY, through="here-main-3", as_of=EXAMPLE[-1][0])["action"] == "clarify"


def test_long_room_uses_pinned_tail_and_declining_lookup_is_quiet(tmp_path):
    filler = [("2026-12-08T08:00:00Z", f"墙上挂了第{i}幅画。") for i in range(110)]
    room, rows = setup_room(tmp_path, [*filler, *EXAMPLE[:2]])
    params = dict(through=rows[-1]["record_id"], as_of=EXAMPLE[2][0])
    assert room.follow("先别查了，今天就去拿行吗？", **params)["action"] == "skip"
    assert [e["quote"] for e in room.follow(ASK, **params)["evidence"]] == [s for _, s in EXAMPLE[:2]]
    assert room.follow(ASK, through=params["through"], as_of="2027-03-12T12:00:00Z")["action"] == "clarify"
