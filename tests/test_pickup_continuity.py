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


# Both independently written stories failed on first use. They are regression
# fixtures now. The questions omit the item and the reason mentions a person.
MULTI_CLAUSE = [
    ("我跟琴行约好了，周五去拿修好的小提琴。",
     "刚接到通知，周五要加班，我跟琴行改约到周六了。",
     "我今天过去拿合适吗？", "我已经拿回来了。", "我当时为啥改到周六来着？", "修好的小提琴"),
    ("今天周四，我跟花店约好了，周五去取那盆栀子花。",
     "我周五得替同事顶班，刚跟花店说了，改到周六去取。",
     "我今天去取合适吗？", "取回来了。", "我当初为啥改期来着？", "栀子花"),
    ("跟巷口的木工铺说好了，我周五去取小板凳。",
     "师傅刚说桐油还没干透，我就跟他改好周六去拿了。",
     "哎，那我今天去拿行不行呀？", "拿回来啦。", "对了，咱们当时是为啥改的日子来着？", "小板凳"),
]


@pytest.mark.parametrize("start,move,ask,done,why,noun", MULTI_CLAUSE)
def test_speaker_and_action_clause_are_distinct_from_the_reason(tmp_path, start, move, ask, done, why, noun):
    story = [(at, text) for (at, _), text in zip(EXAMPLE, (start, move, ask, done, why))]
    _, friday, _, sunday = replay(tmp_path, story)
    assert friday["action"] == sunday["action"] == "recall"
    assert friday["event"] == dict(item=noun, original_day="2026-12-11", day="2026-12-12",
                                   days_from_today=1, status="待取")
    assert sunday["event"]["status"] == "已办完"
    assert [(e["quote"], e["kind"], e["when"]) for e in sunday["evidence"]] == [
        (start, "计划", "周五"), (move, "更正", "周六"), (done, "完成", None)]


@pytest.mark.parametrize("lead", [
    "今天周三，我跟店铺约好了，周五去取茶杯。",
    "同事跟店铺约好了，我周五去取茶杯。",
    "我跟花店约好了，周五去照相馆取照片。",
    "跟巷口的木工铺说好了，周五去取小板凳。",
    "我没跟店铺说好，周五去取茶杯。",
    "我跟店铺约好了，周五去取茶杯吗？",
])
def test_unconfirmed_or_inconsistent_introduction_never_sets_a_plan(tmp_path, lead):
    result = replay(tmp_path, [(EXAMPLE[0][0], lead), EXAMPLE[2]])[-1]
    assert result["action"] != "recall" and not result["evidence"]


@pytest.mark.parametrize("change", [
    "我周五得替同事顶班，刚跟相机店说了，改到周六去取。",
    "我周五得加班，刚跟相机店说了，改到周六去取。",
    "刚接到通知，周五要加班，我跟相机店改约到周六了。",
    "同事周五得替我顶班，刚跟花店说了，改到周六去取。",
    "同事替我去取，刚跟花店说了，改到周六去取。",
    "我替同事取另一份，刚跟花店说了，改到周六去取。",
    "我周五得帮朋友跑腿，刚跟花店说了，要不改到周六去取？",
    "我周五得替同事顶班，他就跟我改好周六去拿了。",
    "师傅刚说桐油还没干透，他就跟我改好周六去拿了。",
    "我就跟他改好周六去拿了吗？",
    "我周五替同事顶班，刚跟花店说了，没有改到周六去取。",
])
def test_different_venue_or_speaker_must_not_move_the_date(tmp_path, change):
    result = replay(tmp_path, [(EXAMPLE[0][0], "我周五去花店取百合。"), (EXAMPLE[1][0], change), EXAMPLE[2]])[-1]
    assert result["action"] == "clarify"
    assert not result["event"] or result["event"]["day"] == "2026-12-11"


def test_date_suggested_in_a_question_does_not_become_a_fact(tmp_path):
    room, rows = setup_room(tmp_path)
    scope = dict(through=rows[-1]["record_id"], as_of=EXAMPLE[-1][0])
    for word in ("周五", "下周六", "明天"):
        result = room.follow(f"我当时为啥改到{word}来着？", **scope)
        assert result["action"] == "clarify" and not result["evidence"]
    assert room.follow("我当时为啥改到周六来着？", **scope)["action"] == "recall"


LITERAL = (
    "明天周五，下了班我去裁缝铺取那件外套。",
    "师傅刚打电话说拉链得周五晚上才到，我跟他约好了改到周六去拿。",
    "刚拿回来啦。",
)


def test_literal_route_is_opt_in_read_only_and_without_inferred_state(tmp_path):
    lines = [(EXAMPLE[i][0], line) for i, line in zip((0, 1, 3), LITERAL)]
    room, rows = setup_room(tmp_path, lines)
    scope = dict(through=rows[-1]["record_id"], as_of=EXAMPLE[-1][0])
    for value in (False, "true", 1):
        assert not room.follow(WHY, **scope, allow_quotes=value)["evidence"]
    result = room.follow(WHY, **scope, allow_quotes=True)
    assert result["action"] == "quotes" and result["event"] is None
    assert [(e["record_id"], e["kind"], e["when"], e["quote"]) for e in result["evidence"]] == [
        (r["record_id"], "原话", None, q) for r, q in zip(rows, LITERAL)]
    assert result == room.follow(WHY, **scope, allow_quotes=True)
    for line in ("怎么改到周日了？", "别查了，为什么改期？", "今天天气如何？", "今天去拿货吗？", "她今天去取吗？"):
        assert not room.follow(line, **scope, allow_quotes=True)["evidence"]
    assert not room.follow(WHY, through=scope["through"], as_of="2026-12-14T00:01:00+08:00",
                           allow_quotes=True)["evidence"]
    with pytest.raises(ValueError, match="时间"):
        room.follow(WHY, through=scope["through"], as_of=EXAMPLE[2][0], allow_quotes=True)
    handle = room.leave(scope["through"])
    other = PickupContinuity(room.db_path, OWNER, SOURCE, "new", BRANCH, handle)
    assert not other.follow(WHY, through=None, as_of=scope["as_of"], allow_quotes=True)["evidence"]


@pytest.mark.parametrize("index,value", [
    (0, "我姐周五下午去裁缝铺取外套。"),
    (0, "我让妈妈周五下午去裁缝铺取外套。"),
    (0, "明天周六，下了班我去裁缝铺取那件外套。"),
    (0, "听说我周五下午去裁缝铺取外套。"),
    (1, "拉链还没到，她改到周六去拿。"),
    (1, "周五公司聚餐，我改到周六。"),
    (1, "提货码在手机上，我改到周六去取。"),
    (1, "约的时间我没改到周六去取。"),
    (1, "我改到周六去取，不过还没定。"),
    (1, "我改到周六去取。" + "字" * 160),
    (2, "我姐刚拿回来啦。"),
    (2, "刚拿回来啦，拿错了。"),
    (2, "刚拿回来啦，不是外套。"),
    (3, "我说错了，其实没取。"),
    (3, "我再去取本书。"),
    (3, "算了，不去了。"),
    (3, "作废了。"),
])
def test_literal_recovery_does_not_bypass_attribution_or_corrections(tmp_path, index, value):
    texts = [*LITERAL, "天晴了。"]
    texts[index] = value
    room, rows = setup_room(tmp_path, [(EXAMPLE[i][0], text) for i, text in zip((0, 1, 3, 4), texts)])
    result = room.follow(WHY, through=rows[-1]["record_id"], as_of=EXAMPLE[-1][0], allow_quotes=True)
    assert not result["evidence"] and result["event"] is None


@pytest.mark.parametrize("reverse", [False, True])
def test_uncertain_pickup_and_recognized_errand_are_ambiguous_in_either_order(tmp_path, reverse):
    plans = [LITERAL[0], "我周五去书店拿课本。"]
    if reverse:
        plans.reverse()
    room, rows = setup_room(tmp_path, [(at, text) for (at, _), text in zip(EXAMPLE, plans)])
    result = room.follow(ASK, through=rows[-1]["record_id"], as_of=EXAMPLE[2][0], allow_quotes=True)
    assert result["action"] == "clarify" and not result["evidence"]
