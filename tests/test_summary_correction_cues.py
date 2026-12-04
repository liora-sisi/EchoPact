"""Fictional corrections, including unpunctuated speech and misleading repeats."""
import json

import pytest

from backend.memory import summary_correction_cues as cues
from backend.memory import summary_review_assist as checks
from backend.memory.caretaker_summary import SummaryError


@pytest.mark.parametrize("text", [
    "我说的不是蓝帽子，那个是蓝手套。",
    "我说的不是蓝帽子那个是蓝手套",
    "刚刚就是话没说完，我约的是周六。",
    "前面的事。"*60 + "正式更正：请留一只。",
])
def test_spoken_repairs_do_not_require_clean_punctuation(text):
    focus, _, _ = cues.locate(text, "user")
    assert focus is not None
    assert "更正" not in text or focus > 240


@pytest.mark.parametrize(("text", "role"), [
    ("你是不是弄清楚了，是吗？", "user"),
    ("这不是说收工了吗？", "user"),
    ("这不是目录，而是原文。", "assistant"),
    ("这件事其实是别人告诉我的。", "user"),
    ("我每天都等着你说话。", "user"),
])
def test_plain_negation_question_or_contrast_is_not_enough(text, role):
    assert cues.locate(text, role) == (None, None, "")


@pytest.mark.parametrize(("text", "marker"), [
    ("要去买提箱，哦呸，提琴，租金也问一下。", "哦呸"),
    ("刚才的故事。" * 65 + "我还以为是蓝莓，结果却是葡萄。", "结果却是"),
    ("我以为门口是石像原来是只猫", "原来是"),
])
def test_spoken_turn_opens_at_the_replacement_without_inventing_a_prior_message(text, marker):
    boundary = text.index(marker)
    assert cues.locate(text, "user") == (boundary, boundary, "")
    assert cues.locate(text, "assistant") == (None, None, "")


@pytest.mark.parametrize("text", [
    "哦呸，笑死我了。", "拿提箱，我呸，这什么天气。", "拿提箱，哦呸，",
    "我以为取消了。另一场的结果是平局。", "我还以为你没来。", "比赛的结果是第一。",
    "我以为是蓝莓，结果是？", "我以为，结果是葡萄。",
])
def test_a_reaction_or_guess_alone_does_not_open_a_correction(text):
    assert cues.locate(text, "user") == (None, None, "")


def test_same_message_credit_requires_a_real_boundary_inside_the_primary_excerpt():
    text = "我刚拿起橙色雨衣哦其实是雨伞"
    _, split, _ = cues.locate(text, "user")
    assert split == text.index("哦")
    card = dict(position=3, earlier=[], following=[], split=split, offsets={"3": 0})
    report = {"direct": [], "cards": [card]}

    def compare(start, end):
        pair = [[3, "r", "sha", start, 2], [3, "r", "sha", end, 2]]
        return checks.compare(report, {"cases": [{"passages": pair}]})

    assert compare(text.index("雨衣"), text.index("雨伞"))["inline"] == [0]
    assert not compare(0, 4)["inline"]
    assert not compare(0, 239)["inline"]
    assert not compare(split - 1, split + 4)["inline"]
    assert not compare(0, 4)["semantic_approval_granted"]


def test_prior_count_needs_an_independent_clue_and_never_matches_a_larger_number():
    past = cues.DialogueHistory()
    past.add(1, "车站寄存了三箱。")
    past.add(2, "车站寄存了十三箱。")
    past.add(3, "仓库有三箱。")
    t = "车站寄存的不是3箱，是两箱。"
    focus, _, replaced = cues.locate(t, "user")
    assert [r["position"] for r in past.find(t, focus, replaced, [])] == [1]
    assert not past.find(t, focus, replaced, [1])
    for p in range(cues.HISTORY):
        past.add(4 + p, "风起了。")
    assert len(past.rows) == cues.HISTORY
    assert not past.find(t, focus, replaced, [])


def test_quoted_symbol_group_is_bounded_and_never_turns_into_a_verdict():
    past = cues.DialogueHistory()
    for p in range(8):
        past.add(p, "画框边上的两个记号是 `○` 和 `□`。")
    assert len(past.find("更正一下：画框记号是 `○□`。", 0, "", [])) == cues.MAX_EXTRA
    assert not past.find("更正一下：换个颜色。", 0, "", [])


def _observe(checker, position, text, *, branch="one", phase="final_answer"):
    manifest = dict(principal="owner", branch_sha256="revision",
                    selector=dict(start=position, room="r", source="chatgpt-official-export-v1", branch=branch),
                    links={"m1": dict(position=position)})
    record = dict(record_id="m1", role="assistant", phase=phase, content=text,
                  source_kind="chatgpt-official-export-v1")
    checker.observe((manifest, [record], {}), {}, None, None)


def test_only_visible_dialogue_in_one_scope_is_eligible_for_older_pointers():
    checker = checks.SourceChecks()
    _observe(checker, 0, "渔船上的夹子是“紫铜”。")
    _observe(checker, 1, "渔船上的夹子是“紫铜”。", phase="commentary")
    for i in range(2, 6):
        _observe(checker, i, "天气不错。")
    _observe(checker, 6, "渔船上的夹子，正式更正：收回“紫铜”这个描述。")
    report = checker.report({"plan": "p"})
    assert report["cards"][0]["further"] == [0]
    assert 1 not in checks.card_positions(report["cards"][0])
    assert "紫铜" not in json.dumps(report, ensure_ascii=False)
    assert report["semantic_approval_granted"] is False
    with pytest.raises(SummaryError, match="scope_changed"):
        _observe(checker, 7, "我收回“紫铜”。", branch="other")
    with pytest.raises(SummaryError, match="scope_changed"):
        _observe(checker, 8, "我收回“紫铜”。")


def test_never_stitch_two_unrelated_cards_or_two_partial_excerpts_into_a_hit():
    report = dict(direct=[], cards=[
        dict(position=2, earlier=[1], following=[3], offsets={"1": 0}, alternatives={"1": 240}),
        dict(position=3, earlier=[2], following=[4], offsets={}, alternatives={}),
    ])
    def pair(p, off, q):
        return {"passages": [[p, "a", "h", off, 4], [q, "b", "h", 0, 3]]}
    grade = checks.compare(report, {"cases": [pair(1, 20, 2), pair(1, 239, 2), pair(1, 251, 2), pair(1, 0, 4)]})
    assert grade["both_excerpts_visible"] == [0]
    assert grade["with_alternate_only"] == [2]
    assert grade["missed"] == [dict(case=3, reason="no_cue")]
