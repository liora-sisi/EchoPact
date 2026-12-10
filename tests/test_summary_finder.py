from pathlib import Path

import pytest

from backend.memory import summary_finder as finder, summary_window_trial as trial
from backend.memory.caretaker_summary import SummaryError
from backend.memory.identity import set_owner
from scripts import summary_window_trial as cli
from test_summary_window_trial import draft, pilot, add_row


def example(pilot, *, name="one", start=5, text="小鹿给雨伞画上星河，作品名是《银河雨伞》。"):
    gateway, root, scope = pilot
    if text is not None:
        add_row(Path(gateway.db_path), start, text)
    case = root.parent / name
    trial.freeze(gateway, case, dict(scope, start=start, count=1))
    w = trial.current(gateway, case)
    answer = draft(None)
    event = answer["events"][0]
    event["topic"] = "小鹿的雨伞画作"
    event["facts"][0].update(text="小鹿给雨伞画星河，题为银河雨伞。",
                             evidence_ids=["s1"], event=dict(status="happened", occurred_at_ref=None))
    trial.submit(case, w[0], window=trial.fingerprint(w[0]), provider="human", model="fixture", answer=answer)
    return case


def test_legacy_partial_hint_points_back_to_full_exchange(pilot):
    gateway = pilot[0]
    add_row(Path(gateway.db_path), 5, "今天画了什么？", role="user")
    add_row(Path(gateway.db_path), 6, "下面是我猜的，等她确认。", phase="thoughts")
    case = example(pilot, start=7)
    with trial.room_snapshot(gateway) as view:
        hit, = finder.compare(view, [case], ["小鹿雨伞的名字"])["suggestions"]
        assert hit["whole_turn_required"]
        assert [r["record_id"] for r in finder.linked_reply._read(view, hit, None)] == [
            "fiction-5", "fiction-6", "fiction-7"]


def test_body_and_fold_keep_literal_clues_even_when_common_words_are_filtered(pilot):
    gateway, root, scope = pilot
    text = "你说我画的雨伞"
    add_row(Path(gateway.db_path), 5, "画好了吗？", role="user")
    add_row(Path(gateway.db_path), 6, text + "有颜色了吗？", phase="thoughts")
    add_row(Path(gateway.db_path), 7, "后来" + text + "很好看。")
    add_row(Path(gateway.db_path), 8, text + "收起来了吗？", role="user")
    first, next_case = root.parent / "first-turn", root.parent / "next-turn"
    trial.freeze(gateway, first, dict(scope, start=5, count=3))
    trial.freeze(gateway, next_case, dict(scope, start=8, count=1))
    with trial.room_snapshot(gateway) as view:
        found = finder.compare(view, [first], [text])
        body, process = found["context_pointers"][0], found["process_pointers"][0]
        assert found["suggestions"] == [None]
        assert (body["record_id"], body["offset"], body["length"]) == ("fiction-7", 2, len(text))
        assert process["record_id"] == "fiction-6"
        assert finder.linked_reply._read(view, body, None) == finder.linked_reply._read(view, process, None)
        repeated = finder.compare(view, [first, next_case], [text])
        assert repeated["context_pointers"] == [None] and repeated["process_pointers"] == [process]


def test_only_originals_can_support_a_hint(pilot):
    gateway = pilot[0]
    case = example(pilot)
    with trial.room_snapshot(gateway) as view:
        report = finder.compare(view, [case], ["小鹿雨伞的名字", "小鹿是雨伞还是雨衣", "陌生词", "小鹿的雨伞99"])
    hit, *other = report["suggestions"]
    assert hit["quote"].endswith("《银河雨伞》。") and hit["record_id"] == "fiction-5"
    assert all(x is None for x in other)
    assert report["original_recall_required"] and not report["semantic_approval_granted"]
    assert trial.read_trial(case, trial.current(gateway, case))["status"] == "use_original_recall"
    set_owner("fiction-5", "agt-peer", actor="test", db_path=gateway.db_path)
    with trial.room_snapshot(gateway) as view, pytest.raises(SummaryError):
        finder.compare(view, [case], ["小鹿的雨伞"])


@pytest.mark.parametrize("text", ["小鹿今天特别开心。", "不对，银河雨伞是小鹿的作品。",
                                     "小鹿画星河和雨伞。https://example.com/"])
def test_no_hint_for_missing_evidence_correction_or_link(pilot, text):
    case = example(pilot, text=text)
    with trial.room_snapshot(pilot[0]) as view:
        assert finder.compare(view, [case], ["小鹿的银河雨伞"])["suggestions"] == [None]


def test_experiment_preserves_existing_request_and_sources(pilot):
    gateway, case, selector = pilot
    old, _, before = trial.current(gateway, case)
    new, _, after = trial.load_window(gateway, selector, edition=trial.sparse.EXPERIMENT)
    assert old["edition"] == trial.sparse.FIRST_SPARSE
    assert old["links"] == new["links"] and old["wire_sha256"] != new["wire_sha256"]
    assert before["messages"][1] == after["messages"][1]
    assert "全窗正文预算" in cli._request(after, "deepseek", "test")["messages"][0]["content"]


def test_disputed_original_blocks_a_different_object_with_shared_words(pilot):
    gateway = pilot[0]
    original = "不对，小鹿把雨伞留在蓝莓花店，并没有拿走。"
    add_row(Path(gateway.db_path), 5, "小鹿给雨伞画了星河，画展已经结束。")
    add_row(Path(gateway.db_path), 6, original)
    other = example(pilot, text=None)
    changed = example(pilot, name="two", start=6, text=None)
    with trial.room_snapshot(gateway) as view:
        queries = ["小鹿雨伞留在蓝莓花店吗", "小鹿雨伞留在蓝莓花店99", "小鹿雨伞还是蓝莓花店"]
        assert finder.compare(view, [other], queries)["suggestions"][0]
        result = finder.compare(view, [other, changed], queries)
    assert result["suggestions"] == [None] * 3
    point, number, choice = result["context_pointers"]
    assert number is choice is None
    assert point["record_id"] == "fiction-6" and "quote" not in point
    assert original[point["offset"]:point["offset"] + point["length"]] in queries[0]
    assert result["original_recall_required"] and not result["semantic_approval_granted"]


@pytest.mark.parametrize("missing", [True, False])
def test_original_only_anchor_beats_weaker_draft_after_old_batch_boundary(pilot, missing):
    gateway, root, scope = pilot
    text = "小鹿把雨伞放在蓝莓花店。"
    add_row(Path(gateway.db_path), 5, "小鹿给雨伞画了星河。")
    add_row(Path(gateway.db_path), 6, text)
    weak = example(pilot, text=None)
    if missing:
        case = root.parent / "original"
        trial.freeze(gateway, case, dict(scope, start=6, count=1))
    else:
        case = example(pilot, name="original", start=6, text=None)
    with trial.room_snapshot(gateway) as view:
        report = finder.compare(view, [weak] * 256 + [case], ["小鹿雨伞留在蓝莓花店吗"],
                                include_draft=lambda child, *_: child != case)
    assert report["checked"] == 256 and report["skipped"] == 1
    assert report["suggestions"] == [None]
    pointer, = report["context_pointers"]
    assert pointer["record_id"] == "fiction-6" and "quote" not in pointer
    assert text[pointer["offset"]:pointer["offset"] + pointer["length"]] == "蓝莓花店"


def test_repeated_exact_question_cannot_yield_an_unrelated_summary(pilot):
    gateway, root, scope = pilot
    phrase = "小鹿雨伞蓝莓花店"
    add_row(Path(gateway.db_path), 5, "小鹿给雨伞画了星河。")
    for n in (6, 7):
        add_row(Path(gateway.db_path), n, phrase + str(n))
    weak = example(pilot, text=None)
    others = []
    for n in (6, 7):
        other = root.parent / str(n)
        trial.freeze(gateway, other, dict(scope, start=n, count=1))
        others.append(other)
    with trial.room_snapshot(gateway) as view:
        assert finder.compare(view, [weak], [phrase])["suggestions"][0]
        unique = finder.compare(view, [weak, others[0]], [phrase])
        assert unique["context_pointers"][0]["length"] == len(phrase)
        ambiguous = finder.compare(view, [weak, *others], [phrase])
    assert ambiguous["suggestions"] == ambiguous["context_pointers"] == [None]
