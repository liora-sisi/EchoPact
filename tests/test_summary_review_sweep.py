"""Only fictional positions and activity labels. No reviewer answer key is used."""
from copy import deepcopy

import pytest

from backend.memory import summary_review_sweep as sweep
from backend.memory.caretaker_summary import SummaryError


@pytest.mark.parametrize(("text", "badge"), [
    ("\u2068Ran\u2069 \u20682 commands\u2069、used Library和searched the web", True),
    ("Explored files和ran 1 commands", True),
    ("获取了上海当前日期时间", True),
    ("使用了文件工具", False),
    ("Used Library和renamed a book", False),
    ("Used Library\nThe upload failed.", False),
    ("获取了上海当前日期时间 08:45", False),
    ("检查图片文件是否存在", False),
    ("", False),
])
def test_only_complete_official_badges_can_use_the_display_pool(text, badge):
    row = dict(content=text, role="assistant", phase="thoughts", source_kind="chatgpt-official-export-v1")
    assert sweep._badge(row) == badge
    for patch in (dict(phase="final_answer"), dict(phase="commentary"), dict(role="user"),
                  dict(source_kind="codex-app-server-v1")):
        assert not sweep._badge({**row, **patch})


@pytest.mark.parametrize("phrase", ["《晨星》", "“晨星”"])
def test_old_word_must_be_absent_from_the_cited_speaker_and_appear_before_the_correction(phrase):
    spans = {f"s{i}": {"record_id": f"m{i}"} for i in range(1, 6)}
    positions = {f"m{i}": i for i in range(1, 6)}
    fact = dict(supersedes=dict(text=f"原先说是{phrase}", evidence_ids=["s1"]), evidence_ids=["s1", "s4"])
    sources = {
        "m1": dict(role="user", phase=None, content="麻烦确认展品名字。"),
        "m2": dict(role="assistant", phase="final_answer", content="星" * 300 + "我猜是晨星。"),
        "m3": dict(role="assistant", phase="commentary", content="找晨星资料。"),
        "m4": dict(role="user", phase=None, content="叫晚星，不是晨星。"),
        "m5": dict(role="assistant", phase="final_answer", content="晨星说错了。"),
    }
    for record in sources.values():
        record["source_kind"] = "chatgpt-official-export-v1"
    clue, = sweep._other_speaker(fact, spans, sources, positions)
    assert clue["position"] == 2 and clue["cited"] == [1] and clue["offset"] > 0
    assert "晨星" not in str(clue)
    fact["supersedes"]["evidence_ids"] = ["s2"]
    assert not list(sweep._other_speaker(fact, spans, sources, positions))
    fact["supersedes"]["evidence_ids"] = ["s1"]
    sources["m2"]["role"] = "user"
    assert not list(sweep._other_speaker(fact, spans, sources, positions))


def _material(n):
    scanner = sweep.Sweep()
    scanner.starts = {pos: pos for pos in range(n)}
    groups = [dict(windows=[dict(start=p, reasons=["ordinary_review"])], reviewed_context=[]) for p in range(n)]
    queue = dict(plan="x", audit="y", groups=groups, reviewed=[], totals=dict(remaining_windows=n))
    report = dict(plan="x", audit="y", cards=[], flags=[])
    return scanner, queue, report


def test_rotating_controls_cover_each_band_and_pool_without_dropping_a_pending_window():
    n = 2 * sweep.BAND + 1
    scanner, queue, report = _material(n)
    scanner.badges.update({2, 4})
    for i in scanner.badges:
        queue["groups"][i]["windows"][0]["reasons"] = ["process_gap"]
    first = scanner.build(queue, report)
    assert first["totals"]["sample_by_pool"] == {"ordinary": 3, "display_only": 1}
    assert not first["semantic_approval_granted"] and first["totals"]["reviewed"] == 0
    reversed_queue = deepcopy(queue)
    reversed_queue["groups"].reverse()
    assert scanner.build(reversed_queue, report)["sample"] == first["sample"]
    selected = set()
    for turn in range(sweep.BAND):
        run = scanner.build(queue, report, rotation=turn)
        assert not run["focus"]
        assert sorted(g["starts"][0] for g in run["sample"] + run["deferred"]) == list(range(n))
        selected.update(g["starts"][0] for g in run["sample"])
    assert selected == set(range(n))


def test_additive_signals_never_downgrade_a_group_or_split_cross_window_context():
    scanner, queue, report = _material(6)
    groups = queue["groups"]
    scanner.badges.update({0, 1, 2})
    for i in scanner.badges:
        groups[i]["windows"][0]["reasons"] = ["process_gap"]
    groups[0]["windows"][0]["reasons"].append("dialogue_gap")
    report["cards"] = [dict(position=1)]
    report["flags"] = [dict(start=2, dates=[dict(kind="message_dates_only")])]
    groups[3]["windows"][0]["reasons"] = ["recover_originals"]
    groups[4]["windows"][0]["reasons"] = ["correction"]
    groups[4]["windows"].extend(groups.pop()["windows"])
    groups[4]["reviewed_context"] = [9]
    run = scanner.build(queue, report)
    assert run["totals"]["first_read"] == run["totals"]["focus"] == 6
    assert run["focus"][-1]["starts"] == [4, 5]
    assert run["focus"][-1]["reviewed_context"] == [9]
    assert scanner.evidence(run, 5)["group"] == run["focus"][-1]
    assert not run["deferred"] and not run["sample"]
    with pytest.raises(SummaryError, match="mismatch"):
        scanner.build(queue, {**report, "audit": "changed"})
    with pytest.raises(SummaryError, match="mismatch"):
        scanner.build(queue, report, rotation=-1)
    groups[-1]["windows"][1]["start"] = 4
    with pytest.raises(SummaryError, match="coverage"):
        scanner.build(queue, report)
