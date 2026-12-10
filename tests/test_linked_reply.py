import hashlib
from pathlib import Path
import sqlite3

import pytest

from backend.memory import linked_reply as link
from backend.memory.identity import set_owner
from scripts import summary_process_book as book
from test_summary_window_trial import pilot, add_row


def put(g, n, body, phase="thoughts", role="assistant"):
    add_row(Path(g.db_path), n, body, phase=phase, role=role)
    return dict(record_id=f"fiction-{n}", expected_content_sha256=hashlib.sha256(body.encode()).hexdigest())


def exchange(g):
    return [put(g, 5, "画完了带什么来？", "final_answer", "user"),
            put(g, 6, "等展览结束，我们就一起"),
            put(g, 7, "思考了两秒", "reasoning_recap"),
            put(g, 8, "去买一个" + "很" * 450 + "漂亮的"),
            put(g, 9, "蓝色画框。", "final_answer")]


def test_join_from_user_fold_and_final_ignores_equal_timestamps_and_neighbor_turns(pilot):
    g = pilot[0]
    points = exchange(g)
    put(g, 10, "再想想。", "final_answer", "user")
    put(g, 11, "改用红色。", "final_answer")
    expected = link.read_turn(g, points[0])
    assert [r["record_id"] for r in expected] == [p["record_id"] for p in points]
    assert [r["kind"] for r in expected] == ["user", "process_text", "elapsed_time", "process_text", "assistant"]
    assert expected[-2]["content"].endswith("漂亮的") and expected[-1]["content"] == "蓝色画框。"
    for p in points:
        assert link.read_turn(g, p) == expected
    assert book.read_turn(g, {"pointer": points[1]}) == expected
    directory, = link.directory(g, points)
    assert [r["record_id"] for r in directory] == [p["record_id"] for p in points]
    assert all("content" not in row for row in directory)
    assert link.read_turn(g, dict(points[1], expected_content_sha256="0" * 64)) is None


@pytest.mark.parametrize("fault", ["gap", "hidden", "boundary", "unfinished", "secret", "collision"])
def test_does_not_bridge_missing_or_unsafe_parts(pilot, fault):
    g = pilot[0]
    put(g, 5, "约在哪里？", "final_answer", "user")
    point = put(g, 6, "信息还在确认。")
    if fault != "gap":
        put(g, 7, "sk-" + "x" * 18 if fault == "secret" else "接着说。",
            role="user" if fault == "boundary" else "assistant")
    if fault == "hidden":
        set_owner("fiction-7", "agt-peer", actor="test", db_path=g.db_path)
    if fault != "unfinished":
        put(g, 8, "还没定。", "final_answer")
    if fault == "collision":
        with sqlite3.connect(g.db_path) as db:
            db.execute("INSERT INTO records_v1_branch_memberships SELECT record_rowid,'duplicate',"
                       "min(position,7) FROM records_v1_branch_memberships WHERE position>=5")
    assert link.read_turn(g, point) is None


def test_fork_requires_explicit_choice_only_when_replies_diverge(pilot):
    g = pilot[0]
    points = exchange(g)
    with sqlite3.connect(g.db_path) as db:
        db.execute("INSERT INTO records_v1_branch_memberships SELECT record_rowid,'alternate',position "
                   "FROM records_v1_branch_memberships WHERE position>=5")
    assert link.read_turn(g, points[1])[-1]["content"] == "蓝色画框。"
    put(g, 10, "换个选项呢？", "final_answer", "user")
    put(g, 11, "木质画框。", "final_answer")
    with sqlite3.connect(g.db_path) as db:
        db.execute("INSERT INTO records_v1_branch_memberships SELECT record_rowid,'diverged',"
                   "min(position,9) FROM records_v1_branch_memberships WHERE branch_id='fiction-branch' "
                   "AND (position BETWEEN 5 AND 8 OR position=11)")
    assert link.read_turn(g, points[1]) is None
    assert link.read_turn(g, points[1], branch="fiction-branch")[-1]["content"] == "蓝色画框。"
    assert book.read_turn(g, {"pointer": points[1], "branch": "diverged"})[-1]["content"] == "木质画框。"


def test_interleaved_body_and_process_continue_until_next_user(pilot):
    g = pilot[0]
    points = exchange(g)
    points.append(put(g, 10, "不过我还想加一朵"))
    points.append(put(g, 11, "蓝色的小花。", "final_answer"))
    put(g, 12, "下个话题", "final_answer", "user")
    for p in points:
        assert [r["record_id"] for r in link.read_turn(g, p)] == [x["record_id"] for x in points]


def test_trailing_aside_is_retained_without_claiming_a_conclusion(pilot):
    g = pilot[0]
    points = exchange(g)
    last = put(g, 10, "等等，还得再想想。")
    put(g, 11, "接着聊别的。", "final_answer", "user")
    rows = link.read_turn(g, points[-1])
    assert rows == link.read_turn(g, last)
    assert rows[-1]["ending"] == "ends_in_process_no_confirmed_conclusion"
    assert link.directory(g, points)[0][-1]["ending"] == rows[-1]["ending"]
