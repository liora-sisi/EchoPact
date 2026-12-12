import hashlib
from pathlib import Path
import sqlite3

import pytest

from backend.memory import linked_reply as link
from backend.mcp.readonly_server import StdioMcpServer
from backend.mcp.recall_packets import json_bytes, MAX_RECORD_JSON_BYTES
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


def mcp_expand(g, point):
    reply = StdioMcpServer(g).handle(dict(id=1, method="tools/call",
                                          params=dict(name="expand_record", arguments=point)))
    assert not reply["result"].get("isError")
    return reply["result"]["structuredContent"]


@pytest.mark.parametrize("badges", [(), (("查询当前时间", "thoughts"), ("思考了两秒", "reasoning_recap"))])
def test_links_join_both_answer_parts_without_process_prose(pilot, badges):
    g = pilot[0]
    question = put(g, 5, "相册怎么取？", "final_answer", "user")
    opening = put(g, 6, "原来约好星期五，", "final_answer")
    for i, (text, phase) in enumerate(badges, 7):
        put(g, i, text, phase)
    ending = put(g, 7 + len(badges), "后来改到了星期六。", "final_answer")
    put(g, 8 + len(badges), "别的事呢？", "final_answer", "user")
    for p in (question, opening, ending):
        page = mcp_expand(g, p)
        chain = page.pop("same_turn")
        assert page == g.expand(p)
        assert [x["part"] for x in chain] == ["user", "assistant", "assistant"]
        assert [x["expand"] for x in chain] == [question, opening, ending]
        assert all(set(x) == {"part", "expand"} for x in chain)
        assert mcp_expand(g, chain[-1]["expand"])["content"] == "后来改到了星期六。"
    # Removing access even to an intervening status breaks continuity.
    set_owner("fiction-7", "agt-peer", actor="test", db_path=g.db_path)
    assert mcp_expand(g, opening) == g.expand(opening)


def test_status_labels_do_not_turn_a_single_answer_into_a_split_reply(pilot):
    g = pilot[0]
    question = put(g, 5, "相册怎么取？", "final_answer", "user")
    put(g, 6, "查询当前时间")
    put(g, 7, "思考了两秒", "reasoning_recap")
    answer = put(g, 8, "星期六取。", "final_answer")
    for p in (question, answer):
        assert mcp_expand(g, p) == g.expand(p)


def test_mcp_expansion_links_visible_parts_without_changing_the_page(pilot):
    g = pilot[0]
    points = exchange(g)
    put(g, 10, "下一轮", "final_answer", "user")
    for p in (points[0], points[1], points[-1]):
        request = dict(p, offset=1, length=2)
        page = mcp_expand(g, request)
        assert json_bytes(page) <= MAX_RECORD_JSON_BYTES
        chain = page.pop("same_turn")
        assert page == g.expand(request)
        assert [x["expand"] for x in chain] == [points[i] for i in (0, 1, 3, 4)]
        assert [x["part"] for x in chain] == ["user", "process_text", "process_text", "assistant"]
        assert all(set(x) == {"expand", "part"} for x in chain)
        assert mcp_expand(g, chain[-1]["expand"])["content"] == "蓝色画框。"
    assert "same_turn" not in mcp_expand(g, {"record_id": "fiction-9"})
    set_owner("fiction-6", "agt-peer", actor="test", db_path=g.db_path)
    assert mcp_expand(g, points[-1]) == g.expand(points[-1])


def test_mcp_does_not_clip_a_chain_or_shorten_the_original(pilot, monkeypatch):
    g = pilot[0]
    points = exchange(g)
    with monkeypatch.context() as patch:
        patch.setattr("backend.mcp.readonly_server.MAX_RECORD_JSON_BYTES", json_bytes(g.expand(points[-1])))
        assert mcp_expand(g, points[-1]) == g.expand(points[-1])
    for n in range(10, 18):
        put(g, n, "继续")
    assert mcp_expand(g, points[1]) == g.expand(points[1])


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
    assert mcp_expand(g, point) == g.expand(point)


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


def test_shared_prefix_is_checked_once_and_compared_by_record_in_each_fork(pilot, monkeypatch):
    g = pilot[0]
    points = exchange(g)
    put(g, 10, "另一个问题。", "final_answer", "user")
    checked = []
    original = link._exchange

    def trace(*args, **kwargs):
        checked.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(link, "_exchange", trace)
    with sqlite3.connect(g.db_path) as db:
        db.executemany(
            "INSERT INTO records_v1_branch_memberships SELECT record_rowid,?,position+? "
            "FROM records_v1_branch_memberships WHERE branch_id='fiction-branch' AND position>=5",
            [(f"shared-{n}", n) for n in range(1, link.MAX_MEMBERSHIPS)])
    assert [x["expand"] for x in mcp_expand(g, points[3])["same_turn"]] == [points[i] for i in (0, 1, 3, 4)]
    assert len(checked) == 1
    with sqlite3.connect(g.db_path) as db:
        db.execute("INSERT INTO records_v1_branch_memberships SELECT record_rowid,'too-many',position "
                   "FROM records_v1_branch_memberships WHERE branch_id='fiction-branch' AND position>=5")
    assert mcp_expand(g, points[3]) == g.expand(points[3])


@pytest.mark.parametrize("fault", ["same_text", "tail", "duplicate", "gap", "hidden_next", "null_position"])
def test_one_bad_fork_withholds_all_links_even_in_a_large_shared_prefix(pilot, fault):
    g = pilot[0]
    points = exchange(g)
    put(g, 10, "别的问题", "final_answer", "user")
    put(g, 11, "蓝色画框。", "final_answer")
    put(g, 12, "暂不公开", "final_answer", "user")
    with sqlite3.connect(g.db_path) as db:
        db.executemany(
            "INSERT INTO records_v1_branch_memberships SELECT record_rowid,?,position "
            "FROM records_v1_branch_memberships WHERE branch_id='fiction-branch' AND position BETWEEN 5 AND 9",
            [(f"shared-{n}",) for n in range(7)])
        db.execute("INSERT INTO records_v1_branch_memberships SELECT record_rowid,'shared-7',"
                   "CASE WHEN ? AND position=6 THEN NULL ELSE position END "
                   "FROM records_v1_branch_memberships WHERE branch_id='fiction-branch' AND position BETWEEN 5 AND ?",
                   (fault == "null_position", 8 if fault == "same_text" else 9))
        if fault != "null_position":
            pos = {"same_text": 9, "tail": 10, "duplicate": 9, "gap": 11, "hidden_next": 10}[fault]
            db.execute("INSERT INTO records_v1_branch_memberships SELECT record_rowid,'shared-7',? "
                       "FROM records_v1_branch_memberships WHERE branch_id='fiction-branch' AND position=?",
                       (pos, 12 if fault in ("hidden_next", "gap") else 11))
    if fault == "hidden_next":
        set_owner("fiction-12", "agt-peer", actor="test", db_path=g.db_path)
    assert mcp_expand(g, points[1]) == g.expand(points[1])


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
