"""Check speaker evidence through the normal read-only MCP entry point."""
from pathlib import Path

import pytest

from backend.mcp.readonly_server import ReadonlyGateway, StdioMcpServer
from backend.mcp import speaker_trace
from backend.mcp.recall_packets import _fits_brief, json_bytes
from backend.memory.identity import register_agent, set_owner
from scripts.pickup_handoff_demo import OWNER, archive, utterance


def line(pos, role, text, *, room="A", branch="main", day=1):
    return utterance(room, pos, text, f"2026-07-{day:02d}T12:00:00+08:00",
                     role=role, branch=branch)


def gateway(tmp_path, rows):
    db = str(tmp_path / "records.sqlite3")
    register_agent(OWNER, "reader", actor="test", db_path=db)
    archive(tmp_path, db, rows)
    return ReadonlyGateway(db, OWNER)


def call(app, name, **arguments):
    result = app.handle(dict(id=1, method="tools/call",
                             params=dict(name=name, arguments=arguments)))["result"]
    assert not result["isError"]
    return result["structuredContent"]


QUESTION = "海风画册的封面换成浅蓝色是谁提议的？"


@pytest.mark.parametrize("first,second", [("assistant", "user"), ("user", "assistant")])
@pytest.mark.parametrize("query", [QUESTION, "海风画册是谁决定换成浅蓝色的？", "海风画册"])
def test_original_proposal_reply_and_later_retelling(tmp_path, first, second, query):
    rows = [line(0, first, "我提议把海风画册的封面换成浅蓝色。"),
            line(1, second, "好呀，就按你说的办。", day=2),
            line(2, second, "还记得你提议把海风画册的封面换成浅蓝色吗？", day=3)]
    g = gateway(tmp_path, rows)
    app = StdioMcpServer(g)
    before = Path(g.db_path).read_bytes()
    packet = call(app, "recall_context", query=query, detail="brief")
    assert _fits_brief(packet)
    assert [m["record_id"] for m in packet["memories"]] == [rows[i]["record_id"] for i in (0, 2)]
    trace = packet["speaker_trace"]
    proposal, approval = trace["groups"][0]
    assert [(p["role"], p["cue"]) for p in (proposal, approval)] == [
        (first, "proposal"), (second, "assent")]
    assert approval["preview"] == rows[1]["content"]
    assert trace["groups"][1][0]["cue"] == "reported_or_quoted"
    assert trace["attribution_confirmed"] is False
    assert trace["exhaustive"] is False
    for group in trace["groups"]:
        for p in group:
            page = call(app, "expand_record", **p["expand"])
            assert page["record"]["role"] == p["role"]
            assert page["content"] == next(r["content"] for r in rows
                                           if r["record_id"] == p["expand"]["record_id"])
    assert Path(g.db_path).read_bytes() == before


def test_delegating_is_not_deciding_or_doing(tmp_path):
    rows = [line(0, "user", "交给你了，你自己决定吧。"),
            line(1, "assistant", "我决定海风画册先用蓝色封面。"),
            line(2, "assistant", "我已经换好了。")]
    g = gateway(tmp_path, rows)
    for detail in ("brief", "full"):
        packet = g.recall(dict(query="海风画册是谁安排的？", detail=detail, limit=1))
        assert [p["cue"] for p in packet["speaker_trace"]["groups"][0]] == [
            "delegation", "decision", "completion_report"]


def test_correction_must_travel_with_consent(tmp_path):
    g = gateway(tmp_path, [line(0, "assistant", "我建议海风画册先用蓝色。"),
                           line(1, "user", "嗯，按你说的办。"),
                           line(2, "user", "不对，我收回刚刚那句。")])
    p = g.recall(dict(query="海风画册谁定的？", detail="brief", limit=1))
    group, = p["speaker_trace"]["groups"]
    assert [r["cue"] for r in group] == ["proposal", "assent", "dispute_or_revision"]
    assert [g.expand(r["expand"])["content"] for r in group][-1] == "不对，我收回刚刚那句。"


def test_forwarded_message_does_not_become_the_senders_proposal(tmp_path):
    g = gateway(tmp_path, [line(0, "user", "小林让我转给你一段话。\n> 我建议海风画册换成浅蓝色。")])
    p = g.recall(dict(query="海风画册是我要求的吗？", detail="brief"))
    group, = p["speaker_trace"]["groups"]
    assert [(r["role"], r["cue"]) for r in group] == [("user", "reported_or_quoted")]
    assert not p["speaker_trace"]["attribution_confirmed"]


def test_ordinary_recall_not_padded(tmp_path):
    g = gateway(tmp_path, [line(0, "assistant", "海风画册的封面是蓝色的。"),
                           line(1, "user", "在吃东西。")])
    assert "speaker_trace" not in g.recall(dict(query="海风画册", detail="brief"))


@pytest.mark.parametrize("text,cue", [
    ("2026-07-02 08:40（成都）\n我建议把画册换成蓝色。", "proposal"),
    ("你之前交代过，封面要用蓝色。", "reported_or_quoted"),
    ("她说：我建议用白色。", "reported_or_quoted"),
    ("这是之前写的交接卡，里面说「我决定换封面」。", "reported_or_quoted"),
    ("好呀。", "acknowledgement"),
    ("好呀，就按你说的来吧！", "assent"),
    ("你自己决定吧。", "delegation"),
    ("你自己决定的。", "reported_or_quoted"),
    ("不是我提的，是你提的。", "dispute_or_revision"),
    ("我没有同意。", "dispute_or_revision"),
    ("我建议过吗？", "question_or_condition"),
    ("如果我提议换成红色呢？", "question_or_condition"),
    ("我来处理这件事。", "intention_to_act"),
    ("我想等画册做好了再看。", "other"),
    ("好呀，我还没同意。", "dispute_or_revision"),
    ("我同意吗？", "question_or_condition"),
    ("我建议的方案已经被否决了。", "dispute_or_revision"),
    ("我之前说过，按你说的来。", "reported_or_quoted"),
    ("我决定了吗？", "question_or_condition"),
    ("我决定不了，交给你。", "other"),
])
def test_cues_never_promote_a_quotation_or_a_question(text, cue):
    assert speaker_trace.wording(text) == cue


@pytest.mark.parametrize("change", ["owner", "room", "branch", "gap", "source", "time", "date",
                                     "fork", "tie", "secret", "phase"])
def test_no_stitching_or_disclosing_out_of_scope_replies(tmp_path, change):
    proposal = line(0, "assistant", "我建议把海风画册换成蓝色。")
    reply = line(1, "user", "好呀，就这么办。", day=2)
    rows = [proposal, reply]
    args = dict(query=QUESTION, detail="brief", limit=1)
    if change == "room":
        reply["conversation_id"] = "B"
    elif change == "branch":
        reply["branch_memberships"][0]["branch_id"] = "other"
    elif change == "gap":
        reply["branch_memberships"][0]["position"] = 2
    elif change == "source":
        reply["source_kind"] = "other"
    elif change == "time":
        args["as_of"] = "2026-07-01T23:59:59+08:00"
    elif change == "date":
        args["query"] = "2026年7月1日海风画册是谁提议的？"
    elif change == "fork":
        proposal["branch_memberships"].append(dict(branch_id="secondary", position=0))
        rows.append(line(1, "user", "我反对。", branch="secondary"))
    elif change == "tie":
        alternative = line(2, "user", "我反对。")
        alternative["branch_memberships"][0]["position"] = 1
        rows.append(alternative)
    elif change == "secret":
        reply["content"] = "我不同意，password=" + ("test" * 6)
    elif change == "phase":
        proposal["source_kind"] = reply["source_kind"] = "chatgpt-official-export-v1"
        reply.update(role="assistant", source_ref="synthetic://phase=commentary")
    g = gateway(tmp_path, rows)
    if change == "owner":
        register_agent("peer", "peer", actor="test", db_path=g.db_path)
        set_owner(reply["record_id"], "peer", actor="test", db_path=g.db_path)
    p = g.recall(args)
    assert p["memories"][0]["record_id"] == proposal["record_id"]
    assert reply["record_id"] not in str(p)
    assert reply["content"] not in str(p)
    assert p["speaker_trace"]["groups"][0][0]["cue"] == "proposal"


def test_long_reply_not_cut_into_a_false_yes_and_expand_checks_access(tmp_path):
    reply = line(1, "user", "好呀，就这么办。" + "再想一想，" * 30 + "我不同意。")
    g = gateway(tmp_path, [line(0, "assistant", "我提议海风画册换成蓝色。"), reply])
    packet = g.recall(dict(query=QUESTION, detail="brief"))
    point = packet["speaker_trace"]["groups"][0][-1]
    assert point["cue"] == "dispute_or_revision" and "preview" not in point
    assert g.expand(point["expand"])["content"] == reply["content"]
    with pytest.raises(ValueError, match="fingerprint"):
        g.expand(dict(point["expand"], expected_content_sha256="0" * 64))
    register_agent("peer", "peer", actor="test", db_path=g.db_path)
    set_owner(reply["record_id"], "peer", actor="test", db_path=g.db_path)
    with pytest.raises(ValueError, match="unavailable"):
        g.expand(point["expand"])


def test_tight_budget_drops_the_whole_group_and_keeps_the_hits(tmp_path, monkeypatch):
    rows = [line(0, "assistant", "我建议海风画册换成蓝色。"), line(1, "user", "好呀。")]
    g = gateway(tmp_path, rows)
    args = dict(query=QUESTION, detail="brief")
    baseline = g.recall(args, manual=False)
    assert "speaker_trace" not in baseline
    normal = g.recall(args)
    assert json_bytes(normal.pop("speaker_trace")) <= speaker_trace.MAX_TRACE_BYTES
    assert baseline == normal
    monkeypatch.setattr(speaker_trace, "MAX_TRACE_BYTES", 10)
    assert g.recall(args) == baseline


def test_unknown_reply_wording_can_be_opened_without_guessing_its_meaning(tmp_path):
    rows = [line(0, "assistant", "我提议海风画册用白色。"),
            line(1, "user", "那另外一份呢，还是老样子嘛。")]
    g = gateway(tmp_path, rows)
    result = g.recall(dict(query=QUESTION, detail="brief", limit=1))
    anchor, reply = result["speaker_trace"]["groups"][0]
    assert anchor["cue"] == "proposal" and reply["cue"] == "other"
    assert "preview" not in reply
    assert g.expand(reply["expand"])["content"] == rows[1]["content"]


def test_verify_display_label_without_counting_it_as_a_reply(tmp_path):
    rows = [line(0, "user", "海风画册的封面怎么弄好呢？"),
            line(1, "assistant", "已思考 6 秒"),
            line(2, "assistant", "我建议这次换成白色。")]
    for row, phase in zip(rows, ["", "reasoning_recap", "final_answer"]):
        row.update(source_kind="chatgpt-official-export-v1", source_ref=f"synthetic://phase={phase}")
    g = gateway(tmp_path, rows)
    args = dict(query="海风画册是谁先提的？", detail="brief", limit=1)
    group, = g.recall(args)["speaker_trace"]["groups"]
    assert [p["cue"] for p in group] == ["question_or_condition", "proposal"]
    assert rows[1]["record_id"] not in str(group)
    register_agent("peer", "peer", actor="test", db_path=g.db_path)
    set_owner(rows[1]["record_id"], "peer", actor="test", db_path=g.db_path)
    assert rows[2]["record_id"] not in str(g.recall(args)["speaker_trace"])


def test_exported_supporting_text_is_not_a_decision(tmp_path):
    rows = [line(0, "user", "这次怎么选？"),
            line(1, "assistant", "我决定把海风画册换成白色。"),
            line(2, "assistant", "我决定还是保留原样。")]
    for row, phase in zip(rows, ["", "commentary", "final_answer"]):
        row.update(source_kind="chatgpt-official-export-v1", source_ref=f"synthetic://phase={phase}")
    g = gateway(tmp_path, rows)
    packet = g.recall(dict(query="海风画册谁决定的？", detail="brief", limit=1))
    group, = packet["speaker_trace"]["groups"]
    assert [p["cue"] for p in group] == ["question_or_condition", "supporting_part", "decision"]
    assert not packet["speaker_trace"]["attribution_confirmed"]


def test_many_groups_do_not_displace_ranked_results_or_overrun_both_byte_limits(tmp_path):
    rows = [line(i, role, text, room=f"book-{n:02}")
            for n in range(14)
            for i, (role, text) in enumerate([
                ("assistant", f"我提议海风画册下册第{n}页用淡蓝色。"), ("user", "就按你说的来。")])]
    g = gateway(tmp_path, rows)
    args = dict(query="海风画册", detail="brief", limit=10)
    packet = g.recall(args)
    assert _fits_brief(packet)
    trace = packet.pop("speaker_trace")
    assert json_bytes(trace) <= speaker_trace.MAX_TRACE_BYTES
    assert 1 <= len(trace["groups"]) <= speaker_trace.MAX_GROUPS
    assert all(len(group) == 2 for group in trace["groups"])
    assert packet == g.recall(args, manual=False)
