"""Check speaker evidence through the normal read-only MCP entry point."""
from pathlib import Path

import pytest

from backend.mcp.readonly_server import ReadonlyGateway, StdioMcpServer
from backend.mcp import speaker_trace
from backend.mcp.recall_packets import _fits_brief, json_bytes
from backend.memory.identity import register_agent, set_owner
from scripts.pickup_handoff_demo import OWNER, archive, utterance


@pytest.fixture(autouse=True)
def isolate_manual_checks(monkeypatch):
    for name in ("ECHO_PACT_MCP_PASSAGE_INDEX", "ECHO_PACT_MCP_MODEL_DIRECTORY"):
        monkeypatch.delenv(name, raising=False)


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


@pytest.mark.parametrize("frame,roles", [
    ("“{}”这句原话是谁说的？", {"user", "assistant"}),
    ("是我说过还是你说过「{}」？", {"user", "assistant"}),
    ('你说过还是我说过"{}"？', {"user", "assistant"}),
    ("我的原话『{}』", {"user"}),
    ("你的原话“{}”", {"assistant"}),
])
@pytest.mark.parametrize("phrase", ["你说过以后慢慢试", "我说过以后慢慢试"])
def test_only_unambiguous_speaker_outside_the_quote_can_narrow_search(tmp_path, frame, roles, phrase):
    rows = [line(0, "user", phrase), line(1, "assistant", "原话是：" + phrase)]
    g = gateway(tmp_path, rows)
    packet = call(StdioMcpServer(g), "recall_context", query=frame.format(phrase), detail="brief")
    assert {m["role"] for m in packet["memories"]} == roles
    assert all(phrase in m["content_preview"] for m in packet["memories"])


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
    ("我收回刚才那句“好呀”，这版先别做。", "dispute_or_revision"),
    ("她说‘我收回那句话’。", "reported_or_quoted"),
    ("我撤回刚才那句“好呀”了吗？", "reported_or_quoted"),
])
def test_cues_never_promote_a_quotation_or_a_question(text, cue):
    assert speaker_trace.wording(text) == cue


@pytest.mark.parametrize("first,other", [("assistant", "user"), ("user", "assistant")])
@pytest.mark.parametrize("query", ["松果探长是谁取的？", "松果探长是谁起的？", "松果探长"])
def test_naming_oneself_is_separate_from_using_the_name_and_assigning_credit(tmp_path, first, other, query):
    rows = [line(0, first, "我给自己取了个外号，叫松果探长。"),
            line(1, other, "松果探长，真可爱啊。"),
            line(2, first, "松果探长是你给我取的。"),
            line(3, other, "松果探长明明是你自己取哒！")]
    g = gateway(tmp_path, rows)
    app = StdioMcpServer(g)
    packet = call(app, "recall_context", query=query, detail="brief")
    trace = packet["speaker_trace"]
    assert not trace["attribution_confirmed"] and not trace["exhaustive"]
    assert json_bytes(trace) <= speaker_trace.MAX_TRACE_BYTES and _fits_brief(packet)
    own = trace["groups"][0][0]
    assert (own["role"], own["cue"]) == (first, "self_naming")
    assert call(app, "expand_record", **own["expand"])["content"] == rows[0]["content"]
    cues = {p["expand"]["record_id"]: p["cue"] for group in trace["groups"] for p in group}
    assert cues.get(rows[1]["record_id"]) == "other"
    assert [cues[r["record_id"]] for r in rows[2:]] == ["reported_or_quoted"] * 2
    assert {m["record_id"] for m in packet["memories"]} == {r["record_id"] for r in rows}


def test_a_claim_alone_never_invents_an_originator(tmp_path):
    claim = "松果探长明明是你自己取哒！"
    g = gateway(tmp_path, [line(0, "user", claim)])
    trace = g.recall(dict(query=claim, detail="brief"))["speaker_trace"]
    assert not trace["attribution_confirmed"]
    assert [p["cue"] for group in trace["groups"] for p in group] == ["reported_or_quoted"]


@pytest.mark.parametrize("text,expected", [
    ("我给自己起名叫海盐船长。", "self_naming"),
    ("我给自己取了个外号，叫松果探长吗？", "question_or_condition"),
    ("他说我给自己取了个外号，叫松果探长。", "reported_or_quoted"),
    ("“我给自己取了个外号，叫松果探长。”", "reported_or_quoted"),
    ("如果我给自己取了个外号，叫松果探长。", "question_or_condition"),
    ("我给自己取的快递到了。", "other"),
    ("松果探长是你自己取的呀。", "reported_or_quoted"),
    ("我给自己取了个外号，叫什么好呢。", "other"),
    ("我给自己取了个外号，叫松果探长吧。", "other"),
    ("不是我给自己取了个外号，叫松果探长。", "dispute_or_revision"),
])
def test_only_a_direct_naming_statement_gets_the_cue(text, expected):
    assert speaker_trace.wording(text) == expected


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


def exchange():
    rows = [
        line(0, "user", "你自己决定吧。"),
        line(1, "assistant", "我再看看。"),
        line(2, "assistant", "已思考 6 秒"),
        line(3, "assistant", "我提议把海风画册的封面换成浅蓝色。"),
        line(4, "assistant", "我正在比较两份材料。"),
        line(5, "assistant", "已思考 8 秒"),
        line(6, "assistant", "我来处理这件事。"),
        line(7, "user", "好呀，就按你说的办。", day=2),
        line(8, "user", "不对，我收回刚刚那句。", day=2),
    ]
    for row, phase in zip(rows, ("", "thoughts", "reasoning_recap", "final_answer",
                                  "commentary", "reasoning_recap", "final_answer", "", ""), strict=True):
        row.update(source_kind="chatgpt-official-export-v1", source_ref=f"synthetic://phase={phase}")
    return rows


@pytest.mark.parametrize("detail", ["brief", "full"])
def test_read_proposal_and_withdrawal_across_a_split_answer(tmp_path, detail):
    rows = exchange()
    g = gateway(tmp_path, rows)
    args = dict(query=QUESTION, detail=detail, limit=1)
    packet = call(StdioMcpServer(g), "recall_context", **args)
    trace = packet.pop("speaker_trace")
    assert packet == g.recall(args, manual=False)
    assert json_bytes(trace) <= speaker_trace.MAX_TRACE_BYTES
    group, = trace["groups"]
    assert [p["cue"] for p in group] == [
        "delegation", "supporting_part", "proposal", "supporting_part",
        "intention_to_act", "assent", "dispute_or_revision"]
    assert [g.expand(p["expand"])["content"] for p in group] == [
        rows[i]["content"] for i in (0, 1, 3, 4, 6, 7, 8)]
    assert not trace["attribution_confirmed"]


@pytest.mark.parametrize("fault", ["hidden", "fork", "secret", "gap", "time", "date", "unrelated"])
def test_split_reply_cannot_bridge_a_bad_position(tmp_path, fault):
    rows = exchange()
    args = dict(query=QUESTION, detail="brief", limit=1)
    if fault == "fork":
        for i, row in enumerate(rows[:7]):
            row["branch_memberships"].append(dict(branch_id="alt", position=i))
        alt = line(7, "user", "明天再说。", branch="alt")
        alt.update(source_kind=rows[0]["source_kind"])
        rows.append(alt)
    if fault == "secret":
        rows[4]["content"] = "password=" + "demo" * 5
    if fault == "time":
        args["as_of"] = "2026-07-01T23:59:59+08:00"
    if fault == "date":
        args["query"] = "2026年7月1日" + QUESTION
    if fault == "gap":
        rows.pop(5)
    if fault == "unrelated":
        rows[7]["content"] = "明天再说。"
    g = gateway(tmp_path, rows)
    if fault == "hidden":
        register_agent("peer", "peer", actor="test", db_path=g.db_path)
        set_owner(rows[5]["record_id"], "peer", actor="test", db_path=g.db_path)
    packet = g.recall(args)
    assert packet["memories"][0]["record_id"] == rows[3]["record_id"]
    assert "A-main-8" not in str(packet["speaker_trace"])
    assert "A-main-9" not in str(packet["speaker_trace"])


def test_unverified_replies_do_not_fall_back_to_a_partial_yes(tmp_path):
    rows = exchange()
    rows[6]["content"] = rows[3]["content"]
    rows[3]["content"] = "先来看看。"
    rows[8]["content"] = "我同意。"
    end = line(9, "user", "我撤回刚才那句“好呀”。", day=2)
    end["source_kind"] = rows[0]["source_kind"]
    g = gateway(tmp_path, [*rows, end])
    trace = g.recall(dict(query=QUESTION, detail="brief", limit=1))["speaker_trace"]
    group, = trace["groups"]
    assert [p["cue"] for p in group] == ["proposal"]


@pytest.mark.parametrize("query,hit", [("就按你说的办是谁说的", 7), ("收回刚刚那句是谁说的", 8)])
def test_reply_alone_can_recover_the_proposal_and_change(tmp_path, query, hit):
    rows = exchange()
    extra = line(9, "assistant", "后来我决定再买一本。", day=2)
    extra.update(source_kind=rows[0]["source_kind"], source_ref="synthetic://phase=final_answer")
    g = gateway(tmp_path, [*rows, extra])
    args = dict(query=query, detail="brief", limit=1)
    packet = call(StdioMcpServer(g), "recall_context", **args)
    assert packet["memories"][0]["record_id"] == rows[hit]["record_id"]
    group, = packet.pop("speaker_trace")["groups"]
    assert packet == g.recall(args, manual=False)
    assert [g.expand(p["expand"])["content"] for p in group] == [
        rows[i]["content"] for i in (0, 1, 3, 4, 6, 7, 8)]


@pytest.mark.parametrize("matches", [True, False])
def test_reverse_read_keeps_the_actual_replaced_words_only_when_found(tmp_path, monkeypatch, matches):
    rows = exchange()[:8]
    rows[0]["content"] = "封面呢？"
    rows[3]["content"] = "下一本封面换成浅蓝色。" if matches else "下一本封面换成白色。"
    rows[6]["content"] = "接下来还有插图。"
    rows[7]["content"] = "哎呀，不是浅蓝色，是深绿色。"
    g = gateway(tmp_path, rows)
    args = dict(query="深绿色是谁说的", detail="brief", limit=1)
    trace = g.recall(args)["speaker_trace"]
    if not matches:
        assert rows[3]["record_id"] not in str(trace)
        return
    # Leave space only for the disputed words and the matching correction.
    pair = [p for p in trace["groups"][0] if p["expand"]["record_id"] in
            (rows[3]["record_id"], rows[7]["record_id"])]
    assert len(pair) == 2
    monkeypatch.setattr(speaker_trace, "MAX_TRACE_BYTES", json_bytes(dict(trace, groups=[pair])))
    group, = g.recall(args)["speaker_trace"]["groups"]
    assert group == pair
    assert g.expand(group[0]["expand"])["content"] == rows[3]["content"]


@pytest.mark.parametrize("statement,kind", [
    ("我同意你说的“封面换成浅蓝色”。", "reported_or_quoted"),
    ("我撤回对「封面换成浅蓝色」的同意。", "dispute_or_revision"),
])
def test_reverse_read_keeps_quoted_conclusion_withdrawal_and_correct_direction(tmp_path, monkeypatch, statement, kind):
    rows = exchange()[:8]
    rows[0]["content"] = "画册怎么改？"
    rows[3]["content"] = "封面换成浅蓝色。"
    rows[6]["content"] = "我建议内页用白色。"
    rows[7]["content"] = statement
    for pos, (text, phase) in enumerate([("看看还有什么。", "commentary"),
                                          ("我建议下册换成粉色。", "final_answer")], 8):
        extra = line(pos, "assistant", text)
        extra.update(source_kind=rows[0]["source_kind"], source_ref=f"synthetic://phase={phase}")
        rows.append(extra)
    g = gateway(tmp_path, rows)
    args = dict(query="同意你说的这句谁提议的" if "我同意" in statement else "撤回对谁说的",
                detail="brief", limit=1)
    packet = g.recall(args)
    assert packet["memories"][0]["record_id"] == rows[7]["record_id"]
    trace = packet["speaker_trace"]
    group, = trace["groups"]
    assert group[-1]["cue"] == kind
    wanted = [rows[i]["record_id"] for i in (3, 6, 7)]
    keep = [p for p in group if p["expand"]["record_id"] in wanted]
    assert [p["expand"]["record_id"] for p in keep] == wanted
    for p in keep:
        p.pop("preview", None)
    monkeypatch.setattr(speaker_trace, "MAX_TRACE_BYTES", json_bytes(dict(trace, groups=[keep])))
    assert g.recall(args)["speaker_trace"]["groups"] == [keep]


@pytest.mark.parametrize("fault", ["owner", "gap", "time", "alternate", "secret", "third"])
def test_starting_from_change_must_not_reach_unverified_proposal(tmp_path, fault):
    rows = exchange()
    proposal = rows[3]
    query = "收回刚刚那句是谁说的"
    if fault == "gap":
        rows.pop(2)
    elif fault == "secret":
        rows[1]["content"] = "password=" + "demo" * 6
    elif fault == "time":
        query = "2026年7月2日" + query
    elif fault == "alternate":
        for i, row in enumerate(rows):
            if i != 3:
                row["branch_memberships"].append(dict(branch_id="alt", position=i))
        other = line(3, "assistant", "我提议先收起来。", branch="alt")
        other.update(source_kind=rows[0]["source_kind"], source_ref=proposal["source_ref"])
        rows.append(other)
    elif fault == "third":
        extra = line(9, "user", "再等一下。", day=2)
        extra.update(source_kind=rows[0]["source_kind"])
        rows.append(extra)
    g = gateway(tmp_path, rows)
    if fault == "owner":
        register_agent("peer", "peer", actor="test", db_path=g.db_path)
        set_owner(rows[1]["record_id"], "peer", actor="test", db_path=g.db_path)
    group, = g.recall(dict(query=query, detail="brief", limit=1))["speaker_trace"]["groups"]
    assert [p["cue"] for p in group] == ["dispute_or_revision"]


def test_tight_budget_keeps_a_dispute_with_the_assent_and_links_the_fold(tmp_path, monkeypatch):
    rows = exchange()
    g = gateway(tmp_path, rows)
    args = dict(query=QUESTION, detail="brief", limit=1)
    full = g.recall(args)["speaker_trace"]
    for point in full["groups"][0]:
        point.pop("preview", None)
    monkeypatch.setattr(speaker_trace, "MAX_TRACE_BYTES", json_bytes(full) - 1)
    compact = g.recall(args)["speaker_trace"]
    group, = compact["groups"]
    assert [p["cue"] for p in group] == [
        "delegation", "proposal", "intention_to_act", "assent", "dispute_or_revision"]
    parts = g.expand(group[1]["expand"], with_links=True)["same_turn"]
    assert [p["expand"]["record_id"] for p in parts] == [rows[i]["record_id"] for i in (0, 1, 3, 4, 6)]
    assert json_bytes(compact) <= speaker_trace.MAX_TRACE_BYTES


def test_later_corrections_have_room_before_expanding_the_first_turn(tmp_path):
    rows = []
    for n in range(3):
        sample = exchange()[:8]
        sample[0]["content"] = "要什么颜色？"
        sample[3]["content"] = f"这本海风画册最后换成浅蓝色，放在柜子第{n+1}层。"
        sample[6]["content"] = "翻过来还有一页。"
        sample[7]["content"] = "哈哈，不是浅蓝色，是深绿色。"
        for i, row in enumerate(sample):
            row.update(conversation_id=f"series-{n}", record_id=f"{n}-{i}-" + "x" * 70,
                       message_id=f"m{n}-{i}")
        rows.extend(sample)
    g = gateway(tmp_path, rows)
    args = dict(query=QUESTION, detail="brief", limit=3)
    packet = g.recall(args)
    trace = packet.pop("speaker_trace")
    assert packet == g.recall(args, manual=False)
    assert len(trace["groups"]) == 3 and json_bytes(trace) <= speaker_trace.MAX_TRACE_BYTES
    for hit, group in zip(packet["memories"], trace["groups"], strict=True):
        ids = [p["expand"]["record_id"] for p in group]
        assert hit["record_id"] in ids
        assert ids[-1] == hit["record_id"].replace("-3-", "-7-")
        assert g.expand(group[-1]["expand"])["content"] == "哈哈，不是浅蓝色，是深绿色。"
