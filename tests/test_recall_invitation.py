"""A request to remember is not evidence of a negated event."""
from contextlib import closing
from pathlib import Path

import pytest

from backend.mcp.active_dialogue import ActiveDialogue
from backend.mcp.delivery import DeliveryScope
from backend.mcp.everyday_recall import EverydayRecall
from backend.memory import linked_reply
from backend.memory.identity import set_owner
from backend.memory.passage_caretaker import question_guard
from backend.memory.records_v1 import _connect_readonly
from test_brief_dialogue import pair, pilot
from test_everyday_recall import ORIGINAL, Search, send, stack
from test_everyday_replay import load, row
from test_recall_wording import make_reader
from test_summary_window_trial import add_row


INVITATION = "你还记不记得蓝莓花店的折叠雨伞？"


@pytest.mark.parametrize("text", [INVITATION, "老公，记不记得蓝莓花店那把折叠雨伞呀？",
                                  "你记不记得，蓝莓花店的折叠雨伞"])
def test_a_direct_memory_question_uses_the_unchanged_query_in_both_routes(stack, text, monkeypatch):
    assert question_guard(text, None)["reasons"] == ["negation_or_revision"]
    add_row(Path(stack.gateway.db_path), 6, "我去看看。")
    seen = []
    compare = stack.search.compare_many
    lookup = type(stack.gateway).recall

    def record_query(gateway, args, **kwargs):
        seen.append(("lexical", args["query"]))
        return lookup(gateway, args, **kwargs)

    def record_vector(query, *args, **kwargs):
        seen.append(("vector", query))
        return compare(query, *args, **kwargs)

    monkeypatch.setattr(type(stack.gateway), "recall", record_query)
    monkeypatch.setattr(stack.search, "compare_many", record_vector)
    host = ActiveDialogue(stack, rehearsal=True)
    result = host.prepare(text, room="A", branch="one", turn=1)
    assert sorted(seen) == [("lexical", text), ("vector", text)]
    assert result["reason"] == "lexical_and_vector"
    assert [q["text"] for q in result["quotes"]] == [ORIGINAL]
    assert host.finish(result["receipt"], delivered=True)
    again = host.prepare(text, room="A", branch="one", turn=2)
    assert not again["quotes"] and again["audit"]["reason_for_hold"] == "already_delivered"


@pytest.mark.parametrize("text", [
    "你还记不记得蓝莓花店没有折叠雨伞？",
    "你还记不记得蓝莓花店的折叠雨伞，不，算了。",
    "你还记不记得上次蓝莓花店的折叠雨伞？",
    "她问你记不记得蓝莓花店的折叠雨伞？",
    "你记不记得我决定去蓝莓花店买折叠雨伞？",
    "你记不记得，蓝莓花店的折叠雨伞，谁买的？",
    "记不记得？", "记不记得😄😄？", "老公，记不记得那件事", "还记不记得“蓝莓花店的折叠雨伞”？",
    "别查，" + INVITATION, INVITATION + "只查昨天。",
])
def test_real_constraints_and_vague_or_reported_questions_stay_out_of_the_offer_route(stack, text, monkeypatch):
    monkeypatch.setattr(type(stack.gateway), "recall", lambda *a, **kw: pytest.fail("unexpected full search"))
    assert not send(stack, text)["quotes"]
    assert not send(stack, "就那个呀", turn=2)["quotes"]


@pytest.mark.parametrize("client", ["reviewer", "service"])
def test_new_offer_is_rehearsal_only(stack, client, monkeypatch):
    if client == "reviewer":
        stack.reviewer = lambda *a: pytest.fail("unexpected external reviewer")
    else:
        stack.delivery = DeliveryScope.bind(stack.gateway, room="A", branch="one",
                                            sources=[("synthetic_conversation", "A", "main")])
    monkeypatch.setattr(stack.search, "compare_many", lambda *a, **kw: pytest.fail("unexpected vector lookup"))
    result = send(stack, INVITATION)
    assert not result["quotes"] and "reading_candidates" not in result


@pytest.mark.parametrize("body", ["你说的是蓝莓花店的折叠雨伞。", "蓝莓花店的折叠雨伞没买到。",
                                  "如果蓝莓花店的折叠雨伞还有货。", "蓝莓花店的折叠雨伞。https://example.invalid"])
def test_a_retelling_or_qualified_source_cannot_become_a_new_offer(stack, body):
    add_row(Path(stack.gateway.db_path), 6, body, role="assistant")
    reader = EverydayRecall(stack.gateway, search=Search(stack.gateway, "fiction-6"))
    result = send(reader, INVITATION)
    assert not result["quotes"] and body not in str(result)
    assert not send(reader, "就那个呀", turn=2)["quotes"]


def test_memory_invitation_cannot_lend_an_unverified_detail_to_a_reviewed_title(pair):
    reader = EverydayRecall(pair[0])
    result = send(reader, "你还记不记得雨伞挂在门口，旁边还有一辆平衡车？")
    assert not result["quotes"]
    assert not send(reader, "就那个呀", turn=2)["quotes"]


@pytest.mark.parametrize("query", [INVITATION, "你还记得蓝莓花店的折叠雨伞吗？"])
@pytest.mark.parametrize("found", [(), (2,)])
def test_lexical_only_topic_reuses_the_existing_searches(tmp_path, monkeypatch, query, found):
    body = "蓝莓花店的折叠雨伞挂在后门。"
    reader, rows = make_reader(tmp_path, source=body, reply="我已经把它收起来啦。", found=found)
    calls = []
    recall = type(reader.gateway).recall

    def lookup(g, args, **kwargs):
        calls.append(args["query"])
        return recall(g, args, **kwargs)

    monkeypatch.setattr(type(reader.gateway), "recall", lookup)
    host = ActiveDialogue(reader, rehearsal=True)
    result = host.prepare(query, room="A", branch="one", turn=1)
    # The established disjoint-vector route can already try a literal query.
    assert calls == [query] + (['"蓝莓花店" "折叠雨伞"'] if found else [])
    assert result["audit"]["reason_for_hold"] == "no_shared_record"
    assert not result["quotes"] and "receipt" not in result and body not in str(result)
    link, = result["reading_candidates"]
    assert link["status"] == "unverified_lead" and link["via"] == "exact_subject"
    assert "preview" not in link and link["expand"]["record_id"] == rows[0]["record_id"]
    assert reader.gateway.expand(link["expand"])["content"] == body
    assert not host.prepare("就那个呀", room="A", branch="one", turn=2)["quotes"]


@pytest.mark.parametrize("source,reply", [
    ("蓝莓花店里摆了很多花，折叠雨伞在车里。", "我拿到啦。"),
    ("蓝莓花店的折叠雨伞挂在后门。", "不对，那是在前门。"),
    ("她说过：蓝莓花店的折叠雨伞挂在后门。", "听说过。"),
    ("蓝莓花店的折叠雨伞挂在后门。https://example.invalid", "收到。"),
])
def test_lexical_topic_does_not_restore_a_partial_disputed_or_private_source(tmp_path, source, reply):
    reader, _ = make_reader(tmp_path, source=source, reply=reply, found=(2,))
    result = send(reader, INVITATION)
    assert not result["quotes"] and not result.get("reading_candidates")


@pytest.mark.parametrize("query", [INVITATION, "你还记得蓝莓花店的折叠雨伞吗？"])
def test_both_searches_agree_but_the_reply_corrects_the_prompt(tmp_path, query):
    reader, _ = make_reader(tmp_path, source="蓝莓花店的折叠雨伞挂在后门。",
                            reply="不对，那是在前门。", found=(0,))
    result = send(reader, query)
    assert result["audit"]["reason_for_hold"] == "exchange_needs_review"
    assert not result["quotes"] and not result.get("reading_candidates")
    assert not send(reader, "就那个呀", turn=2)["quotes"]


@pytest.mark.parametrize("source", [
    "小林来了。小周的折叠雨伞在蓝莓花店。",
    "小林在蓝莓花店看到了小周的折叠雨伞。",
])
def test_a_person_and_somebody_elses_object_do_not_make_a_match(tmp_path, source):
    reader, _ = make_reader(tmp_path, source=source, reply="收好了。", found=(0,))
    result = send(reader, "你记不记得小林的折叠雨伞？")
    assert not result["quotes"]
    assert not send(reader, "就那个呀", turn=2)["quotes"]


@pytest.mark.parametrize("query", [INVITATION, "你还记得蓝莓花店的折叠雨伞吗？"])
def test_tied_invitation_keeps_the_existing_reading_positions(tmp_path, query):
    reader, _ = make_reader(tmp_path, source="蓝莓花店的折叠雨伞挂在后门。",
                            reply="蓝莓花店的折叠雨伞放进柜子。", found=(0, 1))
    result = send(reader, query)
    assert result["reason"] == "ambiguous" and not result["quotes"]
    first, = result["reading_candidates"]
    assert first["via"] == "wording_match" and first["expand"] == reader.search.points[0]
    assert not send(reader, "就那个呀", turn=2)["quotes"]


@pytest.mark.parametrize("after", ["none", "hidden", "gap", "duplicate"])
def test_only_a_verified_end_can_supply_an_unanswered_statement(stack, after):
    g = stack.gateway
    if after == "duplicate":
        load(g, row(1, "另一句话。", room="fiction-room", branches=("fiction-branch",), pos=5))
    elif after != "none":
        add_row(Path(g.db_path), 7 if after == "gap" else 6, "原来如此。")
        if after == "hidden":
            set_owner("fiction-6", "agt-peer", actor="test", db_path=g.db_path)
    else:
        with closing(_connect_readonly(g.db_path)) as conn:
            # Unrelated readers continue to require a full exchange.
            assert linked_reply.with_responses(conn, g, stack.search.points[0]) is None
    result = send(stack, INVITATION)
    assert bool(result["quotes"]) == (after == "none")
    assert not result.get("reading_candidates")


@pytest.mark.parametrize("case", ["ordinary", "late_change", "hidden", "too_many_rows", "too_much_text"])
def test_a_reply_split_over_many_rows_is_checked_to_its_end(stack, case, monkeypatch):
    path = Path(stack.gateway.db_path)
    for n in range(6, 18):
        add_row(path, n, "正在核对展架。", phase="commentary")
    add_row(path, 18, "在那边找到了。")
    add_row(path, 19, "不对，那是在前门。" if case == "late_change" else "好呀。", role="user")
    if case == "hidden":
        set_owner("fiction-15", "agt-peer", actor="test", db_path=stack.gateway.db_path)
    if case == "too_many_rows":
        monkeypatch.setattr(linked_reply, "_VERIFY_ROWS", 13)
    if case == "too_much_text":
        monkeypatch.setattr(linked_reply, "_VERIFY_CHARS", len(ORIGINAL) + 40)
    result = send(stack, INVITATION)
    assert bool(result["quotes"]) == (case == "ordinary")
    assert not result.get("reading_candidates") and "正在核对" not in str(result)
    assert bool(send(stack, "就那个呀", turn=2)["quotes"]) == (case == "ordinary")
