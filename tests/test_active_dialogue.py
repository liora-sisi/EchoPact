import json

import pytest

from backend.mcp.active_dialogue import ActiveDialogue, COOLDOWN_TURNS
from backend.mcp.delivery import DeliveryScope
from backend.mcp.everyday_recall import EverydayRecall
from backend.memory.identity import set_owner
from scripts.everyday_recall import host_lines, read_lines
from test_everyday_recall import TEXT, ORIGINAL, pair, pilot, stack


MENTION = "我又路过展厅了，那两本相册还挺漂亮。"
RETURN = "我又路过蓝莓花店了，门口还有折叠雨伞。"


def prepare(host, turn, text=TEXT, room="A", branch="one", **kw):
    return host.prepare(text, room=room, branch=branch, turn=turn, **kw)


def test_revisit_without_recall_command_needs_a_second_detail(stack):
    host = ActiveDialogue(stack, rehearsal=True)
    hit = prepare(host, 1, RETURN)
    assert hit["audit"]["trigger"] == "repeated_experience"
    assert [q["text"] for q in hit["quotes"]] == [ORIGINAL]
    assert host.finish(hit["receipt"], delivered=True)
    mismatch = prepare(host, 2, "我又路过蓝莓花店了，门口在卖柠檬汽水。")
    assert not mismatch["quotes"] and mismatch["reason"] == "open_originals"
    assert not prepare(host, 3, "就那个呀")["quotes"]


def test_no_revisit_search_for_plans_rejections_or_an_external_reviewer(stack, monkeypatch):
    monkeypatch.setattr(type(stack.gateway), "recall", lambda *a, **kw: pytest.fail("unexpected search"))
    host = ActiveDialogue(stack, rehearsal=True)
    for t, text in enumerate(["我又路过蓝莓花店了，嘿嘿", "我又路过蓝莓花店了，别去查折叠雨伞。",
                              "要是我又路过蓝莓花店，能看到折叠雨伞吗？", "我又去了蓝莓花店，没看到折叠雨伞。"]):
        assert not prepare(host, t, text)["quotes"]
    stack.reviewer = lambda _: pytest.fail("new utterances cannot be sent for review")
    assert not prepare(host, 5, RETURN)["quotes"]


@pytest.mark.parametrize("failed", [True, False])
def test_rejected_or_missing_delivery_cannot_seed_followup(stack, failed):
    host = ActiveDialogue(stack, rehearsal=True)
    offer = prepare(host, 1)
    if failed:
        assert host.finish(offer["receipt"], delivered=False)
    assert not prepare(host, 2, "就那个呀")["quotes"]
    retry = prepare(host, 3)
    assert retry["quotes"] == offer["quotes"]
    assert not host.finish(offer["receipt"], delivered=True)
    assert not host.finish(retry["receipt"], delivered=1)
    assert host.finish(retry["receipt"], delivered=True)
    assert not host.finish(retry["receipt"], delivered=True)


def test_retry_same_turn_and_no_cooldown_extension(stack):
    host = ActiveDialogue(stack, rehearsal=True)
    first = prepare(host, 1)
    second = prepare(host, 1)
    assert first["receipt"] != second["receipt"]
    assert not host.finish(first["receipt"], delivered=True)
    assert host.finish(second["receipt"], delivered=True)
    assert not prepare(host, 2, "先去吃个饭。")["quotes"]
    for turn in range(3, COOLDOWN_TURNS + 2):
        quiet = prepare(host, turn)
        assert not quiet["quotes"] and "receipt" not in quiet
        assert quiet["audit"]["turns_since_delivery"] == turn - 1
    assert prepare(host, COOLDOWN_TURNS + 2)["quotes"]


@pytest.mark.parametrize("follow", ["就那回呀", "就是那次嘛", "嗯嗯，老公，我说的就是刚才那件事呀。"])
@pytest.mark.parametrize("route", ["stack", "pair"])
def test_followup_uses_only_delivered_evidence_once_for_both_routes(request, route, follow, monkeypatch):
    fixture = request.getfixturevalue(route)
    reader, first_text = (fixture, TEXT) if route == "stack" else (EverydayRecall(fixture[0]), MENTION)
    host = ActiveDialogue(reader, rehearsal=True)
    first = prepare(host, 1, first_text)
    assert first["quotes"] and host.finish(first["receipt"], delivered=True)
    with monkeypatch.context() as m:
        m.setattr(type(reader.gateway), "recall", lambda *a, **kw: pytest.fail("unwanted new search"))
        assert not prepare(host, 2, "嗯嗯，嘿嘿。")["quotes"]
        resumed = prepare(host, 3, follow)
        assert resumed["quotes"] == first["quotes"]
        assert host.finish(resumed["receipt"], delivered=True)
        assert not prepare(host, 4, follow)["quotes"]
    host.reset()
    offered = prepare(host, 1, first_text)
    assert host.finish(offered["receipt"], delivered=False)
    assert not prepare(host, 2, follow)["quotes"]


def test_acknowledged_change_and_explicit_followup(pair):
    host = ActiveDialogue(EverydayRecall(pair[0]), rehearsal=True)
    first = prepare(host, 1, MENTION)
    assert len(first["quotes"]) == 3 and first["audit"]["relation"] == "updates"
    assert host.finish(first["receipt"], delivered=False)
    assert not prepare(host, 2, "那后来呢？")["quotes"]
    retry = prepare(host, 3, MENTION)
    assert host.finish(retry["receipt"], delivered=True)
    assert not prepare(host, 4, MENTION)["quotes"]
    assert not prepare(host, 5, "嗯嗯")["quotes"]
    assert prepare(host, 6, "那后来呢？")["quotes"] == first["quotes"]


@pytest.mark.parametrize("change", [dict(room="B"), dict(branch="two")])
def test_no_cooldown_across_scopes(stack, change):
    host = ActiveDialogue(stack, rehearsal=True)
    assert host.finish(prepare(host, 1)["receipt"], delivered=True)
    assert not prepare(host, 2, "就那个呀", **change)["quotes"]
    assert prepare(host, 3, **change)["quotes"]


def test_manual_search_stays_available_and_permissions_rechecked(stack):
    host = ActiveDialogue(stack, rehearsal=True)
    assert host.finish(prepare(host, 1)["receipt"], delivered=True)
    assert prepare(host, 2, ask=True)["original"]["memories"]
    set_owner("fiction-5", "agt-peer", actor="test", db_path=stack.gateway.db_path)
    assert not prepare(host, 3)["quotes"]
    assert not prepare(host, 4, "就那个呀")["quotes"]


def test_local_pipe_receipts_and_rehearsal_privacy(stack):
    def message(n):
        return json.dumps(dict(text=TEXT, room="A", branch="one", turn=n))

    def requests():
        yield message(1)
        yield json.dumps(dict(receipt=ticket["receipt"], room="A", branch="one", turn=1))
        yield json.dumps(dict(receipt=offer["receipt"], delivered=True))
        yield message(2)
        yield "private invalid line"
        yield message(3)
        yield json.dumps(dict(receipt=retry["receipt"], room="A", branch="one", turn=3))

    stack.delivery = DeliveryScope.bind(stack.gateway, room="A", branch="one",
                                      sources=[("chatgpt-official-export-v1","fiction-room","fiction-branch")])
    replies = host_lines(stack, requests())
    ticket = next(replies)
    assert set(ticket) == {"needs_target", "receipt"}
    offer = next(replies)["offer"]
    assert offer["quotes"][0]["text"] == ORIGINAL
    assert next(replies) == {"accepted": True}
    assert next(replies)["audit"]["reason_for_hold"] == "already_delivered"
    assert next(replies) == {"error": "invalid_turn"}
    retry = next(replies)
    assert next(replies)["offer"]["quotes"]
    stack.delivery = None  # Local console rehearsal has no external host.
    logs = list(read_lines(stack, [TEXT, "我先去吃饭了。", TEXT, "", TEXT]))
    assert [r["count"] for r in logs] == [1, 0, 0, 1]
    assert not any(key in json.dumps(logs, ensure_ascii=False) for key in ("receipt", "蓝莓", "fiction-5"))
