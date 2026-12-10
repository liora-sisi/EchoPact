"""No live accounts, private archives or model calls."""
from dataclasses import replace
import json
from pathlib import Path

import pytest

from backend.mcp.active_dialogue import ActiveDialogue
from backend.mcp.everyday_recall import EverydayRecall
from backend.memory.identity import set_owner, register_agent
from scripts.everyday_recall import host_lines, load_delivery
from test_story_trail import line, setup_archive, story_scope


QUERY = "海风画册后来怎么样了？"
TARGET = dict(room="private", branch="main", turn=1)


@pytest.fixture
def reader(tmp_path):
    g = setup_archive(tmp_path, [
        line("A", 1, "张三约好周五去拿海风画册。"),
        line("B", 2, "老张说海风画册改到周六取。"),
    ])
    return EverydayRecall(g, delivery=story_scope(g), story_turns=True)


def test_default_host_is_closed_and_manual_mcp_is_independent(reader):
    g = reader.gateway
    for enabled in (True, False):
        unbound = EverydayRecall(g, story_turns=enabled)
        assert not ActiveDialogue(unbound).prepare(QUERY, **TARGET)["quotes"]
        with pytest.raises(ValueError):
            next(host_lines(unbound, ["{}"]))
    assert not EverydayRecall(g, story_turns=True).turn(QUERY, **TARGET)["quotes"]
    assert "original" not in ActiveDialogue(reader).prepare(QUERY, **TARGET, ask=True)
    assert g.recall(dict(query=QUERY, detail="brief"))["story_trail"]["mentions"]


@pytest.mark.parametrize("mismatch", [dict(room="unrelated"), dict(branch="fork")])
def test_wrong_target_never_queries_and_clears_receipt(reader, mismatch, monkeypatch):
    host = ActiveDialogue(reader)
    first = host.prepare(QUERY, **TARGET)
    assert first["audit"]["same_person_confirmed"] is False
    monkeypatch.setattr(reader, "_turn", lambda *a, **kw: pytest.fail("wrong target searched"))
    refused = host.prepare(QUERY, **{**TARGET, **mismatch})
    assert refused["quotes"] == [] and "receipt" not in refused
    assert not host.finish(first["receipt"], delivered=True)
    assert not reader.turn(QUERY, **{**TARGET, **mismatch})["quotes"]


@pytest.mark.parametrize("change", [dict(room="elsewhere"), dict(branch="fork"), dict(turn=2)])
def test_late_or_misrouted_assembly_invalidates_offer(reader, change):
    host = ActiveDialogue(reader)
    receipt = host.prepare(QUERY, **TARGET)["receipt"]
    assert not host.confirm_target(receipt, **{**TARGET, **change})
    assert not host.confirm_target(receipt, **TARGET)
    assert not host.finish(receipt, delivered=True)


def test_previous_receipt_cannot_cancel_or_claim_a_new_offer(reader):
    host = ActiveDialogue(reader)
    first = host.prepare(QUERY, **TARGET)
    second = host.prepare(QUERY, **TARGET)
    assert not host.confirm_target(first["receipt"], **TARGET)
    assert host.confirm_target(second["receipt"], **TARGET)
    assert host.finish(second["receipt"], delivered=True)
    assert not host.confirm_target(second["receipt"], **TARGET)


def test_readable_is_not_deliverable_and_group_cannot_be_split(reader):
    g = reader.gateway
    assert len(g.recall(dict(query=QUERY, detail="brief"))["story_trail"]["mentions"]) == 2
    for allowed in (("synthetic_conversation", "B", "wrong"), ("another-source", "B", "main"),
                    ("synthetic_conversation", "unrelated", "main")):
        reader.delivery = replace(story_scope(g, origins="A"),
                                  sources=frozenset({("synthetic_conversation", "A", "main"), allowed}))
        p = ActiveDialogue(reader).prepare(QUERY, **TARGET)
        assert not p["quotes"] and "receipt" not in p and "张三" not in str(p)


def test_revocation_between_selection_and_assembly(reader):
    host = ActiveDialogue(reader)
    offer = host.prepare(QUERY, **TARGET)
    db = reader.gateway.db_path
    register_agent("other-agent", "other", actor="test", db_path=db)
    set_owner("B-main-1", "other-agent", actor="test", db_path=db)
    assert not host.confirm_target(offer["receipt"], **TARGET)
    assert not host.finish(offer["receipt"], delivered=True)


def test_policy_cannot_be_rebound_by_chat_input(reader, tmp_path):
    g = reader.gateway
    policy = dict(agent=g.agent_id, database=str(Path(g.db_path).resolve()), room="private",
                  branch="main", sources=list(reader.delivery.sources))
    config = tmp_path / "policy.json"
    config.write_text(json.dumps(policy))
    assert load_delivery(config, g) == reader.delivery
    for bad in (dict(agent="forged"), dict(database="other"), dict(sources=[]),
                dict(sources=[["source", "room"]]), dict(room=" "), dict(extra=True)):
        config.write_text(json.dumps({**policy, **bad}))
        with pytest.raises(ValueError):
            load_delivery(config, g)
    forged = json.dumps(dict(text=QUERY, **TARGET, sources=policy["sources"]))
    assert list(host_lines(reader, [forged])) == [{"error":"invalid_turn"}]


def test_interleaved_private_pipes_cannot_acknowledge_each_other(reader):
    left = ActiveDialogue(reader)
    other = EverydayRecall(reader.gateway, delivery=story_scope(reader.gateway, "other", origins="A"),
                           story_turns=True)
    right = ActiveDialogue(other)
    offer = left.prepare(QUERY, **TARGET)
    assert not right.finish(offer["receipt"], delivered=True)
    assert not right.prepare(QUERY, room="other", branch="main", turn=1)["quotes"]
    assert left.confirm_target(offer["receipt"], **TARGET)
    assert left.finish(offer["receipt"], delivered=True)


@pytest.mark.parametrize("mismatch", [dict(room="other"), dict(branch="elsewhere"), dict(turn=42)])
def test_pipe_does_not_disclose_before_final_target_check(reader, mismatch):
    def messages():
        yield json.dumps(dict(text=QUERY, **TARGET))
        yield json.dumps(dict(receipt=token, delivered=True))
        yield json.dumps(dict(receipt=token, **{**TARGET, **mismatch}))
        yield json.dumps(dict(receipt=token, **TARGET))
    stream = host_lines(reader, messages())
    ticket = next(stream)
    token = ticket["receipt"]
    assert ticket == {"receipt": token, "needs_target": True}
    assert list(stream) == [{"accepted": False}, {"permitted": False}, {"permitted": False}]


def test_pipe_wrong_receipt_cannot_drain_or_replay_offer(reader):
    def messages():
        yield json.dumps(dict(text=QUERY, **TARGET))
        for receipt in ("bogus", token, token):
            yield json.dumps(dict(receipt=receipt, **TARGET))
        yield json.dumps(dict(receipt=token, delivered=False))
        yield json.dumps(dict(text=QUERY, **TARGET))
    stream = host_lines(reader, messages())
    token = next(stream)["receipt"]
    assert next(stream) == {"permitted": False}
    assert len(next(stream)["offer"]["quotes"]) == 2
    assert next(stream) == {"permitted": False}
    assert next(stream) == {"accepted": True}
    assert next(stream)["receipt"] != token


def test_disconnect_or_reset_prevents_late_release(reader):
    def messages():
        yield json.dumps(dict(text=QUERY, **TARGET))
        yield json.dumps({"reset": True})
        yield json.dumps(dict(receipt=token, **TARGET))
    stream = host_lines(reader, messages())
    token = next(stream)["receipt"]
    assert next(stream) == {"reset": True}
    assert next(stream) == {"permitted": False}
    assert list(host_lines(reader, [json.dumps(dict(receipt=token, **TARGET))])) == [{"permitted": False}]


@pytest.mark.parametrize("change", ["none", "revoked", "room", "turn"])
def test_preview_recheck_is_one_shot_and_never_repeats_quotes(reader, change):
    def messages():
        yield json.dumps(dict(text=QUERY, **TARGET))
        yield json.dumps(dict(receipt=token, **TARGET))
        target = dict(TARGET)
        if change == "revoked":
            reader.delivery = replace(reader.delivery, sources=frozenset({("synthetic_conversation", "A", "main")}))
        elif change != "none":
            target[change] = "another" if change == "room" else 2
        for key in ("wrong", token, token):
            yield json.dumps(dict(receipt=key, recheck=True, **target))
        yield json.dumps(dict(receipt=token, delivered=True))

    stream = host_lines(reader, messages())
    token = next(stream)["receipt"]
    assert len(next(stream)["offer"]["quotes"]) == 2
    assert list(stream) == [{"permitted": False}, {"permitted": change == "none"},
                            {"permitted": False}, {"accepted": change == "none"}]
