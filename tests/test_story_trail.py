"""End-to-end story trials use only temporary, synthetic archives."""
from pathlib import Path

import pytest

from backend.mcp import story_trail
from backend.mcp.active_dialogue import ActiveDialogue
from backend.mcp.delivery import DeliveryScope
from backend.mcp.everyday_recall import EverydayRecall
from backend.mcp.readonly_server import ReadonlyGateway, StdioMcpServer
from backend.mcp.recall_packets import _fits_brief
from backend.memory.identity import register_agent
from scripts.pickup_handoff_demo import OWNER, archive, utterance


def setup_archive(tmp_path, rows):
    db = str(tmp_path / "records.sqlite3")
    register_agent(OWNER, "demo", actor="test", db_path=db)
    archive(tmp_path, db, rows)
    return ReadonlyGateway(db, OWNER)


def line(room, day, text, *, pos=0, **kwargs):
    return utterance(room, pos, text, f"2026-07-{day:02d}T14:00:00+08:00", **kwargs)


def ask(gateway, query="海风画册后来怎么样了？", **kwargs):
    return gateway.recall(dict(query=query, detail="brief", **kwargs))


def story_scope(gateway, room="private", branch="main", origins="ABC"):
    return DeliveryScope.bind(gateway, room=room, branch=branch,
                              sources=[("synthetic_conversation", s, "main") for s in origins])


@pytest.fixture
def gateway(tmp_path):
    return setup_archive(tmp_path, [
        line("C", 4, "海风画册已经拿回来了。"),
        line("A", 1, "我约好周五去拿海风画册。"),
        line("B", 2, "书店盘点，海风画册改到周六取。", role="assistant"),
        line("C", 5, "我刚才说错了，其实还没拿。", pos=1),
    ])


def test_call_with_hashed_open_corrections_and_parity(gateway):
    before = Path(gateway.db_path).read_bytes()
    app = StdioMcpServer(gateway)
    args = dict(query="海风画册后来怎么样了？", detail="brief")
    def call(name, **kw):
        reply = app.handle(dict(id=1, method="tools/call", params=dict(name=name, arguments=kw)))
        return reply["result"]["structuredContent"]
    packet = call("recall_context", **args)
    assert _fits_brief(packet)
    story = packet.pop("story_trail")
    assert packet == gateway.recall(args, manual=False)
    assert not story["same_event_confirmed"] and not story["exhaustive"]
    items = story["mentions"]
    assert [m["room"] for m in items] == [1, 2, 3]
    assert [m["role"] for m in items] == ["user", "assistant", "user"]
    assert [m["expand"]["record_id"] for m in items] == ["A-main-1", "B-main-1", "C-main-1"]
    for m in items:
        assert call("expand_record", **m["expand"])["content"] == m["preview"]
    assert "还没拿" in call("expand_record", **items[-1]["possible_correction"])["content"]
    assert Path(gateway.db_path).read_bytes() == before


def test_reply_disputing_displayed_words_is_traceable_in_brief_and_trail(tmp_path):
    from backend.memory.identity import set_owner

    rows = [line("A", 1, "收到流萤纸箱了。"),
            line("B", 2, "流萤纸箱里装的是模型。", role="assistant"),
            line("B", 3, "我刚刚又去打开箱子看了一眼，外面贴了张很大的标签，包装上画着一条船。其实不是模型，是拼图。", pos=1),
            line("B", 3, "说错了，是积木。", pos=2)]
    gateway = setup_archive(tmp_path, rows)
    packet = ask(gateway, "流萤纸箱后来怎么样了？")
    item = next(m for m in packet["memories"] if m["record_id"] == rows[1]["record_id"])
    links = item["possible_corrections"]
    assert [gateway.expand(p)["content"] for p in links] == [r["content"] for r in rows[2:]]
    assert packet["story_trail"]["mentions"][-1]["possible_correction"] == links[0]
    assert "拼图" not in str(packet)
    assert not EverydayRecall(gateway, story_turns=True)._story_turn("流萤纸箱")["quotes"]

    register_agent("peer", "peer", actor="test", db_path=gateway.db_path)
    set_owner(rows[2]["record_id"], "peer", actor="test", db_path=gateway.db_path)
    packet = ask(gateway, "流萤纸箱后来怎么样了？")
    assert not any(m.get("possible_corrections") for m in packet["memories"])
    assert not any(m.get("possible_correction") for m in packet["story_trail"]["mentions"])
    assert rows[2]["record_id"] not in str(packet)


@pytest.mark.parametrize("query,topic", [
    ("渡房船后来怎么样了？", "渡房船"), ("我们当初怎么想起来要做Echo Pact的呀？", "Echo Pact"),
    ("追一件事：海风画册", "海风画册"), ("上次说的海风画册那件事后来怎么样了呀", "海风画册"),
    ("追一件事：那个", None), ("不要查海风画册后来怎么样了", None), ("海风画册", None),
    ("海风画册昨天后来怎么样了", None), ("追一件事：* OR %", None),
])
def test_topic(query, topic):
    assert story_trail.story_topic(query) == topic


def test_omits_ineligible_and_preserves_packet_on_budget_failure(gateway, monkeypatch):
    assert "story_trail" not in ask(gateway, limit=1)
    assert "story_trail" not in ask(gateway, as_of="2026-07-02T10:00:00Z")
    assert "story_trail" not in gateway.recall(dict(query="海风画册后来怎么样了？"))
    monkeypatch.setattr(story_trail, "_fits_brief", lambda p: False)
    assert "story_trail" not in ask(gateway)


def test_visibility_does_not_leak_a_private_room_or_a_private_correction(gateway, tmp_path):
    other = "reader-demo"
    register_agent(other, "reader", actor="test", db_path=gateway.db_path)
    archive(tmp_path, gateway.db_path, [line("D", 6, "海风画册里有暗号。")], owner=other)
    assert len(ask(gateway)["story_trail"]["mentions"]) == 3
    reader = ReadonlyGateway(gateway.db_path, other)
    assert "story_trail" not in ask(reader)
    from backend.memory.identity import grant_access
    grant_access("C-main-1", other, actor="test", db_path=gateway.db_path)
    items = ask(reader)["story_trail"]["mentions"]
    assert len(items) == 2 and all("possible_correction" not in m for m in items)


def test_no_mixed_sources_forks_or_echoed_copies(tmp_path):
    other = dict(line("other", 6, "海风画册改在周四。"), source_kind="another-source")
    g = setup_archive(tmp_path, [
        line("A", 1, "海风画册周五取。"),
        line("B", 2, "海风画册周五取。"),
        line("fork", 3, "海风画册周日取。"),
        line("fork", 4, "海风画册周六取。", branch="variant"),
        dict(line("conflict", 5, "海风画册还没取。"), conflict_group_id="unresolved"),
        other,
    ])
    assert "story_trail" not in ask(g)


def test_english_substrings_do_not_form_a_story(tmp_path):
    g = setup_archive(tmp_path, [line("a", 1, "A song about echoes."), line("b", 2, "Echo 已经完成。")])
    assert "story_trail" not in ask(g, "Echo后来怎么样了？")


def test_similar_names_are_never_an_identity_link(tmp_path):
    g = setup_archive(tmp_path, [
        line("A", 1, "张三说他周五去拿海风画册。"), line("B", 2, "老张说海风画册拿到了。"),
    ])
    trail = ask(g)["story_trail"]
    assert trail["status"] == "candidate_mentions_only"
    assert not trail["same_person_confirmed"] and not trail["same_event_confirmed"]
    assert "story_trail" not in ask(g, "张三后来怎么样了？")


@pytest.mark.parametrize("correction", [False, True])
@pytest.mark.parametrize("size", [550, 3100])
def test_source_coordinates_exact_or_hold_whole_story(tmp_path, correction, size):
    rows = [line("A", 1, "海风画册在书店。"), line("B", 2, "拿到海风画册了。")]
    if correction:
        rows.append(line("B", 3, "刚才说错了，没拿。", pos=1))
    rows[-1]["message_id"] = "m" * size
    if not correction:
        rows[-1]["conversation_id"] = "r" * size
    g = setup_archive(tmp_path, rows)
    packet = ask(g)
    assert packet["memories"] == g.recall(dict(query="海风画册后来怎么样了？", detail="brief"), manual=False)["memories"]
    if size > 3000:
        assert "story_trail" not in packet
        return
    item = packet["story_trail"]["mentions"][-1]
    page = g.expand(item["possible_correction" if correction else "expand"])
    for key in ("record_id", "conversation_id", "message_id", "source_kind"):
        assert page["record"][key] == rows[-1][key]
    assert page["content"] == rows[-1]["content"]


def test_busy_topic_bounded_and_exact_originals_even_at_tail(tmp_path):
    g = setup_archive(tmp_path, [
        line(f"room{i}", i//2+1, "甲"*150+"Sky Book 海风画册 " + str(i)) for i in range(44)
    ])
    assert ask(g, "Sky后来怎么样了")["story_trail"]["status"] == "needs_narrower_topic"
    p = ask(g, "追一件事：Sky Book")
    items = p["story_trail"]["mentions"]
    assert _fits_brief(p) and len(items) == 5
    assert items[0]["mentioned_at"][:10] == "2026-07-01" and items[-1]["mentioned_at"][:10] == "2026-07-22"
    for item in items:
        assert item["expand"]["offset"] > 0
        assert g.expand(item["expand"])["content"] == item["preview"]


def test_opt_in_local_delivery_retries_until_confirmed(tmp_path):
    g = setup_archive(tmp_path, [
        line("A", 1, "海风画册约好周五拿。"), line("B", 2, "海风画册改到周六取。"),
        line("C", 3, "海风画册拿回来了。"),
    ])
    host = ActiveDialogue(EverydayRecall(g, story_turns=True, delivery=story_scope(g)))
    def send(n, text="海风画册后来怎么样了？", room="private"):
        return host.prepare(text, room=room, branch="main", turn=n)
    assert not send(1, "先抱抱。")["quotes"]
    first = send(2)
    assert first["reason"] == "story_mentions"
    assert not first["audit"]["same_event_confirmed"]
    assert [q["expand"]["record_id"] for q in first["quotes"]] == ["A-main-1", "B-main-1", "C-main-1"]
    assert host.finish(first["receipt"], delivered=False)
    retry = send(3)
    assert retry["quotes"] == first["quotes"]
    assert host.finish(retry["receipt"], delivered=True)
    assert not send(4)["quotes"]
    assert not send(1, room="next")["quotes"]
    assert not send(2, "不要查海风画册后来怎么样了", room="next")["quotes"]


def test_local_turn_holds_incomplete_or_corrected_group(gateway):
    for reader in (EverydayRecall(gateway, story_turns=True, delivery=story_scope(gateway)),
                   EverydayRecall(gateway, story_turns=True, delivery=story_scope(gateway),
                                  reviewer=lambda _: pytest.fail("no external calls"))):
        p = reader.turn("海风画册后来怎么样了？", room="private", branch="main", turn=1)
        assert p["reason"] in {"open_originals", "quiet"} and not p["quotes"]
