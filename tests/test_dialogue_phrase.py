"""A partial match can point to an intact phrase without becoming a fact."""
from pathlib import Path

import pytest

from backend.mcp import everyday_recall as recall
from backend.mcp.active_dialogue import ActiveDialogue
from backend.mcp.delivery import DeliveryScope
from backend.memory.identity import register_agent, set_owner
from test_everyday_recall import Search, send
from test_speaker_trace import gateway, line


SHORT = "冒险不等于赌运气。"
COMPLETE = "冒险不等于冒进。山路上记得看路标。"
TEXT = "早就说过了，冒险不等于冒进啊 山路上要看路标呢。"


def example(tmp_path, full=COMPLETE, **options):
    rows = [line(0, "user", SHORT), line(1, "assistant", full)]
    rows.extend(line(i, "user", "茶杯放在窗台。") for i in range(2, 6))
    g = gateway(tmp_path, rows)
    search = Search(g, rows[0]["record_id"])
    return recall.EverydayRecall(g, search=search, **options), rows[1]["record_id"]


def test_look_up_the_missing_words_once_and_keep_the_original_position(tmp_path, monkeypatch):
    reader, rid = example(tmp_path)
    host = ActiveDialogue(reader, rehearsal=True)
    original = type(reader.gateway).recall
    calls = []

    def lookup(g, arguments, **kw):
        calls.append((arguments, kw))
        return original(g, arguments, **kw)

    monkeypatch.setattr(type(reader.gateway), "recall", lookup)
    before = Path(reader.gateway.db_path).read_bytes()
    result = host.prepare(TEXT, room="A", branch="one", turn=1)
    assert not result["quotes"] and "receipt" not in result
    first, second = result["reading_candidates"]
    assert first["expand"] == reader.search.points[0] and first["group_rank"] == 1
    assert second["expand"]["record_id"] == rid and second["group_rank"] == 2
    assert second["via"] == "full_phrase" and second["status"] == "unverified_lead"
    assert "preview" not in second and COMPLETE not in str(result)
    assert reader.gateway.expand(second["expand"])["content"] == COMPLETE
    assert not host.prepare("就那个呀", room="A", branch="one", turn=2)["quotes"]
    assert len(calls) == 1 and calls[0][1]["manual"] is False
    assert calls[0][0]["query"] == '"冒险不等于冒进"'
    assert before == Path(reader.gateway.db_path).read_bytes()


@pytest.mark.parametrize("text", [
    "早就说过了，冒险不等于冒进，山路上要看路标呢。",
    "早就说过了，冒险不等于冒进啊 山路上要看路标呢。",
    "还记得冒险不等于冒进，山路上要看路标呢。",
])
def test_a_detail_in_the_adjacent_clause_can_complete_the_phrase(tmp_path, text):
    reader, rid = example(tmp_path)
    result = send(reader, text)
    one, two = result["reading_candidates"]
    assert one["via"] == "wording_match" and two["expand"]["record_id"] == rid


@pytest.mark.parametrize("text", [
    "早就说过了，风筝线换了，接下来去游泳，冒险不等于冒进，山路上要看路标呢。",
    "早就说过了，冒险不等于冒进。出门山路上要看路标呢。",
    "早就说过了，冒险不等于冒进，嗯哼，山路上要看路标呢。",
])
def test_an_unrelated_tail_cannot_supply_the_anchor_or_detail(tmp_path, text, monkeypatch):
    reader, _ = example(tmp_path)
    monkeypatch.setattr(type(reader.gateway), "recall", lambda *a, **kw: pytest.fail("detached lookup"))
    first, = send(reader, text)["reading_candidates"]
    assert first["expand"] == reader.search.points[0]


@pytest.mark.parametrize("mode", ["same_slogan", "distant_detail", "hidden", "failed", "hash", "corrected", "budget"])
def test_failed_or_unconfirmed_extension_does_not_erase_a_good_position(tmp_path, monkeypatch, mode):
    full = "冒险不等于冒进。新菜谱不错。" if mode == "same_slogan" else COMPLETE
    reader, rid = example(tmp_path, full)
    original = type(reader.gateway).recall

    def lookup(g, arguments, **kw):
        if mode == "failed":
            raise ValueError("unavailable")
        packet = original(g, arguments, **kw)
        if mode == "hash":
            packet["memories"][0]["content_sha256"] = "0" * 64
        if mode == "corrected":
            packet["memories"][0]["possible_corrections"] = [dict(record_id="another")]
        return packet

    if mode == "hidden":
        register_agent("agt-peer", "peer", actor="test", db_path=reader.gateway.db_path)
        set_owner(rid, "agt-peer", actor="test", db_path=reader.gateway.db_path)
    if mode == "budget":
        monkeypatch.setattr(recall, "_fits_brief", lambda p: len(p.get("reading_candidates", [])) < 2)
    monkeypatch.setattr(type(reader.gateway), "recall", lookup)
    text = TEXT if mode != "distant_detail" else "早就说过了，冒险不等于冒进，刚好有课，山路上要看路标呢。"
    result = send(reader, text)
    first, = result["reading_candidates"]
    assert first["expand"] == reader.search.points[0] and not result["quotes"]


@pytest.mark.parametrize("mode", ["host", "reviewer", "decline", "date", "unrelated", "full", "one_phrase"])
def test_only_private_partial_reading_may_request_an_extension(tmp_path, monkeypatch, mode):
    reader, rid = example(tmp_path)
    text = TEXT
    if mode == "host":
        reader.delivery = DeliveryScope.bind(reader.gateway, room="A", branch="one",
                                             sources=[("synthetic_conversation", "A", "main")])
    if mode == "reviewer":
        reader.reviewer = lambda _: pytest.fail("review was not requested")
    if mode == "decline":
        text = "不要查，" + text
    if mode == "date":
        text = "只看昨天，" + text
    if mode == "unrelated":
        text = "今天在聊冒险不等于冒进啊，早就说过了，山路上要看路标呢。"
    if mode == "full":
        reader.search = Search(reader.gateway, rid)
    if mode == "one_phrase":
        text = "早就说过了，冒险不等于冒进啊。"
    monkeypatch.setattr(type(reader.gateway), "recall", lambda *a, **kw: pytest.fail("extra lookup"))
    assert not send(reader, text)["quotes"]
