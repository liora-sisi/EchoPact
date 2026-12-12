"""Two clues in one old message can locate it without deciding today's meaning."""
from pathlib import Path

import pytest

from backend.mcp import everyday_recall as ev
from backend.mcp.active_dialogue import ActiveDialogue
from backend.mcp.delivery import DeliveryScope
from backend.mcp.readonly_server import StdioMcpServer
from backend.memory.identity import register_agent, set_owner
from test_everyday_recall import Search, send
from test_speaker_trace import call, gateway, line


SOURCE = "封底想用银灰，留一圈木刻年画纹样。"
REPLY = "你说的“木刻年画纹样”，我先试一稿银灰。"
MESSAGE = "剪纸展很热闹。上次那套银灰封面，木刻年画纹样挺好看。新稿不用照搬。"


def make_reader(tmp_path, *, source=SOURCE, reply=REPLY, more=(), found=()):
    rows = [line(0, "user", source), line(1, "assistant", reply),
            line(2, "user", "隔壁在办剪纸展。")]
    rows += [line(i, role, text) for i, (role, text) in enumerate(more, 3)]
    rows += [line(i, "user", "下楼了。", room="other") for i in range(len(rows), 10)]
    for row in rows:
        phase = "final_answer" if row["role"] == "assistant" else ""
        row.update(source_kind="chatgpt-official-export-v1", source_ref=f"synthetic://phase={phase}")
    g = gateway(tmp_path, rows)
    return ev.EverydayRecall(g, search=Search(g, *(rows[i]["record_id"] for i in found))), rows


@pytest.mark.parametrize("found", [(), (1,), (0, 1)])
def test_whole_message_and_own_words_are_both_preserved(tmp_path, monkeypatch, found):
    reader, rows = make_reader(tmp_path, found=found)
    before = Path(reader.gateway.db_path).read_bytes()
    host = ActiveDialogue(reader, rehearsal=True)
    calls = []
    compare = reader.search.compare_many

    def record(text, *args):
        calls.append(text)
        return compare(text, *args)

    monkeypatch.setattr(reader.search, "compare_many", record)
    result = host.prepare(MESSAGE, room="A", branch="one", turn=1)
    assert calls == [MESSAGE]
    assert result["audit"]["constraints"] == ["order_or_count", "negation_or_revision"]
    assert not result["quotes"] and "receipt" not in result
    assert SOURCE not in str(result) and REPLY not in str(result)
    cards = result["reading_candidates"]
    if found:
        assert cards[0]["expand"] in reader.search.points
    original, = [card for card in cards if card["role"] == "user"]
    assert original["status"] == "unverified_lead" and "preview" not in original
    assert reader.gateway.expand(original["expand"])["content"] == SOURCE
    assert not host.prepare("就那个呀", room="A", branch="one", turn=2)["quotes"]
    assert Path(reader.gateway.db_path).read_bytes() == before


@pytest.mark.parametrize("message", [
    "银灰用在封底。上次的木刻年画纹样不错。",  # unrelated earlier sentence
    "上次的木刻年画纹样不错。银灰用在封底。",
    "上次的木刻年画纹样。上次那套银灰封面。",
    "上次的木刻年画纹样我没看清。",  # one long run is still one clue
    "上次那套不是银灰封面，木刻年画纹样挺好看。",
    "别再查。" + MESSAGE, "说错了，" + MESSAGE, "昨天" + MESSAGE,
    "只找上个房间。" + MESSAGE, "我说过的原话，" + MESSAGE,
])
def test_a_second_detail_cannot_come_from_another_sentence_or_override_scope(tmp_path, message):
    reader, _ = make_reader(tmp_path)
    result = send(reader, message)
    assert not result.get("reading_candidates") and not result["quotes"]


@pytest.mark.parametrize("mode", ["repeat", "hidden", "different", "revision", "stale", "budget",
                                  "private", "quoted", "service", "reviewer"])
def test_an_ineligible_extra_never_erases_a_previous_result(tmp_path, monkeypatch, mode):
    source = {"different": "封底是青绿，留一圈木刻年画纹样。",
              "private": SOURCE + "https://example.invalid",
              "quoted": f"她说过：{SOURCE}"}.get(mode, SOURCE)
    more = [("user", SOURCE)] if mode == "repeat" else []
    reader, rows = make_reader(tmp_path, source=source, more=more, found=(1,))
    g = reader.gateway
    if mode == "hidden":
        register_agent("agt-peer", "peer", actor="test", db_path=g.db_path)
        set_owner(rows[0]["record_id"], "agt-peer", actor="test", db_path=g.db_path)
    if mode == "revision":
        follow = ev._followup
        monkeypatch.setattr(ev, "_followup", lambda gw, q:
                            {"record_id": "later"} if q["role"] == "user" else follow(gw, q))
    if mode == "stale":
        expand = type(g).expand

        def changed(gw, point):
            result = expand(gw, point)
            if point["record_id"] == rows[0]["record_id"]:
                result["content_sha256"] = "0" * 64
            return result

        monkeypatch.setattr(type(g), "expand", changed)
    if mode == "budget":
        monkeypatch.setattr(ev, "_fits_brief", lambda packet: len(packet.get("reading_candidates", ())) < 2)
    if mode == "service":
        reader.delivery = DeliveryScope.bind(g, room="A", branch="one",
                                             sources=[(rows[0]["source_kind"], "A", "main")])
    if mode == "reviewer":
        reader.reviewer = lambda *_: pytest.fail("no outside review")
    held = send(reader, MESSAGE)
    assert not held["quotes"]
    if mode in ("service", "reviewer"):
        assert "reading_candidates" not in held
    else:
        first, = held["reading_candidates"]
        assert first["expand"] == reader.search.points[0]


@pytest.mark.parametrize("mode", ["split", "withdrawal", "replaced", "swapped", "other_room",
                                  "hidden_reply", "only_process", "first_only", "second_only"])
def test_corroboration_requires_an_intact_visible_exchange(tmp_path, mode):
    source = {"swapped": "封底不是银灰，是青绿。留一圈木刻年画纹样。",
              "second_only": "青绿封面，留一圈木刻年画纹样。"}.get(mode, SOURCE)
    response = {"withdrawal": "不对，‘银灰’改成青绿。",
                "replaced": "不是银灰，是青绿。"}.get(mode, "好呀。")
    rows = [line(0, "user", source), line(1, "assistant", "试试木刻年画纹样。"),
            line(2, "assistant", "先把纸铺开。"), line(3, "assistant", "再配一圈银灰。"),
            line(4, "user", response)]
    for row, phase in zip(rows, ("", "final_answer", "commentary", "final_answer", "")):
        row.update(source_kind="chatgpt-official-export-v1", source_ref=f"synthetic://phase={phase}")
    if mode == "only_process":
        rows[1]["source_ref"] = "synthetic://phase=commentary"
    if mode == "first_only":
        rows[3]["content"] = "再加条边线。"
    if mode == "other_room":
        rows.extend(line(i, "user", "下楼了。", room="other") for i in range(5))
        rows.append(dict(line(0, "assistant", REPLY, room="B"), source_kind=rows[1]["source_kind"],
                         source_ref=rows[1]["source_ref"]))
    g = gateway(tmp_path, rows)
    if mode == "hidden_reply":
        register_agent("agt-peer", "peer", actor="test", db_path=g.db_path)
        set_owner(rows[2]["record_id"], "agt-peer", actor="test", db_path=g.db_path)
    found = [rows[-1]["record_id"]] if mode == "other_room" else []
    reader = ev.EverydayRecall(g, search=Search(g, *found))
    result = send(reader, MESSAGE)
    assert not result["quotes"]
    assert [c["expand"]["record_id"] for c in result.get("reading_candidates", [])] == (
        [rows[0]["record_id"]] if mode == "split" else found)


def test_the_original_can_be_the_answer_instead_of_the_question(tmp_path):
    reader, rows = make_reader(tmp_path, source=REPLY, reply=SOURCE)
    found = send(reader, MESSAGE)
    card, = found["reading_candidates"]
    assert card["role"] == "assistant" and card["expand"]["record_id"] == rows[1]["record_id"]
    assert not found["quotes"] and "preview" not in card


def test_later_turn_must_connect_through_a_verified_prompt(tmp_path):
    reader, rows = make_reader(tmp_path, more=[("assistant", REPLY)], found=(3,))
    result = send(reader, MESSAGE)
    assert [card["expand"]["record_id"] for card in result["reading_candidates"]] == [
        rows[3]["record_id"], rows[0]["record_id"]]
    register_agent("agt-peer", "peer", actor="test", db_path=reader.gateway.db_path)
    set_owner(rows[2]["record_id"], "agt-peer", actor="test", db_path=reader.gateway.db_path)
    keep, = send(reader, MESSAGE, turn=2)["reading_candidates"]
    assert keep["expand"]["record_id"] == rows[3]["record_id"]


def test_mcp_preserves_the_first_page_and_never_duplicates_a_listed_source(tmp_path, monkeypatch):
    reader, rows = make_reader(tmp_path, more=[("assistant", "这种星空帆布画好看。")])
    monkeypatch.setenv("ECHO_PACT_MCP_PASSAGE_INDEX", "fixture")
    monkeypatch.setenv("ECHO_PACT_MCP_MODEL_DIRECTORY", "fixture")
    app = StdioMcpServer(reader.gateway)
    app.reading_index.search = reader.search
    args = dict(query=MESSAGE.replace("剪纸展很热闹", "我喜欢这种星空帆布画"), detail="brief", limit=1)
    original = reader.gateway.recall(args)
    packet = call(app, "recall_context", **args)
    card, = packet.pop("reading_candidates")
    assert packet == original
    assert card["expand"]["record_id"] == rows[0]["record_id"]
    assert card["via"] == "literal_detail" and "preview" not in card
    assert call(app, "expand_record", **card["expand"])["content"] == SOURCE
    listed = call(app, "recall_context", **dict(args, limit=10))
    assert rows[0]["record_id"] in ev._listed_ids(listed)
    assert "reading_candidates" not in listed
