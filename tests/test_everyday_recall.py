import json
from pathlib import Path

import pytest

from backend.mcp.everyday_recall import EverydayRecall
from backend.memory.identity import set_owner
from scripts.everyday_recall import read_lines
from test_brief_dialogue import pair, pilot
from test_summary_window_trial import add_row


TEXT = "我又想起蓝莓花店那把折叠雨伞了。"
ORIGINAL = "蓝莓花店那把折叠雨伞放进柜子里了。"


class Search:
    def __init__(self, gateway, *ids):
        self.points = []
        for rid in ids:
            page = gateway.expand(dict(record_id=rid))
            self.points.append(dict(record_id=rid, expected_content_sha256=page["content_sha256"],
                                    offset=0, length=page["content_chars"]))

    def compare_many(self, text, variants, limit, **kwargs):
        return dict(lanes=1, topics="off", original=[dict(pointers=self.points, anchor=0)], extra=[], focus=None)


def send(chat, text=TEXT, turn=1, room="A", branch="one"):
    return chat.turn(text, room=room, branch=branch, turn=turn)


@pytest.fixture
def stack(pilot):
    gateway = pilot[0]
    add_row(Path(gateway.db_path), 5, ORIGINAL, role="user")
    return EverydayRecall(gateway, search=Search(gateway, "fiction-5"))


def test_reviewed_update_keeps_both_sides_and_skips_search(pair, monkeypatch):
    gateway = pair[0]
    chat = EverydayRecall(gateway)
    monkeypatch.setattr(type(gateway), "recall", lambda *a: pytest.fail("unnecessary full search"))
    result = send(chat, "我又路过展厅了，突然想起那两本相册。")
    assert result["audit"]["relation"] == "updates"
    assert [q["text"] for q in result["quotes"]] == [
        "展厅的两本相册都放在书架上了。", "先把相册放进纸箱吧。", "已经移进纸箱了。"]
    assert not send(chat, "嗯嗯", 2)["quotes"]
    assert send(chat, "那后来呢？", 3)["quotes"] == result["quotes"]


def test_original_reopens_and_keeps_author_and_offsets(stack):
    original = send(stack)
    assert original["reason"] == "lexical_and_vector"
    quote, = original["quotes"]
    assert quote["role"] == "user" and quote["text"] == ORIGINAL
    assert stack.gateway.expand(quote["expand"])["content"] == ORIGINAL
    assert send(stack, "嘿嘿", 2)["reason"] == "quiet"
    assert send(stack, "就那个呀", 3)["quotes"] == [quote]
    assert not send(stack, "就那个呀", 4)["quotes"]


@pytest.mark.parametrize("kw", [dict(room="other"), dict(branch="other"), dict(turn=4)])
def test_carry_is_never_cross_room_or_gap(stack, kw):
    assert send(stack)["quotes"]
    assert not send(stack, "就那个呀", **{"turn": 2, **kw})["quotes"]


@pytest.mark.parametrize("line", ["老公抱抱我", "我不想再翻以前蓝莓花店的事", "别\n查蓝莓花店的雨伞",
                                 "第一次说起蓝莓花店的雨伞是什么时候", "还记得2026年3月1日吗",
                                 "我又想起蓝莓花店了" * 45, "以前说过 sk-fake"])
def test_no_full_search_when_unsafe_or_unnecessary(stack, line, monkeypatch):
    monkeypatch.setattr(type(stack.gateway), "recall", lambda *a: pytest.fail("unwanted search"))
    assert not send(stack, line)["quotes"]


def test_default_stream_never_prints_private_payload_and_resets(stack):
    out = list(read_lines(stack, [TEXT, "", "就那个呀"]))
    assert [item["count"] for item in out] == [1, 0]
    assert "蓝莓" not in json.dumps(out, ensure_ascii=False) and "fiction-5" not in json.dumps(out)


def test_ambiguous_sources_do_not_choose_by_rank(stack):
    add_row(Path(stack.gateway.db_path), 6, ORIGINAL + "但是没有找到。", role="user")
    chat = EverydayRecall(stack.gateway, search=Search(stack.gateway, "fiction-5", "fiction-6"))
    assert send(chat)["reason"] == "ambiguous"


def test_bad_digest_or_unavailable_vector_preserves_baseline(stack, monkeypatch):
    stack.search.points[0]["expected_content_sha256"] = "0" * 64
    assert not send(stack)["quotes"]
    def broken(*args, **kwargs):
        raise ValueError("stale")
    monkeypatch.setattr(stack.search, "compare_many", broken)
    assert send(stack, turn=2)["reason"] == "open_originals"
    assert stack.gateway.recall(dict(query=TEXT, detail="brief"))["memories"]


def test_lost_access_stops_repeat(stack):
    assert send(stack)["quotes"]
    set_owner("fiction-5", "agt-peer", actor="test", db_path=stack.gateway.db_path)
    assert not send(stack, "就那个呀", 2)["quotes"]


def test_ask_adds_only_fresh_reopened_evidence_without_changing_the_original_packet(stack, monkeypatch):
    gateway = stack.gateway
    add_row(Path(gateway.db_path), 6, "蓝莓花店的雨伞借给小鹿了。")
    chat = EverydayRecall(gateway, search=Search(gateway, "fiction-6"))
    original = gateway.recall(dict(query=TEXT, detail="brief", limit=1))
    assert original["memories"][0]["record_id"] == "fiction-5"
    monkeypatch.setattr(type(gateway), "recall", lambda *args: original)
    result = chat.ask(TEXT, room="here", branch="main", turn=1, limit=1)
    assert result["original"] is original and result["use"] == "context_only"
    extra, = result["quotes"]
    assert extra["via"] == "vector" and extra["text"] == "蓝莓花店的雨伞借给小鹿了。"
    assert not stack.ask(TEXT, room="here", branch="main", turn=2)["quotes"]
    assert "蓝莓" not in json.dumps(list(read_lines(chat, [TEXT], ask=True)), ensure_ascii=False)
    chat.search.points[0]["expected_content_sha256"] = "f" * 64
    result = chat.ask(TEXT, room="here", branch="main", turn=3)
    assert result["original"] is original and not result["quotes"]


def test_deliberate_question_with_dates_keeps_ordinary_recall(stack, monkeypatch):
    monkeypatch.setattr(stack.search, "compare_many", lambda *a, **k: pytest.fail("date bypass"))
    result = stack.ask("2040年4月7日我们干了什么？", room="A", branch="B", turn=1)
    assert "original" in result and not result["quotes"]
    assert stack.ask("不用查那把折叠雨伞", room="A", branch="B", turn=2)["reason"] == "quiet"


def test_read_only_expansion_from_spoken_body_includes_interleaved_text(pilot):
    gateway = pilot[0]
    db = Path(gateway.db_path)
    add_row(db, 5, "上次那件事怎么样了？", role="user")
    add_row(db, 6, "现在还只是在考虑。", phase="thoughts")
    add_row(db, 7, ORIGINAL)
    search = Search(gateway, "fiction-7")
    chat = EverydayRecall(gateway, search=search)
    assert [r["record_id"] for r in chat.open_turn(search.points[0])] == ["fiction-5", "fiction-6", "fiction-7"]
