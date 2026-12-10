from pathlib import Path

import numpy as np
import pytest

from backend.mcp import story_neighbors
from backend.mcp.recall_packets import _fits_brief
from backend.memory import semantic_incremental as inc
from backend.memory.identity import register_agent, set_owner
from scripts.story_vectors import build
from test_story_trail import ask, line, setup_archive


class Encoder:
    fingerprint = "synthetic-sign-test"
    dimensions = 512
    max_tokens = 384
    count_tokens = staticmethod(len)

    def documents(self, texts):
        return np.array([[-1 if "无关" in t else 1] * self.dimensions for t in texts], dtype="<f4")


@pytest.fixture
def example(tmp_path, monkeypatch):
    g = setup_archive(tmp_path, [
        line("A", 1, "渡房船用来导入聊天记录，放在手机里看。"),
        line("B", 2, "那个小船船能导入聊天记录了。"),
        line("B", 3, "说错了，还在试。", pos=1),
        line("C", 4, "河里的那个小船船开过来了。"),
        line("D", 5, "无关的旧项目也能导入聊天记录。"),
        line("E", 6, "日记里保存了原文。"),
    ])
    db = Path(g.db_path)
    before = db.read_bytes()
    index = tmp_path / "index.db"
    inc.build(db, g.agent_id, index, Encoder())
    path = build(db, g.agent_id, index, tmp_path)
    assert db.read_bytes() == before and "聊天记录".encode() not in path.read_bytes()
    monkeypatch.setattr(story_neighbors, "configured", lambda: path)
    return g, path


def test_cross_room_by_example_requires_both_vector_and_detail(example):
    g, _ = example
    p = ask(g, "渡房船后来怎么样了？")
    assert _fits_brief(p)
    hint = p.pop("story_neighbors")
    assert p == g.recall({"query":"渡房船后来怎么样了？","detail":"brief"}, manual=False)
    assert not hint["same_event_confirmed"] and not hint["same_person_confirmed"]
    pair, = hint["pairs"]
    for side, room in [("anchor","A"),("candidate","B")]:
        page = g.expand(pair[side]["expand"])
        assert page["record"]["conversation_id"] == room
        assert page["content"] == pair[side]["preview"]
    assert "还在试" in g.expand(pair["candidate"]["possible_correction"])["content"]
    reverse = ask(g, "那个小船船后来怎么样了？")
    assert reverse["story_neighbors"]["pairs"][0]["candidate"]["preview"].startswith("渡房船")


def test_filler_signature_and_short_overlap_are_not_enough():
    similar = story_neighbors.shared_detail
    assert not similar("海风画册 Alice 署名。", "厨房照片 Alice 署名。", "海风画册")
    assert not similar("渡房船存的原文在这里", "日记的原文还在", "渡房船")
    assert similar("海风画册一起去取", "画册改天一起去拿", "海风画册")


@pytest.mark.parametrize("case", ["missing", "corrupt", "owner", "limit", "date", "budget"])
def test_bad_index_and_constraints_keep_original_path(example, monkeypatch, case):
    g, path = example
    args = {}
    if case == "missing":
        monkeypatch.setattr(story_neighbors, "configured", lambda: path.with_suffix(".absent"))
    if case == "corrupt":
        path.write_bytes(path.read_bytes()[:-1])
    if case == "owner":
        register_agent("other-agent", "other", actor="test", db_path=g.db_path)
        set_owner("B-main-1","other-agent",actor="test",db_path=g.db_path)
    if case == "limit":
        args["limit"] = 1
    if case == "date":
        args["as_of"] = "2026-07-01T10:00:00+08:00"
    if case == "budget":
        monkeypatch.setattr("backend.mcp.story_trail._fits_brief", lambda packet: False)
    result = ask(g, "渡房船后来怎么样了？", **args)
    assert "story_neighbors" not in result
    monkeypatch.setattr(story_neighbors, "configured", lambda: None)
    assert result == ask(g, "渡房船后来怎么样了？", **args)
