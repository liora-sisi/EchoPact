"""Sparse local wording can point to a discussion, never answer for either speaker."""
from pathlib import Path

import pytest

from backend.mcp import everyday_recall as ev
from backend.mcp.active_dialogue import ActiveDialogue
from backend.mcp.delivery import DeliveryScope
from backend.memory import semantic_incremental
from backend.memory.identity import register_agent, set_owner
from backend.memory.semantic_passages import PassageSearch
from test_active_dialogue import prepare
from test_everyday_recall import Search
from test_recall_response_guard import _row
from test_semantic_shadow import FakeEncoder
from test_speaker_trace import gateway, line


QUESTION = "上次那件青瓷是不是嵌的金箔？"
OLD = "展览里的青瓷用了金箔。"


class Details(Search):
    """Control the rank of a hit without making a second search."""
    def __init__(self, g, rows, rare="瓷箔"):
        super().__init__(g, *(r["record_id"] for r in rows))
        self.rare = frozenset(rare)
        self.calls = 0

    def compare_for_reading(self, text, hints):
        self.calls += 1
        return dict(original=[dict(pointers=[p], anchor=0) for p in self.points]), self.rare


def reader_for(path, *texts, rare="瓷箔", response=None):
    rows = [_row(n, "到附近走走。") for n in range(9)]
    for text in texts:
        rows.append(_row(len(rows), text))
        rows.append(_row(len(rows), "好的。", "final_answer"))
    if response:
        rows.append(_row(len(rows), response))
    g = gateway(path, rows)
    return ev.EverydayRecall(g, search=Details(g, rows[:9] + rows[9::2][:len(texts)], rare))


def test_last_group_can_locate_both_terms_but_never_becomes_context(tmp_path):
    reader = reader_for(tmp_path, OLD)
    host = ActiveDialogue(reader, rehearsal=True)
    before = Path(reader.gateway.db_path).read_bytes()
    result = prepare(host, 1, QUESTION)
    assert not result["quotes"] and "receipt" not in result and OLD not in str(result)
    link, = result["reading_candidates"]
    assert link["via"] == "shared_details" and link["status"] == "unverified_lead"
    assert "preview" not in link and reader.search.calls == 1
    assert reader.gateway.expand(link["expand"])["content"] == OLD
    assert not prepare(host, 2, "就那个呀")["quotes"]
    assert Path(reader.gateway.db_path).read_bytes() == before


@pytest.mark.parametrize("text,rare", [
    (OLD, "瓷"), ("只有金箔。", "瓷箔"), ("青瓷到了。新买了金箔。", "瓷箔"),
    (OLD + "https://example.invalid", "瓷箔"), ("不是青瓷，是陶器，配了金箔。", "瓷箔"),
    ("青瓷是不是嵌的金箔？", "瓷箔"), ("青瓷" + "很远" * 56 + "金箔。", "瓷箔"),
])
def test_a_single_phrase_or_disconnected_details_do_not_qualify(tmp_path, text, rare):
    reader = reader_for(tmp_path, text, rare=rare)
    result = prepare(ActiveDialogue(reader, rehearsal=True), 1, QUESTION)
    assert "reading_candidates" not in result and not result["quotes"]


@pytest.mark.parametrize("name", ["天鹅湖剧院", "天鹅湖 剧院"])
def test_repeating_a_suffix_cannot_turn_one_name_into_a_pair(tmp_path, name):
    reader = reader_for(tmp_path, "天鹅湖剧院。", rare="鹅剧")
    query = f"上次{name}是不是又在别的剧院演出了？"
    result = prepare(ActiveDialogue(reader, rehearsal=True), 1, query)
    assert not result.get("reading_candidates") and not result["quotes"]


@pytest.mark.parametrize("ending", ["不对，不是金箔，是银箔。", "参观结束了。"])
def test_a_chunk_boundary_cannot_hide_a_revision_in_the_same_record(tmp_path, ending):
    reader = reader_for(tmp_path, OLD + ending)
    reader.search.points[-1]["length"] = len(OLD)
    result = prepare(ActiveDialogue(reader, rehearsal=True), 1, QUESTION)
    assert not result["quotes"] and ending not in str(result)
    if ending.startswith("不对"):
        assert not result.get("reading_candidates")
    else:
        link, = result["reading_candidates"]
        assert link["context_incomplete"] and link["expand"]["length"] == len(OLD)


def test_a_late_hit_never_displaces_a_first_page_location(tmp_path):
    reader = reader_for(tmp_path, "陶艺展厅的青瓷。", "青瓷贴上了金箔。")
    anchor = reader.search.points.pop(-2)
    reader.search.points[0] = anchor
    result = prepare(ActiveDialogue(reader, rehearsal=True), 1, "上次陶艺展厅的青瓷是不是嵌的金箔？")
    link, = result["reading_candidates"]
    assert link["via"] == "wording_match" and link["expand"] == anchor


@pytest.mark.parametrize("copies", [2, 3])
def test_dont_pick_a_single_winner_among_equally_good_occurrences(tmp_path, copies):
    reader = reader_for(tmp_path, *([OLD] * copies))
    result = prepare(ActiveDialogue(reader, rehearsal=True), 1, QUESTION)
    assert not result["quotes"]
    assert len(result.get("reading_candidates", ())) == (copies if copies <= 2 else 0)


def test_a_broken_reserve_cannot_disable_the_regular_reader(tmp_path, monkeypatch):
    reader = reader_for(tmp_path, "陶艺展厅里的青瓷。")
    reader.search.points = [reader.search.points[-1]]

    def unavailable(*_):
        raise ValueError("invalid extra hit")

    monkeypatch.setattr(reader.search, "compare_for_reading", unavailable)
    result = prepare(ActiveDialogue(reader, rehearsal=True), 1, "上次陶艺展厅的青瓷是不是嵌的金箔？")
    link, = result["reading_candidates"]
    assert link["via"] == "wording_match" and link["expand"] == reader.search.points[0]


@pytest.mark.parametrize("query", [
    "我没见青瓷。上次谁说的金箔？", "上次青瓷还在吗？我记得有金箔。",
    "上次的青瓷。金箔是不是新的？", "上次你提议给青瓷镶金箔了吗？",
    "别回忆" + QUESTION, "昨天" + QUESTION, "只查本地房间，" + QUESTION,
])
def test_a_new_sentence_scope_or_attribution_cannot_lend_a_detail(tmp_path, query):
    host = ActiveDialogue(reader_for(tmp_path, OLD), rehearsal=True)
    result = prepare(host, 1, query)
    assert not result["quotes"] and "reading_candidates" not in result


@pytest.mark.parametrize("mode", ["budget", "permission", "correction", "retelling", "question"])
def test_detail_evidence_remains_conditional(tmp_path, monkeypatch, mode):
    text = dict(retelling=f"她说过“{OLD}”", question="展览里的青瓷用了金箔吗？").get(mode, OLD)
    revision = "不是金箔，是银箔。" if mode == "correction" else None
    reader = reader_for(tmp_path, text, response=revision)
    g = reader.gateway
    if mode == "budget":
        monkeypatch.setattr(ev, "_fits_brief", lambda _: False)
    if mode == "permission":
        register_agent("other", "other", actor="test", db_path=g.db_path)
        set_owner(reader.search.points[-1]["record_id"], "other", actor="test", db_path=g.db_path)
    result = prepare(ActiveDialogue(reader, rehearsal=True), 1, QUESTION)
    assert not result["quotes"] and text not in str(result)
    if mode in ("budget", "permission"):
        assert "reading_candidates" not in result
    else:
        link, = result["reading_candidates"]
        if revision:
            assert g.expand(link["possible_correction"])["content"] == revision
        else:
            assert link["wording_cue"] == ("reported_or_quoted" if mode == "retelling" else "question_or_condition")


def test_no_new_lookups_for_bound_or_reviewed_readers(tmp_path):
    reader = reader_for(tmp_path, OLD)
    reader.reviewer = lambda _: pytest.fail("unexpected review")
    assert not prepare(ActiveDialogue(reader, rehearsal=True), 1, QUESTION).get("reading_candidates")
    reader.reviewer = None
    reader.delivery = DeliveryScope.bind(reader.gateway, room="A", branch="one",
                                          sources=[("chatgpt-official-export-v1", "A", "main")])
    assert not prepare(ActiveDialogue(reader), 1, QUESTION).get("reading_candidates")
    assert reader.search.calls == 0


def test_real_index_computes_rarity_from_visible_messages_in_one_scan(tmp_path, monkeypatch):
    rows = [line(0, "user", OLD)]
    rows.extend(line(0, "user", "展览里还有别的作品。", room=f"fiction-{n}") for n in range(80))
    g = gateway(tmp_path, rows)
    encoder, index = FakeEncoder(), tmp_path / "index"
    semantic_incremental.build(Path(g.db_path), g.agent_id, index, encoder)
    search = PassageSearch(g.db_path, g.agent_id, index, encoder)
    before = search.compare_many(QUESTION, (), 3)
    calls = []
    original = encoder.query
    monkeypatch.setattr(encoder, "query", lambda q: calls.append(q) or original(q))
    data, rare = search.compare_for_reading(QUESTION, ())
    assert calls == [QUESTION] and data["original"][:3] == before["original"]
    assert {"瓷", "箔"} <= rare <= set(QUESTION)
    assert not search.compare_for_reading("不要查上次的青瓷和金箔", ())[1]
    assert calls == [QUESTION]
    result = prepare(ActiveDialogue(ev.EverydayRecall(g, search=search), rehearsal=True), 1, QUESTION)
    link, = result["reading_candidates"]
    assert link["via"] == "shared_details" and g.expand(link["expand"])["content"] == OLD
