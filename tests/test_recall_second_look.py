"""Deliberately looking farther must not change the first reading or widen its scope."""
from pathlib import Path

import pytest

from backend.mcp import everyday_recall as ev
from backend.mcp.readonly_server import StdioMcpServer
from backend.memory.identity import register_agent, set_owner
from test_recall_details import reader_for
from test_recall_response_guard import QUESTION, TOPIC


TEXT = "周末看了海风画册。"


def setup_reader(path, *texts, response=None):
    reader = reader_for(path, *texts, response=response)
    index = ev.ManualReadingIndex(reader.gateway, None, None)
    index.search = reader.search
    calls = []

    def compare(text, variants, limit):
        assert not variants
        calls.append(limit)
        return dict(original=[dict(pointers=[p], anchor=0) for p in index.search.points[:limit]])

    index.search.compare_many = compare
    return index, calls


def brief(index, related, **options):
    server = StdioMcpServer(index.gateway)
    server.reading_index = index
    args = dict(query=QUESTION, detail="brief", limit=1)
    if related is not None:
        args["include_related"] = related
    args.update(options)
    result = server.handle(dict(id=1, method="tools/call", params=dict(
        name="recall_context", arguments=args)))["result"]
    assert not result.get("isError")
    return result["structuredContent"]


def test_local_server_only_adds_an_unverified_position_when_asked(tmp_path):
    wording = "翻了“海风画册”。"
    index, calls = setup_reader(tmp_path, wording, TOPIC + "了。")
    before = Path(index.gateway.db_path).read_bytes()
    base = brief(index, False)
    assert not calls and base["memories"] and not base.get("reading_candidates")
    assert brief(index, None) == base and calls == [3]
    more = brief(index, True)
    link, = more.pop("reading_candidates")
    assert more == base and calls == [3, 10]
    assert link["status"] == "unverified_lead" and link["via"] == "rare_phrase"
    assert link["wording_cue"] == "reported_or_quoted" and link["role"] == "user"
    assert "preview" not in link and "text" not in link
    assert index.gateway.expand(link["expand"])["content"] == wording
    assert Path(index.gateway.db_path).read_bytes() == before


@pytest.mark.parametrize("fail", [False, True])
def test_first_page_survives_both_a_success_and_a_broken_deeper_search(tmp_path, fail):
    index, calls = setup_reader(tmp_path, TEXT, "还有海风画册的封面。")
    index.search.points[0] = index.search.points.pop(-2)
    compare = index.search.compare_many

    def sometimes_broken(text, variants, limit):
        if fail and limit > 3:
            raise ValueError("reserve not available")
        return compare(text, variants, limit)

    index.search.compare_many = sometimes_broken
    ordinary, expanded = {"memories": []}, {"memories": []}
    index.supplement(ordinary, dict(query=QUESTION))
    index.supplement(expanded, dict(query=QUESTION), more=True)
    link, = ordinary["reading_candidates"]
    assert expanded == ordinary and link["via"] == "wording_match"
    assert calls == [3, 3 if fail else 10]


@pytest.mark.parametrize("options", [
    dict(as_of="2040-04-06T00:00:00Z"), dict(include_projection=False),
    dict(query="别查了，" + QUESTION), dict(query="昨天" + QUESTION),
    dict(query="只查本地房间，" + QUESTION), dict(query="我记得你提议过海风画册的封面吗？"),
    dict(query="上次海风画册还在吗？我记得还有手稿。"),
])
def test_more_is_not_permission_to_change_the_question(tmp_path, options):
    index, _ = setup_reader(tmp_path, TEXT)
    packet = {"memories": []}
    index.supplement(packet, {"query": QUESTION, **options}, more=True)
    assert packet == {"memories": []}


@pytest.mark.parametrize("query", [
    "只看你说的，上次海风画册的封面是什么颜色？",
    "只用你说的话，上次海风画册的封面是什么颜色？",
    "上次只看云朵画册，不要看海风画册。",
    "上次看了哪些画册？不 要 看海风画册。",
    "只从 Co dex 查，上次海风画册的事。",
    "在 Co dex 聊过的海风画册，上次怎么说的？",
    "只 看 你 说的海风画册。",
    "我昨天说了什么？别看海风画册。",
])
def test_search_cannot_apply_a_phrase_from_an_excluded_scope(tmp_path, query):
    index, calls = setup_reader(tmp_path, TEXT)
    for options in ({}, {"more": True}):
        packet = dict(memories=[])
        index.supplement(packet, dict(query=query), **options)
        assert "reading_candidates" not in packet
    assert not calls
    assert not ev.PassageSearch("missing", "test", "missing", None).compare(query)["passages"]


def test_a_restriction_in_a_story_is_not_always_a_restriction_on_search(tmp_path):
    index, calls = setup_reader(tmp_path, TEXT)
    packet = dict(memories=[])
    index.supplement(packet, dict(query="上次海风画册的封面只用了一种颜色吗？"), more=True)
    assert calls == [10]
    link, = packet["reading_candidates"]
    assert index.gateway.expand(link["expand"])["content"] == TEXT


@pytest.mark.parametrize("mode", ["unreadable", "stale", "already_there", "nested", "trace", "changed"])
def test_check_the_position_the_response_and_room_for_the_existing_trace(tmp_path, monkeypatch, mode):
    revision = "不是海风画册，是云朵画册。" if mode == "changed" else None
    index, calls = setup_reader(tmp_path, TEXT, response=revision)
    point = index.search.points[-1]
    g = index.gateway
    packet = {"memories": []}
    if mode == "unreadable":
        register_agent("other", "other", actor="test", db_path=g.db_path)
        set_owner(point["record_id"], "other", actor="test", db_path=g.db_path)
    elif mode == "stale":
        point["expected_content_sha256"] = "0" * 64
    elif mode == "already_there":
        packet["memories"].append(dict(record_id=point["record_id"]))
    elif mode == "nested":
        packet["story_trail"] = dict(mentions=[dict(expand=point)])
    elif mode == "trace":
        monkeypatch.setattr(ev, "_fits_brief", lambda p: not ("reading_candidates" in p and "speaker_trace" in p))
    index.supplement(packet, dict(query=QUESTION), more=True, trace={"groups": [[dict(expand=index.search.points[0])]]})
    assert calls == [10]
    if revision:
        link, = packet["reading_candidates"]
        assert link["expand"] == point and TEXT not in str(link)
        assert g.expand(link["possible_correction"])["content"] == revision
    else:
        assert "reading_candidates" not in packet


@pytest.mark.parametrize("text,cue", [
    ("周末看了海风画册吗？", "question_or_condition"),
    ("不是海风画册。", "possible_negation_or_revision"),
])
def test_matching_a_question_or_negated_phrase_does_not_confirm_the_event(tmp_path, text, cue):
    index, _ = setup_reader(tmp_path, text)
    packet = dict(memories=[])
    index.supplement(packet, dict(query=QUESTION), more=True)
    link, = packet["reading_candidates"]
    assert link["wording_cue"] == cue and link["status"] == "unverified_lead"
    assert index.gateway.expand(link["expand"])["content"] == text
    assert "preview" not in link and "text" not in link


@pytest.mark.parametrize("text", ["海风，画册。", "不是海风画册，是云朵画册。", TEXT + "https://example.invalid"])
def test_do_not_stitch_together_or_leak_an_unsafe_passage(tmp_path, text):
    index, _ = setup_reader(tmp_path, text)
    packet = dict(memories=[])
    index.supplement(packet, dict(query=QUESTION), more=True)
    assert "reading_candidates" not in packet


@pytest.mark.parametrize("copies", [2, 3, 11])
def test_ambiguous_or_frequent_wording_stays_out(tmp_path, copies):
    index, _ = setup_reader(tmp_path, *([TEXT] * copies))
    ids = index.search.points
    # In the frequent case only one of the numerous matches is in the search window.
    index.search.points = ids[:3] + (ids[-1:] if copies == 11 else ids[9:])
    packet = dict(memories=[])
    index.supplement(packet, dict(query=QUESTION), more=True)
    assert len(packet.get("reading_candidates", ())) == (2 if copies == 2 else 0)
