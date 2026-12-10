import hashlib

import pytest

from backend.memory import passage_caretaker as core
from backend.memory import semantic_incremental as inc
from backend.memory import evidence_packet as codec
from test_semantic_ordered_evidence import setup, QUERY, OLD, NEW
from test_semantic_shadow import FakeEncoder
from test_semantic_shortlist import shortlist, reviewer

AS_OF = "2035-05-02T00:00:00Z"


def runner(tmp_path, specs=None):
    db, *_ = setup(tmp_path, specs)
    enc, index = FakeEncoder(), tmp_path / "incremental"
    inc.build(db, "owner", index, enc)
    return core.PassageCaretaker(db, "owner", index, enc)


def hint(text=NEW, **changes):
    point = dict(record_id="r1", role="assistant", quote=text, offset=0, length=len(text),
                 expected_content_sha256=hashlib.sha256(text.encode()).hexdigest(), item="draft-only")
    return {**point, **changes}


def test_partial_draft_retains_local_pointer_without_injecting_fragment(tmp_path):
    run = runner(tmp_path)
    result = run.run(QUERY, as_of=AS_OF, limit=1, summary_lookup=lambda q: hint(whole_turn_required=True))
    audit = result["audit"]
    assert audit["summary"] == "read_whole_turn"
    assert audit["reserve"]["summary"] == core._pointer(hint())
    assert [r["text"] for r in audit["selection"]["audit"]["seed"]["request"]["candidates"]] == [OLD]


def test_summary_reopens_only_real_authorized_text_and_preserves_prefix(tmp_path):
    run = runner(tmp_path)
    before = run.run(QUERY, as_of=AS_OF, limit=1)
    baseline = before["audit"]["selection"]["audit"]["seed"]["request"]["candidates"]
    assert [c["text"] for c in baseline] == [OLD]
    calls = []

    def pick(request):
        calls.append(request)
        assert request["candidates"][:-1] == baseline
        assert request["candidates"][-1]["text"] == NEW
        assert "draft-only" not in str(request)
        return shortlist(request, ("c2",))

    result = run.run(QUERY, as_of=AS_OF, limit=1, summary_lookup=lambda q: hint(),
                     shortlister=pick, reviewer=reviewer)
    assert result["audit"]["summary"] == "added" and len(calls) == 1
    assert result["status"] == "reviewed_requires_acceptance" and not result["production_accepted"]
    assert codec.expand(result["brief"])["items"][0]["text"] == NEW
    assert run.run(QUERY, as_of=AS_OF, limit=1, summary_lookup=lambda q: hint(OLD, record_id="r0")
                   )["audit"]["summary"] == "covered"


@pytest.mark.parametrize("change", [dict(quote="伪造"), dict(role="user"), dict(offset=-1),
                                    dict(expected_content_sha256=None), dict(record_id="other")])
def test_bad_hint_keeps_unmodified_seed(tmp_path, change):
    run = runner(tmp_path)
    expected = run.run(QUERY, as_of=AS_OF)
    got = run.run(QUERY, as_of=AS_OF, summary_lookup=lambda q: hint(**change))
    assert got["audit"]["summary"] == "unavailable"
    assert got["audit"]["selection"] == expected["audit"]["selection"]
    assert got["brief"] == expected["brief"]


def test_incremental_passage_reaches_shortlist_and_broken_index_preserves_original(tmp_path):
    run = runner(tmp_path, [{"role": "user", "content": OLD}, {"content": NEW}])
    q = "白昼盒平常可以用来装哪些东西呀"
    baseline = run.run(q, as_of=AS_OF)
    assert baseline["audit"]["passages"][0] in ("added", "covered")
    run.search._index = tmp_path / "missing"
    got = run.run(q, as_of=AS_OF)
    assert got["audit"]["passages"] == ["unavailable"]
    assert got["brief"] == baseline["brief"]


@pytest.mark.parametrize("q", ["昨天白昼盒装什么", "第一次收的什么", "别翻上次吃烧烤的话"])
def test_constraints_skip_extra_routes_and_callbacks(tmp_path, q, monkeypatch):
    run = runner(tmp_path)
    def fail(*args):
        pytest.fail("blocked route accessed")
    monkeypatch.setattr(run.search, "compare", fail)
    assert run.run(q, as_of=AS_OF, summary_lookup=fail, shortlister=fail,
                   reviewer=fail)["status"] == "original_only"


def test_full_packet_cannot_lose_lexical_or_passage_cards(tmp_path, monkeypatch):
    run = runner(tmp_path, [{"content": OLD}, {"content": NEW}, {"content": "第三句"}])
    monkeypatch.setattr(core.selection, "MAX_CANDIDATES", 2)
    monkeypatch.setattr(run.search, "compare", lambda *a: {"passages": [{"anchor": 0, "pointers": [hint()]}]})
    baseline = run.run(QUERY, as_of=AS_OF, limit=1)
    result = run.run(QUERY, as_of=AS_OF, limit=1, summary_lookup=lambda q: hint("第三句", record_id="r2"))
    assert result["audit"]["passages"] == ["added"]
    assert result["audit"]["summary"] == "full"
    assert result["audit"]["selection"] == baseline["audit"]["selection"]
    reserve = result["audit"]["reserve"]["summary"]
    assert set(reserve) == {"record_id", "expected_content_sha256", "offset", "length"}
    assert run.bridge.base.gateway.expand(reserve)["content"] == "第三句"
    assert "第三句" not in str(result["brief"])


def test_review_cannot_hide_an_unseen_reserve(tmp_path, monkeypatch):
    run = runner(tmp_path, [{"content": OLD}, {"content": NEW}, {"content": "额外记录",
                              "conversation_id": "another-room"}])
    monkeypatch.setattr(core.selection, "MAX_CANDIDATES", 2)
    monkeypatch.setattr(run.search, "compare", lambda *a: {"passages": [{"anchor": 0, "pointers": [hint()]}]})
    result = run.run(QUERY, as_of=AS_OF, limit=1, summary_lookup=lambda q: hint("额外记录", record_id="r2"),
                     shortlister=shortlist, reviewer=reviewer)
    assert result["status"] == "reviewed_requires_acceptance"
    brief = codec.expand(result["brief"])
    assert brief["needs_more_evidence"] and "additional_sources_outside_shortlist" in brief["limitations"]
    assert "额外记录" not in str(brief)


def test_cli_reuses_one_batch_without_printing_quotes_or_mixing_questions(tmp_path, monkeypatch):
    from scripts import passage_caretaker as cli
    run = runner(tmp_path)
    calls = []

    def lookup(gateway, cabinet, stamp, questions):
        calls.append(questions)
        return {"suggestions": [hint(), None]}

    monkeypatch.setattr(cli.summary_finder, "inspect", lookup)
    qs = [QUERY, "昨天把东西放在哪里", "陶瓷碟子", QUERY]
    rows = list(cli.compare(run, qs, as_of=AS_OF, cabinet=None, stamp="test"))
    assert calls == [[QUERY, "陶瓷碟子"]]
    assert [r["summary"] for r in rows] == ["added", "off", "no_hint", "added"]
    assert rows[0]["summary_new_record"] is True
    assert all(s not in str(rows) for s in (QUERY, OLD, NEW, "draft-only"))
    monkeypatch.setattr(cli.summary_finder, "inspect", lambda *a: {})
    failed, = cli.compare(run, [QUERY], as_of=AS_OF, cabinet=None, stamp="missing")
    assert failed["summary"] == "unavailable" and failed["cards"] == rows[0]["lexical"]
