import json
import sqlite3

import numpy as np
import pytest

from backend.memory import semantic_incremental as inc
from backend.memory import semantic_passages as passages
from backend.mcp.readonly_server import ReadonlyGateway
from test_semantic_shadow import FakeEncoder, corpus


def test_neighbours_require_exact_scope_and_contiguous_visible_positions():
    def turn(n, **kw):
        return (kw.get("source", "g"), kw.get("room", "r"), kw.get("branch", "b"),
                kw.get("pos", n), kw.get("role", "user"), n)

    for change in (dict(source="x"), dict(room="x"), dict(branch="x"), dict(pos=7)):
        assert list(passages._pairs([turn(1), turn(2, **change)])) == [(1,), (2,)]
    assert list(passages._pairs([turn(1), turn(2, role="system"), turn(3)])) == [(1,), (3,)]
    rows = [turn(1), ("g", "r", "b", 2, "assistant", None), turn(3, role="assistant"),
            turn(4), turn(5, role="assistant"), turn(6)]
    assert list(passages._pairs(rows * 2)) == [(1, 3), (1, 3, 4, 5), (4, 5, 6)]
    assert list(passages._pairs([turn(1)] + [turn(i, role="assistant") for i in range(2, 13)]
                               + [turn(13)])) == [(13,)]


@pytest.mark.parametrize("text", ["别翻上回我们吃烧烤聊过的事情", "昨天去烧烤店的时候喝了什么",
                                  "我们在云端说过哪一种烧烤", "在烧烤店说过的那句原话是什么", "羊肉串"])
def test_without_scope_or_consent_no_index_access(text):
    assert not passages.PassageSearch("absent", "owner", "absent", None).compare(text)["passages"]


@pytest.mark.parametrize("ranking", ["peak", "exchange"])
def test_references_only_with_preserved_constraints_and_unchanged_originals(tmp_path, ranking):
    db, enc, index = corpus(tmp_path), FakeEncoder(), tmp_path / "index"
    inc.build(db, "owner", index, enc)
    gateway = ReadonlyGateway(str(db), "owner")
    q = "以前去烧烤店的时候我说过不吃什么呀"
    before = gateway.recall(dict(query=q, limit=2))
    runner = passages.PassageSearch(db, "owner", index, enc, ranking=ranking)
    report = runner.compare(q)
    assert runner.compare(q) == report
    assert "negation_or_revision" in report["constraints"]
    assert "speaker_or_relationship" in report["constraints"]
    assert not report["production_accepted"]
    assert "羊肉串" not in json.dumps(report, ensure_ascii=False)
    assert gateway.recall(dict(query=q, limit=2)) == before
    for group in report["passages"]:
        assert gateway.expand(group["pointers"][group["anchor"]])["content"]
    assert runner.compare(q, limit=1)["passages"] == report["passages"][:1]
    points = [p for group in report["passages"] for p in group["pointers"]]
    assert len({p["record_id"] for p in points}) == len(points) > 0
    assert any("羊肉串" in gateway.expand(p)["content"] for p in points)
    with pytest.raises(inc.Error):
        passages.PassageSearch(db, "outsider", index, enc).compare(q)
    with sqlite3.connect(index) as conn:
        conn.execute("UPDATE vectors SET checksum=zeroblob(32) WHERE id=1")
    with pytest.raises(inc.Error, match="invalid_vector_checkpoint"):
        runner.compare(q)


def test_sustained_exchange_beats_a_single_peak_and_anchor_stays_in_winning_turn():
    # First turn appears alone and in a pair. Its outlier must not become the
    # entry for the next exchange. The third group has its own local offsets.
    layout = (np.array([0, 2, 6]), np.array([0, 2, 4, 6]), np.array([0, 1, 0, 1, 2, 3, 4]))
    signal = np.array([.99, .01, .80, .85, .10])
    total, overlap, evidence = passages._exchange_scores(signal, signal, layout)
    assert total.argmax() == 1
    assert overlap == pytest.approx([.5, .6625, .1])
    assert [passages._entry(i, evidence) for i in range(3)] == [0, 3, 0]


def test_uniform_exchange_scores_are_finite_and_stable():
    layout = (np.array([0]), np.array([0, 1]), np.arange(2))
    total, _, evidence = passages._exchange_scores(np.ones(2), np.ones(2), layout)
    assert total.tolist() == [0.]
    assert passages._entry(0, evidence) == 0


def test_unknown_ranking_rejected_before_read():
    with pytest.raises(ValueError, match="invalid_passage_ranking"):
        passages.PassageSearch("absent", "owner", "absent", None, ranking="typo")


def test_no_partial_generation_or_changed_source(tmp_path):
    db, enc, index = corpus(tmp_path), FakeEncoder(), tmp_path / "index"
    q = "咱俩以前讨论过的烤串是什么口味"
    inc.build(db, "owner", index, enc, batch_size=1, max_batches=1)
    runner = passages.PassageSearch(db, "owner", index, enc)
    with pytest.raises(inc.Error, match="incomplete"):
        runner.compare(q)
    inc.build(db, "owner", index, enc)
    runner.compare(q)
    with sqlite3.connect(db) as conn:
        conn.execute("PRAGMA user_version=33")
    with pytest.raises(inc.Error):
        runner.compare(q)
