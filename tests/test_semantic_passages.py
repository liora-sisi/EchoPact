import json
import sqlite3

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


def test_references_only_with_preserved_constraints_and_unchanged_originals(tmp_path):
    db, enc, index = corpus(tmp_path), FakeEncoder(), tmp_path / "index"
    inc.build(db, "owner", index, enc)
    gateway = ReadonlyGateway(str(db), "owner")
    q = "以前去烧烤店的时候我说过不吃什么呀"
    before = gateway.recall(dict(query=q, limit=2))
    runner = passages.PassageSearch(db, "owner", index, enc)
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
