import json
import os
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


def test_three_phrasings_share_one_verified_scan_and_keep_original(tmp_path, monkeypatch):
    db, enc, index = corpus(tmp_path), FakeEncoder(), tmp_path / "index"
    inc.build(db, "owner", index, enc)
    search = passages.PassageSearch(db, "owner", index, enc)
    question = "以前咱俩去烧烤店吃的是什么呀"
    hints = ["还记得那回晚上出去吃串串吗", "咱们去阳台种的香草叫什么呀"]
    baseline = search.compare(question)
    scans = []
    scan = inc._scan_vectors

    def track(conn, state, hasher, query):
        scans.append(query.shape)
        return scan(conn, state, hasher, query)

    monkeypatch.setattr(inc, "_scan_vectors", track)
    got = search.compare_many(question, hints)
    assert scans == [(3, 2)] and got["lanes"] == 3
    assert got["original"] == baseline["passages"] and got["original"]
    assert not got["extra"] and not got["extra_routes"]
    assert got["passages"][0] == got["original"][0] and got["routes"][0] == (0, 1)
    assert not got["production_accepted"]
    assert all(s not in json.dumps(got, ensure_ascii=False) for s in [question, *hints])
    with sqlite3.connect(index) as conn:
        conn.execute("UPDATE vectors SET checksum=zeroblob(32) WHERE id=1")
    with pytest.raises(inc.Error, match="invalid_vector_checkpoint"):
        search.compare_many(question, hints)


def test_interleave_deduplicates_neighbouring_records_and_bounds_reading():
    def group(*ids):
        return dict(pointers=[dict(record_id=i) for i in ids])

    original = [group(1, 2), group(3), group(4)]
    lanes = [original, [group(2, 5), group(6)], [group(7), group(7, 8)]]
    mixed, routes = passages._interleave(lanes, 4)
    assert mixed == [original[0], group(7), original[1], group(6)]
    assert routes == [(0, 1), (2, 1), (0, 2), (1, 2)]
    assert passages._interleave(lanes, 1) == ([original[0]], [(0, 1)])
    extra, _ = passages._interleave(lanes[1:], 2, exclude={1, 2, 3, 4})
    assert extra == [group(7), group(6)]


def test_refocus_identifies_a_neighbour_or_tail_without_changing_the_anchor():
    def point(key, start, size):
        return dict(record_id=key, expected_content_sha256="sha", offset=start, length=size)

    original = [dict(anchor=1, pointers=[point("older", 0, 10), point("newer", 0, 200)])]
    assert passages._refocus(original, point("newer", 20, 180)) is None
    for key, offset, member in [("older", 0, 0), ("newer", 180, 1)]:
        clue = point(key, offset, 30)
        assert passages._refocus(original, clue) == dict(group=0, member=member, pointer=clue)
    assert original[0]["anchor"] == 1
    with pytest.raises(inc.Error, match="invalid_chunk_reference"):
        passages._refocus(original, dict(point("older", 0, 4), expected_content_sha256="changed"))


def test_rephrasing_cannot_unlock_a_blocked_question_or_relax_constraints(tmp_path):
    db, enc, index = corpus(tmp_path), FakeEncoder(), tmp_path / "index"
    inc.build(db, "owner", index, enc)
    search = passages.PassageSearch(db, "owner", index, enc)
    q = "咱们以前去烧烤店到底有没有点烤串"
    other = "咱们以前去烧烤店点了哪些东西"
    blocked = "别去搜以前在烧烤店里点的东西"
    assert search.compare_many(blocked, [other])["lanes"] == 0
    assert search.compare_many("昨天咱俩在烧烤店里吃的是什么", [other])["lanes"] == 0
    assert search.compare_many(q, [other, blocked])["lanes"] == 1
    assert search.compare_many(q, [q, q])["lanes"] == 1
    assert search.compare_many(q, [None, ""])["original"] == search.compare(q)["passages"]
    with pytest.raises(ValueError, match="invalid_passage_variants"):
        search.compare_many(q, [q] * 3)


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


def test_session_reuses_verified_vectors_but_never_questions_or_answers(tmp_path, monkeypatch):
    db, enc, index = corpus(tmp_path, long=True), FakeEncoder(), tmp_path / "index"
    inc.build(db, "owner", index, enc)
    slow = passages.PassageSearch(db, "owner", index, enc)
    fast = passages.PassageSearch(db, "owner", index, enc, cache_mib=1)
    a, b = "以前咱俩去烧烤店吃的是什么呀", "还记得咱们在阳台种了什么吗"
    expected = [slow.compare_many(a, ()), slow.compare_many(b, (a,))]
    assert fast.compare_many(a, ()) == expected[0]
    assert fast._warm and all(not block.flags.writeable for block in fast._warm[3])
    calls = []
    read = passages.can_read_record

    def check(*args):
        calls.append(args[2])
        return read(*args)

    with monkeypatch.context() as m:
        m.setattr(inc, "_signature", lambda *a: pytest.fail("rehashed unchanged source"))
        m.setattr(inc, "_matrices", lambda *a: pytest.fail("reloaded unchanged vectors"))
        m.setattr(passages, "can_read_record", check)
        assert fast.compare_many(b, (a,)) == expected[1]
        assert calls
        m.setattr(passages, "can_read_record", lambda *a: False)
        with pytest.raises(inc.Error, match="visibility"):
            fast.compare(a)
        assert fast._warm is fast._saved is None
    assert fast.compare_many(a, ()) == expected[0]
    fast.clear_cache()
    assert fast._warm is fast._saved is None


@pytest.mark.parametrize("damage", ["source", "index", "model", "journal"])
def test_session_rejects_changed_inputs_even_at_the_same_write_time(tmp_path, damage):
    db, enc, index = corpus(tmp_path), FakeEncoder(), tmp_path / "index"
    inc.build(db, "owner", index, enc)
    reader = passages.PassageSearch(db, "owner", index, enc, cache_mib=1)
    q = "以前咱俩去烧烤店吃的是什么呀"
    reader.compare(q)
    if damage == "model":
        enc.fingerprint = "changed"
    elif damage == "journal":
        (tmp_path / "index-journal").touch()
    else:
        path = db if damage == "source" else index
        old = path.stat()
        with sqlite3.connect(path) as conn:
            conn.execute("PRAGMA user_version=3" if damage == "source" else
                         "UPDATE vectors SET checksum=zeroblob(32) WHERE id=1")
        os.utime(path, ns=(old.st_atime_ns, old.st_mtime_ns))
    with pytest.raises(inc.Error):
        reader.compare(q)
    assert reader._warm is reader._saved is None


def test_session_keeps_streaming_when_out_of_space_and_checks_ending_version(tmp_path, monkeypatch):
    db, enc, index = corpus(tmp_path), FakeEncoder(), tmp_path / "index"
    inc.build(db, "owner", index, enc)
    reader = passages.PassageSearch(db, "owner", index, enc, cache_mib=1)
    q = "以前咱俩去烧烤店吃的是什么呀"
    reader._cache_limit = 1
    original = reader.compare(q)
    assert reader._warm is None
    reader._cache_limit = 1024**2
    matrices = inc._matrices
    calls = []

    def once(*args):
        calls.append(1)
        if len(calls) == 1:
            raise MemoryError()
        return matrices(*args)

    monkeypatch.setattr(inc, "_matrices", once)
    assert reader.compare(q) == original and reader._warm is None
    assert reader.compare(q) == original and reader._warm
    version = iter((reader._version(), None))
    monkeypatch.setattr(reader, "_version", lambda: next(version))
    with pytest.raises(inc.Error, match="source_changed_during_query"):
        reader.compare(q)
    assert reader._warm is reader._saved is None
