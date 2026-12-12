"""Local records-v1 vector generations. A checkpoint is never a queryable index.

Every generation derives its own occurrences from the currently visible originals.
Only numeric vectors for identical, scoped text can be borrowed from another build.
No source text, credentials or model calls outside the local encoder.
"""
from __future__ import annotations

from contextlib import closing, ExitStack
import hashlib
import heapq
import json
from pathlib import Path
import sqlite3
import struct

from . import semantic_shadow as core
from .identity import can_read_record, visible_record_rowids_query
from .records_v1 import _connect_readonly

VERSION = "echo-incremental-vectors-v1"
APPLICATION_ID = 0x45505631
MAX_BATCH = 512
ENCODE_BATCH = 64
SCAN_BATCH = 1024
Error = core.SemanticError


def _frozen(path):
    if any(Path(str(path) + suffix).exists() for suffix in ("-wal", "-journal")):
        raise Error("frozen_snapshot_required")
    s = path.stat()
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns


def _signature(path):
    stamp = _frozen(path)
    digest = core.file_digest(path)
    if _frozen(path) != stamp:
        raise Error("source_changed_during_fingerprint")
    return stamp, digest


def _recipe(agent_id, encoder):
    return dict(version=VERSION, agent_id=agent_id, encoder=encoder.fingerprint,
                dimensions=encoder.dimensions, max_tokens=encoder.max_tokens,
                max_chars=core.MAX_CHARS, overlap=core.OVERLAP, chunker="natural-boundaries-v1")


def _visible(db, agent_id):
    sql, args = visible_record_rowids_query(db, agent_id)
    return [r[0] for r in db.execute(f"SELECT id FROM records_v1 WHERE id IN ({sql}) ORDER BY id", args)]


def _open(path, mode="ro"):
    conn = sqlite3.connect(path.as_uri() + "?mode=" + mode, uri=True, timeout=30)
    if mode == "ro":
        conn.execute("PRAGMA query_only=ON")
    return conn


def _state(conn):
    if conn.execute("PRAGMA application_id").fetchone()[0] != APPLICATION_ID:
        raise Error("not_an_incremental_vector_index")
    row = conn.execute("SELECT state FROM build WHERE id=1").fetchone()
    if not row:
        raise Error("missing_vector_checkpoint")
    state = json.loads(row[0])
    fields = ("records", "total", "chunks", "encoded", "reused")
    if (not isinstance(state, dict) or state.get("version") != VERSION
            or type(state.get("complete")) is not bool
            or any(type(state.get(k)) is not int or state[k] < 0 for k in fields)
            or state["records"] > state["total"] or state["records"] > state["chunks"]
            or state["complete"] and state["records"] != state["total"]
            or any(not isinstance(state.get(k), str) or len(state[k]) != 64
                   for k in ("references", "vectors", "source_sha256"))):
        raise Error("invalid_vector_checkpoint")
    return state


def status(index_path):
    """Read committed counts only. Does not certify the source, identity or index."""
    with closing(_open(Path(index_path).resolve(strict=True))) as conn:
        return counts(_state(conn))


def counts(state):
    return {k: state[k] for k in ("records", "total", "chunks", "encoded", "reused", "complete")}


def _save(conn, state):
    conn.execute("INSERT OR REPLACE INTO build VALUES(1,?)", (json.dumps(state, sort_keys=True),))


def _initialize(conn, config, digest, total):
    # New destination was exclusively created by the caller. No in-place migrations.
    empty = hashlib.sha256().hexdigest()
    conn.executescript(f"""
        PRAGMA page_size=16384;
        BEGIN IMMEDIATE;
        PRAGMA application_id={APPLICATION_ID};
        CREATE TABLE build(id INTEGER PRIMARY KEY CHECK(id=1), state TEXT NOT NULL);
        CREATE TABLE vectors(id INTEGER PRIMARY KEY, key BLOB NOT NULL UNIQUE, value BLOB NOT NULL,
                             checksum BLOB NOT NULL);
        CREATE TABLE occurrences(row_id INTEGER PRIMARY KEY, record_id TEXT UNIQUE NOT NULL,
                                 content_sha256 TEXT NOT NULL, spans BLOB NOT NULL);
    """)
    _save(conn, dict(config, source_sha256=digest, total=total, records=0, chunks=0,
                     encoded=0, reused=0, references=empty, vectors=empty, complete=False))
    conn.commit()


def _tag(key, value):
    return hashlib.sha256(key + value).digest()


def piece_key(namespace, text):
    return hashlib.sha256(namespace.encode() + b"\0" + text.encode()).digest()


def _ref_hash(hasher, row_id, rid, sha, spans):
    hasher.update(struct.pack(">q", row_id))
    hasher.update(hashlib.sha256(rid.encode()).digest())
    hasher.update(bytes.fromhex(sha))
    hasher.update(struct.pack(">I", len(spans)))
    hasher.update(spans)


def _verified_blocks(conn, state, hasher):
    """Consume to the end before publishing scores or a reusable generation."""
    count = state["encoded"] + state["reused"]
    if conn.execute("SELECT count(*) FROM vectors").fetchone()[0] != count or count > state["chunks"]:
        raise Error("invalid_vector_count")
    cursor = conn.execute("SELECT id,key,value,checksum FROM vectors ORDER BY id")
    pos = 1
    while rows := cursor.fetchmany(SCAN_BATCH):
        for vid, key, value, checksum in rows:
            if vid != pos or len(value) != state["dimensions"] * 4 or _tag(key, value) != checksum:
                raise Error("invalid_vector_checkpoint")
            hasher.update(checksum)
            pos += 1
        yield rows
    if pos != count + 1 or hasher.hexdigest() != state["vectors"]:
        raise Error("invalid_vector_digest")


def _matrices(conn, state, hasher):
    import numpy as np
    for rows in _verified_blocks(conn, state, hasher):
        # Backed by immutable bytes. No keys, SQLite rows or raw text are retained.
        yield np.frombuffer(b"".join(r[2] for r in rows), dtype="<f4").reshape(len(rows), -1)


def _score_matrices(matrices, state, query):
    import numpy as np
    if query.ndim not in (1, 2) or (query.ndim == 2 and not 1 <= len(query) <= 3):
        raise Error("invalid_vector_query_count")
    queries = np.atleast_2d(query)
    scores = np.zeros((len(queries), state["encoded"] + state["reused"] + 1), dtype="<f4")
    pos = 1
    for matrix in matrices:
        for dest, vector in zip(scores, queries):
            dest[pos:pos + len(matrix)] = np.einsum("ij,j->i", matrix, vector)
        pos += len(matrix)
    if pos != scores.shape[1] or not np.isfinite(scores).all():
        raise Error("invalid_vector_digest")
    return scores[0] if query.ndim == 1 else scores


def _scan_vectors(conn, state, hasher, query=None):
    """The streaming path also works when the index does not fit in RAM."""
    if query is not None:
        return _score_matrices(_matrices(conn, state, hasher), state, query)
    for _ in _verified_blocks(conn, state, hasher):
        pass


def _occurrences(conn, state, visible, hasher):
    count = pieces = 0
    for row_id, rid, sha, raw in conn.execute(
            "SELECT row_id,record_id,content_sha256,spans FROM occurrences ORDER BY row_id"):
        if count >= len(visible) or visible[count] != row_id:
            raise Error("vector_visibility_mismatch")
        _ref_hash(hasher, row_id, rid, sha, raw)
        spans = json.loads(raw)
        if (not isinstance(spans, list) or not spans
                or any(not isinstance(s, list) or len(s) != 3
                       or any(type(v) is not int for v in s)
                       or not 0 <= s[0] < s[1] or not 0 < s[2] <= state["encoded"] + state["reused"]
                       for s in spans)):
            raise Error("invalid_chunk_reference")
        pieces += len(spans)
        count += 1
        yield row_id, rid, sha, spans
    if count != state["records"] or pieces != state["chunks"] or hasher.hexdigest() != state["references"]:
        raise Error("invalid_occurrence_digest")


def _cache_keys(conn, keys):
    if not keys:
        return {}
    params = ",".join("?" for _ in keys)
    return dict(conn.execute(f"SELECT key,id FROM vectors WHERE key IN ({params})", list(keys)))


def encode_pieces(missing, encoder, *, previous=None, require_cached=False):
    """Encode a bounded set of distinct source chunks, or read verified values by key."""
    if len(missing) > ENCODE_BATCH:
        raise Error("invalid_piece_batch_size")
    copies = {}
    if missing and previous is not None:
        params = ",".join("?" for _ in missing)
        for key, value, checksum in previous.execute(
                f"SELECT key,value,checksum FROM vectors WHERE key IN ({params})", list(missing)):
            if len(value) != encoder.dimensions * 4 or _tag(key, value) != checksum:
                raise Error("invalid_previous_vector")
            copies[key] = value
    fresh = [key for key in missing if key not in copies]
    if fresh and require_cached:
        raise Error("missing_cached_vector")
    if fresh:
        matrix = core.normalized(encoder.documents([missing[k] for k in fresh]), encoder.dimensions)
        if len(matrix) != len(fresh):
            raise Error("vector_count_mismatch")
        copies.update((k, v.tobytes()) for k, v in zip(fresh, matrix, strict=True))
    return copies, len(fresh)


def _vectors(conn, previous, texts, encoder, state, hasher):
    keys = _cache_keys(conn, texts)
    missing = {k: text for k, text in texts.items() if k not in keys}
    copies, encoded = encode_pieces(missing, encoder, previous=previous)
    for key in missing:
        value = copies[key]
        tag = _tag(key, value)
        keys[key] = conn.execute("INSERT INTO vectors(key,value,checksum) VALUES(?,?,?)",
                                 (key, value, tag)).lastrowid
        hasher.update(tag)
    state["encoded"] += encoded
    state["reused"] += len(missing) - encoded
    return keys


def _append(conn, previous, rows, encoder, state, refs, vectors):
    # Bound encoding calls even when one long record spans several model batches.
    pending, links = {}, []

    def flush():
        keys = _vectors(conn, previous, pending, encoder, state, vectors)
        for span in links:
            span[2] = keys[span[2]]
        pending.clear()
        links.clear()

    group = []
    for row_id, rid, namespace, text, sha in rows:
        if not text or hashlib.sha256(text.encode()).hexdigest() != sha:
            raise Error("original_fingerprint_mismatch")
        spans = []
        for start, end in core.chunks(text, encoder):
            piece = text[start:end]
            key = piece_key(namespace, piece)
            pending[key] = piece
            span = [start, end, key]
            links.append(span)
            spans.append(span)
            if len(links) >= ENCODE_BATCH:
                flush()
        group.append((row_id, rid, sha, spans))
    if links:
        flush()
    for row_id, rid, sha, spans in group:
        raw = json.dumps(spans, separators=(",", ":")).encode()
        _ref_hash(refs, row_id, rid, sha, raw)
        conn.execute("INSERT INTO occurrences VALUES(?,?,?,?)", (row_id, rid, sha, raw))
        state["records"] += 1
        state["chunks"] += len(spans)
    state.update(references=refs.hexdigest(), vectors=vectors.hexdigest())


def _compatible(state, recipe):
    if any(state.get(k) != v for k, v in recipe.items()):
        raise Error("index_snapshot_or_model_mismatch")


def build(db_path, agent_id, index_path, encoder, *, previous=None, batch_size=128,
          max_batches=None, progress=None):
    """Create/resume a separate generation. Never mutate a previous generation or the archive."""
    if (type(batch_size) is not int or not 1 <= batch_size <= MAX_BATCH
            or max_batches is not None and (type(max_batches) is not int or max_batches < 1)):
        raise Error("invalid_vector_batch_limit")
    source = Path(db_path).resolve(strict=True)
    target = Path(index_path).resolve()
    prior = Path(previous).resolve(strict=True) if previous is not None else None
    if target == source or prior in (source, target) or (target.exists() and (
            target.samefile(source) or prior is not None and target.samefile(prior))):
        raise Error("index_destination_conflict")
    mark, digest = _signature(source)
    recipe = _recipe(agent_id, encoder)
    with ExitStack() as stack:
        db = stack.enter_context(closing(_connect_readonly(str(source))))
        visible = _visible(db, agent_id)
        donor = None
        if prior is not None:
            donor = stack.enter_context(closing(_open(prior)))
            donor.execute("BEGIN")
            _compatible(_state(donor), recipe)
        target.parent.mkdir(parents=True, exist_ok=True)
        new = not target.exists()
        if new:
            with target.open("xb"):
                pass
        conn = stack.enter_context(closing(_open(target, "rw")))
        if new:
            _initialize(conn, recipe, digest, len(visible))
        state = _state(conn)
        _compatible(state, dict(recipe, source_sha256=digest, total=len(visible)))
        refs, vectors = hashlib.sha256(), hashlib.sha256()
        _scan_vectors(conn, state, vectors)
        for _ in _occurrences(conn, state, visible, refs):
            pass
        if state["complete"]:
            if state["records"] != len(visible) or _frozen(source) != mark:
                raise Error("invalid_completed_index")
            return state
        batches = 0
        while True:
            if _frozen(source) != mark:
                raise Error("source_changed_during_build")
            offset = state["records"]
            ids = visible[offset:offset + batch_size]
            with conn:
                conn.execute("BEGIN IMMEDIATE")
                if _state(conn) != state:
                    raise Error("vector_checkpoint_advanced")
                if ids:
                    params = ",".join("?" for _ in ids)
                    rows = db.execute("SELECT id,record_id,source_kind,content,content_sha256 FROM records_v1 "
                                      f"WHERE id IN ({params}) ORDER BY id", ids).fetchall()
                    if [r["id"] for r in rows] != ids:
                        raise Error("source_changed_during_build")
                    _append(conn, donor, rows, encoder, state, refs, vectors)
                state["complete"] = state["records"] == len(visible)
                if _frozen(source) != mark or state["complete"] and _signature(source)[1] != digest:
                    raise Error("source_changed_during_build")
                _save(conn, state)
            batches += 1
            if progress:
                progress(dict(state))
            if state["complete"] or batches == max_batches:
                return state


def candidates(index, db_path, agent_id, encoder, query, limit):
    """Score unique vectors in blocks. Keep only the best K distinct occurrences' records."""
    index.execute("BEGIN")
    state = _state(index)
    _compatible(state, _recipe(agent_id, encoder))
    if state["complete"] is not True or state["records"] != state["total"]:
        raise Error("incomplete_vector_index")
    source = Path(db_path).resolve(strict=True)
    mark, digest = _signature(source)
    _compatible(state, dict(source_sha256=digest))
    with closing(_connect_readonly(str(source))) as db:
        visible = _visible(db, agent_id)
        if len(visible) != state["records"]:
            raise Error("vector_visibility_mismatch")
        q = core.normalized([encoder.query(query)], encoder.dimensions)[0]
        scores = _scan_vectors(index, state, hashlib.sha256(), q)

        def ranked():
            for row_id, rid, sha, spans in _occurrences(index, state, visible, hashlib.sha256()):
                best = sorted(spans, key=lambda s: (-float(scores[s[2]]), s[0]))[:2]
                yield -float(scores[best[0][2]]), rid, row_id, sha, best

        top = heapq.nsmallest(limit, ranked())
        if _frozen(source) != mark:
            raise Error("source_changed_during_query")
        results = []
        for negative, rid, row_id, sha, spans in top:
            if not can_read_record(db, agent_id, row_id):
                raise Error("vector_visibility_mismatch")
            original = db.execute("SELECT * FROM records_v1 WHERE id=?", (row_id,)).fetchone()
            if not original:
                raise Error("source_changed_during_query")
            row = dict(original)
            text = row["content"]
            if (row["record_id"] != rid or row["content_sha256"] != sha or hashlib.sha256(text.encode()).hexdigest() != sha
                    or any(not 0 <= start < end <= len(text) for start, end, _ in spans)):
                raise Error("invalid_chunk_reference")
            row["memberships"] = [dict(m) for m in db.execute(
                "SELECT branch_id,position FROM records_v1_branch_memberships WHERE record_rowid=? ORDER BY branch_id",
                (row_id,))]
            results.append(dict(record=row, semantic_score=-negative,
                                spans=[dict(start=s, end=e) for s, e, _ in spans]))
        if _frozen(source) != mark or _signature(source)[1] != digest:
            raise Error("source_changed_during_query")
        return results
