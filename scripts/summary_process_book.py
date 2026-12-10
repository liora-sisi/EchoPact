"""Private, verbatim process appendix. No provider, model input or production write."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import sys
import tempfile

from backend.memory import summary_window_trial as trial
from backend.memory import summary_finder as finder
from backend.memory import linked_reply
from backend.memory.passage_caretaker import question_guard
from backend.memory.caretaker_summary import SummaryError
from backend.memory.identity import visible_record_rowids_query
from backend.memory.records_v1 import _content_phase
from backend.memory.semantic_incremental import _signature
from scripts import summary_window_trial as single

VERSION = "process-book-v1"


def _location(gateway):
    source = Path(gateway.db_path)
    gateway.validate()
    signature = _signature(source)
    key = trial.fingerprint([VERSION, gateway.agent_id, signature[1]])
    target = single.transport.protected(single.PRIVATE_ROOT / "process-books" / (key + ".sqlite3"))
    return source, signature, target


def _rows(view, counts):
    visible, params = visible_record_rowids_query(view.conn, view.gateway.agent_id)
    for key, rid, src, ref, room, recorded, sha, body in view.conn.execute(f"""
            SELECT id,record_id,source_kind,source_ref,conversation_id,created_at,content_sha256,content
            FROM records_v1 WHERE role='assistant' AND id IN ({visible}) ORDER BY id""", params):
        phase = _content_phase(src, ref)
        kind = trial.process_record_kind(dict(role="assistant", phase=phase, source_kind=src, content=body))
        if not kind:
            continue
        if kind != "process_text" or not body.strip():
            counts["display_only"] += 1
            continue
        if trial.SECRET_MARKER.search(body):
            counts["private_hold"] += 1
            continue
        if hashlib.sha256(body.encode()).hexdigest() != sha:
            raise SummaryError("original_fingerprint_mismatch")
        counts[phase] += 1
        counts["records"] += 1
        counts["chars"] += len(body)
        yield key, rid, src, room, phase, recorded, sha, body


def _open(path):
    db = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)
    db.execute("PRAGMA query_only=ON")
    db.execute("PRAGMA trusted_schema=OFF")
    return db


def _check(book, gateway, signature):
    if book.execute("SELECT * FROM binding").fetchall() != [(VERSION, gateway.agent_id, signature[1])]:
        raise SummaryError("process_book_changed")


def _verify(path, gateway, signature):
    counts = Counter()
    with closing(_open(path)) as book, trial.room_snapshot(gateway) as view:
        _check(book, gateway, signature)
        if book.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
            raise SummaryError("process_book_changed")
        actual = iter(book.execute("SELECT * FROM entries ORDER BY id"))
        for row in _rows(view, counts):
            if next(actual, None) != row:
                raise SummaryError("process_book_changed")
        if next(actual, None) is not None:
            raise SummaryError("process_book_changed")
        # Multi-branch messages have one text and multiple ordered locations.
        locations = iter(book.execute("SELECT * FROM positions ORDER BY id,branch,pos"))
        visible, params = visible_record_rowids_query(view.conn, gateway.agent_id)
        ids = {r[0] for r in book.execute("SELECT id FROM entries")}
        for pos in view.conn.execute(f"""SELECT record_rowid,branch_id,position FROM records_v1_branch_memberships
                WHERE record_rowid IN ({visible}) ORDER BY record_rowid,branch_id,position""", params):
            if pos[0] in ids and next(locations, None) != tuple(pos):
                raise SummaryError("process_positions_changed")
        if next(locations, None) is not None:
            raise SummaryError("process_positions_changed")
    return dict(counts)


def build(gateway):
    """Create once per owner and frozen source. Verify every character before publication."""
    source, signature, target = _location(gateway)
    if target.exists():
        counts = _verify(target, gateway, signature)
        if _signature(source) != signature:
            raise SummaryError("process_source_changed")
        return counts
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as stream:
        tmp = Path(stream.name)
    try:
        with closing(sqlite3.connect(tmp)) as book, trial.room_snapshot(gateway) as view:
            book.execute("PRAGMA temp_store=MEMORY")
            book.executescript("""
                CREATE TABLE binding(version,agent,source_sha256);
                CREATE TABLE entries(id INTEGER PRIMARY KEY,rid TEXT UNIQUE,source,room,phase,recorded,sha,body TEXT);
                CREATE TABLE positions(id,branch,pos,PRIMARY KEY(id,branch,pos)) WITHOUT ROWID;
                CREATE INDEX reading_order ON positions(branch,pos);
            """)
            book.execute("INSERT INTO binding VALUES (?,?,?)", (VERSION, gateway.agent_id, signature[1]))
            book.executemany("INSERT INTO entries VALUES (?,?,?,?,?,?,?,?)", _rows(view, Counter()))
            ids = {r[0] for r in book.execute("SELECT id FROM entries")}
            visible, params = visible_record_rowids_query(view.conn, gateway.agent_id)
            positions = view.conn.execute(f"""SELECT record_rowid,branch_id,position
                FROM records_v1_branch_memberships WHERE record_rowid IN ({visible})""", params)
            book.executemany("INSERT INTO positions VALUES (?,?,?)", (tuple(p) for p in positions if p[0] in ids))
            book.commit()
        counts = _verify(tmp, gateway, signature)
        if _signature(source) != signature:
            raise SummaryError("process_source_changed")
        if os.name == "nt":
            os.rename(tmp, target)
        else:
            os.link(tmp, target)
        return counts
    finally:
        tmp.unlink(missing_ok=True)


def search(gateway, phrase, *, limit=5, room=None, branch=None):
    """Bounded source pointers only. Exact phrases can occur after the first page."""
    if (not isinstance(phrase, str) or len(phrase.strip()) < 2 or len(phrase) > 120
            or type(limit) is not int or not 1 <= limit <= 20 or (branch is not None and not room)):
        raise SummaryError("invalid_process_search")
    source, signature, target = _location(gateway)
    found = []
    with closing(_open(target)) as book:
        _check(book, gateway, signature)
        for rid, phase, sha, start in book.execute("""
                SELECT rid,phase,sha,instr(body,?)-1 FROM entries
                WHERE instr(body,?) AND (? IS NULL OR room=?)
                AND (? IS NULL OR EXISTS (SELECT 1 FROM positions p WHERE p.id=entries.id AND p.branch=?))
                ORDER BY recorded DESC,id DESC LIMIT ?""", (phrase, phrase, room, room, branch, branch, limit)):
            pointer = dict(record_id=rid, expected_content_sha256=sha, offset=start, length=len(phrase))
            page = gateway.expand(pointer)
            if (page["content"] != phrase or page["record"]["role"] != "assistant"
                    or page["record"]["content_phase"] != phase or phase not in trial.PROCESS_PHASES):
                raise SummaryError("process_book_changed")
            found.append(dict(phase=phase, pointer=pointer, evidence="process_only", branch=branch))
    if _signature(source) != signature:
        raise SummaryError("process_source_changed")
    return found


def read_turn(gateway, hit, *, branch=None):
    """Read the full exchange from a process hit, retaining single-page fallback."""
    return linked_reply.read_turn(gateway, hit["pointer"], branch=branch if branch is not None else hit.get("branch"))


def read_page(gateway, hit, *, offset=None):
    """Read an authenticated page around the match, or continue at next_offset."""
    point = hit["pointer"]
    if not point.get("expected_content_sha256") or hit.get("evidence") != "process_only":
        raise SummaryError("invalid_process_pointer")
    source, signature, target = _location(gateway)
    with closing(_open(target)) as book:
        _check(book, gateway, signature)
        row = book.execute("SELECT phase,sha,length(body) FROM entries WHERE rid=?",
                           (point["record_id"],)).fetchone()
        if (not row or row[:2] != (hit["phase"], point["expected_content_sha256"])
                or not 0 <= point["offset"] < row[2] or offset is not None and not 0 <= offset < row[2]):
            raise SummaryError("invalid_process_pointer")
    start = max(0, point["offset"] - 80) if offset is None else offset
    page = gateway.expand(dict(point, offset=start, length=trial.PROCESS_PAGE_CHARS))
    if (_signature(source) != signature or page["record"]["role"] != "assistant"
            or page["record"]["content_phase"] != hit["phase"]
            or hit["phase"] not in trial.PROCESS_PHASES or trial.SECRET_MARKER.search(page["content"])):
        raise SummaryError("invalid_process_pointer")
    return dict(text=page["content"], offset=page["offset"], next_offset=page["next_offset"],
                phase=hit["phase"], evidence="process_only")


def locate(gateway, questions, *, as_of):
    """One local scan for a batch of ordinary questions, without opening any model route."""
    if not 1 <= len(questions) <= 64:
        raise SummaryError("invalid_question_count")
    cues = [finder.query_cues(q) if question_guard(q, as_of)["decision"] == "eligible" else set()
            for q in questions]
    wanted = finder._process_targets(questions, cues)
    hits = [{} for _ in questions]
    if not wanted:
        return [None] * len(questions)
    source, signature, target = _location(gateway)
    with closing(_open(target)) as book:
        _check(book, gateway, signature)
        for rid, sha, text in book.execute("SELECT rid,sha,body FROM entries"):
            finder._index_original(text, dict(record_id=rid, sha256=sha), wanted, cues, hits)
    result = []
    for q, matches in zip(questions, hits, strict=True):
        point = finder._process_pointer(q, matches)
        if point:
            page = gateway.expand(point)
            if (page["content"] not in q or len(page["content"]) != point["length"]
                    or page["record"]["role"] != "assistant"
                    or page["record"]["content_phase"] not in trial.PROCESS_PHASES):
                raise SummaryError("process_book_changed")
        result.append(point)
    if _signature(source) != signature:
        raise SummaryError("process_source_changed")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true")
    args = parser.parse_args()
    gateway = single.ReadonlyGateway.from_environment()
    if args.build:
        print(json.dumps(build(gateway)))
    else:
        print(json.dumps({"matches": len(search(gateway, sys.stdin.readline().strip()))}))


if __name__ == "__main__":
    main()
