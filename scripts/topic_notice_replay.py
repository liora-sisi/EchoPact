"""Replay later user turns against an earlier reviewed catalog. Only print counts."""
from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import closing
import json
from pathlib import Path
import sys

from backend.mcp.brief_dialogue import BriefDialogue
from backend.mcp.readonly_server import ReadonlyGateway
from backend.mcp.recall_packets import json_bytes
from backend.memory import reviewed_topics as topics
from backend.memory.identity import can_read_record, visible_record_rowids_query
from backend.memory.records_v1 import _connect_readonly
from backend.memory.room_evidence import MAX_CHARS
from backend.memory.semantic_incremental import _signature
from scripts.assistant_recall_baseline import _private


def _cutoff(conn, gateway):
    index = topics.load_index(gateway.reviewed_topic_index, gateway.agent_id, strict_corrections=True)
    if not index or len({w["source"] for w in index["windows"]}) != 1:
        raise ValueError("one fixed reviewed source required")
    source = index["windows"][0]["source"]
    ids = set()
    for window in index["windows"]:
        if not topics._checked_window(conn, gateway.agent_id, window):
            raise ValueError("reviewed window unavailable")
        ids.update(rid for rid, _ in window["members"])
    review = index.get("corrections")
    if review:
        scope = review["branch"], review["room"], review["source"]
        for before, after in review["pairs"]:
            for point in (before, after):
                topics._checked_passage(conn, gateway.agent_id, scope, point)
                ids.add(point[1])
    times = [conn.execute("SELECT julianday(created_at) FROM records_v1 WHERE record_id=?", (rid,)).fetchone()[0]
             for rid in ids]
    if not times or None in times:
        raise ValueError("missing source clock")
    return source, max(times), sum(len(w["events"]) for w in index["windows"])


def _check(conn, gateway, pointer, source, cutoff):
    point = pointer["expand"]
    row = conn.execute("SELECT id,role,content,source_kind,julianday(created_at) AS clock FROM records_v1 "
                       "WHERE record_id=?", (point["record_id"],)).fetchone()
    if (not row or row["source_kind"] != source or row["role"] != pointer["role"]
            or row["clock"] is None or row["clock"] > cutoff
            or not can_read_record(conn, gateway.agent_id, row["id"])):
        raise ValueError("unverified source")
    start, size = point["offset"], point["length"]
    page = gateway.expand(point)
    if len(page["content"]) != size or page["content"] != row["content"][start:start + size]:
        raise ValueError("citation mismatch")


def _adjacent(conn, gateway, scope, previous, current):
    """Never carry a notice over missing, hidden, or out-of-order user turns."""
    if previous is None or previous + 1 == current:
        return True
    expected = previous + 1
    for pos, row_id, role in conn.execute(
            "SELECT b.position,r.id,r.role " + topics.BRANCH_ROWS
            + " AND b.position>? AND b.position<? ORDER BY b.position", (*scope, previous, current)):
        if pos != expected or role != "assistant" or not can_read_record(conn, gateway.agent_id, row_id):
            return False
        expected += 1
    return expected == current


def replay(gateway, *, maximum=3000):
    """Exercise every selected branch in order, retaining no text in the result."""
    if type(maximum) is not int or not 1 <= maximum <= 10_000:
        raise ValueError("invalid replay limit")
    path = Path(gateway.db_path).resolve(strict=True)
    stamp = _signature(path)
    with closing(_connect_readonly(str(path))) as conn:
        conn.execute("BEGIN")
        source, cutoff, count = _cutoff(conn, gateway)
        sql, args = visible_record_rowids_query(conn, gateway.agent_id)
        rows = conn.execute(
            "SELECT id,conversation_id,substr(content,1,?) AS body FROM records_v1 "
            "WHERE source_kind=? AND role='user' AND julianday(created_at)>? "
            f"AND id IN ({sql}) ORDER BY julianday(created_at), id LIMIT ?",
            (MAX_CHARS + 1, source, cutoff, *args, maximum + 1)).fetchall()
        streams = defaultdict(dict)
        shared = 0
        for row in rows[:maximum]:
            branches = conn.execute("SELECT branch_id,position FROM records_v1_branch_memberships "
                                    "WHERE record_rowid=?", (row["id"],)).fetchall()
            if not branches:
                raise ValueError("missing branch")
            shared += int(len(branches) > 1)
            for branch, position in branches:
                stream = streams[row["conversation_id"], branch]
                if position is None or position in stream:
                    raise ValueError("ambiguous branch order")
                stream[position] = row
        hints = set()
        checked = offers = longest = visits = 0
        for (room, branch), stream in streams.items():
            chat = BriefDialogue(gateway)
            previous = None
            for turn, position in enumerate(sorted(stream), 1):
                row = stream[position]
                visits += 1
                if not _adjacent(conn, gateway, (branch, room, source), previous, position):
                    chat.clear()
                previous = position
                if not row["body"] or not row["body"].strip():
                    chat.clear()
                    continue
                item = chat.listen(row["body"], room=room, branch=branch, turn=turn)
                if not item:
                    continue
                for point in item["originals"]:
                    _check(conn, gateway, point, source, cutoff)
                    checked += 1
                longest = max(longest, json_bytes(item))
                offers += 1
                hints.add(row["id"])
    if _signature(path) != stamp:
        raise ValueError("source changed during replay")
    return dict(reviewed_topics=count, messages=min(maximum, len(rows)), truncated=len(rows) > maximum,
                shared_messages=shared, rooms=len({room for room, _ in streams}), branches=len(streams),
                branch_visits=visits, branch_notices=offers, messages_with_notice=len(hints),
                checked_pointers=checked, max_notice_bytes=longest)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--maximum", type=int, default=3000)
    args = parser.parse_args(argv)
    try:
        host = ReadonlyGateway.from_environment()
        gateway = ReadonlyGateway(host.db_path, host.agent_id, reviewed_topic_index=str(_private(args.index)))
        print(json.dumps(replay(gateway, maximum=args.maximum)))
        return 0
    except Exception as exc:
        print(f"Replay unavailable ({type(exc).__name__}).", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
