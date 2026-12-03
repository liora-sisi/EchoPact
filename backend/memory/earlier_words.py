"""Read the earlier part of explicitly handed-off branches, on a recent miss only."""
from __future__ import annotations

from datetime import datetime

from .identity import can_read_record, visible_record_rowids_query
from .projection import _sha256_text
from .quote_window import quote_start
from .records_v1 import _content_phase
from .reviewed_topics import BRANCH_ROWS, branch_fingerprint
from .room_evidence import MAX_CHARS, RECORD_FIELDS, starts_correction


MAX_CANDIDATES = 16
MAX_QUOTES = 3


def in_range(created_at, bounds):
    if not bounds:
        return True
    return bounds[0] <= datetime.fromisoformat(created_at.replace("Z", "+00:00")) < bounds[1]


def _hits(conn, agent_id, scope, before, role, cues, bounds):
    # Apply the pinned branch and current visibility before the candidate limit.
    # The existing trigram index cannot represent a set of Chinese bigrams.
    visible, params = visible_record_rowids_query(conn, agent_id)
    values = ",".join("(?)" for _ in cues)
    # Imported timestamps are canonical UTC. The bounds are local midnights
    # converted to UTC, so subsecond precision at either boundary is immaterial.
    dates = "AND substr(r.created_at,1,19)>=? AND substr(r.created_at,1,19)<? " if bounds else ""
    times = [t.isoformat()[:19] for t in bounds] if bounds else []
    return conn.execute(
        f"WITH cues(cue) AS (VALUES {values}) SELECT b.position,r.created_at " + BRANCH_ROWS +
        " AND b.position < ? AND r.role=? AND r.conflict_group_id IS NULL "
        f"{dates}AND EXISTS (SELECT 1 FROM ({visible}) allowed WHERE allowed.id=r.id) "
        "AND (SELECT count(*) FROM cues WHERE instr(lower(r.content),cue)>0)>=2 "
        "ORDER BY b.position DESC LIMIT ?",
        [*cues, *scope, before, role, *times, *params, MAX_CANDIDATES + 1])


def _group(conn, agent_id, scope, before, pos, role, eligible):
    """Follow adjacent same-speaker corrections in both directions, never past the pin."""
    def read(position):
        if position < 0 or position >= before:
            return None
        row = conn.execute("SELECT b.position," + RECORD_FIELDS + " " + BRANCH_ROWS +
                           " AND b.position=?", (*scope, position)).fetchone()
        if row is None or row["role"] != role:
            return None
        if (row["conflict_group_id"] or not can_read_record(conn, agent_id, row["id"])
                or _content_phase(scope[2], row["source_ref"]) not in (None, "final_answer")):
            # A hidden neighbour might retract the statement. Don't return one side.
            return False
        text = conn.execute("SELECT content FROM records_v1 WHERE id=?", (row["id"],)).fetchone()[0]
        if _sha256_text(text) != row["content_sha256"]:
            raise ValueError("旧房原话与归档指纹不一致")
        return dict(row, content=text)

    hit = read(pos)
    if not hit or not eligible(hit):
        return []
    rows = [hit]
    while starts_correction(rows[0]["content"]):
        prior = read(rows[0]["position"] - 1)
        if not prior or not eligible(prior):
            return None
        rows.insert(0, prior)
        if len(rows) > MAX_QUOTES:
            return None
    while True:
        following = read(rows[-1]["position"] + 1)
        if following is False:
            return None
        if not following or not starts_correction(following["content"]):
            return rows
        if not eligible(following) or len(rows) == MAX_QUOTES:
            return None
        rows.append(following)


def earlier_matches(conn, agent_id, source, windows, cues, role, bounds, eligible):
    """Return up to two independent groups. None means the evidence cannot be split."""
    found = {}
    for window in windows:
        pin = window.get("earlier")
        if pin is None:
            continue
        scope = window["branch"], window["room"], source
        before = pin["before"]
        if branch_fingerprint(conn, scope, before=before) != pin["revision"]:
            raise ValueError("旧房补录或发言顺序已变，需要重新交接")
        for index, hit in enumerate(_hits(conn, agent_id, scope, before, role, cues, bounds)):
            if index >= MAX_CANDIDATES:
                return None
            if not in_range(hit["created_at"], bounds):
                continue
            group = _group(conn, agent_id, scope, before, hit["position"], role, eligible)
            if group is None or any(not in_range(r["created_at"], bounds) for r in group):
                return None
            if group:
                found[tuple(r["record_id"] for r in group)] = group
                if len(found) > 1:
                    break
        if len(found) > 1:
            break
    return list(found.values())


def quote(row, cues):
    text = row["content"]
    start = quote_start(text, cues, MAX_CHARS)
    excerpt = text[start:start + MAX_CHARS]
    return {"record_id": row["record_id"], "role": row["role"], "created_at": row["created_at"],
            "source_ref": row["source_ref"], "quote": excerpt, "offset": start,
            "content_sha256": row["content_sha256"], "content_chars": len(text)}
