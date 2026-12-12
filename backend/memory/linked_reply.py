"""Read one visible exchange in source order, anchored on either half of a reply."""
from __future__ import annotations

from contextlib import closing, contextmanager
import hashlib
from types import SimpleNamespace

from . import reply_parts as parts
from .identity import can_read_record
from .records_v1 import _connect_readonly, _content_phase
from .reviewed_topics import BRANCH_ROWS, ends_turn
from .reply_parts import MAX_MEMBERSHIPS


def _at(view, scope, position):
    rows = view.conn.execute("SELECT r.id,r.record_id,r.role,r.source_ref,r.content_sha256,r.created_at "
                             + BRANCH_ROWS + " AND b.position=? LIMIT 2", (*scope, position)).fetchall()
    if len(rows) != 1 or not can_read_record(view.conn, view.gateway.agent_id, rows[0]["id"]):
        return None
    row = rows[0]
    phase = _content_phase(scope[2], row["source_ref"])
    return dict(id=row["id"], record_id=row["record_id"], role=row["role"], phase=phase,
                expected_content_sha256=row["content_sha256"], recorded_at=row["created_at"])


def _exchange(view, scope, position, key, *, limit=None):
    # Stop at boundaries, never jump over an inaccessible or missing position.
    if type(position) is not int:
        return None
    start = position
    while start >= 0:
        if limit and position - start >= limit:
            return None
        row = _at(view, scope, start)
        if not row or (start == position and row["id"] != key):
            return None
        if row["role"] == "user":
            break
        if row["role"] != "assistant" or row["phase"] not in parts.PROCESS_PHASES | {"final_answer"}:
            return None
        start -= 1
    else:
        return None
    rows, body = [row], False
    while True:
        row = _at(view, scope, start + len(rows))
        if not row or row["role"] == "user":
            # Exports also tag mid-reply text as final_answer. Only the
            # next prompt or the verified end of the branch closes the turn.
            end = start + len(rows) - 1
            # The export can split a reply into two final_answer rows even
            # when no process text was emitted. Count parts, not phase names.
            if len(rows) >= 3 and body and end >= position and ends_turn(view.conn, view.gateway.agent_id, scope, end):
                if rows[-1]["phase"] != "final_answer":
                    rows[-1]["ending"] = "ends_in_process_no_confirmed_conclusion"
                return rows
            return None
        if row["role"] != "assistant" or row["phase"] not in parts.PROCESS_PHASES | {"final_answer"}:
            return None
        if limit and len(rows) >= limit:
            return None
        rows.append(row)
        body |= row["phase"] == "final_answer"


def _same_exchange(view, scope, start, rows):
    """Check a shared prefix by identity in the same read snapshot, never by matching text."""
    if start < 0:
        return False
    # The first branch already proved access, phases and the initial prompt.
    # Read only positions and IDs on other branches. The range includes every
    # intervening status, and one extra row makes duplicate positions fail.
    found = view.conn.execute(
        "SELECT b.position,r.id " + BRANCH_ROWS
        + " AND b.position>=? ORDER BY b.position LIMIT ?",
        (*scope, start, len(rows) + 1)).fetchall()
    if len(found) < len(rows) or any(
            found[i][0] != start + i or found[i][1] != row["id"] for i, row in enumerate(rows)):
        return False
    end = start + len(rows) - 1
    if len(found) == len(rows):
        return True
    return found[-1][0] > end and ends_turn(view.conn, view.gateway.agent_id, scope, end)


def _read(view, point, branch, *, limit=None):
    anchor = view.conn.execute("SELECT id,source_kind,conversation_id,content_sha256 FROM records_v1 "
                               "WHERE record_id=?", (point["record_id"],)).fetchone()
    if (not anchor or anchor["source_kind"] not in parts.SOURCE_KINDS
            or anchor["content_sha256"] != point.get("expected_content_sha256")
            or not can_read_record(view.conn, view.gateway.agent_id, anchor["id"])):
        return None
    places = view.conn.execute(
        "SELECT branch_id,position FROM records_v1_branch_memberships WHERE record_rowid=? "
        "AND (? IS NULL OR branch_id=?) LIMIT ?", (anchor["id"], branch, branch, MAX_MEMBERSHIPS + 1)).fetchall()
    if not 1 <= len(places) <= MAX_MEMBERSHIPS:
        return None
    room, source = anchor["conversation_id"], anchor["source_kind"]
    bid, pos = places[0]
    rows = _exchange(view, (bid, room, source), pos, anchor["id"], limit=limit)
    if not rows:
        return None
    offset = next(i for i, row in enumerate(rows) if row["id"] == anchor["id"])
    for bid, pos in places[1:]:
        if type(pos) is not int or not _same_exchange(view, (bid, room, source), pos - offset, rows):
            return None
    for row in rows:
        found = view.conn.execute("SELECT content FROM records_v1 WHERE id=? AND (? IS NULL OR length(content)<=?)",
                                  (row.pop("id"), limit, 32000)).fetchone()
        if not found:
            return None
        text = found[0]
        if (hashlib.sha256(text.encode()).hexdigest() != row["expected_content_sha256"]
                or parts.SECRET_MARKER.search(text)):
            return None
        row.update(content=text, source_kind=anchor["source_kind"])
        row["kind"] = parts.process_record_kind(row) or row["role"]
    if rows[-1].get("ending"):
        last = next((r for r in reversed(rows) if r["kind"] != "elapsed_time"), None)
        if last and last["phase"] == "final_answer":
            rows[-1].pop("ending")
    return rows


def related_parts(conn, gateway, point):
    """Only pointers, in the same ACL snapshot as the explicit expansion. Never a partial chain."""
    rows = _read(SimpleNamespace(conn=conn, gateway=gateway), point, None, limit=12)
    if not rows:
        return None
    # A prompt plus at least two actual reply parts. Keep display-only labels
    # in the continuity and access checks, but never send them as reading links.
    visible = [r for r in rows if r["kind"] not in ("elapsed_time", "activity_label")]
    if len(visible) < 3:
        return None
    return [dict(part=row["kind"], expand={k: row[k] for k in ("record_id", "expected_content_sha256")},
                 **({"ending": row["ending"]} if "ending" in row else {}))
            for row in visible]


@contextmanager
def _snapshot(gateway):
    with closing(_connect_readonly(gateway.db_path)) as conn:
        conn.execute("BEGIN")
        yield SimpleNamespace(conn=conn, gateway=gateway)


def read_turn(gateway, point, *, branch=None):
    """Return the actual local text only on explicit read. None means retain the independent hit."""
    with _snapshot(gateway) as view:
        return _read(view, point, branch)


def directory(gateway, points):
    """One compact local entry per linked turn, without forwarding it to a model."""
    linked = {}
    with _snapshot(gateway) as view:
        for point in points:
            if not point:
                continue
            rows = _read(view, point, None)
            if rows:
                linked[rows[-1]["record_id"]] = [
                    {k: r[k] for k in ("record_id", "expected_content_sha256", "kind", "phase", "ending")
                     if k in r} for r in rows]
    return list(linked.values())
