"""Read one visible exchange in source order, anchored on either half of a reply."""
from __future__ import annotations

import hashlib

from . import summary_window_trial as trial
from .identity import can_read_record
from .records_v1 import _content_phase
from .reviewed_topics import BRANCH_ROWS, ends_turn
from .semantic_ordered_evidence import MAX_MEMBERSHIPS


def _at(view, scope, position):
    rows = view.conn.execute("SELECT r.id,r.record_id,r.role,r.source_ref,r.content_sha256,r.created_at "
                             + BRANCH_ROWS + " AND b.position=? LIMIT 2", (*scope, position)).fetchall()
    if len(rows) != 1 or not can_read_record(view.conn, view.gateway.agent_id, rows[0]["id"]):
        return None
    row = rows[0]
    phase = _content_phase(scope[2], row["source_ref"])
    return dict(id=row["id"], record_id=row["record_id"], role=row["role"], phase=phase,
                expected_content_sha256=row["content_sha256"], recorded_at=row["created_at"])


def _exchange(view, scope, position, key):
    # Stop at boundaries, never jump over an inaccessible or missing position.
    if type(position) is not int:
        return None
    start = position
    while start >= 0:
        row = _at(view, scope, start)
        if not row or (start == position and row["id"] != key):
            return None
        if row["role"] == "user":
            break
        if row["role"] != "assistant" or row["phase"] not in trial.PROCESS_PHASES | {"final_answer"}:
            return None
        start -= 1
    else:
        return None
    rows, folded, body = [row], False, False
    while True:
        row = _at(view, scope, start + len(rows))
        if not row or row["role"] == "user":
            # Exports also tag mid-reply text as final_answer. Only the
            # next prompt or the verified end of the branch closes the turn.
            end = start + len(rows) - 1
            if folded and body and end >= position and ends_turn(view.conn, view.gateway.agent_id, scope, end):
                if rows[-1]["phase"] != "final_answer":
                    rows[-1]["ending"] = "ends_in_process_no_confirmed_conclusion"
                return rows
            return None
        if row["role"] != "assistant" or row["phase"] not in trial.PROCESS_PHASES | {"final_answer"}:
            return None
        rows.append(row)
        folded |= row["phase"] in trial.PROCESS_PHASES
        body |= row["phase"] == "final_answer"


def _read(view, point, branch):
    anchor = view.conn.execute("SELECT id,source_kind,conversation_id,content_sha256 FROM records_v1 "
                               "WHERE record_id=?", (point["record_id"],)).fetchone()
    if (not anchor or anchor["source_kind"] not in trial.SOURCE_KINDS
            or anchor["content_sha256"] != point.get("expected_content_sha256")
            or not can_read_record(view.conn, view.gateway.agent_id, anchor["id"])):
        return None
    places = view.conn.execute(
        "SELECT branch_id,position FROM records_v1_branch_memberships WHERE record_rowid=? "
        "AND (? IS NULL OR branch_id=?) LIMIT ?", (anchor["id"], branch, branch, MAX_MEMBERSHIPS + 1)).fetchall()
    if not 1 <= len(places) <= MAX_MEMBERSHIPS:
        return None
    rows = None
    for bid, pos in places:
        current = _exchange(view, (bid, anchor["conversation_id"], anchor["source_kind"]), pos, anchor["id"])
        if not current or (rows is not None and current != rows):
            return None  # Two different continuations must not be combined or silently chosen.
        rows = current
    for row in rows:
        text = view.conn.execute("SELECT content FROM records_v1 WHERE id=?", (row.pop("id"),)).fetchone()[0]
        if (hashlib.sha256(text.encode()).hexdigest() != row["expected_content_sha256"]
                or trial.SECRET_MARKER.search(text)):
            return None
        row.update(content=text, source_kind=anchor["source_kind"])
        row["kind"] = trial.process_record_kind(row) or row["role"]
    if rows[-1].get("ending"):
        last = next((r for r in reversed(rows) if r["kind"] != "elapsed_time"), None)
        if last and last["phase"] == "final_answer":
            rows[-1].pop("ending")
    return rows


def read_turn(gateway, point, *, branch=None):
    """Return the actual local text only on explicit read. None means retain the independent hit."""
    with trial.room_snapshot(gateway) as view:
        return _read(view, point, branch)


def directory(gateway, points):
    """One compact local entry per linked turn, without forwarding it to a model."""
    linked = {}
    with trial.room_snapshot(gateway) as view:
        for point in points:
            if not point:
                continue
            rows = _read(view, point, None)
            if rows:
                linked[rows[-1]["record_id"]] = [
                    {k: r[k] for k in ("record_id", "expected_content_sha256", "kind", "phase", "ending")
                     if k in r} for r in rows]
    return list(linked.values())
