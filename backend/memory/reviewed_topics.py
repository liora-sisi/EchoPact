"""Optional topic pointers for ordinary brief recall; originals remain independently ranked."""
from __future__ import annotations

from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import unicodedata

from backend.memory.identity import can_read_record
from backend.memory.records_v1 import _connect_readonly, _focused_query_segments, _recall_query_plan


SCHEMA = "echo-reviewed-topic-index-v1"
MAX_INDEX_BYTES = 1_048_576
BRANCH_ROWS = """FROM records_v1_branch_memberships b JOIN records_v1 r ON r.id=b.record_rowid
                 WHERE b.branch_id=? AND r.conversation_id=? AND r.source_kind=?"""
WORDS = re.compile(r"[\u3400-\u9fff]+|[a-z0-9]+")
SCOPED_QUERY = re.compile(
    r"(?:上|下|这|那|前|后)(?:一|个)?间房|(?:上一|下一|这个|那个|上个|下个)房间|"
    r"(?:第?[零〇一二三四五六七八九十百\d]+号?房)|"
    r"(?:chatgpt|gpt|codex|kimi|本地|云端)\s*(?:的)?(?:库|房间|记录|来源)", re.I)


def configured_index():
    override = os.getenv("ECHO_PACT_MCP_REVIEWED_TOPICS")
    if override is not None:
        return override.strip() or None
    # A private release may pin one external, read-only file. Code rollback
    # restores the previous release's choice without touching either archive.
    pointer = Path(__file__).resolve().parents[2] / "deploy" / "reviewed-topics.path"
    try:
        with pointer.open(encoding="utf-8") as stream:
            value = stream.read(2049).strip()
        path = Path(value)
        if len(value) <= 2048 and path.is_absolute() and re.fullmatch(r"reviewed-topics-[0-9a-f]{64}\.json", path.name):
            return str(path)
    except (OSError, ValueError):
        pass
    return None


def branch_fingerprint(conn, scope, *, before=None):
    """Use the same ordered source fingerprint as the reviewed author window."""
    revision = hashlib.sha256()
    cutoff = "" if before is None else " AND b.position < ?"
    args = scope if before is None else (*scope, before)
    previous = None
    for row in conn.execute("SELECT b.position,r.record_id,r.content_sha256 " + BRANCH_ROWS
                            + cutoff + " ORDER BY b.position,r.record_id", args):
        if before is not None and row[0] == previous:
            raise ValueError("旧房中有先后不明的发言")
        previous = row[0]
        revision.update(json.dumps(list(row), ensure_ascii=False, separators=(",", ":")).encode() + b"\n")
    return revision.hexdigest()


def _cues(value):
    result = set()
    for word in WORDS.findall(unicodedata.normalize("NFKC", value).casefold()):
        if word.isascii():
            if len(word) > 1:
                result.add(word)
        else:
            result.update(word[i:i+2] for i in range(len(word) - 1))
    return result


def _find_topic(index, query):
    plan = _recall_query_plan(query)
    if (SCOPED_QUERY.search(query) or plan.prefer_oldest or plan.prefer_latest or plan.directional_relation
            or plan.explicit_literal_anchors):
        return None
    parts = _focused_query_segments(plan.normalized_query)
    cues = _cues(" ".join(parts) if parts else plan.normalized_query)
    matches = []
    for window in index["windows"]:
        for event in window["events"]:
            matched = cues & _cues(event["topic"])
            # Two independent clues can occur in either order. Overlapping
            # bigrams of a single three-character name do not corroborate it.
            if any(set(a).isdisjoint(b) for a in matched for b in matched):
                matches.append((len(matched), window, event))
    if not matches:
        return None
    matches.sort(key=lambda item: item[0], reverse=True)
    if len(matches) > 1 and matches[0][0] == matches[1][0]:
        return None
    _, window, event = matches[0]
    return window, event, cues


def _followup_pointer(event, rows, pointers):
    """Only reuse a checked citation in this event, never scan the following messages."""
    link = event.get("followup")
    if not isinstance(link, dict) or link.get("kind") not in ("plan_update", "unresolved_reply"):
        return None

    def cited(span):
        return (isinstance(span, list) and len(span) == 3 and all(type(v) is int for v in span)
                and span in event["spans"])

    def shown(span):
        member, offset, length = span
        for pointer in pointers:
            p = pointer["expand"]
            if (p["record_id"] == rows[member]["record_id"] and p["offset"] <= offset
                    and offset + length <= p["offset"] + p["length"]):
                return True
        return False

    target = link.get("span")
    if not cited(target) or shown(target):
        return None
    member, offset, length = target
    if length > 480 or not any(s < target and shown(s) for s in event["spans"]):
        return None
    if link["kind"] == "unresolved_reply":
        before = link.get("after")
        if (not cited(before) or before[0] >= member or not shown(before)
                or rows[before[0]]["role"] != "user" or rows[member]["role"] != "assistant"):
            return None
    row = rows[member]
    return {"role": row["role"], "reason": link["kind"],
            "expand": dict(record_id=row["record_id"], expected_content_sha256=row["content_sha256"],
                           offset=offset, length=length)}


def _source_pointers(conn, principal, match):
    window, event, cues = match
    scope = (window["branch"], window["room"], window["source"])
    if branch_fingerprint(conn, scope) != window["branch_sha256"]:
        return None
    start, members = window["start"], window["members"]
    rows = conn.execute("SELECT b.position,r.id,r.record_id,r.content_sha256,r.role " + BRANCH_ROWS
                        + " AND b.position BETWEEN ? AND ? ORDER BY b.position,r.id",
                        (*scope, start, start+len(members)-1)).fetchall()
    if len(rows) != len(members):
        return None
    for i, (row, member) in enumerate(zip(rows, members)):
        if (row["position"] != start+i or [row["record_id"], row["content_sha256"]] != member
                or not can_read_record(conn, principal, row["id"])):
            return None
    bodies = []
    for row in rows:
        body = conn.execute("SELECT content FROM records_v1 WHERE id=?", (row["id"],)).fetchone()[0]
        if hashlib.sha256(body.encode()).hexdigest() != row["content_sha256"]:
            return None
        bodies.append(body)

    # Rank cited passages only. When both voices match, provide a route to
    # the question and the response; a question alone can repeat all the cues.
    candidates = []
    previous = None
    for member_index, offset, length in event["spans"]:
        if type(member_index) is not int or not 0 <= member_index < len(rows):
            return None
        row = rows[member_index]
        passage = bodies[member_index][offset:offset+length]
        if not (0 <= offset and 0 < length == len(passage)):
            return None
        signals = cues & _cues(passage)
        if signals:
            candidates.append((len(signals), row, offset, length))
        # A comparison or a change of mind can span two neighbouring citations.
        # Extend only when the adjacent cited text supplies additional clues.
        if previous:
            other_index, begin, prev_length, prev_signals = previous
            together = signals | prev_signals
            if (member_index == other_index and begin + prev_length == offset
                    and length + prev_length <= 480 and len(together) > max(len(signals), len(prev_signals))):
                candidates.append((len(together), row, begin, prev_length + length))
        previous = member_index, offset, length, signals
    candidates.sort(key=lambda item: (-item[0], item[3], item[2]))
    pointers = []
    seen_roles = set()
    for _, row, offset, length in candidates:
        if row["role"] in seen_roles:
            continue
        seen_roles.add(row["role"])
        pointers.append({"role": row["role"], "expand": dict(record_id=row["record_id"],
                         expected_content_sha256=row["content_sha256"], offset=offset, length=length)})
        if len(pointers) == 2:
            break
    if pointers:
        hint = {"topic": event["topic"], "source_kind": window["source"], "originals": pointers}
        followup = _followup_pointer(event, rows, pointers)
        if followup:
            hint["followup"] = followup
        return hint
    return None


def lookup(path, db_path, principal, query, packet, originals):
    """Read an immutable operator-selected index and recheck live access in one snapshot."""
    mode = str(packet.get("recall_mode", ""))
    if (not (mode.startswith("sqlite_fts5") or mode in
             {"sqlite_adaptive_bounded", "sqlite_like_fallback", "sqlite_like_terms_fallback", "sqlite_like_terms_focused"})
            or packet.get("temporal_scope", {}).get("status") not in (None, "not_requested")
            or any(packet.get(key) for key in ("query_clarification", "event_collection", "named_collection"))
            or packet.get("record_time_filter", {}).get("applied") or packet.get("metadata_incomplete")):
        return None
    try:
        path = Path(path)
        with path.open("rb") as stream:
            data = stream.read(MAX_INDEX_BYTES + 1)
        if len(data) > MAX_INDEX_BYTES or path.name != f"reviewed-topics-{hashlib.sha256(data).hexdigest()}.json":
            return None
        index = json.loads(data)
        if index["schema"] != SCHEMA or index["principal"] != principal:
            return None
        match = _find_topic(index, query)
        if match:
            window, event, cues = match
            members = {record_id for record_id, _ in window["members"]}
            title_clues = cues & _cues(event["topic"])
            for record in originals:
                if record["record_id"] in members:
                    continue
                # A different original with the same clues can describe another
                # occasion. The partial cabinet cannot break that tie.
                content = unicodedata.normalize("NFKC", record["content"]).casefold()
                if all(clue in content for clue in title_clues):
                    return None
            with closing(_connect_readonly(db_path)) as conn:
                conn.execute("BEGIN")
                return _source_pointers(conn, principal, match)
    except (OSError, ValueError, TypeError, KeyError, IndexError, sqlite3.Error):
        # A missing, stale or invalid supplement must not suppress the raw route.
        return None
    return None
