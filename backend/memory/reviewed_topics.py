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
from backend.memory.records_v1 import _connect_readonly, _content_phase, _focused_query_segments, _recall_query_plan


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


def ends_turn(conn, principal, scope, position):
    """Only the end of a branch or a unique, readable next user closes a reply."""
    following = conn.execute("SELECT b.position,r.id,r.role " + BRANCH_ROWS
                             + " AND b.position>? ORDER BY b.position LIMIT 2", (*scope, position)).fetchall()
    if not following:
        return True
    pos, row_id, role = following[0]
    return (pos == position + 1 and (len(following) == 1 or following[1][0] != pos)
            and can_read_record(conn, principal, row_id) and role == "user")


def _cues(value):
    result = set()
    for word in WORDS.findall(unicodedata.normalize("NFKC", value).casefold()):
        if word.isascii():
            if len(word) > 1:
                result.add(word)
        else:
            result.update(word[i:i+2] for i in range(len(word) - 1))
    return result


def _ordinary_plan(query):
    plan = _recall_query_plan(query)
    if (SCOPED_QUERY.search(query) or plan.prefer_oldest or plan.prefer_latest or plan.directional_relation
            or plan.explicit_literal_anchors):
        return None
    return plan


def _find_topic(index, query):
    plan = _ordinary_plan(query)
    if not plan:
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


def _checked_window(conn, principal, window):
    """Recheck the entire reviewed window, including records not selected for display."""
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

    return rows, bodies


def _source_pointers(conn, principal, match):
    window, event, cues = match
    checked = _checked_window(conn, principal, window)
    if checked is None:
        return None
    rows, bodies = checked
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


def matches_review_scope(index, review):
    keys = ("branch", "room", "source", "branch_sha256")
    return isinstance(review, dict) and any(
        isinstance(window, dict) and all(window.get(k) and window[k] == review.get(k) for k in keys)
        for window in index["windows"])


def load_for_brief(path, principal, packet):
    """One immutable snapshot for both topic hints and reviewed corrections."""
    mode = str(packet.get("recall_mode", ""))
    corrections_only = mode == "sqlite_like_intent_focused"
    if (not (corrections_only or mode.startswith("sqlite_fts5") or mode in
             {"sqlite_adaptive_bounded", "sqlite_like_fallback", "sqlite_like_terms_fallback", "sqlite_like_terms_focused"})
            or packet.get("temporal_scope", {}).get("status") not in (None, "not_requested")
            or any(packet.get(key) for key in ("query_clarification", "event_collection", "named_collection"))
            or packet.get("record_time_filter", {}).get("applied") or packet.get("metadata_incomplete")):
        return None
    index = load_index(path, principal)
    if index and corrections_only:
        # A focused match permits qualifying visible words, never a new topic.
        return {**index, "windows": []} if index.get("corrections") else None
    return index


def load_index(path, principal, *, strict_corrections=False):
    """Check immutable catalog identity. Every use of a passage still requires live ACLs."""
    try:
        path = Path(path)
        with path.open("rb") as stream:
            data = stream.read(MAX_INDEX_BYTES + 1)
        if len(data) > MAX_INDEX_BYTES or path.name != f"reviewed-topics-{hashlib.sha256(data).hexdigest()}.json":
            return None
        index = json.loads(data)
        if index["schema"] != SCHEMA or index["principal"] != principal or not isinstance(index["windows"], list):
            return None
        if "corrections" in index:
            review = index["corrections"]
            if not matches_review_scope(index, review) or not isinstance(review.get("pairs"), list):
                # A bad supplement cannot switch rooms or suppress otherwise valid topics.
                if strict_corrections:
                    return None
                del index["corrections"]
        return index
    except (OSError, ValueError, TypeError, KeyError):
        return None


def lookup(path, db_path, principal, query, packet, originals):
    index = load_for_brief(path, principal, packet)
    return topic_hint(index, db_path, principal, query, originals)


def topic_hint(index, db_path, principal, query, originals):
    """Recheck live access before returning a secondary topic hint."""
    if not index or index.get("principal") != principal:
        return None
    try:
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


def _checked_passage(conn, principal, scope, point):
    pos, record_id, digest, offset, size = point
    if (not all(type(i) is int and i >= 0 for i in (pos, offset, size))
            or not 1 <= size <= 240 or not isinstance(record_id, str) or not 1 <= len(record_id) <= 256):
        raise ValueError("invalid reviewed passage")
    rows = conn.execute(
        "SELECT r.id,r.record_id,r.content_sha256,r.role,r.source_ref,r.conflict_group_id,"
        "(SELECT count(*) FROM records_v1_branch_memberships m WHERE m.record_rowid=r.id) AS memberships "
        + BRANCH_ROWS + " AND b.position=?", (*scope, pos)).fetchall()
    if len(rows) != 1:
        raise ValueError("ambiguous reviewed passage")
    row = rows[0]
    if (row["record_id"] != record_id or row["content_sha256"] != digest or row["memberships"] != 1
            or row["conflict_group_id"] or row["role"] not in ("user", "assistant")
            or _content_phase(scope[2], row["source_ref"]) not in (None, "final_answer")
            or not can_read_record(conn, principal, row["id"])):
        raise ValueError("reviewed passage unavailable")
    body = conn.execute("SELECT content FROM records_v1 WHERE id=?", (row["id"],)).fetchone()[0]
    if hashlib.sha256(body.encode()).hexdigest() != digest or offset + size > len(body):
        raise ValueError("reviewed passage changed")
    return body, row["role"]


def _expand_near(point, body):
    # Leave room on both sides for the actual speaker's intent and negation.
    _, rid, digest, start, size = point
    offset = max(0, start + size - 240, min(start - 60, len(body) - 240))
    return dict(record_id=rid, expected_content_sha256=digest, offset=offset, length=min(240, len(body) - offset))


def _in_order(before, after):
    return (before[0], before[3] + before[4]) <= (after[0], after[3])


def reviewed_reading_pair(index, db_path, principal, pointer):
    """Reopen one reviewed change from a vector hit, within its original branch."""
    review = index.get("corrections")
    if not review or index.get("principal") != principal or not matches_review_scope(index, review):
        return None
    lo, hi = pointer["offset"], pointer["offset"] + pointer["length"]
    hits = [(a, b) for a, b in review["pairs"] if a[1] == pointer["record_id"]
            and a[3] < hi and lo < a[3] + a[4]]
    if len(hits) != 1:
        return None
    before, after = hits[0]
    if (before[2] != pointer["expected_content_sha256"] or not _in_order(before, after)
            or not lo <= before[3] < before[3] + before[4] <= hi):
        return None
    scope = review["branch"], review["room"], review["source"]
    with closing(_connect_readonly(db_path)) as conn:
        conn.execute("BEGIN")
        if branch_fingerprint(conn, scope) != review["branch_sha256"]:
            return None
        out = []
        for point in (before, after):
            body, role = _checked_passage(conn, principal, scope, point)
            out.append((role, _expand_near(point, body), point[3]))
        return out


def literal_key(phrase):
    if 6 <= len(phrase) <= 48 and sum(ch.isalnum() for ch in phrase) >= 6:
        return hashlib.sha256(phrase.encode()).hexdigest()
    return None


def quoted_pair_hint(index, db_path, principal, query, originals):
    """Recover a uniquely quoted pair omitted by raw ranking. Never store the quote in the index."""
    if (not index or index.get("principal") != principal or not index.get("windows")
            or not index.get("corrections") or not 6 <= len(query) <= 256):
        return None
    try:
        review = index["corrections"]
        if not review.get("literal_keys") or not _ordinary_plan(query):
            return None
        # Compare only widths present in this review. Unrelated queries need no source reads.
        by_size = {}
        matches = []
        for (before, after), key in zip(review["pairs"], review["literal_keys"], strict=True):
            size = before[4]
            if not key or not 6 <= size <= min(len(query), 48):
                continue
            if size not in by_size:
                by_size[size] = {literal_key(query[i:i+size]) for i in range(len(query) - size + 1)}
            if key in by_size[size]:
                matches.append((before, after, key))
        if len(matches) != 1:
            return None
        before, after, key = matches[0]
        if not _in_order(before, after):
            return None
        scope = (review["branch"], review["room"], review["source"])
        with closing(_connect_readonly(db_path)) as conn:
            conn.execute("BEGIN")
            if branch_fingerprint(conn, scope) != review["branch_sha256"]:
                return None
            original, speaker = _checked_passage(conn, principal, scope, before)
            phrase = original[before[3]:before[3]+before[4]]
            if (literal_key(phrase) != key or phrase not in query
                    or any(phrase in row["content"] or row["record_id"] == before[1] for row in originals)):
                return None
            reply, respondent = _checked_passage(conn, principal, scope, after)
            return {"topic": "原话与后续说法（需对照）", "source_kind": scope[2], "originals": [
                {"role": speaker, "expand": _expand_near(before, original)},
                {"role": respondent, "expand": _expand_near(after, reply)}]}
    except (OSError, ValueError, TypeError, KeyError, IndexError, OverflowError, sqlite3.Error):
        return None


def correction_pointers(index, db_path, principal, packet):
    """A reviewed pair qualifies only its exact earlier passage, not the whole message."""
    if not index or index.get("principal") != principal or not index.get("corrections"):
        return {}
    try:
        review = index["corrections"]
        scope = (review["branch"], review["room"], review["source"])
        visible = {p["record_id"]: p for p in packet["memories"]}
        selected = []
        for before, after in review["pairs"]:
            _, rid, digest, start, size = before
            preview = visible.get(rid)
            if (not preview or preview.get("conflict_group_id") or preview["content_sha256"] != digest
                    or preview["source_kind"] != scope[2]
                    or not preview["preview_start"] <= start < start + size <= preview["preview_end"]):
                continue
            if not _in_order(before, after):
                return {}
            selected.append((before, after))
        if not selected:
            return {}
        result = {}
        with closing(_connect_readonly(db_path)) as conn:
            conn.execute("BEGIN")
            if branch_fingerprint(conn, scope) != review["branch_sha256"]:
                return {}
            for before, after in sorted(selected, key=lambda pair: (pair[1][0], pair[1][3])):
                original, _ = _checked_passage(conn, principal, scope, before)
                body, _ = _checked_passage(conn, principal, scope, after)
                item = visible[before[1]]
                if original[item["preview_start"]:item["preview_end"]] != item["content_preview"]:
                    return {}
                # No detour when the same preview already includes the actual reply.
                if before[0] == after[0] and after[3] + after[4] <= item["preview_end"]:
                    continue
                pointer = _expand_near(after, body)
                links = result.setdefault(before[1], [])
                if pointer not in links:
                    links.append(pointer)
        return result
    except (OSError, ValueError, TypeError, KeyError, IndexError, OverflowError, sqlite3.Error):
        return {}
