"""One optional, visibility-scoped FTS lookup for an empty manual brief."""
from contextlib import closing
import re
import sqlite3

from backend.memory.identity import visible_record_rowids_query
from backend.memory.query_caretaker import eligibility
from backend.memory.records_v1 import _connect_readonly
from backend.memory.reviewed_topics import _ordinary_plan
from .recall_packets import _brief_memory, _fits_brief


def add_phrase_hints(packet, query, db_path, agent_id, limit):
    """Never change the primary evidence, its ordering or its reported count."""
    if (packet["memories"] or packet["omitted"]["memory_count"] or "reviewed_topic" in packet
            or any(packet.get(k) for k in ("query_clarification", "event_collection", "named_collection"))
            or packet.get("temporal_scope", {}).get("status") != "not_requested"
            or not re.fullmatch(r"[\u3400-\u9fff]{4,10}", query)
            or re.search(r"[不没别未无非勿否谁我你他她它们第最昨今明年月日周哪几吗]|以前|后来|上次|记得|原话|取消|改成", query)
            or not _ordinary_plan(query) or eligibility(query, None) != "eligible"):
        return
    # Keep all but one edge character. Neither a general fuzzy search nor a
    # second pass of the natural-language planner is appropriate here.
    terms = tuple(dict.fromkeys((query[1:], query[:-1])))
    expression = " OR ".join(f'"{term}"' for term in terms)
    try:
        with closing(_connect_readonly(db_path)) as conn:
            conn.execute("BEGIN")
            scope, params = visible_record_rowids_query(conn, agent_id)
            rows = conn.execute(f"""
                SELECT r.record_id, r.role, r.created_at, r.source_kind, r.source_ref,
                       r.content, r.verified, r.authority, r.conflict_group_id
                FROM records_v1_fts JOIN records_v1 r ON r.id=records_v1_fts.rowid
                WHERE records_v1_fts MATCH ? AND r.id IN ({scope})
                AND r.role IN ('user','assistant') AND r.conflict_group_id IS NULL
                ORDER BY bm25(records_v1_fts), r.id LIMIT 13
            """, [expression, *params]).fetchall()
    except sqlite3.OperationalError:
        # The optional trigram index may not be available. No LIKE scan.
        return
    if len(rows) > 12:
        return  # A common fragment is insufficient to suggest a near match.
    hints, seen = [], set()
    for row in rows:
        content = row["content"]
        match = next((t for t in terms if t in content), None)
        if not match or query in content:
            continue
        item = _brief_memory(dict(row), set())
        if not item or item["content_sha256"] in seen:
            continue
        seen.add(item["content_sha256"])
        offset = max(0, content.index(match) - 32)
        hints.append(dict(matched_fragment=match, role=item["role"], source_channel=item["source_channel"],
                          content_phase=item["content_phase"], created_at=item["created_at"],
                          preview=content[offset:offset + 88],
                          expand=dict(record_id=item["record_id"], expected_content_sha256=item["content_sha256"],
                                      offset=offset, length=88)))
        if len(hints) >= min(3, limit):
            break
    if hints:
        extra = dict(status="partial_match_only", primary_count=0, candidates=hints)
        if _fits_brief({**packet, "phrase_hints": extra}):
            packet["phrase_hints"] = extra
