"""Bounded, deterministic evidence previews; never generated summaries.

The full recall contract remains the audit view. Brief is an explicit allowlist,
so new debug/timeline fields cannot silently grow the assistant's context again.
Offsets are Python/Unicode code points, hashes cover the original UTF-8 text.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from typing import Any, Mapping

from backend.memory.event_timeline import calendar_quote, day_overview, explicit_event_clock
from backend.memory.quote_window import query_cues, quote_start, starts_correction
from backend.memory.records_v1 import _content_phase
from backend.memory.source_provenance import source_channel_for_kind
from backend.memory.summary_correction_cues import reply_replaces_preview


BRIEF_PREVIEW_CHARS = 120
MAX_BRIEF_JSON_BYTES = 12_000
MAX_BRIEF_MCP_RESULT_BYTES = 28_000
MAX_RECORD_JSON_BYTES = 16_000
MAX_RECORD_ID_CHARS = 256


def json_text(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def json_bytes(value: Any) -> int:
    return len(json_text(value).encode("utf-8"))


def tool_result(payload: Mapping[str, Any], *, is_error: bool = False) -> dict:
    structured = dict(payload)
    return {
        "content": [{"type": "text", "text": json_text(structured)}],
        "structuredContent": structured,
        "isError": is_error,
    }


def content_hash(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def _fields(source: Mapping, names: tuple[str, ...], *, budget: int = 1_200,
            field_budget: int = 512) -> dict:
    """Never silently shorten a provenance value into a different identifier."""
    result: dict = {}
    omitted = []
    for name in names:
        if name not in source:
            continue
        value = source[name]
        if not isinstance(value, (str, int, float, bool, type(None))):
            omitted.append(name)
            continue
        try:
            fits = json_bytes(value) <= field_budget and json_bytes({**result, name: value}) <= budget
        except (ValueError, UnicodeError):
            fits = False
        if fits:
            result[name] = value
        else:
            omitted.append(name)
    if omitted:
        result["fields_omitted"] = omitted
    return result


RECORD_FIELDS = (
    "record_id", "source_kind", "role", "created_at", "verified", "authority",
    "source_cutoff_at", "conflict_group_id", "conversation_id", "message_id",
    "branch_id", "source_ref",
)
BRIEF_RECORD_FIELDS = (
    "record_id", "source_kind", "role", "created_at", "verified", "authority",
    "source_cutoff_at", "conflict_group_id", "confidence",
)


LOCATOR_FIELDS = ("record_id", "source_kind", "conversation_id", "message_id", "branch_id")


def record_metadata(record: Mapping) -> dict:
    result = _fields(record, RECORD_FIELDS, budget=3_000)
    if any(key in record and key not in result for key in LOCATOR_FIELDS):
        # Spend space on exact source coordinates before optional display fields.
        # Never slice or hash a room/message ID into a different identifier.
        ordered = LOCATOR_FIELDS + tuple(k for k in RECORD_FIELDS if k not in LOCATOR_FIELDS)
        result = _fields(record, ordered, budget=3_000, field_budget=3_000)
    if "verified" in result:
        result["verified"] = bool(result["verified"])
    result["source_channel"] = source_channel_for_kind(record.get("source_kind"))
    result["content_phase"] = _content_phase(record.get("source_kind"), record.get("source_ref"))
    return result


def has_locator(record: Mapping) -> bool:
    metadata = record_metadata(record)
    return all(isinstance(metadata.get(k), str) and metadata[k].strip()
               and metadata[k] == record[k] for k in LOCATOR_FIELDS)


def _preview(item, content, cues, width, phrase=None):
    hit = content.find(phrase) if phrase else -1
    if hit >= 0:
        margin = max(0, width - len(phrase)) // 2
        start = max(0, min(hit - margin, len(content) - width))
    else:
        start = quote_start(content, cues, width)
    preview = content[start:start + width]
    item.update(content_preview=preview, preview_start=start,
                preview_end=start + len(preview), content_truncated=len(preview) < len(content))


def _brief_memory(record: Mapping, cues, phrase=None) -> dict | None:
    record_id = record.get("record_id")
    # An unusable ID must not become a plausible-looking, unexpandable preview.
    if not isinstance(record_id, str) or not 1 <= len(record_id) <= MAX_RECORD_ID_CHARS:
        return None
    result = _fields(record, BRIEF_RECORD_FIELDS, budget=1_800)
    if "verified" in result:
        result["verified"] = bool(result["verified"])
    result["source_channel"] = source_channel_for_kind(record.get("source_kind"))
    result["content_phase"] = _content_phase(record.get("source_kind"), record.get("source_ref"))
    if result.get("record_id") != record_id:
        return None
    content = record.get("content")
    if not isinstance(content, str):
        return None
    result.update({
        "content_chars": len(content),
        "content_sha256": content_hash(content),
    })
    _preview(result, content, cues, BRIEF_PREVIEW_CHARS, phrase)
    for field in ("claims", "conversation_context", "event_evidence", "supporting_phase_records"):
        count = len(record.get(field) or [])
        if count:
            result[field + "_count"] = count
    return result


SECTION_FIELDS = {
    "coverage": (
        "coverage_gap", "coverage_status", "verified_knowledge_cutoff_at",
        "latest_imported_record_at", "requested_as_of",
        "contains_post_cutoff_unverified_recent_patch", "_visible_record_count",
    ),
    "temporal_scope": (
        "status", "used_for_record_filtering", "filter_start_at", "filter_end_at_exclusive",
        "resolved_on", "resolved_start_on", "resolved_end_on", "precision",
        "reference_at", "reference_source", "display_timezone", "month_inferred", "quoted_wording",
    ),
    "temporal_coverage": (
        "coverage_gap", "status", "requested_date", "latest_imported_record_at", "date_source",
    ),
    "query_clarification": ("status", "reason", "suggested_action"),
    "record_time_filter": ("applied", "start_at", "end_at_exclusive"),
    "event_collection": ("status", "event_count_lower_bound", "exhaustive"),
    "named_collection": ("status", "item_count_lower_bound", "exhaustive"),
}


def _fits_brief(packet: dict) -> bool:
    return (json_bytes(packet) <= MAX_BRIEF_JSON_BYTES
            and json_bytes(tool_result(packet)) <= MAX_BRIEF_MCP_RESULT_BYTES)


def _next_corrections(record, bounds, *, reply_preview=None):
    """Use only the visible neighbours already present in this recall, without a new search."""
    if (record.get("role") not in ("user", "assistant") or record.get("conflict_group_id")
            or _content_phase(record.get("source_kind"), record.get("source_ref")) not in (None, "final_answer")):
        return []
    positions = {m["branch_id"]: m["position"] for m in record.get("branch_memberships") or ()
                 if type(m.get("position")) is int}
    nearby = {}
    for row in record.get("conversation_context") or ():
        if any(not record.get(k) or record[k] != row.get(k) for k in ("source_kind", "conversation_id")):
            continue
        for m in row.get("branch_memberships") or ():
            branch, pos = m.get("branch_id"), m.get("position")
            if branch in positions and type(pos) is int and pos > positions[branch]:
                nearby.setdefault(pos - positions[branch], []).append((branch, row))
    pointers = []
    branch = None
    speaker = record["role"] if reply_preview is None else "user"
    for step in (1, 2):
        options = nearby.get(step, [])
        if len(options) != 1:
            break
        candidate_branch, row = options[0]
        if branch is not None and branch != candidate_branch:
            break
        branch = candidate_branch
        content, rid = row.get("content"), row.get("record_id")
        if (row.get("role") != speaker or row.get("conflict_group_id")
                or _content_phase(row.get("source_kind"), row.get("source_ref")) not in (None, "final_answer")
                or not isinstance(rid, str) or not 1 <= len(rid) <= MAX_RECORD_ID_CHARS or json_bytes(rid) > 512
                or not isinstance(content, str)):
            break
        if step == 1 and reply_preview is not None:
            if record["role"] != "assistant" or not reply_replaces_preview(reply_preview, content):
                break
        elif not starts_correction(content):
            break
        if bounds.get("applied"):
            try:
                start, end, stamp = (datetime.fromisoformat(value.replace("Z", "+00:00")) for value in
                                     (bounds["created_at_start"], bounds["created_at_end_exclusive"], row["created_at"]))
                if not start <= stamp < end:
                    break
            except (KeyError, ValueError, TypeError, AttributeError):
                break
        pointers.append({"record_id": rid, "expected_content_sha256": content_hash(content)})
    return pointers


def add_correction_pointers(packet, raw, *, replies=False):
    """Spend only space left after regular results and any reviewed topic."""
    records = {r["record_id"]: r for r in raw.get("memories") or ()}
    for item in packet["memories"]:
        if replies and (item.get("role") != "assistant" or item.get("possible_corrections")):
            continue
        links = _next_corrections(records[item["record_id"]], raw.get("record_time_filter") or {},
                                  reply_preview=item["content_preview"] if replies else None)
        if links:
            item["possible_corrections"] = links
            if not _fits_brief(packet):
                del item["possible_corrections"]


def brief_result(raw: Mapping[str, Any]) -> dict:
    """Project the RAW recall before any text truncation, then cap the whole packet."""
    records = raw.get("memories") or []
    packet = {
        "schema_version": "echo-pact-mcp-brief-v1",
        "detail": "brief",
        "recall_mode": _fields(raw, ("recall_mode",)).get("recall_mode"),
        "evidence_notice": (
            "Previews are candidates, not summaries or complete evidence. Expand selected IDs "
            "with expected_content_sha256 before quoting or concluding. created_at is message "
            "time, not event time. Counts are not exhaustive. Mirrors are one support unit. "
            "confidence is a heuristic, not probability. Full recall is the audit view for "
            "omitted context, conflicts and timelines."
        ),
        "limits": {"json_bytes": MAX_BRIEF_JSON_BYTES, "mcp_result_bytes": MAX_BRIEF_MCP_RESULT_BYTES},
        "memories": [],
        "omitted": {"memory_count": 0, "sections": []},
    }
    for name, fields in SECTION_FIELDS.items():
        value = raw.get(name)
        if isinstance(value, Mapping):
            packet[name] = _fields(value, fields, budget=900)

    temporal = raw.get("temporal_scope") or {}
    quoted = calendar_quote(raw.get("query")) if temporal.get("quoted_wording") else None
    phrase = quoted.phrase if quoted else None
    if not records and not quoted and temporal.get("used_for_record_filtering"):
        packet["time_word_hint"] = "已按日期查找。仅当想查含时间词的原句时，可改用「找原话：“完整片段”」。"
    retellings = temporal.get("outside_scope_retellings") or []
    if retellings:
        packet["temporal_scope"]["outside_scope_retellings_omitted"] = len(retellings)
    provenance = raw.get("source_provenance") or {}
    selection = provenance.get("selection") or {}
    packet["source_provenance"] = {
        **_fields(provenance, ("status", "source_group_count")),
        "mirror_group_count": len(provenance.get("exact_cross_source_mirror_groups") or []),
        "compacted_mirror_record_count": len(selection.get("compacted_mirror_record_ids") or []),
    }
    timeline = raw.get("event_timeline") or {}
    mentions = timeline.get("mentions") or []
    packet["event_timeline"] = {
        **_fields(timeline, ("status",)),
        "mentions_omitted": len(mentions),
        "conflict_or_correction_mentions_omitted": sum(
            bool(node.get("preserve_even_when_ordinary_limit_reached")) for node in mentions
        ),
    }
    # Report omitted sections without copying any of their possibly large bodies.
    packet["omitted"]["sections"] = [
        name for name in (
            "source_provenance", "event_timeline", "adaptive_recall", "recall_debug",
            "event_collection", "named_collection", "speech_query_rescue", "event_recall",
        ) if name in raw
    ]
    cues = query_cues(raw.get("query"))
    originals = []
    for record in records[:10]:
        item = _brief_memory(record, cues, phrase)
        if item is not None:
            packet["memories"].append(item)
            originals.append(record["content"])
    packet["omitted"]["memory_count"] = len(records) - len(packet["memories"])

    # Prefer keeping all IDs with smaller previews over losing support units.
    for preview_limit in (60, 0):
        if _fits_brief(packet):
            break
        for item, original in zip(packet["memories"], originals):
            _preview(item, original, cues, preview_limit, phrase)
    while not _fits_brief(packet) and packet["memories"]:
        packet["memories"].pop()
        packet["omitted"]["memory_count"] += 1
    # Each allowlisted section is bounded; fail closed if a future edit breaks
    # that invariant rather than returning a surprise unbounded packet.
    if not _fits_brief(packet):
        raise ValueError("brief metadata exceeds its output budget")
    packet["metadata_incomplete"] = any(
        isinstance(value, dict) and bool(value.get("fields_omitted"))
        for value in packet.values()
    ) or any(item.get("fields_omitted") for item in packet["memories"])
    # Reserve for the final flag in the actual bound as well.
    while not _fits_brief(packet) and packet["memories"]:
        packet["memories"].pop()
        packet["omitted"]["memory_count"] += 1
    if not _fits_brief(packet):
        raise ValueError("brief metadata exceeds its output budget")
    outline = day_overview(packet)
    if outline and _fits_brief({**packet, "day_overview": outline}):
        packet["day_overview"] = outline
    return packet


def record_page(record: Mapping, *, offset: int, length: int, include_event_time: bool = False) -> dict:
    content = record["content"]
    if offset > len(content):
        raise ValueError("offset exceeds record length")
    packet = {
        "schema_version": "echo-pact-mcp-record-page-v1",
        "record": record_metadata(record),
        "content_sha256": content_hash(content),
        "content_chars": len(content),
        "offset_unit": "unicode_code_points",
        "offset": offset,
        "content": content[offset:offset + length],
        "end_offset": min(offset + length, len(content)),
        "next_offset": None,
        "content_truncated": False,
        "evidence_notice": "Original text only; created_at is message time, not proof of event time.",
    }
    if include_event_time:
        packet["event_time"] = explicit_event_clock(content, include_source_span=True)
    while True:
        end = offset + len(packet["content"])
        packet["end_offset"] = end
        packet["next_offset"] = end if end < len(content) else None
        packet["content_truncated"] = offset > 0 or end < len(content)
        if json_bytes(packet) <= MAX_RECORD_JSON_BYTES:
            return packet
        if not packet["content"]:
            raise ValueError("record metadata exceeds its output budget")
        packet["content"] = packet["content"][:len(packet["content"]) // 2]
