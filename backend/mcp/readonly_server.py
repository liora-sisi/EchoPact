"""Dependency-free, local-only MCP gateway for Echo Pact recall.

The server speaks MCP over newline-delimited JSON-RPC on stdin/stdout.  It
publishes only read-only tools, fixes identity at process startup, opens SQLite
with ``mode=ro`` and refuses schema drift instead of running migrations.
"""

from __future__ import annotations

import copy
from datetime import datetime, timedelta, timezone
import json
import os
import sqlite3
import sys
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional

from backend.mcp.recall_packets import (
    MAX_RECORD_JSON_BYTES,
    MAX_RECORD_ID_CHARS,
    _fits_brief,
    add_correction_pointers,
    brief_result,
    content_hash,
    json_bytes,
    record_page,
    tool_result,
)
from backend.memory.adaptive_recall import adaptive_recall
from backend.mcp.phrase_hints import add_phrase_hints
from backend.mcp.speaker_trace import add_speaker_trace
from backend.mcp.story_trail import add_story_trail
from backend.memory.event_timeline import (
    CHENGDU_TIMEZONE_NAME,
    query_uses_relative_time,
)
from backend.memory.identity import IdentityError, can_read_record, visible_coverage
from backend.memory.records_v1 import _connect_readonly
from backend.memory import linked_reply, reviewed_topics
from backend.memory.speech_query_rescue import SpeechQueryRescuePolicy


_CHENGDU_TIMEZONE = timezone(timedelta(hours=8), CHENGDU_TIMEZONE_NAME)


LATEST_PROTOCOL_VERSION = "2025-11-25"
SUPPORTED_PROTOCOL_VERSIONS = {
    LATEST_PROTOCOL_VERSION,
    "2025-06-18",
    "2025-03-26",
    "2024-11-05",
    "2024-10-07",
}
SERVER_VERSION = "0.2.0"
MAX_QUERY_CHARS = 2_000
MAX_RESULT_LIMIT = 10
MAX_CONTENT_CHARS = 4_000

SERVER_INSTRUCTIONS = (
    "Echo Pact is a read-only external memory fallback, not a replacement for "
    "the current conversation. Prefer reliable in-context information. Call "
    "recall_context when the current context or reliable memory is insufficient "
    "for a user-specific past event, prior conversation, exact wording, date, "
    "decision, shared history, or the origin of a past artifact. Before saying "
    "you do not remember, answering from a vague impression, or asking the user "
    "for a hint, call recall_context once when the archive could help. A mention "
    "of a past image, drawing, photo, song, gift, or other artifact is still a "
    "memory question unless the user explicitly asks to create or edit content. "
    "Pass only the semantic memory question in query. Do not copy tool-use "
    "instructions, call-count rules, answer formatting, or evidence-reporting "
    "boilerplate into the search text. Preserve the question speaker's first/"
    "second-person relationship direction; do not rewrite I/you roles into the "
    "assistant narrator's perspective. For a relative time phrase, provide a "
    "reliable timezone-aware as_of when available; otherwise the local gateway "
    "anchors it to its Asia/Shanghai server clock. "
    "To find old wording containing a date, use 找原话：“…” with an exact excerpt. "
    "Keep any requested message date outside the quotation. Never drop a date to rescue a miss. "
    "For an explicitly plural history question, use event_collection when "
    "present: distinguish completed occurrences from plans and retellings, "
    "and describe event_count_lower_bound as at least rather than an exact total. "
    "For a plural inventory question about named things, use named_collection "
    "when present: keep confirmed items separate from candidates and excluded "
    "relationship evidence, deduplicate retellings, and describe the count as "
    "a lower bound rather than a proven exhaustive total. "
    "When query_clarification says the topic is missing, ask for one literal "
    "clue instead of guessing which past event the speaker meant. When its "
    "reason is calendar_scope_unresolved, ask for one explicit calendar date "
    "with its year; no search was performed, so do not claim records are absent. Archived "
    "evaluations, jokes, or possible sarcasm are evidence of what was written, "
    "not an automatic ruling about tone, intent, or truth; quote the evidence "
    "and leave an unsupported interpretation open. An image placeholder proves "
    "only that a non-text item existed. Never claim to see or describe image "
    "content that the archive does not contain. "
    "When source_provenance is present, keep ChatGPT and Codex source channels "
    "visible. Members of one exact cross-source mirror group are one support "
    "unit, not independent corroboration. A mirror candidate does not by itself "
    "prove real-world event identity or truth, and ungrouped semantic similarity "
    "must not be auto-merged. The result limit counts distinct support units; "
    "source_provenance keeps metadata for compacted mirror counterparts. Archive "
    "coverage continues to count immutable raw records. "
    "Do not call merely because a past topic is mentioned when the current "
    "conversation already supports the answer. Use memory_coverage to check what "
    "the archive can honestly support. Treat verified, authority, "
    "source_cutoff_at, coverage_gap and conflict metadata as evidence boundaries. "
    "Never present unverified archive text as a user-confirmed fact. The server "
    "cannot write, delete, migrate or change identity; it returns only records "
    "visible to its fixed startup agent. Start retrieval with detail='brief' "
    "to receive a bounded candidate list. Previews are not generated summaries "
    "or complete evidence. If an item has possible_corrections, expand those pointers "
    "as well before relying on the earlier wording. Check who spoke each line. "
    "A role identifies the message sender, not the author of quoted or relayed words. "
    "Read speaker_trace groups in source order via expand_record. Cues are wording hints only. "
    "Separate who proposed, agreed, delegated, decided, acted or later objected. "
    "Do not attribute an assistant's choice to the user on the strength of assent, a handoff or a retelling. "
    "Leave unsupported roles and who was first unresolved. "
    "A reply may dispute the preview. The list is not exhaustive. "
    "An optional reviewed_topic is a secondary search hint. "
    "Optional reading_candidates can be pointers without previews. Expand relevant ones and any "
    "possible_correction before use. A wording match cannot settle who, whether or how often. "
    "phrase_hints are partial matches after an empty search. Expand and verify them separately. "
    "Never claim the full phrase matched or infer a missing detail. "
    "Use originals[].expand as expand_record arguments before drawing conclusions; "
    "the independently ranked memories remain available. Use expand_record with the selected record_id and "
    "expected_content_sha256 to read that exact original, following next_offset "
    "only when needed. Never re-search to stand in for an exact expansion. "
    "For split replies, same_turn lists visible parts in reading order. Open missing parts "
    "only if relevant, once per ID. Check the original speaker, any later correction and whether "
    "the passage actually answers the question. A sequence alone does not establish a cause. "
    "Use detail='full' for the existing audit view when omitted context, "
    "timeline, conflict or collection details matter. A brief with "
    "metadata_incomplete requires the full audit view before interpretation."
)


TOOLS = (
    {
        "name": "recall_context",
        "title": "Recall Echo Pact context",
        "description": (
            "Search the fixed agent's visible Echo Pact evidence when current "
            "conversation context or reliable memory is insufficient for a "
            "user-specific past event, prior conversation, exact wording, date, "
            "decision, shared history, or a past artifact's origin. Before saying "
            "you do not remember or asking for a hint, call this read-only tool "
            "once if the archive could help, even when words such as image, "
            "drawing, photo, song, or gift appear, unless the user explicitly "
            "asks to create or edit. A casual callback to a shared past event can also "
            "qualify without an explicit search request when earlier details are needed. "
            "Skip incidental mentions, opt-outs and questions already answered in context. "
            "Results include source, branch, verification, "
            "cutoff, coverage, source_provenance for mixed ChatGPT/Codex "
            "evidence, optional Claim annotations, and a conservative "
            "multi-occurrence event_collection when the query explicitly asks "
            "for several related events, or named_collection when it asks for "
            "the count and names of a category of things. Prefer detail='brief' "
            "for an initial bounded list, then expand_record for exact original "
            "text. For a cross-room history, try '追一件事：' followed by a specific "
            "literal topic in brief mode. story_trail lists candidate mentions only. "
            "story_neighbors offers unverified similarities. Expand both sides before use. "
            "Optional reading_candidates are unverified local leads, sometimes without previews. "
            "Open a linked before_change and later_statement together. For day_contrast, "
            "unmatched_activities remain unresolved. Never infer a date or completion from a match. "
            "Expand selected originals and check the speaker and event before answering. "
            "For attribution, open speaker_trace groups together. Sending a quote, approving "
            "a proposal and making the decision are separate. Cues alone prove none of these. "
            "Open the cited originals before linking events or inferring changes. "
            "detail='full' retains the existing audit response."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": MAX_QUERY_CHARS,
                    "description": (
                        "Only the semantic natural-language memory question. "
                        "Exclude instructions about tool use, number of calls, "
                        "answer format, or evidence reporting. Preserve the "
                        "original question speaker's I/you direction."
                    ),
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": MAX_RESULT_LIMIT,
                    "default": 5,
                },
                "as_of": {
                    "type": "string",
                    "description": (
                        "Optional timezone-aware ISO-8601 reference instant. "
                        "It anchors relative phrases such as yesterday, last "
                        "Wednesday, or last month and also bounds knowledge "
                        "coverage. Never provide a timezone-naive value."
                    ),
                },
                "include_projection": {
                    "type": "boolean",
                    "default": True,
                    "description": "Attach visible Claim/conflict annotations.",
                },
                "detail": {
                    "type": "string",
                    "enum": ["full", "brief"],
                    "default": "full",
                    "description": "Prefer brief for discovery; full is the compatible audit view.",
                },
            },
            "required": ["query"],
            "additionalProperties": False,
        },
        "annotations": {
            "readOnlyHint": True,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": False,
        },
    },
    {
        "name": "expand_record",
        "title": "Read an exact Echo Pact original record",
        "description": (
            "Read one visible immutable original by record_id. Optional same_turn links "
            "identify related parts without adding their text. Pass its brief content_sha256 as "
            "expected_content_sha256; a changed original fails closed. Follow "
            "next_offset for another bounded page only if needed. Offsets count "
            "Unicode code points, not bytes. Rechecks visibility on every call."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "record_id": {"type": "string", "minLength": 1, "maxLength": MAX_RECORD_ID_CHARS},
                "expected_content_sha256": {
                    "type": "string", "pattern": "^[0-9a-f]{64}$",
                    "description": "Content fingerprint from brief or the previous page; required for nonzero offset.",
                },
                "offset": {"type": "integer", "minimum": 0, "default": 0},
                "length": {"type": "integer", "minimum": 1, "maximum": MAX_CONTENT_CHARS, "default": 2000},
                "include_event_time": {
                    "type": "boolean", "default": False,
                    "description": "Include the source-bound event clock for the whole record. A known clock has a [start, end) source span; check that it describes the event in question.",
                },
            },
            "required": ["record_id"],
            "additionalProperties": False,
        },
        "annotations": {
            "readOnlyHint": True,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": False,
        },
    },
    {
        "name": "memory_coverage",
        "title": "Inspect Echo Pact memory coverage",
        "description": (
            "Return the current agent's visible record count and honest "
            "verified/latest-imported cutoff metadata without returning chat text."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
        "annotations": {
            "readOnlyHint": True,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": False,
        },
    },
)


class GatewayConfigError(RuntimeError):
    """The fixed local gateway configuration is missing or unsafe."""


def _required_text(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return value.strip()


def _truncate_text(value: Any) -> Any:
    if not isinstance(value, str) or len(value) <= MAX_CONTENT_CHARS:
        return value
    return value[:MAX_CONTENT_CHARS] + "\n[Echo Pact: content truncated]"


def _bounded_result(result: Mapping[str, Any]) -> Dict[str, Any]:
    """Bound tool output while preserving provenance and coverage metadata."""

    bounded = copy.deepcopy(dict(result))

    def bound_memory(memory: Dict[str, Any]) -> None:
        original = memory.get("content")
        if isinstance(original, str):
            memory["content_chars"] = len(original)
            memory["content_truncated"] = len(original) > MAX_CONTENT_CHARS
            memory["content"] = _truncate_text(original)
        for claim in memory.get("claims", []):
            if "content" in claim:
                claim["content"] = _truncate_text(claim["content"])
        for field in (
            "conversation_context",
            "event_evidence",
            "supporting_phase_records",
        ):
            for context_record in memory.get(field, []):
                original = context_record.get("content")
                if isinstance(original, str):
                    context_record["content_chars"] = len(original)
                    context_record["content_truncated"] = (
                        len(original) > MAX_CONTENT_CHARS
                    )
                    context_record["content"] = _truncate_text(original)

    for memory in bounded.get("memories", []):
        bound_memory(memory)
    temporal_scope = bounded.get("temporal_scope")
    if isinstance(temporal_scope, dict):
        for memory in temporal_scope.get("outside_scope_retellings", []):
            bound_memory(memory)
    return bounded


@dataclass(frozen=True)
class ReadonlyGateway:
    db_path: str
    agent_id: str
    speech_query_policy: Optional[SpeechQueryRescuePolicy] = None
    reviewed_topic_index: Optional[str] = None

    @classmethod
    def from_environment(cls) -> "ReadonlyGateway":
        db_path = os.getenv("ECHO_PACT_MCP_DB_PATH", "").strip()
        agent_id = os.getenv("ECHO_PACT_MCP_AGENT_ID", "").strip()
        if not db_path:
            raise GatewayConfigError("ECHO_PACT_MCP_DB_PATH is not configured")
        if not agent_id:
            raise GatewayConfigError("ECHO_PACT_MCP_AGENT_ID is not configured")
        return cls(db_path=db_path, agent_id=agent_id, reviewed_topic_index=reviewed_topics.configured_index())

    def coverage(self) -> Dict[str, Any]:
        conn = _connect_readonly(self.db_path)
        try:
            coverage = visible_coverage(conn, self.agent_id)
            visible_count = coverage.pop("_visible_record_count")
            return {
                "schema_version": "echo-pact-mcp-coverage-v1",
                "agent_id": self.agent_id,
                "visible_record_count": visible_count,
                **coverage,
            }
        finally:
            conn.close()

    def validate(self) -> None:
        self.coverage()

    def recall(self, arguments: Mapping[str, Any], *, manual=True) -> Dict[str, Any]:
        allowed = {"query", "limit", "as_of", "include_projection", "detail"}
        unknown = sorted(set(arguments) - allowed)
        if unknown:
            raise ValueError("unknown arguments: " + ", ".join(unknown))
        query = _required_text(arguments.get("query"), "query")
        if len(query) > MAX_QUERY_CHARS:
            raise ValueError(f"query must not exceed {MAX_QUERY_CHARS} characters")
        limit = arguments.get("limit", 5)
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise ValueError("limit must be an integer")
        if not 1 <= limit <= MAX_RESULT_LIMIT:
            raise ValueError(f"limit must be between 1 and {MAX_RESULT_LIMIT}")
        as_of = arguments.get("as_of")
        reference_time_source = "caller_as_of" if as_of is not None else None
        if as_of is None and query_uses_relative_time(query):
            as_of = datetime.now(_CHENGDU_TIMEZONE).isoformat()
            reference_time_source = "mcp_server_clock"
        include_projection = arguments.get("include_projection", True)
        if not isinstance(include_projection, bool):
            raise ValueError("include_projection must be a boolean")
        detail = arguments.get("detail", "full")
        if detail not in ("full", "brief"):
            raise ValueError("detail must be full or brief")

        result = adaptive_recall(
            query,
            agent_id=self.agent_id,
            limit=limit,
            as_of=as_of,
            db_path=self.db_path,
            read_only=True,
            include_projection=include_projection,
            reference_time_source=reference_time_source,
            speech_query_policy=self.speech_query_policy,
        )
        if detail == "full":
            packet = _bounded_result(result)
            if manual:
                add_speaker_trace(packet, result, query, self)
            return packet
        packet = brief_result(result)
        quoted = result.get("temporal_scope", {}).get("quoted_wording")
        followup = index = None
        if self.reviewed_topic_index and as_of is None:
            index = reviewed_topics.load_for_brief(self.reviewed_topic_index, self.agent_id, packet)
            hint = None if quoted else reviewed_topics.topic_hint(
                index, self.db_path, self.agent_id, query, result.get("memories") or [])
            if hint:
                followup = hint.pop("followup", None)
            if hint and _fits_brief({**packet, "reviewed_topic": hint}):
                packet["reviewed_topic"] = hint
        add_correction_pointers(packet, result)
        # A follow-up must never displace the original hint or its correction links.
        if followup and "reviewed_topic" in packet:
            pointers = packet["reviewed_topic"]["originals"]
            pointers.append(followup)
            if not _fits_brief(packet):
                pointers.pop()
        linked = reviewed_topics.correction_pointers(index, self.db_path, self.agent_id, packet)
        for item in packet["memories"]:
            additions = linked.get(item["record_id"])
            if not additions:
                continue
            previous = item.get("possible_corrections", [])
            ids = {p["record_id"] for p in previous}
            combined = previous + [p for p in additions if p["record_id"] not in ids]
            if len(combined) > 2:
                continue
            # The whole reviewed group must fit without dropping any existing result.
            item["possible_corrections"] = combined
            if not _fits_brief(packet):
                if previous:
                    item["possible_corrections"] = previous
                else:
                    del item["possible_corrections"]
        if not quoted and not linked and "reviewed_topic" not in packet:
            pair = reviewed_topics.quoted_pair_hint(index, self.db_path, self.agent_id, query,
                                                   result.get("memories") or [])
            if pair and _fits_brief({**packet, "reviewed_topic": pair}):
                packet["reviewed_topic"] = pair
        if manual and as_of is None and not quoted:
            if not result.get("memories") and not result.get("event_recall"):
                add_phrase_hints(packet, query, self.db_path, self.agent_id, limit)
            add_story_trail(packet, query, self.db_path, self.agent_id, limit)
        # Preserve existing corrections and story budgets before adding optional replies.
        add_correction_pointers(packet, result, replies=True)
        if manual:
            add_speaker_trace(packet, result, query, self)
        return packet

    def expand(self, arguments: Mapping[str, Any], *, with_links=False) -> Dict[str, Any]:
        if set(arguments) - {"record_id", "expected_content_sha256", "offset", "length", "include_event_time"}:
            raise ValueError("unknown expand_record arguments")
        include_event_time = arguments.get("include_event_time", False)
        if type(include_event_time) is not bool:
            raise ValueError("include_event_time must be a boolean")
        record_id = _required_text(arguments.get("record_id"), "record_id")
        if len(record_id) > MAX_RECORD_ID_CHARS or json_bytes(record_id) > 512:
            raise ValueError("record_id exceeds its size limit")
        offset, length = arguments.get("offset", 0), arguments.get("length", 2000)
        if type(offset) is not int or not 0 <= offset <= 2**63 - 1:
            raise ValueError("offset must be a non-negative bounded integer")
        if type(length) is not int or not 1 <= length <= MAX_CONTENT_CHARS:
            raise ValueError(f"length must be between 1 and {MAX_CONTENT_CHARS}")
        expected = arguments.get("expected_content_sha256")
        if expected is not None and (
            not isinstance(expected, str) or len(expected) != 64
            or any(char not in "0123456789abcdef" for char in expected)
        ):
            raise ValueError("expected_content_sha256 must be a lowercase SHA-256 fingerprint")
        if offset and expected is None:
            raise ValueError("nonzero offset requires expected_content_sha256")

        conn = _connect_readonly(self.db_path)
        try:
            # One read snapshot for lookup, ACL replay and original. No migration,
            # writable cache or duplicated permission logic is involved.
            conn.execute("BEGIN")
            row = conn.execute("SELECT id FROM records_v1 WHERE record_id = ?", (record_id,)).fetchone()
            if row is None or not can_read_record(conn, self.agent_id, row["id"]):
                raise ValueError("record unavailable")
            record = dict(conn.execute("SELECT * FROM records_v1 WHERE id = ?", (row["id"],)).fetchone())
            if expected is not None and content_hash(record["content"]) != expected:
                raise ValueError("record fingerprint changed; obtain a fresh preview")
            page = record_page(record, offset=offset, length=length, include_event_time=include_event_time)
            if with_links and expected:
                try:
                    links = linked_reply.related_parts(conn, self, dict(record_id=record_id,
                                                                       expected_content_sha256=expected))
                    if (links and all(0 < len(link["expand"]["record_id"]) <= MAX_RECORD_ID_CHARS
                                      and json_bytes(link["expand"]["record_id"]) <= 512 for link in links)
                            and json_bytes({**page, "same_turn": links}) <= MAX_RECORD_JSON_BYTES):
                        page["same_turn"] = links
                except (ValueError, KeyError, TypeError, IndexError, sqlite3.Error):
                    pass  # Preserve the independently verified page when links are unavailable.
            return page
        except IdentityError:
            # Disabled identity, hidden row and absent row reveal no existence.
            raise ValueError("record unavailable") from None
        finally:
            conn.close()


def tool_definitions(*, local_reading=False) -> list[Dict[str, Any]]:
    tools = [copy.deepcopy(tool) for tool in TOOLS]
    if local_reading:
        recall = next(tool for tool in tools if tool["name"] == "recall_context")
        recall["inputSchema"]["properties"]["include_related"] = {
            "type": "boolean",
            "description": (
                "Local brief only. Omit for automatic lookup. After opening the cited originals, "
                "set true with the same query if more leads are needed. False skips the supplement. "
                "This cannot broaden access, source or date limits."
            ),
        }
    return tools


def _tool_result(payload: Mapping[str, Any], *, is_error: bool = False) -> Dict[str, Any]:
    return tool_result(payload, is_error=is_error)


def _safe_error(message: str) -> Dict[str, Any]:
    return _tool_result({"error": message}, is_error=True)


class StdioMcpServer:
    def __init__(self, gateway: ReadonlyGateway):
        self.gateway = gateway
        self.reading_index = None
        index = os.getenv("ECHO_PACT_MCP_PASSAGE_INDEX")
        model = os.getenv("ECHO_PACT_MCP_MODEL_DIRECTORY")
        if index and model:
            from .everyday_recall import ManualReadingIndex
            self.reading_index = ManualReadingIndex(gateway, index, model)

    def handle(self, message: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
        request_id = message.get("id")
        method = message.get("method")
        if not isinstance(method, str):
            return self._error(request_id, -32600, "Invalid Request")

        # Notifications never receive a JSON-RPC response.
        if request_id is None:
            return None

        try:
            if method == "initialize":
                params = message.get("params") or {}
                requested = params.get("protocolVersion")
                protocol = (
                    requested
                    if requested in SUPPORTED_PROTOCOL_VERSIONS
                    else LATEST_PROTOCOL_VERSION
                )
                self.gateway.validate()
                result = {
                    "protocolVersion": protocol,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {
                        "name": "echo-pact-readonly",
                        "title": "Echo Pact Read-only Memory",
                        "version": SERVER_VERSION,
                    },
                    "instructions": SERVER_INSTRUCTIONS,
                }
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                result = {"tools": tool_definitions(local_reading=self.reading_index is not None)}
            elif method == "tools/call":
                params = message.get("params") or {}
                name = params.get("name")
                arguments = params.get("arguments") or {}
                if not isinstance(arguments, Mapping):
                    raise ValueError("tool arguments must be an object")
                if name == "recall_context":
                    # Keep the local preference out of the baseline gateway and
                    # other transports. Neither the query nor the limit changes.
                    related = None
                    if self.reading_index is not None and "include_related" in arguments:
                        arguments = dict(arguments)
                        related = arguments.pop("include_related")
                        if type(related) is not bool or arguments.get("detail") != "brief":
                            raise ValueError("include_related requires a boolean and brief detail")
                    packet = self.gateway.recall(arguments)
                    if self.reading_index is not None and arguments.get("detail") == "brief" and related is not False:
                        # The optional reading guide must not crowd out a vector hit or a linked correction.
                        trace = packet.pop("speaker_trace", None)
                        self.reading_index.supplement(packet, arguments, more=related is True, trace=trace)
                        if trace and _fits_brief({**packet, "speaker_trace": trace}):
                            packet["speaker_trace"] = trace
                    result = _tool_result(packet)
                elif name == "expand_record":
                    result = _tool_result(self.gateway.expand(arguments, with_links=True))
                elif name == "memory_coverage":
                    if arguments:
                        raise ValueError("memory_coverage accepts no arguments")
                    result = _tool_result(self.gateway.coverage())
                else:
                    raise ValueError("unknown tool")
            else:
                return self._error(request_id, -32601, "Method not found")
            return {"jsonrpc": "2.0", "id": request_id, "result": result}
        except ValueError as exc:
            if method == "tools/call":
                return {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "result": _safe_error(str(exc)),
                }
            return self._error(request_id, -32602, "Invalid params")
        except Exception as exc:
            # stderr is local diagnostics only; arguments, record text and
            # credentials are deliberately never logged.
            print(
                f"Echo Pact MCP {method} failed: {type(exc).__name__}",
                file=sys.stderr,
                flush=True,
            )
            if method == "tools/call":
                return {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "result": _safe_error("Echo Pact read-only operation failed"),
                }
            return self._error(request_id, -32603, "Internal error")

    @staticmethod
    def _error(request_id: Any, code: int, message: str) -> Dict[str, Any]:
        return {
            "jsonrpc": "2.0",
            "id": request_id,
            "error": {"code": code, "message": message},
        }

    def run(self) -> int:
        for raw_line in sys.stdin.buffer:
            line = raw_line.strip()
            if not line:
                continue
            try:
                message = json.loads(line.decode("utf-8"))
                if not isinstance(message, Mapping):
                    raise ValueError
                response = self.handle(message)
            except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
                response = self._error(None, -32700, "Parse error")
            if response is not None:
                sys.stdout.write(
                    json.dumps(response, ensure_ascii=False, separators=(",", ":"))
                    + "\n"
                )
                sys.stdout.flush()
        return 0


def main() -> int:
    # MCP stdio is UTF-8 regardless of the Windows console code page.  Without
    # this, non-ASCII memory text can be encoded as the local ANSI code page and
    # fail in clients that correctly decode protocol messages as UTF-8.
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="strict")
    try:
        gateway = ReadonlyGateway.from_environment()
    except GatewayConfigError as exc:
        print(f"Echo Pact MCP configuration error: {exc}", file=sys.stderr)
        return 2
    return StdioMcpServer(gateway).run()


if __name__ == "__main__":
    raise SystemExit(main())
