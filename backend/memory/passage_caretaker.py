"""Offline shortlist rehearsal against the incremental passage index.

Preserve the entire lexical seed. Extra routes can spend spare card slots
only. Neither summaries nor alternate questions are evidence.
"""
from __future__ import annotations

from . import evidence_packet as codec
from . import evidence_selector as selection
from . import query_caretaker as planning
from . import linked_reply
from .reviewed_topics import _ordinary_plan
from .semantic_caretaker_pipeline import _seed
from .semantic_passages import PassageSearch, _STOP
from .semantic_shadow import SemanticError, file_digest
from .semantic_shortlist import ShortlistBridge
from .summary_window_trial import PROCESS_PHASES


def question_guard(query, as_of):
    guard = planning.assess_question(query, as_of)
    if guard["decision"] == "eligible" and (not _ordinary_plan(query) or _STOP.search(query)):
        return dict(guard, decision="constrained_question_original_only", reasons=["scoped_or_opt_out"])
    return guard


def _pointer(point):
    return {k: point[k] for k in ("record_id", "expected_content_sha256", "offset", "length")}


def _reopen(gateway, point, origin, rank):
    args = _pointer(point)
    if (not args["expected_content_sha256"] or type(args["length"]) is not int
            or not 1 <= args["length"] <= selection.MAX_EXCERPT_CHARS):
        raise SemanticError("invalid_pointer")
    page = gateway.expand(args)
    meta = selection._metadata(page["record"])
    if (len(page["content"]) != args["length"] or page["content_sha256"] != args["expected_content_sha256"]
            or meta["role"] not in ("assistant", "user") or meta.get("conflict_group_id")
            or origin == "summary" and (point["quote"] != page["content"] or point["role"] != meta["role"])):
        raise SemanticError("unsupported_pointer")
    return {**meta, "text": page["content"], "excerpt_start": args["offset"],
            "observed_content_sha256": page["content_sha256"], "observed_content_chars": page["content_chars"],
            "source_truncated": False, "retrieval_rank": rank, "window_origin": origin,
            "fingerprint_basis": "authoritative_full_record"}


def _append(bridge, seed, point, origin):
    rows = list(seed["local"].values())
    row = _reopen(bridge.base.gateway, point, origin, len(rows) + 1)
    start = row["excerpt_start"]
    if any(r["record_id"] == row["record_id"] and r["excerpt_start"] <= start
           and start + len(row["text"]) <= r["excerpt_start"] + len(r["text"]) for r in rows):
        return seed, "covered"
    proposed = _seed(seed, [*rows, row], total=seed["candidate_count"] + 1, coverage=seed["coverage_gap"])
    if len(proposed["local"]) == len(rows):
        return seed, "full"
    # ShortlistBridge verifies the complete packet before any callback.
    return proposed, "added"


class PassageCaretaker:
    """Fixed owner and snapshot, no live provider or production registration."""

    def __init__(self, db_path, agent_id, index_path, encoder):
        self.bridge = ShortlistBridge(db_path, agent_id, source_sha256=file_digest(db_path))
        self.search = PassageSearch(db_path, agent_id, index_path, encoder)

    def run(self, query, *, as_of, limit=10, summary_lookup=None, process_lookup=None,
            shortlister=None, reviewer=None):
        if type(limit) is not int or not 1 <= limit <= 10:
            raise SemanticError("invalid_passage_limit")
        guard = question_guard(query, as_of)
        self.bridge.base.check_snapshot()
        raw = self.bridge.base.gateway.recall(dict(query=query, limit=limit, as_of=as_of))
        eligible = guard["decision"] == "eligible"
        audit = {"original": raw, "passages": [], "summary": "off", "reserve": {}}
        result = dict(status="original_only", production_accepted=False, audit=audit,
                      brief=planning._fallback_brief(raw, query, limit, None if eligible else guard))
        if not eligible:
            return result
        seed = self.bridge.prepare(raw, query=query)
        audit["lexical_cards"] = len(seed["local"])
        try:
            groups = self.search.compare(query, limit)["passages"]
            for group in groups:
                point = group["pointers"][group["anchor"]]
                seed, status = _append(self.bridge, seed, point, "passage")
                audit["passages"].append(status)
                if status == "full":
                    audit["reserve"]["passage"] = _pointer(point)
                    break
        except Exception:
            audit["passages"].append("unavailable")
        if summary_lookup is not None:
            try:
                point = summary_lookup(query)
                if point is None:
                    audit["summary"] = "no_hint"
                elif point.get("whole_turn_required"):
                    _reopen(self.bridge.base.gateway, point, "summary", 1)
                    audit["reserve"]["summary"] = _pointer(point)
                    audit["summary"] = "read_whole_turn"
                else:
                    seed, audit["summary"] = _append(self.bridge, seed, point, "summary")
                    if audit["summary"] == "full":
                        pointer = _pointer(point)
                        if pointer not in audit["reserve"].values():
                            audit["reserve"]["summary"] = pointer
            except Exception:
                audit["summary"] = "unavailable"
        # An aside is an independent reading path, never a body card or a
        # model judgment. A match may also exist in a whole-group fallback.
        if process_lookup is not None:
            try:
                point = process_lookup(query)
                if point is not None:
                    pointer = _pointer(point)
                    if not pointer["expected_content_sha256"] or not 4 <= pointer["length"] <= 120:
                        raise SemanticError("invalid_process_pointer")
                    page = self.bridge.base.gateway.expand(pointer)
                    if (page["record"]["role"] != "assistant" or page["record"]["content_phase"] not in PROCESS_PHASES
                            or len(page["content"]) != pointer["length"] or page["content"] not in query):
                        raise SemanticError("invalid_process_pointer")
                    audit["reserve"]["process"] = pointer
            except Exception:
                audit["process_unavailable"] = True
        points = [dict(record_id=r["record_id"], expected_content_sha256=r["observed_content_sha256"])
                  for r in seed["local"].values()]
        audit["linked_turns"] = linked_reply.directory(self.bridge.base.gateway, [*points, *audit["reserve"].values()])
        selected = self.bridge.run(seed, shortlister=shortlister, reviewer=reviewer)
        audit["selection"] = selected
        result["status"] = selected["status"]
        if selected["status"] == "reviewed_requires_acceptance":
            brief = selected["brief"]
            if audit["reserve"] or seed["omitted_candidates"]:
                expanded = codec.expand(brief)
                expanded["needs_more_evidence"] = True
                expanded["limitations"].append("additional_sources_outside_shortlist")
                brief = codec.pack(expanded)
                if len(selection.encoded(brief)) > selection.MAX_BRIEF_BYTES:
                    result["status"] = "output_budget_failed_original_preserved"
                    return result
            result["brief"] = brief
        return result
