"""Prioritize local review without writing a verdict or copying conversation text."""
from __future__ import annotations

from collections import Counter

from . import summary_window_trial as trial
from .caretaker_summary import SummaryError
from .quote_window import starts_correction


# One work item may have several reasons. Preserve them even when an earlier
# reason decides the reading order.
PRIORITY = ("recover_originals", "dialogue_gap", "correction", "fact_or_structure",
            "process_gap", "check_process_notes", "ordinary_review")


def _members(window):
    manifest, rows, _ = window
    return [manifest["links"][r["record_id"]] for r in rows]


def _credit(directory, window):
    if not any((directory / f).is_file() for f in ("review.json", "revision-review.json")):
        return None
    view = trial.read_trial(directory, window, reviewing=True)
    if not view.get("reviewed_for_window"):
        return None
    return dict(trial=directory.name, edition=view["edition"], answer=view["answer_fingerprint"])


def joined_credit(directory, window):
    credit = _credit(directory, window)
    if not credit or window[0]["edition"] not in trial.JOINED_EDITIONS:
        raise SummaryError("verified_joined_review_required")
    return dict(credit=credit, members=_members(window))


def observe(directory, window, row, corrections):
    """Keep only source locations and review signals from a freshly checked window."""
    members = _members(window)
    reasons = set()
    missing = row.get("fallback_originals")
    if missing is not None:
        reasons.add("recover_originals")
    else:
        missing = [p for p in row["uncited_originals"] if p.get("delivery") not in {"original_activity", "process_note"}]
        if row.get("process_appendix"):
            reasons.add("check_process_notes")
        for p in missing:
            process = p["role"] == "assistant" and p["phase"] in trial.PROCESS_PHASES
            reasons.add("process_gap" if process else "dialogue_gap")
    if row["state"] == "requires_fact_or_structure_review" or any(
            (directory / f).is_file() for f in ("review.json", "revised-answer.json", "revision-review.json")):
        reasons.add("fact_or_structure")
    if (corrections or row.get("correction_targets_to_review")
            or "correction_missing_combined_context" in row.get("issues", [])):
        reasons.add("correction")
    # An author may have omitted a correction altogether. Inspect visible
    # dialogue independently, ignoring intervening process-only labels.
    dialogue = [(link["position"], r["content"]) for link, r in zip(members, window[1], strict=True)
                if r["role"] in ("user", "assistant") and trial.process_record_kind(r) is None]
    cues = [pos for pos, text in dialogue if starts_correction(text)]
    if cues:
        reasons.add("correction")
    if row.get("first_route") == "compare_originals":
        reasons.add("fact_or_structure")
    batch = dict(start=row["start"], count=len(members), trial=directory.name, state=row["state"],
                 original_cues=cues, correction_items=corrections, issues=row.get("issues", []),
                 original_fallbacks=[dict(record_id=p["record_id"], expected_content_sha256=p["expected_content_sha256"])
                                     for p in missing])
    if row.get("correction_targets_to_review"):
        batch["correction_targets_to_review"] = row["correction_targets_to_review"]
    if "first_route" in row:
        batch["first_route"] = row["first_route"]
    return dict(batch=batch, members=members, credit=_credit(directory, window), reasons=reasons,
                boundary_cue=bool(cues and cues[0] == dialogue[0][0]))


def _covered(batches, supplements):
    """A replacement must match entire, adjacent frozen windows, including their order."""
    covered = {}
    for alternate in supplements:
        members = alternate["members"]
        start, stop = members[0]["position"], members[-1]["position"] + 1
        span = [b for b in batches if start <= b["batch"]["start"] < stop]
        if (len(span) < 2 or [m for b in span for m in b["members"]] != members
                or any(b["batch"]["start"] in covered for b in span)):
            raise SummaryError("joined_review_scope_mismatch")
        for b in span:
            covered[b["batch"]["start"]] = alternate["credit"]
    return covered


def build(audit, batches, supplements):
    """Make disjoint reading groups. A reviewed neighbour is context only."""
    for left, right in zip(batches, batches[1:]):
        if left["batch"]["start"] + left["batch"]["count"] != right["batch"]["start"]:
            raise SummaryError("review_windows_not_contiguous")
    covered = _covered(batches, supplements)
    pairs = {p["start"]: p["correction_items"] for p in audit["adjacent_correction_reviews"]}
    reviewed, pending, edges = [], {}, []
    for i, b in enumerate(batches):
        batch = b["batch"]
        start = batch["start"]
        credit = covered.get(start, b["credit"])
        if credit:
            reviewed.append(dict(start=start, count=batch["count"], **credit))
        else:
            pending[start] = b
        if i and (start in pairs or b["boundary_cue"]):
            edges.append(dict(previous_start=batches[i-1]["batch"]["start"], start=start,
                              correction_items=pairs.get(start, []), original_cue=b["boundary_cue"]))

    contexts, linked = {}, set()
    for edge in edges:
        left, right = edge["previous_start"], edge["start"]
        for pos, neighbour in ((left, right), (right, left)):
            if pos in pending:
                pending[pos]["reasons"].add("correction")
                if neighbour not in pending:
                    contexts.setdefault(pos, []).append(neighbour)
        if left in pending and right in pending:
            linked.add(right)

    groups = []
    for start, b in pending.items():
        if start not in linked:
            groups.append(dict(windows=[], reviewed_context=[]))
        group = groups[-1]
        group["reviewed_context"].extend(contexts.get(start, []))
        reasons = [key for key in PRIORITY if key in b["reasons"]] or ["ordinary_review"]
        group["windows"].append(dict(b["batch"], reasons=reasons))
    for group in groups:
        group["priority"] = min((w["reasons"][0] for w in group["windows"]), key=PRIORITY.index)
    groups.sort(key=lambda g: (PRIORITY.index(g["priority"]), g["windows"][0]["start"]))
    counts = Counter(g["priority"] for g in groups)
    counts_by_window = Counter(w["reasons"][0] for g in groups for w in g["windows"])
    totals = dict(windows=len(batches), records=audit["totals"]["source_records"],
                  reviewed_windows=len(reviewed), reviewed_records=sum(w["count"] for w in reviewed),
                  remaining_windows=len(pending), groups=len(groups), groups_by_priority=dict(counts),
                  windows_by_priority=dict(counts_by_window), adjacent_pairs=len(edges),
                  extra_pairs_from_originals=sum(not edge["correction_items"] for edge in edges),
                  fallback_records=sum(len(b["batch"]["original_fallbacks"]) for b in pending.values()))
    return dict(schema="echo-room-review-queue-v1", plan=audit["plan"], audit=trial.fingerprint(audit),
                totals=totals, reviewed=reviewed, pairs=edges, groups=groups, semantic_approval_granted=False)
