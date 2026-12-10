"""Freeze and resume disjoint official-summary work in the private trial cabinet."""
from __future__ import annotations

from collections import Counter, defaultdict
from decimal import Decimal
from functools import partial
import hashlib
import re
import sqlite3
import time

from backend.memory import summary_window_trial as trial
from backend.memory.caretaker_summary import SummaryError
from scripts import summary_branch_trial as branch
from scripts import summary_review_sweep as sweep
from scripts import summary_room_trial as room


LOCAL_ONLY = trial.summary_redaction.LOCAL_ONLY


def private_reference(view, row):
    body = view.conn.execute("SELECT content FROM records_v1 WHERE id=?", (row["id"],)).fetchone()[0]
    return bool(LOCAL_ONLY.search(body))


def hold_reference(view, row, edition):
    if edition != trial.sparse.MASKED:
        return private_reference(view, row)
    text = view.conn.execute("SELECT content FROM records_v1 WHERE id=?", (row["id"],)).fetchone()[0]
    if trial.SECRET_MARKER.search(text):
        return True
    try:
        for start, end, kind in trial.summary_redaction.pieces(text):
            if not kind:
                trial.summary_redaction.check_visible(text[start:end])
    except SummaryError:
        return True
    return False


# Local inspection only. Never substitute this projection into a frozen writer request.
_LINK = re.compile(r"\[([^\[\]\r\n]+)\]\((https://(?:github\.com|app\.notion\.com|chatgpt\.com)/"
                   r"[^\s()<>\\\x00-\x1f]+)\)", re.ASCII)


def local_link_preview(body, expected_hash):
    """Return retained spans in original coordinates. Never stitch across hidden destinations."""
    if hashlib.sha256(body.encode()).hexdigest() != expected_hash:
        raise SummaryError("original_fingerprint_mismatch")
    if trial.SECRET_MARKER.search(body):
        return None
    spans, cursor, links = [], 0, 0
    for match in _LINK.finditer(body):
        start, end = match.span(2)
        spans.append((cursor, start))
        cursor = end
        links += 1
    if not links:
        return None
    spans.append((cursor, len(body)))
    pieces = [dict(start=start, end=end, text=body[start:end]) for start, end in spans]
    if any(LOCAL_ONLY.search(piece["text"]) or re.search(r"(?:\w+://|sandbox:|mailto:)", piece["text"], re.I)
           for piece in pieces):
        return None
    return dict(links=links, pieces=pieces)


def inspect_held_links(gateway, cabinet, stamp):
    """Measure skipped references in a single room. Output counts only, with no upload path."""
    info, plans = _preflight(gateway, cabinet, stamp)
    keys = {p["room"] for p in plans}
    if len(keys) != 1:
        raise SummaryError("single_room_required")
    included = set()
    counts = Counter()
    with trial.room_snapshot(gateway) as view:
        tree = branch._tree(view, next(iter(keys)))
        for ref, plan in zip(info["segments"], plans, strict=True):
            for job in plan["jobs"]:
                _, window = room._current_job(gateway, cabinet / ref["trial"], plan, job, snapshot=view)
                included.update(link["record_id"] for link in window[0]["links"].values())
        if len(included) != info["records"] or not included <= tree.identities.keys():
            raise SummaryError("summary_inventory_mismatch")
        for _, rows in branch._segments(tree, tree.identities.keys() - included):
            for row in rows:
                body = view.conn.execute("SELECT content FROM records_v1 WHERE id=?", (row["id"],)).fetchone()[0]
                if not LOCAL_ONLY.search(body):
                    counts["other_outside_batch"] += 1
                    continue
                preview = local_link_preview(body, tree.identities[row["record_id"]][2])
                if preview is None:
                    counts["still_held"] += 1
                    continue
                counts.update(previewed=1, links=preview["links"], source_chars=len(body),
                              retained_chars=sum(len(piece["text"]) for piece in preview["pieces"]))
    return dict(counts=dict(counts), local_only=True)


def windows(cabinet, principal):
    """Include standalone, revised and joined trials, not just the latest room plan."""
    index = defaultdict(list)
    root = cabinet.parent / "real-summary-windows"
    if not root.exists():
        return index
    for case in sorted(root.iterdir()):
        if not case.is_dir():
            continue
        path = case / "window.json"
        if not path.is_file():
            if attempted(case):
                raise SummaryError("unlocated_summary_attempt")
            continue
        try:
            m = trial._read(path)
            sel = m["selector"]
            if m["principal"] != principal or sel["source"] != branch.SOURCE:
                continue
            links = [m["links"][f"m{i+1}"] for i in range(sel["count"])]
            ids = {link["record_id"] for link in links}
            if not ids or len(ids) != len(links) or len(ids) != len(m["links"]):
                raise ValueError
            index[sel["room"]].append((case, ids))
        except (ValueError, KeyError, TypeError) as exc:
            raise SummaryError("unlocated_summary_window") from exc
    return index


def attempted(case):
    return any(p.name.endswith(("-attempt.json", "-answer.json", "-error.json", "-final.json"))
               or p.name == "room-result.json" for p in case.iterdir())


def segment(view, key, tree, rows, revision, *, edition=trial.EDITION):
    if edition not in {trial.DISPLAY_EDITION, *trial.NOTES_EDITIONS}:
        raise SummaryError("unknown_batch_writer_edition")
    scope = tree.members[rows[0]["record_id"]]
    start = rows[0]["position"]
    if any(row["branch_id"] != scope[0] or tree.members[row["record_id"]] != scope for row in rows):
        raise SummaryError("branch_window_mismatch")
    # Do not feed a held original back into review through a neighbouring pointer.
    prior = []
    for pos in reversed(branch._prior_dialogue(tree, scope[0], start)):
        point = tree.paths[scope[0]][pos]
        if private_reference(view, point):
            break
        try:
            trial.load_window(view.gateway, dict(source=branch.SOURCE, room=key, branch=scope[0],
                                                  start=pos, count=1), snapshot=view)
        except SummaryError:
            break
        prior.append(pos)
    context = dict(prior_dialogue=prior[::-1], branches=scope,
                   current_tree=revision, on_current=tree.current in scope)
    if edition != trial.DISPLAY_EDITION:
        context["writer_edition"] = edition
    plan, manifests = room._stage(view, branch.SOURCE, key, rows, dict(start=start, count=len(rows)),
                                  edition=edition, continuation=context)
    if ([link["record_id"] for m in manifests for link in m["links"].values()]
            != [row["record_id"] for row in rows]):
        raise SummaryError("branch_window_mismatch")
    return plan, manifests


def describe(principal, staged):
    return dict(schema="echo-summary-batch-v1", principal=principal, source=branch.SOURCE,
                provider=room.PROVIDER, model=room.MODEL,
                segments=[dict(trial="batch-" + stamp[:32], plan=stamp)
                          for plan, _ in staged for stamp in [trial.fingerprint(plan)]],
                rooms=len({plan["room"] for plan, _ in staged}),
                records=sum(p["records"] for p, _ in staged), chars=sum(p["chars"] for p, _ in staged),
                windows=sum(len(ms) for _, ms in staged),
                reserved_usd=str(sum(Decimal(p["reserved_usd"]) for p, _ in staged)))


def freeze(cabinet, principal, staged):
    if not staged:
        raise SummaryError("empty_summary_batch")
    info = describe(principal, staged)
    if Decimal(info["reserved_usd"]) > 20:
        raise SummaryError("split_batch_before_freezing")
    stamp = trial.fingerprint(info)
    # Persist every selector before registering any work as frozen. If a write
    # stops mid-way, the exact batch can recover missing unattempted windows.
    cabinet.mkdir(parents=True, exist_ok=True)
    for ref, (plan, _) in zip(info["segments"], staged):
        child = cabinet / ref["trial"]
        child.mkdir(parents=True, exist_ok=True)
        path = child / "room-plan.json"
        if not trial._publish(path, plan) and trial._read(path) != plan:
            raise SummaryError("room_plan_changed_use_another_trial")
    path = cabinet / f"batch-{stamp}.json"
    if not trial._publish(path, info) and trial._read(path) != info:
        raise SummaryError("summary_batch_changed")
    for ref, (plan, manifests) in zip(info["segments"], staged):
        room._publish_plan(cabinet / ref["trial"], plan, manifests)
    return stamp


def _preflight(gateway, cabinet, stamp, *, for_run=False):
    if not re.fullmatch("[a-f0-9]{64}", stamp):
        raise SummaryError("wrong_summary_batch")
    info = trial._read(cabinet / f"batch-{stamp}.json")
    if trial.fingerprint(info) != stamp or info["principal"] != gateway.agent_id or not info["segments"]:
        raise SummaryError("wrong_summary_batch")
    saved = windows(cabinet, gateway.agent_id)
    checked, claimed = [], defaultdict(dict)
    with trial.room_snapshot(gateway) as view:
        previous = None
        for ref in info["segments"]:
            digest = ref["plan"]
            if not re.fullmatch("[a-f0-9]{64}", digest) or ref["trial"] != "batch-" + digest[:32]:
                raise SummaryError("wrong_summary_batch")
            directory = cabinet / ref["trial"]
            plan = room.load_plan(directory, digest)
            key = plan["room"]
            if previous != key:
                tree = branch._tree(view, key)
                revision = tree.revision()
                previous = key
            start, count = plan["selection"]["start"], plan["records"]
            rows = tree.paths.get(plan["branch"], [])[start:start+count]
            edition = plan["continuation"].get("writer_edition", trial.DISPLAY_EDITION)
            if len(rows) != count or not rows or any(hold_reference(view, row, edition) for row in rows):
                raise SummaryError("summary_batch_sources_changed")
            expected, manifests = segment(view, key, tree, rows, revision, edition=edition)
            if expected != plan:
                raise SummaryError("summary_batch_sources_changed")
            for m in manifests:
                case = room.window_dir(directory, m["selector"]["start"])
                path = case / "window.json"
                if (path.exists() and trial._read(path) != m) or (not path.exists() and not for_run):
                    raise SummaryError("summary_batch_window_changed")
                for link in m["links"].values():
                    rid = link["record_id"]
                    if rid in claimed[key]:
                        raise SummaryError("overlapping_summary_batch")
                    claimed[key][rid] = case
            checked.append((plan, manifests))
    if describe(gateway.agent_id, checked) != info:
        raise SummaryError("wrong_summary_batch")
    if for_run:
        for key, claims in claimed.items():
            for case, ids in saved[key]:
                if any(claims[rid] != case for rid in claims.keys() & ids) and attempted(case):
                    raise SummaryError("previous_summary_attempt_in_other_trial")
        for ref, (plan, manifests) in zip(info["segments"], checked):
            room._publish_plan(cabinet / ref["trial"], plan, manifests)
    return info, [p for p, _ in checked]


def expansion_check(totals, *, records_chars, windows):
    """A mechanical veto for optional follow-on runs. It never funds or approves a run."""
    sizes = totals.get("measured_drafts", {})
    reasons = []
    if (not records_chars or not windows or sizes.get("source_chars") != records_chars
            or sum(totals.get("first_routes", {}).values()) != windows
            or totals["screening"].get("unchecked_windows")
            or totals["first_drafts"].get("invalid_draft")
            or totals["first_drafts"].get("no_parseable_first_draft")):
        reasons.append("unmeasured_or_incomplete")
    if sizes.get("reading_chars", 0) * 10 > records_chars * 3:
        reasons.append("reading_over_30_percent")
    if sizes.get("response_chars", 0) > records_chars:
        reasons.append("reply_larger_than_original")
    if totals.get("rewrite_count"):
        reasons.append("individual_rewrites_pending")
    if totals.get("body_bands", {}).get("no_saving"):
        reasons.append("body_not_shorter_than_original")
    if totals["first_drafts"].get("uncited_dialogue"):
        reasons.append("missing_dialogue")
    if totals["current_drafts"].get("unresolved"):
        reasons.append("unresolved")
    return dict(blockers=reasons, semantic_approval_granted=False)


def _screen(gateway, cabinet, stamp, info, plans):
    results, checks, first, gaps = Counter(), Counter(), Counter(), Counter()
    routes, sizes = Counter(), Counter()
    bands, rewrites = Counter(), 0
    appendix, current, fallback = Counter(), Counter(), Counter()
    details = []
    for ref, plan in zip(info["segments"], plans):
        child = cabinet / ref["trial"]
        try:
            status = room.report(child, plan)
            result = sweep.screen(gateway, child, save=True)
            audit = trial._read(child / ("audit-" + result["audit"] + ".json"))
            if trial.fingerprint(audit) != result["audit"] or result["plan"] != ref["plan"]:
                raise SummaryError("summary_batch_review_changed")
        except (ValueError, KeyError, TypeError, IndexError, OSError, sqlite3.Error):
            checks["failed_segments"] += 1
            checks["unchecked_windows"] += len(plan["jobs"])
            details.append(dict(ref, state="review_unavailable"))
            continue
        results.update(status["windows"])
        checks.update({k: result["totals"][k] for k in ("reviewed", "focus", "sample", "deferred")})
        first.update(audit["totals"]["windows"])
        current.update(audit["totals"]["current_drafts"])
        fallback.update(audit["totals"]["current_fallback"])
        routes.update(audit["totals"].get("first_routes", {}))
        sizes.update(audit["totals"].get("measured_drafts", {}))
        bands.update(audit["totals"].get("body_bands", {}))
        rewrites += audit["totals"].get("rewrite_count", 0)
        gaps.update(audit["totals"]["still_requires_citation_by_phase"])
        appendix.update(audit["totals"].get("process_appendix", {}))
        details.append(dict(ref, sweep=trial.fingerprint(result), audit=result["audit"]))
    if sum(first.values()) + checks["unchecked_windows"] != info["windows"]:
        raise SummaryError("summary_batch_review_incomplete")
    if current["ready_for_source_review"] + current["unresolved"] + checks["unchecked_windows"] != info["windows"]:
        raise SummaryError("summary_batch_review_incomplete")
    if sum(fallback.values()) != current["unresolved"]:
        raise SummaryError("summary_batch_review_incomplete")
    totals = dict(windows=dict(results), screening=dict(checks), first_drafts=dict(first),
                  current_fallback=dict(fallback),
                  current_drafts=dict(current), citation_gaps=dict(gaps))
    if routes:
        totals.update(first_routes=dict(routes), measured_drafts=dict(sizes), body_bands=dict(bands),
                      rewrite_count=rewrites, body_percent=trial.sparse.body_percent(sizes))
        totals["expansion"] = expansion_check(totals, records_chars=info["chars"], windows=info["windows"])
    if appendix:
        totals["process_appendix"] = dict(appendix)
        totals["ready_with_appendix"] = first["ready_for_source_review"] + appendix["windows"]
    report = dict(schema="echo-summary-batch-check-v1", batch=stamp, segments=details, totals=totals,
                  semantic_approval_granted=False)
    path = cabinet / ("batch-check-" + trial.fingerprint(report) + ".json")
    if not trial._publish(path, report) and trial._read(path) != report:
        raise SummaryError("summary_batch_report_changed")
    return totals


def check(gateway, cabinet, stamp):
    return _screen(gateway, cabinet, stamp, *_preflight(gateway, cabinet, stamp))


def _triage_one(case, window, *, save):
    """Preserve every prior decision. Try only the existing deterministic repairs."""
    if any((case / name).exists() for name in
           ("process-notes.json", "revised-answer.json", "review.json", "revision-review.json")):
        return "preserved"
    if not (case / "first-answer.json").is_file():
        return "no_draft"
    try:
        first = trial.inspect_answer(case, window)
        if first[-1]:
            return "already_ready"
        trial.attach_process_notes(case, window, answer_hash=trial.fingerprint(first[0]),
                                   notes=None, verbatim=True, save=save)
        return "short_process"
    except SummaryError:
        pass
    action = trial.repair_references(case, window, save=save, dates=True)
    if action == "unresolved":
        action = trial.repair_references(case, window, save=save)
    return action


def triage_completed(gateway, cabinet, stamp, *, save=False):
    """One offline pass. Distinguish unattempted jobs from terminal issues needing source checks."""
    info, plans = _preflight(gateway, cabinet, stamp)
    counts, reasons, focus = Counter(), Counter(), []
    with trial.room_snapshot(gateway) as view:
        for ref, plan in zip(info["segments"], plans, strict=True):
            child = cabinet / ref["trial"]
            for job in plan["jobs"]:
                case = room.window_dir(child, job["start"])
                result = case / "room-result.json"
                if not result.is_file():
                    counts["not_finished"] += 1
                    continue
                if trial._read(result).get("window") != job["window"]:
                    raise SummaryError("room_result_mismatch")
                case, window = room._current_job(gateway, child, plan, job, snapshot=view)
                action = _triage_one(case, window, save=save)
                counts[action] += 1
                if not save and action not in {"unresolved", "preserved", "no_draft"}:
                    continue
                if action == "no_draft":
                    reason = "original_only"
                else:
                    try:
                        checked = trial.checked_answer(case, window, revised=(case / "revised-answer.json").is_file())
                    except SummaryError:
                        reason = "invalid_structure"
                    else:
                        if checked[-1]:
                            continue
                        missing = set(checked[3]["uncited_records"])
                        if any(r["record_id"] in missing and trial.process_record_kind(r) is None
                               for r in window[1]):
                            reason = "dialogue_gap"
                        elif any(v for k, v in checked[3].items() if k != "uncited_records"):
                            reason = "fact_or_structure"
                        elif missing:
                            reason = "process_gap"
                        else:
                            reason = "original_only"
                reasons[reason] += 1
                focus.append(dict(trial=ref["trial"], start=job["start"], window=job["window"], reason=reason))
    if sum(counts.values()) != info["windows"]:
        raise SummaryError("summary_batch_review_incomplete")
    totals = dict(actions=dict(counts), needs_source_check=dict(reasons), saved=save,
                  semantic_approval_granted=False)
    if save:
        # Keep source order within each priority. Missing chat outranks
        # an unlinked process note, regardless of where it appeared.
        priority = ("dialogue_gap", "invalid_structure", "fact_or_structure", "original_only", "process_gap")
        focus.sort(key=lambda x: priority.index(x["reason"]))
        report = dict(schema="echo-summary-local-triage-v1", batch=stamp, totals=totals, focus=focus)
        path = cabinet / ("triage-" + trial.fingerprint(report) + ".json")
        if not trial._publish(path, report) and trial._read(path) != report:
            raise SummaryError("summary_batch_report_changed")
        totals = dict(totals, report=path.name)
    return totals


def _disposition(case, window):
    """Decide whether to keep an isolated candidate. Never issue a review."""
    revised = (case / "revised-answer.json").is_file()
    if not revised and not (case / "first-answer.json").is_file():
        return "original", "no_draft", []
    try:
        assessment = trial.checked_answer(case, window, revised=revised)
    except SummaryError:
        return "original", "invalid_draft", []
    return lookup_route(case, window, revised, assessment)


def lookup_route(case, window, revised, assessment):
    """Split uncited process originals only for local lookup. Never clear audit gaps."""
    receipt, audit, _, diagnostics, eligible = assessment
    # Keep historical receipts reproducible, but recheck old whole-reply hints
    # against their own sources before allowing them into today's shortlist.
    if window[0]["edition"] in trial.sparse.WHOLE_EDITIONS:
        flags = diagnostics.get("speaker")
        if flags is None:
            flags = trial.summary_speaker.warnings(
                receipt["answer"], window[1], window[2]["catalog"], trial.process_record_kind)
        if flags:
            return "original", flags[0]["code"], []
    supplement = []
    if not eligible:
        if all(trial.process_record_kind(r) for r in window[1]):
            return "original", "process_only", []
        if any(v for k, v in diagnostics.items() if k != "uncited_records"):
            return "original", "fact_or_structure", []
        missing = diagnostics["uncited_records"]
        if not missing or audit["draft"]["status"] != "ok":
            return "original", "insufficient", []
        supplement = [r for r in window[1] if r["record_id"] in missing
                      and trial.process_record_kind(r) == "process_text"]
        if len(supplement) != len(missing):
            return "original", "missing_source", []
    # A long aside must not make an overlong body appear to save space.
    chars = window[0]["source_chars"] - sum(len(r["content"]) for r in supplement)
    route, reason = eligible_route(case, window, revised, receipt, chars=chars)
    if route == "original":
        return route, reason, []
    return ("candidate" if supplement else route), reason, [r["record_id"] for r in supplement]


def eligible_route(case, window, revised, receipt, *, chars=None):
    """Apply review and length policy after the mechanical checks pass."""
    review = case / ("revision-review.json" if revised else "review.json")
    if review.exists() and not room.review_queue._credit(case, window):
        return "original", "failed_review"
    if chars is None:
        chars = window[0]["source_chars"]
    sizes = trial.sparse.measure(receipt["answer"], chars, 0)
    if chars <= trial.sparse.PREVIEW_CHARS:
        return "original", "short_source"
    if sizes["reading_chars"] >= chars:
        return "original", "no_saving"
    check = trial.sparse.body_check(sizes)
    if check["rewrite"]:
        return "original", "filler"
    return ("reviewed" if review.exists() else "candidate",
            "over_40" if check["band"] == "over_40" else None)


def _finish(gateway, cabinet, stamp, info, plans, *, replay=False):
    """One local pass. Terminal quality failures never enqueue another model call."""
    groups, records, reasons = Counter(), Counter(), Counter()
    exceptions, advisories, supplements = [], [], []
    with trial.room_snapshot(gateway) as view:
        for ref, plan in zip(info["segments"], plans, strict=True):
            child = cabinet / ref["trial"]
            for job in plan["jobs"]:
                case, window = room._current_job(gateway, child, plan, job, snapshot=view)
                result = case / "room-result.json"
                supplement = []
                if not result.is_file():
                    route, reason = "unfinished", "attempt_only" if attempted(case) else "pending"
                else:
                    saved = trial._read(result)
                    if saved["window"] != job["window"]:
                        raise SummaryError("room_result_mismatch")
                    if saved["state"] not in {"needs_source_review", "requires_repair", "attempt_without_answer"}:
                        raise SummaryError("unknown_room_result")
                    if not replay:
                        _triage_one(case, window, save=True)
                    route, reason, supplement = _disposition(case, window)
                groups[route] += 1
                records[route] += job["count"] - len(supplement)
                if supplement:
                    records["process_original"] += len(supplement)
                    supplements.append(dict(trial=ref["trial"], start=job["start"], count=job["count"],
                                            window=job["window"], aliases=supplement))
                if route in {"reviewed", "candidate"} and reason:
                    advisories.append(dict(trial=ref["trial"], start=job["start"], count=job["count"],
                                           window=job["window"], route=route, reason=reason))
                elif reason:
                    reasons[reason] += 1
                    exceptions.append(dict(trial=ref["trial"], start=job["start"], count=job["count"],
                                           window=job["window"], route=route, reason=reason))
    if sum(groups.values()) != info["windows"] or sum(records.values()) != info["records"]:
        raise SummaryError("summary_batch_review_incomplete")
    totals = dict(groups=dict(groups), records=dict(records), reasons=dict(reasons),
                  finished=not groups["unfinished"], semantic_approval_granted=False)
    totals["advisories"] = dict(Counter(x["reason"] for x in advisories))
    report = dict(schema="echo-summary-disposition-v2", batch=stamp, totals=totals,
                  exceptions=exceptions, advisories=advisories)
    if supplements:
        totals["split_groups"] = len(supplements)
        report.update(schema="echo-summary-disposition-v3", supplements=supplements)
    digest = trial.fingerprint(report)
    path = cabinet / f"disposition-{digest}.json"
    if not trial._publish(path, report) and trial._read(path) != report:
        raise SummaryError("summary_batch_report_changed")
    return dict(totals, report=digest)


def finish(gateway, cabinet, stamp, *, replay=False):
    """Replay publishes a new immutable report only, never revises an existing draft."""
    return _finish(gateway, cabinet, stamp, *_preflight(gateway, cabinet, stamp), replay=replay)


def original_from_report(gateway, cabinet, digest, position, *, process=False):
    """Reopen one fallback group from the authenticated archive, never from a draft."""
    if not re.fullmatch("[a-f0-9]{64}", digest):
        raise SummaryError("invalid_disposition")
    report = trial._read(cabinet / f"disposition-{digest}.json")
    entries = report.get("supplements" if process else "exceptions", [])
    if (trial.fingerprint(report) != digest or report["schema"] not in {
            "echo-summary-disposition-v1", "echo-summary-disposition-v2", "echo-summary-disposition-v3"}
            or type(position) is not int or not 0 <= position < len(entries)):
        raise SummaryError("invalid_disposition")
    row = entries[position]
    if not process and row["route"] != "original":
        raise SummaryError("not_an_original_fallback")
    stamp = report["batch"]
    if not re.fullmatch("[a-f0-9]{64}", stamp):
        raise SummaryError("wrong_summary_batch")
    info = trial._read(cabinet / f"batch-{stamp}.json")
    if trial.fingerprint(info) != stamp or info["principal"] != gateway.agent_id:
        raise SummaryError("wrong_summary_batch")
    for ref in info["segments"]:
        if ref["trial"] != row["trial"] or ref["trial"] != "batch-" + ref["plan"][:32]:
            continue
        if not re.fullmatch("[a-f0-9]{64}", ref["plan"]):
            raise SummaryError("wrong_summary_batch")
        child = cabinet / ref["trial"]
        plan = room.load_plan(child, ref["plan"])
        for job in plan["jobs"]:
            if all(row[key] == job[key] for key in ("start", "count", "window")):
                _, window = room._current_job(gateway, child, plan, job)
                if process:
                    rows = [r for r in window[1] if r["record_id"] in row["aliases"]
                            and trial.process_record_kind(r) == "process_text"]
                    if not rows or [r["record_id"] for r in rows] != row["aliases"]:
                        raise SummaryError("invalid_disposition")
                    return rows
                return window[1]
    raise SummaryError("invalid_disposition")


def link_short_process(gateway, cabinet, stamp, *, save=False):
    """Local appendix only. Leave mixed gaps, long text and all previous decisions alone."""
    info, plans = _preflight(gateway, cabinet, stamp)
    counts = Counter()
    records = 0
    with trial.room_snapshot(gateway) as view:
        for ref, plan in zip(info["segments"], plans, strict=True):
            for job in plan["jobs"]:
                case, window = room._current_job(gateway, cabinet / ref["trial"], plan, job, snapshot=view)
                if (not (case / "first-answer.json").is_file() or any((case / name).exists() for name in
                        ("process-notes.json", "revised-answer.json", "review.json", "revision-review.json"))):
                    counts["preserved"] += 1
                    continue
                try:
                    first = trial.inspect_answer(case, window)
                    if first[-1]:
                        counts["already_ready"] += 1
                        continue
                    result = trial.attach_process_notes(case, window, answer_hash=trial.fingerprint(first[0]),
                                                        notes=None, verbatim=True, save=save)
                except SummaryError:
                    counts["needs_other_review"] += 1
                    continue
                records += result["records"]
                counts["linked" if save else "eligible"] += 1
    if sum(counts.values()) != info["windows"]:
        raise SummaryError("summary_batch_review_incomplete")
    return dict(windows=dict(counts), process_records=records, saved=save, semantic_approval_granted=False)


def repair_references(gateway, cabinet, stamp, *, save=False, dates=False):
    """Reopen the exact batch before preparing any local revisions."""
    info, plans = _preflight(gateway, cabinet, stamp)
    counts, records = Counter(), Counter()
    with trial.room_snapshot(gateway) as view:
        for ref, plan in zip(info["segments"], plans, strict=True):
            for job in plan["jobs"]:
                case, window = room._current_job(gateway, cabinet / ref["trial"], plan, job, snapshot=view)
                state = trial.repair_references(case, window, save=save, dates=dates)
                counts[state] += 1
                records[state] += job["count"]
    if sum(counts.values()) != info["windows"] or sum(records.values()) != info["records"]:
        raise SummaryError("summary_batch_review_incomplete")
    return dict(windows=dict(counts), records=dict(records), saved=save, semantic_approval_granted=False)


def _batch_client():
    """One execution, one credential at a time. Only the model list is reusable."""
    cached = {}

    class BatchClient(room.single.transport.Client):
        def request(self, endpoint, payload=None):
            if self.provider != "deepseek" or endpoint != "/models" or payload is not None:
                return super().request(endpoint, payload)
            # write_model serializes this GET under the reservation lock. Inference
            # runs outside that lock and must never be replayed by this adapter.
            key = hashlib.sha256(self.api_key.encode()).digest()
            if cached.get("key") == key and time.monotonic() < cached["until"]:
                return cached["models"]
            for attempt in range(3):
                try:
                    models = super().request(endpoint)
                    break
                except SummaryError as exc:
                    if str(exc) != "deepseek_network_failure_no_retry" or attempt == 2:
                        raise
                    time.sleep(2 ** attempt)
            cached.update(key=key, until=time.monotonic() + 120, models=models)
            return models

    return BatchClient


def execute(gateway, cabinet, stamp, *, cumulative_limit, batch_limit, workers=3,
            writer=room.single.write_model, progress=None, after_pilot=None):
    """Only an explicit batch, ceiling and per-batch allowance can reach the writer."""
    if after_pilot is not None:
        if after_pilot == stamp:
            raise SummaryError("pilot_must_be_separate")
        pilot, prior = _preflight(gateway, cabinet, after_pilot)
        report = _screen(gateway, cabinet, after_pilot, pilot, prior)
        if "expansion" not in report or report["expansion"]["blockers"]:
            raise SummaryError("summary_pilot_not_ready")
    info, plans = _preflight(gateway, cabinet, stamp, for_run=True)
    if after_pilot is not None:
        editions = {p.get("continuation", {}).get("writer_edition") for p in [*prior, *plans]}
        if len(editions) != 1 or not editions.issubset(trial.sparse.EDITIONS):
            raise SummaryError("pilot_writer_changed")
    if (workers not in range(1, 5) or not all(x.is_finite() for x in (batch_limit, cumulative_limit))
            or not 0 < Decimal(info["reserved_usd"]) <= batch_limit <= min(cumulative_limit, Decimal(20))
            or cumulative_limit > room.DeepSeekRoomLedger.ceiling):
        raise SummaryError("summary_batch_outside_limits")
    parent = cabinet.parent / room.LEDGER_NAME
    with room.DeepSeekRoomLedger(parent) as ledger:
        prior = {r["run_id"] for r in ledger.data["reservations"]}
        extra = sum(Decimal(p["reserved_usd"]) for ref, p in zip(info["segments"], plans)
                    if "room-allocation:" + ref["plan"] not in prior)
        if ledger.limit > cumulative_limit or ledger.total + extra > cumulative_limit:
            raise SummaryError("parent_budget_cannot_fund_batch")
    # Reserve all segments before contacting the provider. Existing allocations
    # are bound to their original plan and path and survive an interrupted run.
    for ref, plan in zip(info["segments"], plans):
        room.fund(cabinet / ref["trial"], ref["plan"], parent, cumulative_limit=cumulative_limit,
                  room_limit=Decimal(plan["reserved_usd"]))
    if writer is room.single.write_model:
        writer = partial(writer, client_factory=_batch_client())
    results = Counter()
    for ref in info["segments"]:
        child = cabinet / ref["trial"]
        status = room.run(gateway, child, ref["plan"], workers=workers, writer=writer)
        results.update(status["windows"])
        if progress:
            progress(dict(results))
    if all(p["continuation"].get("writer_edition") in trial.sparse.CONCISE_EDITIONS for p in plans):
        return dict(windows=dict(results), disposition=_finish(gateway, cabinet, stamp, info, plans))
    return _screen(gateway, cabinet, stamp, info, plans)
