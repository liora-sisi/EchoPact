"""Count unfinished originals independently of export age. No calls until an explicit run."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import nullcontext
from decimal import Decimal
from itertools import groupby
import json
from pathlib import Path
import re

from backend.mcp.readonly_server import ReadonlyGateway
from backend.memory import summary_window_trial as trial
from backend.memory import summary_sparse as sparse
from backend.memory.caretaker_summary import SummaryError
from backend.memory.identity import visible_record_rowids_query
from scripts import summary_batch as batch
from scripts import summary_branch_trial as branch
from scripts import summary_room_trial as room


# Record coverage is the union of windows, never the sum of trial sizes.
# Review credit only comes from the exact, still readable writer input.
STATES = ("pending", "frozen", "recheck", "attempt_only", "repair", "draft", "reviewed")


def _state(view, case):
    try:
        window = trial.current(view.gateway, case, snapshot=view)
    except SummaryError:
        return "recheck"
    if not batch.attempted(case):
        return "frozen"
    revised = (case / "revised-answer.json").is_file()
    if not revised and not (case / "first-answer.json").is_file():
        return "attempt_only"
    if room.review_queue._credit(case, window):
        return "reviewed"
    if (case / ("revision-review.json" if revised else "review.json")).exists():
        return "repair"
    try:
        eligible = trial.checked_answer(case, window, revised=revised)[-1]
    except SummaryError:
        return "repair"
    return "draft" if eligible else "repair"


def _coverage(view, tree, cases, row):
    states = {}
    for case, ids in cases:
        if not ids <= tree.identities.keys():
            raise SummaryError("saved_window_not_in_room")
        try:
            state = _state(view, case)
        except (KeyError, ValueError, TypeError, SummaryError):
            state = "recheck"
        if state in {"recheck", "attempt_only", "repair", "frozen"}:
            row.setdefault("follow_up", []).append(dict(trial=case.name, state=state))
        for rid in ids:
            if STATES.index(state) > STATES.index(states.get(rid, "pending")):
                states[rid] = state
    return states


def _recent(view):
    visible, params = visible_record_rowids_query(view.conn, view.gateway.agent_id)
    return [r[0] for r in view.conn.execute(f"""SELECT conversation_id FROM records_v1
        WHERE source_kind=? AND id IN ({visible}) GROUP BY conversation_id
        ORDER BY max(created_at) DESC,conversation_id""", [branch.SOURCE, *params])]


def _count(view, past, cases):
    current = room._inventory(view)
    old = room._inventory(past) if past else {}
    rows, tasks = [], []
    for key in _recent(view):
        count = current[key][0]
        row = dict(room=key, records=count, incoming={}, history={})
        rows.append(row)
        changed = key in old and old[key] != current[key]
        # An unchanged room may have no summary whatsoever. Do not load
        # individual originals for it until it is actually selected.
        if not changed and not cases.get(key):
            group = "incoming" if past and key not in old else "history"
            row[group] = dict(pending=count)
            tasks.append((row, None, set()))
            continue
        try:
            tree = branch._tree(view, key)
            if len(tree.identities) != count:
                raise SummaryError("room_visibility_changed")
            if changed:
                prior = branch._tree(past, key)
                if any(tree.identities.get(rid) != identity or tree.parents[rid] != prior.parents[rid]
                       for rid, identity in prior.identities.items()):
                    raise SummaryError("history_changed")
                fresh = tree.identities.keys() - prior.identities.keys()
            else:
                fresh = set(tree.identities) if past and key not in old else set()
            states = _coverage(view, tree, cases.get(key, ()), row)
        except SummaryError as exc:
            row.update(held=count, reason=str(exc))
            continue
        row["incoming"] = dict(Counter(states.get(k, "pending") for k in fresh))
        row["history"] = dict(Counter(states.get(k, "pending") for k in tree.identities.keys() - fresh))
        tasks.append((row, fresh, set(states)))
    if sum(r["records"] for r in rows) != sum(c for c, _ in current.values()):
        raise SummaryError("summary_inventory_mismatch")
    return rows, tasks, len(old.keys() - current.keys())


def _fold_bounds(tree, *, view=None, edition=trial.EDITION, legacy_forks=False):
    """Inclusive positions of each exchange with visible process text, per source branch."""
    turns, folded = defaultdict(list), set()
    for bid, path in tree.paths.items():
        start = 0
        while start < len(path):
            end = start + 1
            while end < len(path) and path[end]["role"] == "assistant":
                end += 1
            if path[start]["role"] == "user":
                rid = path[start]["record_id"]
                # Old v2 previews grouped each path separately. Replay only.
                key = (bid, rid) if legacy_forks else rid
                turns[key].append((bid, start, end))
                if any(tree.identities[r["record_id"]][4] in trial.PROCESS_PHASES for r in path[start:end]):
                    folded.add(key)
            start = end
    bounds = {}
    for key in folded:
        # The tree has one parent per record. Equal end IDs therefore mean the
        # whole exchange is shared. A fork inside it cannot fit one branch scope,
        # even when the representative path alone has a complete, plain reply.
        spans = turns[key]
        endings = {tree.paths[bid][end - 1]["record_id"] for bid, _, end in spans}
        bid, start, end = spans[0]
        complete = len(endings) == 1 and trial.ends_in_body(
            tree.paths[bid][start:end], branch.SOURCE, edition=edition, view=view)
        for bid, start, end in spans:
            for pos in range(start, end):
                bounds[bid, pos] = (start if complete else -1, end - 1)
    return bounds


def _split(view, key, tree, rows, revision, holds, *, edition=trial.EDITION, bounds=None):
    """A bad original should not drop valid neighbours or join across the gap."""
    bid = rows[0]["branch_id"]
    def retry(part):
        return _split(view, key, tree, part, revision, holds, edition=edition, bounds=bounds)

    def hold(part, reason):
        holds.extend(dict(branch=bid, position=r["position"], reason=reason) for r in part)

    try:
        plan, manifests = batch.segment(view, key, tree, rows, revision, edition=edition)
    except SummaryError as exc:
        # Isolate faults at exchange boundaries. Never salvage one half of a reply.
        cuts = [i for i in range(1, len(rows)) if not bounds or
                bounds.get((bid, rows[i - 1]["position"]), (None, None))[1] in (None, rows[i - 1]["position"])]
        if not cuts:
            hold(rows, str(exc) if len(rows) == 1 else "linked_turn_original")
            return
        middle = min(cuts, key=lambda i: abs(i - len(rows) // 2))
        yield from retry(rows[:middle])
        yield from retry(rows[middle:])
    else:
        if bounds:
            # Check actual writer inputs, including breaks at private links,
            # already-written records, branch forks and per-call size limits.
            blocked = set()
            for manifest in manifests:
                sel = manifest["selector"]
                lo, stop = sel["start"], sel["start"] + sel["count"]
                for pos in range(lo, stop):
                    first, last = bounds.get((bid, pos), (pos, pos))
                    if first < lo or last >= stop:
                        blocked.add(pos)
            if blocked:
                for excluded, part in groupby(rows, key=lambda r: r["position"] in blocked):
                    if excluded:
                        hold(part, "linked_turn_original")
                    else:
                        yield from retry(list(part))
                return
        yield plan, manifests


def _select(view, tasks, limit, groups, *, skip_short=False, edition=trial.EDITION, whole_turns=True,
            legacy_forks=False):
    staged = []
    for group in groups:
        for row, fresh, occupied in tasks:
            if not limit:
                return staged
            if not row[group].get("pending"):
                continue
            key = row["room"]
            try:
                tree = branch._tree(view, key)
            except SummaryError as exc:
                row["blocked"] = str(exc)
                continue
            wanted = tree.identities.keys() - occupied
            if fresh is not None:
                wanted = wanted & fresh if group == "incoming" else wanted - fresh
            if len(wanted) != row[group]["pending"]:
                raise SummaryError("summary_inventory_mismatch")
            revision = tree.revision()
            bounds = (_fold_bounds(tree, view=view, edition=edition, legacy_forks=legacy_forks)
                      if whole_turns and edition in sparse.EDITIONS else None)
            holds = row.setdefault("exceptions", [])
            for _, path in branch._segments(tree, wanted):
                pos = 0
                while limit and pos < len(path):
                    part = path[pos:pos+limit]
                    pos += len(part)
                    for private, span in groupby(part, key=lambda r: batch.hold_reference(view, r, edition)):
                        if private:
                            holds.extend(dict(branch=r["branch_id"], position=r["position"],
                                              reason="private_reference") for r in span)
                            continue
                        for plan, manifests in _split(view, key, tree, list(span), revision, holds,
                                                      edition=edition, bounds=bounds):
                            # Never detach a short correction from a longer surrounding segment.
                            if skip_short and len(part) == len(path) and plan["chars"] <= sparse.PREVIEW_CHARS:
                                holds.extend(dict(branch=plan["branch"], position=link["position"],
                                                  reason="short_original")
                                             for m in manifests for link in m["links"].values())
                                continue
                            staged.append((plan, manifests))
                            limit -= plan["records"]
    return staged


def _verify_selection(staged, cases):
    """Verify coverage by room and original ID, independently of branch positions."""
    claimed = set()
    for plan, manifests in staged:
        key = plan["room"]
        records = [(key, link["record_id"]) for m in manifests for link in m["links"].values()]
        if (len(records) != plan["records"] or len(set(records)) != len(records)
                or not claimed.isdisjoint(records)):
            raise SummaryError("overlapping_summary_batch")
        claimed.update(records)
    if any((key, rid) in claimed for key, windows in cases.items() for _, ids in windows for rid in ids):
        raise SummaryError("previous_window_in_summary_batch")


def inventory_plan(gateway, cabinet, *, edition=sparse.MASKED, progress=None):
    """Price and bind the remaining archive without claiming windows or funding calls."""
    if edition not in sparse.EDITIONS:
        raise SummaryError("unknown_batch_writer_edition")
    cases = batch.windows(cabinet, gateway.agent_id)
    totals, holds = Counter(), Counter()
    rooms, reserved = [], Decimal(0)
    with trial.room_snapshot(gateway) as view:
        inventory = room._inventory(view)
        for key in _recent(view):
            count, digest = inventory[key]
            occupied = set().union(*(ids for _, ids in cases.get(key, ())))
            if occupied:
                tree = branch._tree(view, key)
                if not occupied <= tree.identities.keys() or len(tree.identities) != count:
                    raise SummaryError("saved_window_not_in_room")
            pending = count - len(occupied)
            row = dict(room=key, history=dict(pending=pending))
            staged = _select(view, [(row, None, occupied)], pending, ("history",),
                             skip_short=True, edition=edition)
            _verify_selection(staged, cases)
            info = batch.describe(gateway.agent_id, staged)
            held = Counter(h["reason"] for h in row.get("exceptions", []))
            if row.get("blocked"):
                held["blocked_room"] += pending
            if info["records"] + sum(held.values()) != pending:
                raise SummaryError("summary_inventory_mismatch")
            holds.update(held)
            totals.update(originals=count, already_planned=len(occupied), held=sum(held.values()),
                          records=info["records"], chars=info["chars"], windows=info["windows"],
                          selected_rooms=info["rooms"])
            reserved += Decimal(info["reserved_usd"])
            rooms.append(dict(room=key, revision=digest, total=count, held=dict(held),
                              occupied=trial.fingerprint(sorted(occupied)), selection=info))
            if progress:
                progress(len(rooms), len(inventory), dict(totals))
    if totals["originals"] != sum(c for c, _ in inventory.values()):
        raise SummaryError("summary_inventory_mismatch")
    return dict(schema="echo-summary-archive-preview-v2", edition=edition, rooms=rooms, totals=dict(totals),
                held=dict(holds), reserved_usd=str(reserved), authorized=False)


def preview_slice(gateway, cabinet, digest, *, start, budget, expected_batch=None):
    """Rebuild a bounded portion of a pinned preview. This never authorizes an API call."""
    if (not re.fullmatch("[a-f0-9]{64}", digest) or type(start) is not int or start < 0
            or not isinstance(budget, Decimal) or not budget.is_finite() or not 0 < budget <= 20):
        raise SummaryError("invalid_preview_slice")
    preview = trial._read(cabinet / f"archive-preview-{digest}.json")
    if (trial.fingerprint(preview) != digest or preview["schema"] not in (
            "echo-summary-archive-preview-v1", "echo-summary-archive-preview-v2")
            or preview["edition"] not in sparse.EDITIONS or start >= len(preview["rooms"])):
        raise SummaryError("archive_preview_changed")
    cases = batch.windows(cabinet, gateway.agent_id)
    remaining, staged, stop = budget, [], start
    replan_required = False
    with trial.room_snapshot(gateway) as view:
        inventory = room._inventory(view)
        for entry in preview["rooms"][start:]:
            info = entry["selection"]
            if not info["records"]:
                stop += 1
                continue
            amount = Decimal(info["reserved_usd"])
            if amount > remaining:
                break
            key = entry["room"]
            occupied = set().union(*(ids for _, ids in cases.get(key, ())))
            if (inventory.get(key) != (entry["total"], entry["revision"])
                    or trial.fingerprint(sorted(occupied)) != entry["occupied"]):
                raise SummaryError("archive_room_changed")
            pending = entry["total"] - len(occupied)
            row = dict(room=key, history=dict(pending=pending))
            plans = _select(view, [(row, None, occupied)], pending, ("history",),
                            skip_short=True, edition=preview["edition"])
            if batch.describe(gateway.agent_id, plans) != info:
                # Only an exact replay of the pinned selection can explain a
                # legacy difference. Never freeze a slice containing one.
                row = dict(room=key, history=dict(pending=pending))
                plans = _select(view, [(row, None, occupied)], pending, ("history",),
                                skip_short=True, edition=preview["edition"], legacy_forks=True,
                                whole_turns=preview["schema"] == "echo-summary-archive-preview-v2")
                if batch.describe(gateway.agent_id, plans) != info:
                    raise SummaryError("archive_scope_changed")
                replan_required = True
            staged.extend(plans)
            remaining -= amount
            stop += 1
    if not staged:
        raise SummaryError("no_whole_room_within_slice")
    _verify_selection(staged, cases)
    selection = batch.describe(gateway.agent_id, staged)
    stamp = trial.fingerprint(selection)
    if expected_batch is not None:
        if stamp != expected_batch:
            raise SummaryError("archive_slice_changed")
        if replan_required:
            raise SummaryError("archive_replan_required")
        if batch.freeze(cabinet, gateway.agent_id, staged) != stamp:
            raise SummaryError("summary_batch_changed")
    result = dict(preview=digest, start=start, next_start=stop, batch=stamp, frozen=expected_batch is not None,
                  selection={k: selection[k] for k in ("rooms", "records", "windows", "chars", "reserved_usd")})
    if replan_required:
        result["replan_required"] = True
    return result


def whole_room(gateway, cabinet, key, *, edition=trial.EDITION, expected_batch=None):
    """Plan one untouched room, accounting for every original before freezing any work."""
    if edition not in sparse.EDITIONS:
        raise SummaryError("unknown_batch_writer_edition")
    cases = batch.windows(cabinet, gateway.agent_id)
    if cases.get(key):
        raise SummaryError("room_already_started")
    with trial.room_snapshot(gateway) as view:
        count = room._inventory(view).get(key, (0,))[0]
        if not count:
            raise SummaryError("room_not_visible")
        row = dict(room=key, history=dict(pending=count))
        staged = _select(view, [(row, None, set())], count, ("history",), skip_short=True, edition=edition)
    _verify_selection(staged, cases)
    holds = row.get("exceptions", [])
    info = batch.describe(gateway.agent_id, staged)
    if (not staged or row.get("blocked") or info["records"] + len(holds) != count
            or len({(h["branch"], h["position"]) for h in holds}) != len(holds)):
        raise SummaryError("whole_room_coverage_incomplete")
    stamp = trial.fingerprint(info)
    if expected_batch is not None:
        if expected_batch != stamp:
            raise SummaryError("whole_room_selection_changed")
        if batch.freeze(cabinet, gateway.agent_id, staged) != stamp:
            raise SummaryError("summary_batch_changed")
    return dict(batch=stamp, edition=edition, total=count, frozen=expected_batch is not None,
                held=dict(Counter(h["reason"] for h in holds)),
                selection={k: info[k] for k in ("rooms", "records", "windows", "chars", "reserved_usd")})


def prepare(gateway, cabinet, *, earlier=None, limit=0, scope="both", save=False, report_only=False,
            skip_short=False):
    if (type(limit) is not int or limit < 0 or scope not in ("both", "history", "incoming")
            or (earlier is None and scope == "incoming") or (save and report_only)
            or (earlier is not None and earlier.agent_id != gateway.agent_id)):
        raise SummaryError("invalid_backlog_scope")
    groups = ("incoming", "history") if scope == "both" else (scope,)
    cases = batch.windows(cabinet, gateway.agent_id)
    with trial.room_snapshot(gateway) as view, (trial.room_snapshot(earlier) if earlier else nullcontext()) as past:
        rows, tasks, vanished = _count(view, past, cases)
        staged = _select(view, tasks, limit, groups, skip_short=skip_short)
    totals = dict(rooms=len(rows), records=sum(r["records"] for r in rows),
                  held=sum(r.get("held", 0) for r in rows), no_longer_visible=vanished,
                  exceptions=sum(len(r.get("exceptions", [])) for r in rows),
                  reasons=dict(Counter(item["reason"] for r in rows for item in r.get("exceptions", []))),
                  blocked_rooms=sum("blocked" in r for r in rows))
    for group in ("incoming", "history"):
        counts = Counter()
        for row in rows:
            counts.update(row[group])
        totals[group] = dict(counts)
    if totals["held"] + sum(sum(totals[g].values()) for g in ("incoming", "history")) != totals["records"]:
        raise SummaryError("summary_inventory_mismatch")
    report = dict(schema="echo-summary-backlog-v1", principal=gateway.agent_id, source=branch.SOURCE,
                  compared=earlier is not None, scope=scope, limit=limit, totals=totals, rooms=rows)
    if staged:
        _verify_selection(staged, cases)
        info = batch.describe(gateway.agent_id, staged)
        if info["records"] > limit:
            raise SummaryError("summary_batch_too_large")
        report["selection"] = {k: info[k] for k in ("rooms", "records", "windows", "chars", "reserved_usd")}
        report["batch"] = trial.fingerprint(info)
        if save:
            batch.freeze(cabinet, gateway.agent_id, staged)
    if save or report_only:
        cabinet.mkdir(parents=True, exist_ok=True)
        path = cabinet / f"backlog-{trial.fingerprint(report)}.json"
        if not trial._publish(path, report) and trial._read(path) != report:
            raise SummaryError("backlog_report_changed")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    inventory = actions.add_parser("inventory-plan", help="Price remaining whole-reply drafts offline. No funding.")
    inventory.add_argument("--save", action="store_true", help="Keep the private scope without reserving work.")
    portion = actions.add_parser("preview-slice", help="Recheck a sequence of whole rooms. No funding.")
    portion.add_argument("--preview", required=True)
    portion.add_argument("--start", type=int, required=True)
    portion.add_argument("--budget", type=Decimal, required=True)
    portion.add_argument("--expected-batch")
    whole = actions.add_parser("whole-room", help="Preview one new room, or freeze an exact prior preview.")
    whole.add_argument("--room", required=True)
    whole.add_argument("--expected-batch")
    whole.add_argument("--concise", action="store_true")
    whole.add_argument("--whole-reply", action="store_true")
    whole.add_argument("--speaker", action="store_true", help="Use the speaker-aware whole-reply writer.")
    whole.add_argument("--masked", action="store_true", help="Mask links and email in the writer input.")
    plan = actions.add_parser("plan", help="Offline. Default is inventory only.")
    plan.add_argument("--previous-db", type=Path)
    plan.add_argument("--max-records", type=int, default=0)
    plan.add_argument("--include-short", action="store_true", help="Also draft isolated segments of at most 120 characters.")
    plan.add_argument("--scope", choices=("both", "history", "incoming"), default="both")
    save = plan.add_mutually_exclusive_group()
    save.add_argument("--save", action="store_true", help="Freeze the selected records. No funding.")
    save.add_argument("--report-only", action="store_true", help="Keep the report without claiming any records.")
    inspect = actions.add_parser("check", help="Screen a frozen batch offline, without charging or sending.")
    inspect.add_argument("--batch", required=True)
    finish = actions.add_parser("finish", help="Save local fixes and a text-free fallback list. No model calls.")
    finish.add_argument("--batch", required=True)
    links_preview = actions.add_parser("inspect-links", help="Count locally maskable links outside a single-room batch.")
    links_preview.add_argument("--batch", required=True)
    triage = actions.add_parser("triage", help="Check finished drafts and group remaining issues offline.")
    triage.add_argument("--batch", required=True)
    triage.add_argument("--save", action="store_true", help="Keep separate local repairs and a text-free review list.")
    links = actions.add_parser("link-process", help="Preview short process originals for the local review appendix.")
    links.add_argument("--batch", required=True)
    links.add_argument("--save", action="store_true", help="Save pointers only, without granting review credit.")
    repairs = actions.add_parser("repair-references", help="Preview local citation fixes without sending anything.")
    repairs.add_argument("--batch", required=True)
    repairs.add_argument("--dates", action="store_true", help="Only repair date metadata and explicit date pointers.")
    repairs.add_argument("--save", action="store_true", help="Keep separate unapproved revisions.")
    run = actions.add_parser("run", help="Explicitly fund and run a previously frozen batch.")
    run.add_argument("--batch", required=True)
    run.add_argument("--after-pilot", help="Recheck this earlier trial before reserving a follow-on batch.")
    run.add_argument("--cumulative-limit", required=True, type=Decimal)
    run.add_argument("--batch-limit", required=True, type=Decimal)
    args = parser.parse_args(argv)
    cabinet = room.single.transport.protected(room.single.PRIVATE_ROOT / "real-summary-rooms")
    gateway = ReadonlyGateway.from_environment()
    if args.action == "inventory-plan":
        preview = inventory_plan(gateway, cabinet)
        result = {k: v for k, v in preview.items() if k != "rooms"}
        result["fingerprint"] = trial.fingerprint(preview)
        if args.save:
            cabinet.mkdir(parents=True, exist_ok=True)
            path = cabinet / ("archive-preview-" + result["fingerprint"] + ".json")
            if not trial._publish(path, preview) and trial._read(path) != preview:
                raise SummaryError("archive_preview_changed")
    elif args.action == "preview-slice":
        result = preview_slice(gateway, cabinet, args.preview, start=args.start, budget=args.budget,
                               expected_batch=args.expected_batch)
    elif args.action == "whole-room":
        result = whole_room(gateway, cabinet, args.room, expected_batch=args.expected_batch,
                            edition=sparse.MASKED if args.masked else
                            sparse.SPEAKER if args.speaker else
                            sparse.WHOLE_REPLY if args.whole_reply else
                            sparse.CONCISE if args.concise else trial.EDITION)
    elif args.action == "plan":
        previous = (ReadonlyGateway(str(args.previous_db.resolve(strict=True)), gateway.agent_id)
                    if args.previous_db else None)
        report = prepare(gateway, cabinet, earlier=previous, limit=args.max_records, scope=args.scope,
                         save=args.save, report_only=args.report_only, skip_short=not args.include_short)
        result = {k: report[k] for k in ("totals", "batch", "selection") if k in report}
        result.update(frozen=args.save and "batch" in report, report_saved=args.save or args.report_only,
                      report=trial.fingerprint(report))
    elif args.action == "check":
        result = batch.check(gateway, cabinet, args.batch)
    elif args.action == "finish":
        result = batch.finish(gateway, cabinet, args.batch)
    elif args.action == "inspect-links":
        result = batch.inspect_held_links(gateway, cabinet, args.batch)
    elif args.action == "triage":
        result = batch.triage_completed(gateway, cabinet, args.batch, save=args.save)
    elif args.action == "link-process":
        result = batch.link_short_process(gateway, cabinet, args.batch, save=args.save)
    elif args.action == "repair-references":
        result = batch.repair_references(gateway, cabinet, args.batch, save=args.save, dates=args.dates)
    else:
        result = batch.execute(gateway, cabinet, args.batch, cumulative_limit=args.cumulative_limit,
                               batch_limit=args.batch_limit, after_pilot=args.after_pilot)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
