"""Count unfinished originals independently of export age. No calls until an explicit run."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import nullcontext
from decimal import Decimal
from itertools import groupby
import json
from pathlib import Path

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


def _split(view, key, tree, rows, revision, holds):
    """A bad original should not drop valid neighbours or join across the gap."""
    try:
        plan, manifests = batch.segment(view, key, tree, rows, revision)
    except SummaryError as exc:
        if len(rows) == 1:
            holds.append(dict(branch=rows[0]["branch_id"], position=rows[0]["position"], reason=str(exc)))
            return
        middle = len(rows) // 2
        yield from _split(view, key, tree, rows[:middle], revision, holds)
        yield from _split(view, key, tree, rows[middle:], revision, holds)
    else:
        yield plan, manifests


def _select(view, tasks, limit, groups, *, skip_short=False):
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
            holds = row.setdefault("exceptions", [])
            for _, path in branch._segments(tree, wanted):
                pos = 0
                while limit and pos < len(path):
                    part = path[pos:pos+limit]
                    pos += len(part)
                    for private, span in groupby(part, key=lambda r: batch.private_reference(view, r)):
                        if private:
                            holds.extend(dict(branch=r["branch_id"], position=r["position"],
                                              reason="private_reference") for r in span)
                            continue
                        for plan, manifests in _split(view, key, tree, list(span), revision, holds):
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
    if args.action == "plan":
        previous = (ReadonlyGateway(str(args.previous_db.resolve(strict=True)), gateway.agent_id)
                    if args.previous_db else None)
        report = prepare(gateway, cabinet, earlier=previous, limit=args.max_records, scope=args.scope,
                         save=args.save, report_only=args.report_only, skip_short=not args.include_short)
        result = {k: report[k] for k in ("totals", "batch", "selection") if k in report}
        result.update(frozen=args.save and "batch" in report, report_saved=args.save or args.report_only,
                      report=trial.fingerprint(report))
    elif args.action == "check":
        result = batch.check(gateway, cabinet, args.batch)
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
