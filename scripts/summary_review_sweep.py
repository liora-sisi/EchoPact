"""Screen existing private room drafts offline. No model calls, approvals or publication."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import re
import sqlite3

from backend.memory import summary_window_trial as trial
from backend.memory.caretaker_summary import SummaryError
from backend.memory.summary_review_sweep import Sweep
from scripts import summary_correction_review as corrections
from scripts import summary_review_assist as assist
from scripts import summary_room_trial as room


def screen(gateway, directory, *, joined=(), rotation=0, save=False, at=None):
    plan = trial._read(directory / "room-plan.json")
    if plan["principal"] != gateway.agent_id or not plan["jobs"]:
        raise SummaryError("original_window_unavailable")
    scanner = Sweep()
    with trial.room_snapshot(gateway) as snapshot:
        assist.seed_context(snapshot, plan, scanner)
        queue, audit = room.collect_reviews(snapshot, directory, plan, joined, assistant=scanner)
        report = scanner.report(audit)
        result = scanner.build(queue, report, rotation=rotation)
        if at is not None:
            selected = scanner.evidence(result, at)
            group = selected["group"]
            cards = {p for detail in group["details"] for p in detail["cards"]}
            selected["cards"] = [dict(position=c["position"], points=assist._card_points(snapshot, plan, c))
                                 for c in report["cards"] if c["position"] in cards]
            selected["windows"] = [w for g in queue["groups"] for w in g["windows"] if w["start"] in group["starts"]]
    if save:
        for prefix, data in (("audit", audit), ("review-queue", queue), ("source-checks", report),
                             ("review-sweep", result)):
            corrections._save(directory, prefix, data)
    return result if at is None else dict(result, selected=selected)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial", action="append", required=True, help="Repeat for each frozen trial.")
    parser.add_argument("--joined", nargs=2, action="append", default=[], metavar=("TRIAL", "JOINED"),
                        help="Credit an already reviewed combined edition in the named trial.")
    parser.add_argument("--rotation", type=int, default=0, help="Rotate controls within each unchanged pool.")
    parser.add_argument("--save", action="store_true", help="Keep immutable local reports without chat text.")
    parser.add_argument("--show", type=int, choices=range(1, 21), help="Show the first N groups per lane and trial.")
    parser.add_argument("--at", type=int, help="Expand one focus group into checked source pointers, by window start.")
    args = parser.parse_args(argv)
    names = args.trial + [other for _, other in args.joined]
    if (args.rotation < 0 or len(set(names)) != len(names)
            or (args.at is not None and (args.at < 0 or len(args.trial) != 1))
            or any(parent not in args.trial for parent, _ in args.joined)
            or not all(re.fullmatch(r"[a-z0-9][a-z0-9-]{0,45}", name) for name in names)):
        parser.error("invalid or duplicate trial, joined assignment or rotation")
    root = room.single.PRIVATE_ROOT / "real-summary-rooms"
    gateway = room.ReadonlyGateway.from_environment()
    extras = defaultdict(list)
    for name, other in args.joined:
        extras[name].append(other)
    failed = 0
    for name in args.trial:
        output = dict(trial=name, semantic_approval_granted=False)
        try:
            directory = room.single.transport.protected(root / name)
            joined = [room.single.transport.protected(root / other) for other in extras[name]]
            result = screen(gateway, directory, joined=joined, rotation=args.rotation, save=args.save, at=args.at)
            if args.at is not None:
                output["selected"] = result.pop("selected")
            output.update(result["totals"], fingerprint=trial.fingerprint(result))
            if args.show:
                output.update(focus_groups=result["focus"][:args.show], sample_groups=result["sample"][:args.show])
        except (ValueError, TypeError, OSError, KeyError, IndexError, sqlite3.Error) as exc:
            # Do not print private data from parse errors, paths or database messages.
            failed += 1
            output["error"] = str(exc) if isinstance(exc, SummaryError) else "review_material_unavailable"
        print(json.dumps(output), flush=True)
    return int(bool(failed))


if __name__ == "__main__":
    raise SystemExit(main())
