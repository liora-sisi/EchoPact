"""Scan original dialogue and first drafts offline, optionally score against a separate review."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import re

from backend.memory import summary_review_assist as checks
from backend.memory import summary_window_trial as trial
from backend.memory.caretaker_summary import SummaryError
from backend.memory.summary_correction_cues import WIDTH
from scripts import summary_correction_review as corrections
from scripts import summary_room_trial as room


def _point(snapshot, plan, pos, offset=0, alternate=None):
    selector = dict(source=plan["source"], room=plan["room"], branch=plan["branch"], start=pos, count=1)
    manifest, records, _ = trial.load_window(snapshot.gateway, selector, snapshot=snapshot)
    if (manifest["branch_sha256"] != plan["branch_sha256"] or trial.process_record_kind(records[0]) is not None
            or records[0]["role"] not in ("user", "assistant")):
        raise SummaryError("review_assist_scope_changed")
    link = manifest["links"]["m1"]

    def pointer(start):
        if type(start) is not int or not 0 <= start < manifest["source_chars"]:
            raise SummaryError("review_assist_scope_changed")
        return dict(record_id=link["record_id"], expected_content_sha256=link["sha256"],
                    offset=start, length=min(WIDTH, manifest["source_chars"] - start))

    result = dict(position=pos, role=link["role"], expand=pointer(offset))
    if alternate is not None:
        result["also_expand"] = pointer(alternate)
    return result


def _card_points(snapshot, plan, hit):
    return [_point(snapshot, plan, p, hit["offsets"].get(str(p), 0), hit["alternatives"].get(str(p)))
            for p in checks.card_positions(hit)]


def seed_context(snapshot, plan, assistant):
    """Verify any continuation pointers before letting them supply review context."""
    tail = plan.get("continuation", {}).get("prior_dialogue", [])
    if (len(tail) > checks.LOOKBACK or any(type(p) is not int for p in tail)
            or tail != sorted(set(tail)) or any(p >= plan["jobs"][0]["start"] for p in tail)):
        raise SummaryError("review_assist_scope_changed")
    for pos in tail:
        _point(snapshot, plan, pos)
        assistant.recent.append(pos)


def scan(gateway, directory, *, card=None):
    """No answer key, joined drafts, revision text or reviewed index are used as candidate signals."""
    plan = trial._read(directory / "room-plan.json")
    if plan["principal"] != gateway.agent_id:
        raise SummaryError("original_window_unavailable")
    assistant = checks.SourceChecks()
    points = []
    with trial.room_snapshot(gateway) as snapshot:
        seed_context(snapshot, plan, assistant)
        audit = room._inspect_room(gateway, directory, plan, snapshot=snapshot, assistant=assistant)
        report = assistant.report(audit)
        if card is not None:
            hit = next((c for c in report["cards"] if c["position"] == card), None)
            if hit is None:
                raise SummaryError("review_card_not_found")
            points = _card_points(snapshot, plan, hit)
    return report, points


def _pinned(directory, name, digest):
    if not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise SummaryError("invalid_review_assist_fingerprint")
    data = trial._read(directory / f"{name}-{digest}.json")
    if trial.fingerprint(data) != digest:
        raise SummaryError("review_assist_checked_file_changed")
    return data


def grade(gateway, directory, report, against):
    review = _pinned(directory, "correction-review", against)
    queue = _pinned(directory, "review-queue", review["queue"])
    if (queue["plan"], queue["audit"]) != (report["plan"], report["audit"]):
        raise SummaryError("review_assist_comparison_mismatch")
    decisions = [[c["group"], c["kind"], *([p[0], p[3], p[4]] for p in c["passages"])] for c in review["cases"]]
    if corrections.build(gateway, directory, queue, decisions) != review:
        raise SummaryError("review_assist_comparison_mismatch")
    return checks.compare(report, review)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial", required=True)
    parser.add_argument("--against", help="Optional fingerprint of an independently stored correction review.")
    parser.add_argument("--card", type=int, help="Return read-only expansion pointers at this flagged position.")
    parser.add_argument("--show", type=int, choices=range(1, 21), help="List the first N flagged positions.")
    parser.add_argument("--save", action="store_true", help="Save immutable position-only reports in the trial.")
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,45}", args.trial):
        parser.error("invalid trial")
    directory = room.single.transport.protected(room.single.PRIVATE_ROOT / "real-summary-rooms" / args.trial)
    gateway = room.ReadonlyGateway.from_environment()
    report, points = scan(gateway, directory, card=args.card)
    output = dict(report["totals"], report=trial.fingerprint(report), semantic_approval_granted=False)
    if points:
        output["originals"] = points
    if args.show:
        output["positions"] = [c["position"] for c in report["cards"][:args.show]]
    if args.save:
        corrections._save(directory, "source-checks", report)
    if args.against:
        result = grade(gateway, directory, report, args.against)
        output["comparison"] = dict(paired=result["paired"], unpaired=result["unpaired"],
            direct=result["direct"], in_shortlist=result["in_shortlist"], context_only=len(result["context_only"]),
            further=len(result["further"]), inline=len(result["inline"]),
            both_excerpts_visible=len(result["both_excerpts_visible"]),
            with_alternate_only=len(result["with_alternate_only"]),
            missed=dict(Counter(m["reason"] for m in result["missed"])), fingerprint=trial.fingerprint(result))
        if args.save:
            corrections._save(directory, "source-comparison", result)
    print(json.dumps(output))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, TypeError, OSError, KeyError) as exc:
        raise SystemExit(str(exc) if isinstance(exc, SummaryError) else "invalid_review_assist_material") from None
