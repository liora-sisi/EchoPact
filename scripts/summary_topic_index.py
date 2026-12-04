"""Publish only reviewed topic labels and citation positions to a private, immutable file."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import re

from backend.mcp.readonly_server import ReadonlyGateway
from backend.memory import reviewed_topics, summary_window_trial as trial
from backend.memory.caretaker_summary import SummaryError
from backend.memory.summary_event_booklet import HARD_LINKS
from backend.memory.summary_reading_card import compact, fingerprint
from scripts.prepare_summary_comprehensive_comparison import PRIVATE_ROOT


def _followup(facts, positions, records):
    """An optional reading position, never an inferred decision or a new fact."""
    changes = [f for f in facts if f["event"].get("replaced_by")]
    if len(changes) == 1:
        old = changes[0]
        later = facts[old["event"]["replaced_by"] - 1]
        before = max(positions[r] for r in old["evidence_ids"])
        end = max(positions[r] for r in later["evidence_ids"])
        if end > before:
            return {"kind": "plan_update", "span": end}
    if changes:
        return None
    # For an unresolved exchange only follow the very question we displayed.
    pending = [f for f in facts if f["event"]["status"] == "unknown"]
    if len(pending) == 1 and len(pending[0]["evidence_ids"]) == 2:
        a, b = sorted(positions[r] for r in pending[0]["evidence_ids"])
        if records[a[0]]["role"] == "user" and records[b[0]]["role"] == "assistant":
            return {"kind": "unresolved_reply", "after": a, "span": b}
    return None


def _link_changes(answer, events, positions):
    """Expose only a whole, unambiguous pair. Never clip a chain or pick a side of a conflict."""
    links = [r for r in answer["relations"] if r["kind"] in HARD_LINKS]
    degree = Counter(r[k] for r in links for k in ("from_event", "to_event"))
    order = {e["event_id"]: i for i, e in enumerate(answer["events"])}
    for link in links:
        old, new = link["to_event"], link["from_event"]
        if link["kind"] not in ("updates", "corrects") or degree[old] != 1 or degree[new] != 1:
            continue
        before, after = events[order[old]], events[order[new]]
        refs = sorted(positions[sid] for sid in link["evidence_ids"])
        left = [s for s in refs if s in before["spans"]]
        right = [s for s in refs if s in after["spans"]]
        if left and right and left + right == refs and left[-1][0] < right[0][0]:
            before["change"] = dict(kind=link["kind"], target=order[new], before=left, after=right)


def publish(gateway, directories, destination, *, with_followups=False, with_changes=False):
    windows, covered = [], set()
    for directory in directories:
        window = trial.current(gateway, directory)
        manifest, records, prepared = window
        view = trial.read_trial(directory, window)
        if not view.get("reviewed_for_window"):
            raise SummaryError("window_needs_source_review")
        revised = view["edition"] == "reviewer_revision"
        receipt = trial._read(directory / ("revised-answer.json" if revised else "first-answer.json"))
        members = [[manifest["links"][r["record_id"]]["record_id"], manifest["links"][r["record_id"]]["sha256"]]
                   for r in records]
        scope = manifest["selector"]
        positions = {(scope["source"], scope["room"], scope["branch"], pos)
                     for pos in range(scope["start"], scope["start"] + len(members))}
        if covered.intersection(positions):
            raise SummaryError("overlapping_reviewed_windows")
        covered.update(positions)
        indices = {r["record_id"]: i for i, r in enumerate(records)}
        positions_by_id = {sid: (indices[s["record_id"]], s["start"], s["end"] - s["start"])
                           for sid, s in prepared["catalog"].items()}
        events = []
        for event in receipt["answer"]["events"]:
            positions_by_ref = {}
            for fact in event["facts"]:
                refs = list(fact["evidence_ids"])
                if fact["supersedes"]:
                    refs.extend(fact["supersedes"]["evidence_ids"])
                for ref in refs:
                    positions_by_ref[ref] = positions_by_id[ref]
            entry = {"topic": event["topic"], "spans": sorted(set(positions_by_ref.values()))}
            if with_followups:
                followup = _followup(event["facts"], positions_by_ref, records)
                if followup:
                    entry["followup"] = followup
            events.append(entry)
        if with_changes:
            _link_changes(receipt["answer"], events, positions_by_id)
        windows.append({**scope, "members": members, "events": events, "answer": fingerprint(receipt),
                        "branch_sha256": manifest["branch_sha256"]})
    if not windows:
        raise SummaryError("empty_reviewed_topic_index")
    windows.sort(key=lambda w: (w["source"], w["room"], w["branch"], w["start"]))
    index = {"schema": reviewed_topics.SCHEMA, "principal": gateway.agent_id, "windows": windows}
    if len(compact(index)) > reviewed_topics.MAX_INDEX_BYTES:
        raise SummaryError("reviewed_topic_index_exceeds_budget")
    destination.mkdir(parents=True, exist_ok=True)
    path = destination / f"reviewed-topics-{fingerprint(index)}.json"
    if not trial._publish(path, index) and path.read_bytes() != compact(index):
        raise SummaryError("existing_reviewed_topic_index_differs")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--with-followups", action="store_true",
                        help="Include an optional later citation for a changed plan or unresolved exchange.")
    parser.add_argument("--with-changes", action="store_true",
                        help="Keep isolated reviewed update pairs for local dialogue previews.")
    parser.add_argument("trials", nargs="+", help="Names of reviewed windows in the private trial cabinet.")
    args = parser.parse_args()
    root = (PRIVATE_ROOT / "real-summary-windows").resolve()
    windows = []
    for name in args.trials:
        if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,79}", name):
            parser.error("invalid trial name")
        directory = (root / name).resolve(strict=True)
        if directory.parent != root:
            parser.error("trial outside private cabinet")
        windows.append(directory)
    path = publish(ReadonlyGateway.from_environment(), windows, PRIVATE_ROOT / "real-summary-search" / "indexes",
                   with_followups=args.with_followups, with_changes=args.with_changes)
    print(json.dumps({"index": path.name, "windows": len(windows)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
