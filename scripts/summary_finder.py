"""Private offline review: read one question per line on stdin. No network or writes."""
from __future__ import annotations

import argparse
import json
import sys

from backend.memory import summary_finder as finder, summary_window_trial as trial
from backend.memory import linked_reply
from backend.memory.caretaker_summary import SummaryError
from scripts import summary_batch as batch, summary_room_trial as room


def inspect(gateway, cabinet, stamp, questions):
    info, plans = batch._preflight(gateway, cabinet, stamp)
    if info["windows"] > finder.MAX_WINDOWS:
        raise SummaryError("too_many_review_windows")
    cases = [room.window_dir(cabinet / ref["trial"], job["start"])
             for ref, plan in zip(info["segments"], plans, strict=True) for job in plan["jobs"]]
    with trial.room_snapshot(gateway) as view:
        return finder.compare(view, cases, questions, lookup_route=batch.lookup_route)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", required=True)
    parser.add_argument("--show-originals", action="store_true", help="Print private matched quotes locally.")
    args = parser.parse_args()
    cabinet = room.single.transport.protected(room.single.PRIVATE_ROOT / "real-summary-rooms")
    gateway = room.ReadonlyGateway.from_environment()
    questions = [q.strip() for q in sys.stdin if q.strip()]
    result = inspect(gateway, cabinet, args.batch, questions)
    if args.show_originals:
        result["linked_turns"] = []
        for hits in zip(result["suggestions"], result["context_pointers"], result["process_pointers"], strict=True):
            turns = linked_reply.directory(gateway, hits)
            result["linked_turns"].append([linked_reply.read_turn(gateway, turn[-1]) for turn in turns])
    else:
        result["suggestions"] = [bool(item) for item in result["suggestions"]]
        result["context_pointers"] = [bool(item) for item in result["context_pointers"]]
        result["process_pointers"] = [bool(item) for item in result["process_pointers"]]
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
