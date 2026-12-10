"""Rehearse the caretaker input locally. Stdin questions, counts only on stdout."""
import argparse
from collections import Counter
import json
import sys

from backend.memory.passage_caretaker import PassageCaretaker, question_guard
from backend.memory.semantic_shadow import LocalEncoder, SemanticError
from scripts import summary_finder
from scripts import summary_room_trial as room


def compare(runner, questions, *, as_of, cabinet, stamp):
    if not 1 <= len(questions) <= 64:
        raise SemanticError("invalid_question_count")
    eligible = list(dict.fromkeys(q for q in questions if question_guard(q, as_of)["decision"] == "eligible"))
    hints = {}
    if eligible:
        try:
            report = summary_finder.inspect(runner.bridge.base.gateway, cabinet, stamp, eligible)
            hints = dict(zip(eligible, report["suggestions"], strict=True))
        except Exception:
            # Preserve the distinction between an unavailable batch and a miss.
            hints = {}
    for n, query in enumerate(questions, 1):
        result = runner.run(query, as_of=as_of, summary_lookup=hints.__getitem__)
        audit = result["audit"]
        summary = audit["summary"]
        seed = audit.get("selection", {}).get("audit", {}).get("seed")
        rows = list(seed["local"].values()) if seed else []
        distinct = None
        if summary == "added":
            distinct = all(row["record_id"] != rows[-1]["record_id"] for row in rows[:-1])
        yield dict(number=n, status=result["status"], lexical=audit.get("lexical_cards"),
                   passages=dict(Counter(audit["passages"])), summary=summary,
                   summary_new_record=distinct, reserve=list(audit["reserve"]),
                   cards=len(rows), chars=sum(len(r["text"]) for r in rows),
                   production_accepted=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("index", "model-directory", "batch", "as-of"):
        parser.add_argument("--" + option, required=True)
    args = parser.parse_args()
    gateway = room.ReadonlyGateway.from_environment()
    cabinet = room.single.transport.protected(room.single.PRIVATE_ROOT / "real-summary-rooms")
    questions = [q.strip() for q in sys.stdin if q.strip()]
    runner = PassageCaretaker(gateway.db_path, gateway.agent_id, args.index, LocalEncoder(args.model_directory))
    for counts in compare(runner, questions, as_of=args.as_of, cabinet=cabinet, stamp=args.batch):
        print(json.dumps(counts), flush=True)


if __name__ == "__main__":
    main()
