"""Bind a local source review to pairs of real passages, without approving whole drafts."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import closing
import json
import re
import sys

from backend.memory import reviewed_topics as topics
from backend.memory import summary_window_trial as trial
from backend.memory.caretaker_summary import SummaryError
from backend.memory.records_v1 import _connect_readonly
from scripts import summary_room_trial as room


LINKED = {"correction", "clarification", "withdrawal", "change"}
UNPAIRED = {"self_report", "confirmation", "unclear"}


def build(gateway, directory, queue, decisions):
    """Decisions name a group by its first pending position and cite exact source offsets."""
    plan = trial._read(directory / "room-plan.json")
    if (plan["principal"] != gateway.agent_id or queue["plan"] != trial.fingerprint(plan)
            or queue["schema"] != "echo-room-review-queue-v1" or not isinstance(decisions, list)):
        raise SummaryError("correction_review_scope_mismatch")
    groups = {g["windows"][0]["start"]: g for g in queue["groups"] if g["priority"] == "correction"}
    jobs = {p: job for job in plan["jobs"] for p in range(job["start"], job["start"] + job["count"])}
    scope = (plan["branch"], plan["room"], plan["source"])
    windows = {}

    def bind(point):
        if (not isinstance(point, list) or len(point) != 3 or any(type(v) is not int for v in point)
                or point[0] not in jobs):
            raise SummaryError("invalid_correction_position")
        pos, offset, length = point
        job = jobs[pos]
        start = job["start"]
        if start not in windows:
            windows[start] = room._current_job(gateway, directory, plan, job)[1][0]["links"]
        link = windows[start][f"m{pos-start+1}"]
        bound = [pos, link["record_id"], link["sha256"], offset, length]
        try:
            body, _ = topics._checked_passage(conn, gateway.agent_id, scope, bound)
        except (ValueError, OverflowError) as exc:
            raise SummaryError("correction_source_unavailable") from exc
        phrase = body[offset:offset+length]
        if not phrase.strip():
            raise SummaryError("empty_correction_passage")
        return bound, topics.literal_key(phrase)

    covered, seen, cases = set(), set(), []
    with closing(_connect_readonly(gateway.db_path)) as conn:
        conn.execute("BEGIN")
        if topics.branch_fingerprint(conn, scope) != plan["branch_sha256"]:
            raise SummaryError("room_window_no_longer_matches")
        for row in decisions:
            if (not isinstance(row, list) or len(row) not in (3, 4) or type(row[0]) is not int
                    or row[0] not in groups or not isinstance(row[1], str)
                    or row[1] not in (LINKED if len(row) == 4 else UNPAIRED)):
                raise SummaryError("invalid_correction_decision")
            key, kind, *points = row
            group = groups[key]
            members = {w["start"] for w in group["windows"]} | set(group["reviewed_context"])
            passages = [bind(p) for p in points]
            bound = [p for p, _ in passages]
            if not any(jobs[p[0]]["start"] in members for p in points):
                raise SummaryError("correction_outside_review_group")
            if len(points) == 2:
                a, b = points
                if (a[0], a[1] + a[2]) > (b[0], b[1]):
                    raise SummaryError("correction_must_follow_original")
            signature = trial.fingerprint(bound)
            if signature in seen:
                raise SummaryError("duplicate_correction_decision")
            seen.add(signature)
            covered.add(key)
            case = dict(group=key, kind=kind, passages=bound)
            if len(bound) == 2 and passages[0][1]:
                case["literal_key"] = passages[0][1]
            cases.append(case)
    if not cases:
        raise SummaryError("empty_correction_review")
    return dict(schema="echo-reviewed-corrections-v1", principal=gateway.agent_id, source=plan["source"],
                room=plan["room"], branch=plan["branch"], branch_sha256=plan["branch_sha256"],
                queue=trial.fingerprint(queue), cases=cases, groups=len(covered), remaining_groups=len(groups)-len(covered),
                semantic_approval_granted=False)


def _save(directory, prefix, value):
    path = directory / f"{prefix}-{trial.fingerprint(value)}.json"
    if not trial._publish(path, value) and path.read_bytes() != trial.compact(value):
        raise SummaryError("existing_correction_review_differs")
    return path


def publish(directory, review, base_path):
    """Derive an opt-in index. Unpaired notes stay in the local review only."""
    index = trial._read(base_path)
    if (base_path.name != f"reviewed-topics-{trial.fingerprint(index)}.json"
            or index["schema"] != topics.SCHEMA or index["principal"] != review["principal"]
            or "corrections" in index or not topics.matches_review_scope(index, review)):
        raise SummaryError("correction_index_scope_mismatch")
    linked = [c for c in review["cases"] if c["kind"] in LINKED]
    if not linked:
        raise SummaryError("no_paired_corrections")
    scope = {k: review[k] for k in ("source", "room", "branch", "branch_sha256")}
    index["corrections"] = dict(scope, review=trial.fingerprint(review),
                                pairs=[c["passages"] for c in linked],
                                literal_keys=[c.get("literal_key") for c in linked])
    if len(trial.compact(index)) > topics.MAX_INDEX_BYTES:
        raise SummaryError("reviewed_topic_index_exceeds_budget")
    _save(directory, "correction-review", review)
    return _save(base_path.parent, "reviewed-topics", index)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial", required=True)
    parser.add_argument("--queue", required=True, help="SHA-256 of the private review queue")
    parser.add_argument("--save-with-index", help="SHA-256 of an unchanged local topic index")
    args = parser.parse_args(argv)
    if (not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,45}", args.trial)
            or not re.fullmatch(r"[a-f0-9]{64}", args.queue)
            or (args.save_with_index is not None and not re.fullmatch(r"[a-f0-9]{64}", args.save_with_index))):
        parser.error("invalid trial or fingerprint")
    root = room.single.PRIVATE_ROOT
    directory = room.single.transport.protected(root / "real-summary-rooms" / args.trial)
    queue = trial._read(directory / f"review-queue-{args.queue}.json")
    if trial.fingerprint(queue) != args.queue:
        raise SummaryError("correction_queue_changed")
    decisions = json.load(sys.stdin)
    review = build(room.ReadonlyGateway.from_environment(), directory, queue, decisions)
    report = dict(groups=review["groups"], remaining_groups=review["remaining_groups"],
                  kinds=dict(Counter(c["kind"] for c in review["cases"])), review=trial.fingerprint(review),
                  semantic_approval_granted=False)
    if args.save_with_index:
        folder = room.single.transport.protected(root / "real-summary-search" / "indexes")
        report["index"] = publish(directory, review, folder / f"reviewed-topics-{args.save_with_index}.json").name
    print(json.dumps(report))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError, TypeError) as exc:
        raise SystemExit(str(exc) if isinstance(exc, SummaryError) else "invalid_local_correction_input") from None
