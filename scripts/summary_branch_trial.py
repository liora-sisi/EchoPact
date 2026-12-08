"""Prepare official export additions as disjoint, branch-scoped local trials. No model calls."""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
from decimal import Decimal
from itertools import groupby
import json
from pathlib import Path
import re

from backend.mcp.readonly_server import ReadonlyGateway
from backend.memory import summary_window_trial as trial
from backend.memory.caretaker_summary import SummaryError
from backend.memory.summary_review_assist import LOOKBACK
from scripts import summary_room_trial as room


SOURCE = "chatgpt-official-export-v1"


@dataclass
class _Tree:
    paths: dict
    identities: dict
    parents: dict
    members: dict
    current: str

    def revision(self):
        return trial.fingerprint([self.identities, self.parents, self.members])


def _tree(view, key):
    paths, members = defaultdict(list), defaultdict(list)
    identities, parents = {}, {}
    rows = view.conn.execute("""SELECT b.branch_id,b.position,r.id,r.record_id,length(r.content) AS chars,
            r.verified,r.authority,r.conflict_group_id,r.role,r.source_ref
        FROM records_v1 r LEFT JOIN records_v1_branch_memberships b ON b.record_rowid=r.id
        WHERE r.conversation_id=? AND r.source_kind=? ORDER BY b.branch_id,b.position,r.id""", (key, SOURCE))
    for row in rows:
        branch, rid = row["branch_id"], row["record_id"]
        if not branch or not re.fullmatch(r"chatgpt_official_(?:0current|1branch)_[a-f0-9]{24}", branch):
            raise SummaryError("official_branch_required")
        path = paths[branch]
        if row["position"] != len(path):
            raise SummaryError("room_positions_not_contiguous")
        parent = path[-1]["record_id"] if path else None
        # The official adapter emits complete root-to-leaf paths. A second
        # predecessor would splice incompatible histories into one excerpt.
        if rid in parents and parents[rid] != parent:
            raise SummaryError("ambiguous_branch_parent")
        if rid not in identities:
            identities[rid] = room._official_record(view, row)
            parents[rid] = parent
        members[rid].append(branch)
        path.append(row)
    current = [branch for branch in paths if room._official_leaf(branch)]
    if len(current) != 1:
        raise SummaryError("unique_current_branch_required")
    return _Tree(dict(paths), identities, parents, dict(members), current[0])


def _prior_dialogue(tree, branch, start):
    positions = []
    path = tree.paths[branch]
    for pos in range(start - 1, -1, -1):
        row = path[pos]
        if row["chars"] > trial.MAX_SOURCE_CHARS:
            break
        role, phase = tree.identities[row["record_id"]][3:5]
        if role in ("user", "assistant") and phase not in trial.PROCESS_PHASES:
            positions.append(pos)
            if len(positions) == LOOKBACK:
                break
    return positions[::-1]


def _segments(tree, added):
    # Members are ordered by branch ID, with current first when present. The
    # representative only chooses where to read. Every other location survives.
    for branch, path in tree.paths.items():
        for scope, rows in groupby(path, key=lambda r: tree.members[r["record_id"]]
                                   if r["record_id"] in added else None):
            if scope and scope[0] == branch:
                yield scope, list(rows)


def _writer_edition(directory):
    path = directory / "branch-plan.json"
    if not path.is_file():
        return trial.EDITION
    saved = trial._read(path)
    if "writer_edition" in saved:
        if saved["writer_edition"] not in trial.TURN_EDITIONS:
            raise SummaryError("unknown_branch_writer_edition")
        return saved["writer_edition"]
    # v4-v6 shared one unversioned branch plan format. Recover the actual
    # writer from the first frozen child instead of guessing the newest one.
    first = saved["segments"][0]
    if not re.fullmatch(r"fork-[a-f0-9]{32}", first["trial"]):
        raise SummaryError("unknown_branch_writer_edition")
    child = directory.parent / first["trial"]
    job = room.load_plan(child, first["plan"])["jobs"][0]
    manifest = trial._read(room.window_dir(child, job["start"]) / "window.json")
    if (trial.fingerprint(manifest) != job["window"]
            or manifest["edition"] not in (trial.DISPLAY_EDITION, trial.NOTES_EDITION, trial.CUTOFF_EDITION)):
        raise SummaryError("unknown_branch_writer_edition")
    return manifest["edition"]


def prepare(earlier, gateway, directory, key, *, save=False):
    """Validate both trees and every new window before publishing the first child."""
    if earlier.agent_id != gateway.agent_id or not key.startswith("chatgpt-official:"):
        raise SummaryError("official_history_required")
    staged, segments, seen = [], [], set()
    edition = _writer_edition(directory)
    with trial.room_snapshot(earlier) as past, trial.room_snapshot(gateway) as current:
        old, now = _tree(past, key), _tree(current, key)
        if len(now.paths) < 2:
            raise SummaryError("branched_room_required")
        for rid, identity in old.identities.items():
            if now.identities.get(rid) != identity or old.parents[rid] != now.parents[rid]:
                raise SummaryError("room_prefix_changed")
        added = now.identities.keys() - old.identities.keys()
        previous, revision = old.revision(), now.revision()
        for scope, rows in _segments(now, added):
            start = rows[0]["position"]
            selection = dict(start=start, count=len(rows))
            context = dict(prior_dialogue=_prior_dialogue(now, scope[0], start), branches=scope,
                           previous_tree=previous, current_tree=revision, on_current=now.current in scope)
            plan, manifests = room._stage(current, SOURCE, key, rows, selection, continuation=context, edition=edition)
            links = [link["record_id"] for m in manifests for link in m["links"].values()]
            if links != [r["record_id"] for r in rows] or seen.intersection(links):
                raise SummaryError("branch_window_mismatch")
            seen.update(links)
            digest = trial.fingerprint(plan)
            child = "fork-" + trial.fingerprint([directory.name, digest])[:32]
            staged.append((directory.parent / child, plan, manifests))
            segments.append(dict(trial=child, plan=digest, branches=scope, on_current=context["on_current"],
                                 windows=len(manifests), **selection))
        memberships = sum(len(now.members[rid]) for rid in added)
        if seen != added or sum(s["count"] * len(s["branches"]) for s in segments) != memberships:
            raise SummaryError("branch_window_mismatch")
    info = dict(schema="echo-branch-summary-trial-v1", principal=gateway.agent_id, room=key, source=SOURCE,
                previous_tree=previous, current_tree=revision, prior_summary_status="not_assessed",
                inherited_reviews=0, new_records=len(added), new_memberships=memberships,
                side_only=sum(now.current not in now.members[rid] for rid in added),
                windows=sum(s["windows"] for s in segments), segments=segments,
                reserved_usd=str(sum(Decimal(p["reserved_usd"]) for _, p, _ in staged)))
    if edition in trial.TURN_EDITIONS:
        info["writer_edition"] = edition
    if save and staged:
        path = directory / "branch-plan.json"
        if path.exists() and trial._read(path) != info:
            raise SummaryError("branch_plan_changed_use_another_trial")
        for child, plan, manifests in staged:
            room._publish_plan(child, plan, manifests)
        directory.mkdir(parents=True, exist_ok=True)
        if not trial._publish(path, info) and trial._read(path) != info:
            raise SummaryError("branch_plan_changed_use_another_trial")
    return info


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial", required=True)
    parser.add_argument("--previous-db", type=Path, required=True)
    parser.add_argument("--room", required=True)
    parser.add_argument("--save", action="store_true", help="Save local plans without allocating any budget.")
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,45}", args.trial):
        parser.error("invalid trial name")
    directory = room.single.transport.protected(room.single.PRIVATE_ROOT / "real-summary-rooms" / args.trial)
    gateway = ReadonlyGateway.from_environment()
    earlier = ReadonlyGateway(str(args.previous_db.resolve(strict=True)), gateway.agent_id)
    info = prepare(earlier, gateway, directory, args.room, save=args.save)
    result = {k: info[k] for k in ("new_records", "new_memberships", "side_only", "windows",
                                    "inherited_reviews", "reserved_usd")}
    result.update(segments=len(info["segments"]), saved=bool(args.save and info["segments"]))
    print(json.dumps(result))


if __name__ == "__main__":
    try:
        main()
    except SummaryError as exc:
        raise SystemExit(str(exc)) from None
