"""Replay later official user turns against a frozen earlier reader. Counts only."""
from __future__ import annotations

import argparse
from contextlib import closing, redirect_stderr, redirect_stdout
import json
import os
from pathlib import Path
import sys
from weakref import WeakSet

from backend.mcp.active_dialogue import ActiveDialogue
from backend.mcp.everyday_recall import EverydayRecall, _followup, _read
from backend.mcp.readonly_server import ReadonlyGateway
from backend.mcp.recall_packets import content_hash
from backend.memory import reviewed_topics, semantic_incremental as vectors
from backend.memory.identity import can_read_record, visible_record_rowids_query
from backend.memory.records_v1 import _connect_readonly, _content_phase
from backend.memory.semantic_passages import PassageSearch
from scripts.topic_notice_replay import _adjacent


OFFICIAL = "chatgpt-official-export-v1"


def _cutoff(conn, agent):
    visible, args = visible_record_rowids_query(conn, agent)
    # records_v1 stores normalized UTC ISO times. Removing the final Z keeps
    # fractional seconds in order, even below SQLite julianday's precision.
    cutoff, total, dated = conn.execute(
        f"""SELECT max(rtrim(created_at,'Z')), count(*), count(julianday(created_at))
            FROM records_v1 WHERE source_kind=? AND id IN ({visible})""",
        (OFFICIAL, *args)).fetchone()
    if not cutoff or total != dated:
        raise ValueError("missing official clock")
    return cutoff


def _known(old, agent, row):
    # Official IDs survive re-export. Also check the original message locator
    # in case the package used a different record-ID convention.
    matches = old.execute(
        """SELECT id FROM records_v1 WHERE record_id=? OR
           (source_kind=? AND conversation_id=? AND message_id=?)""",
        (row["record_id"], OFFICIAL, row["conversation_id"], row["message_id"]))
    return any(can_read_record(old, agent, key) for key, in matches)


def _turns(old, new, agent, cutoff, counts):
    visible, args = visible_record_rowids_query(new, agent)
    # Select the stored primary membership once, even along a shared prefix.
    # The official adapter sorts the current leaf first. Never guess a position.
    rows = new.execute(f"""
        SELECT r.id,r.record_id,r.message_id,r.conversation_id,r.branch_id,r.source_ref,
               r.content_sha256,b.position
        FROM records_v1 r JOIN records_v1_branch_memberships b
          ON b.record_rowid=r.id AND b.branch_id=r.branch_id
        WHERE r.source_kind=? AND r.role='user' AND r.conflict_group_id IS NULL
          AND r.id IN ({visible}) AND rtrim(r.created_at,'Z')>?
          AND julianday(r.created_at) IS NOT NULL AND b.position>=0
          AND NOT EXISTS (
              SELECT 1 FROM records_v1_branch_memberships x JOIN records_v1 other ON other.id=x.record_rowid
              WHERE x.branch_id=b.branch_id AND x.position=b.position AND x.record_rowid!=r.id
                AND other.conversation_id=r.conversation_id AND other.source_kind=r.source_kind)
        ORDER BY rtrim(r.created_at,'Z'),r.id
    """, (OFFICIAL, *args, cutoff))
    seen = set()
    for row in rows:
        if _content_phase(OFFICIAL, row["source_ref"]) not in (None, "final_answer"):
            continue
        key = row["conversation_id"], row["message_id"]
        if key in seen or _known(old, agent, row):
            counts["excluded_repeats"] += 1
            continue
        seen.add(key)
        yield row


def _dialogue(earlier, factory, readers, digest, indexes):
    reader = factory(earlier)
    if (not isinstance(reader, EverydayRecall) or reader.gateway != earlier or reader in readers
            or reader.reviewer is not None or reader.delivery is not None or reader.story_turns):
        raise ValueError("fresh offline reader required")
    search = reader.search
    if isinstance(search, PassageSearch):
        if search._agent != earlier.agent_id or not search._source.samefile(earlier.db_path):
            raise ValueError("wrong search snapshot")
        indexes.setdefault(search._index, vectors._frozen(search._index))
        # Ordinary dialogue can quietly fall back if vectors are unavailable.
        # Do not silently score a replay with an index for a different archive.
        recipe = vectors._recipe(earlier.agent_id, search._encoder)
        with closing(vectors._open(search._index)) as index:
            vectors._compatible(vectors._state(index), dict(recipe, source_sha256=digest, complete=True))
    readers.add(reader)
    return ActiveDialogue(reader, rehearsal=True)


def _check(earlier, cutoff, item, *, quote):
    # _read verifies the complete digest even for a one-character access probe.
    # Long exchanges and corrections can have a whole-record link, no excerpt.
    point = item["expand"]
    if not quote and set(point) == {"record_id", "expected_content_sha256"}:
        point = dict(point, offset=0, length=1)
    source = _read(earlier, point, item["role"])
    if (source["source"] != item["source"] or source["role"] != item["role"]
            or source["recorded_at"].rstrip("Z") > cutoff
            or quote and any(item.get(k) != v for k, v in source.items())):
        raise ValueError("unverified replay evidence")
    if "possible_correction" in item:
        change = _read(earlier, dict(item["possible_correction"], offset=0, length=1))
        if (change["source"] != source["source"] or change["recorded_at"].rstrip("Z") > cutoff
                or _followup(earlier, source) != item["possible_correction"]):
            raise ValueError("unverified replay correction")


def _observe(host, result, earlier, cutoff, counts):
    quotes = result["quotes"]
    links = result.get("reading_candidates", ())
    if (quotes and links) or bool(quotes) != bool(result.get("receipt")):
        raise ValueError("ambiguous rehearsal result")
    for item in (*quotes, *links):
        _check(earlier, cutoff, item, quote=bool(quotes))
        counts["checked_corrections"] += int("possible_correction" in item)
    if quotes and not host.finish(result["receipt"], delivered=True):
        raise ValueError("unconfirmed rehearsal")
    counts["messages"] += 1
    counts["messages_with_quotes"] += int(bool(quotes))
    counts["checked_quotes"] += len(quotes)
    counts["messages_with_reading_only"] += int(bool(links))
    counts["reading_positions"] += len(links)
    # Only fixed counters may leave the rehearsal, never arbitrary audit fields.
    hold = result["audit"].get("reason_for_hold")
    # Together with quotes and reading-only turns, the next two counts
    # partition all utterances. Silence is not a label for a true negative.
    quiet = result.get("reason") == "quiet" and not hold
    counts["quiet_without_evidence"] += int(not quotes and not links and quiet)
    counts["held_without_evidence"] += int(not quotes and not links and not quiet)
    counts["scoped_questions"] += int(hold == "scoped_question")
    counts["scoped_with_reading"] += int(hold == "scoped_question" and bool(links))
    counts["literal_detail_positions"] += sum(item.get("via") == "literal_detail" for item in links)
    counts["already_delivered"] += int(hold == "already_delivered")
    counts["no_vector_lane"] += int(hold == "no_vector_lane")
    counts["unavailable"] += int(hold in ("unavailable", "stale_shelf"))


def replay(earlier, later, factory=EverydayRecall, *, offset=0, maximum=None):
    """Select a zero-based chronological slice. No warm-up from outside it.

    factory(earlier) supplies a new EverydayRecall per contiguous dialogue.
    Only the old reader's local search resources may be shared.
    """
    if (type(offset) is not int or offset < 0
            or maximum is not None and (type(maximum) is not int or maximum < 1)):
        raise ValueError("invalid replay interval")
    old_path, new_path = Path(earlier.db_path), Path(later.db_path)
    if earlier.agent_id != later.agent_id or old_path.samefile(new_path):
        raise ValueError("distinct snapshots of the same identity required")
    paths = [old_path, new_path]
    if earlier.reviewed_topic_index:
        paths.append(Path(earlier.reviewed_topic_index))
    stamps = [vectors._signature(p) for p in paths]
    streams, readers, indexes = {}, WeakSet(), {}
    counts = dict(offset=offset, eligible=0, excluded_repeats=0, messages=0, segments=0,
                  messages_with_quotes=0, checked_quotes=0, messages_with_reading_only=0,
                  reading_positions=0, checked_corrections=0, already_delivered=0,
                  quiet_without_evidence=0, held_without_evidence=0, scoped_questions=0,
                  scoped_with_reading=0, literal_detail_positions=0,
                  no_vector_lane=0, unavailable=0)
    with closing(_connect_readonly(str(old_path))) as old, closing(_connect_readonly(str(new_path))) as new:
        old.execute("BEGIN")
        new.execute("BEGIN")
        cutoff = _cutoff(old, earlier.agent_id)
        if earlier.reviewed_topic_index:
            index = reviewed_topics.load_index(earlier.reviewed_topic_index, earlier.agent_id,
                                               strict_corrections=True)
            if not index or not index["windows"] or any(
                    not reviewed_topics._checked_window(old, earlier.agent_id, window)
                    for window in index["windows"]):
                raise ValueError("topic references unavailable in earlier snapshot")
        for i, row in enumerate(_turns(old, new, later.agent_id, cutoff, counts)):
            counts["eligible"] += 1
            if i < offset or maximum is not None and i >= offset + maximum:
                continue
            body, = new.execute("SELECT content FROM records_v1 WHERE id=?", (row["id"],)).fetchone()
            if not body.strip() or content_hash(body) != row["content_sha256"]:
                raise ValueError("invalid replay input")
            room, branch, pos = row["conversation_id"], row["branch_id"], row["position"]
            scope = branch, room, OFFICIAL
            host, previous, turn = streams.get(scope, (None, None, 0))
            if host is None or not _adjacent(new, later, scope, previous, pos):
                host = _dialogue(earlier, factory, readers, stamps[0][1], indexes)
                counts["segments"] += 1
                turn = 0
            result = host.prepare(body, room=room, branch=branch, turn=turn + 1)
            _observe(host, result, earlier, cutoff, counts)
            streams[scope] = host, pos, turn + 1
        if not streams:
            # An empty slice is not evidence that the selected index loaded.
            _dialogue(earlier, factory, readers, stamps[0][1], indexes)
    if (any(vectors._frozen(path) != stamp for path, stamp in indexes.items()) or
            stamps != [vectors._signature(p) for p in paths]):
        raise ValueError("snapshot changed during rehearsal")
    counts.update(rooms=len({s[1] for s in streams}), branches=len(streams),
                  truncated=counts["eligible"] > offset + counts["messages"])
    return counts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--earlier", required=True)
    parser.add_argument("--later", required=True)
    parser.add_argument("--agent-id", required=True)
    parser.add_argument("--reviewed-topic-index")
    parser.add_argument("--index", help="completed local vectors for the earlier snapshot")
    parser.add_argument("--model-directory", help="offline local encoder")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--maximum", type=int)
    try:
        # Parser errors and third-party model diagnostics may include private paths.
        with open(os.devnull, "w") as sink, redirect_stderr(sink):
            args = parser.parse_args(argv)
        with open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
            if bool(args.index) != bool(args.model_directory):
                raise ValueError("both vector arguments required")
            earlier = ReadonlyGateway(args.earlier, args.agent_id, reviewed_topic_index=args.reviewed_topic_index)
            later = ReadonlyGateway(args.later, args.agent_id)
            factory = EverydayRecall
            if args.index:
                from backend.memory.semantic_shadow import LocalEncoder
                base = EverydayRecall.local(earlier, args.index, LocalEncoder(args.model_directory))

                def factory(gateway):
                    return EverydayRecall(gateway, search=base.search, semantic=base.chat._semantic)

            counts = replay(earlier, later, factory, offset=args.offset, maximum=args.maximum)
            if not counts["messages"]:
                raise ValueError("no eligible turns")
        print(json.dumps(counts))
        return 0
    except SystemExit as exc:
        if not exc.code:
            return 0
    except Exception:
        pass
    print("Replay unavailable. Check the arguments and frozen inputs locally.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
