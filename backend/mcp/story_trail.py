"""Bounded cross-room mentions for a manual brief. Never write an event or infer identity."""
from collections import defaultdict
from contextlib import closing
from datetime import datetime
import re
import sqlite3

from backend.memory.event_timeline import classify_mention_types
from backend.memory.identity import can_read_record, visible_record_rowids_query
from . import story_neighbors
from backend.memory.reviewed_topics import SCOPED_QUERY
from backend.memory.quote_window import starts_correction
from backend.memory.summary_correction_cues import reply_replaces_preview
from backend.memory.records_v1 import _connect_readonly, _content_phase
from .recall_packets import MAX_RECORD_ID_CHARS, _fits_brief, content_hash, has_locator, json_bytes


_TOPIC = r'[\u3400-\u9fffA-Za-z0-9][\u3400-\u9fffA-Za-z0-9 _·-]{1,31}'
_REQUESTS = (
    re.compile(rf'追一件事[：:]\s*({_TOPIC})'),
    re.compile(rf'(?:我们(?:的)?|咱们(?:的)?|上次(?:说的)?)?[「“《]?({_TOPIC}?)[」”》]?'
               r'(?:这件事|那件事)?[，, ]*(?:后来怎么样了?|后来怎么了|后来怎么改的|'
               r'从头到尾是怎么回事|的来龙去脉|的时间线|是怎么一步步走过来的)[啊呀呢吗嘛]*'),
    re.compile(rf'(?:我们|咱们)?当初怎么(?:想起来|想到)(?:要)?(?:做|弄|建)?[「“《]?({_TOPIC}?)[」”》]?的[啊呀呢吗嘛]*'),
)


def story_topic(query):
    text = query.strip().rstrip("？?。！!～~").strip()
    for pattern in _REQUESTS:
        match = pattern.fullmatch(text)
        if match:
            topic = match[1].strip()
            if (len(topic) < 2 or topic in {"这个", "那个", "那件事", "这件事", "之前", "后来", "东西", "我们"}
                    or re.search(r"别查|别翻|不要|不用|不许|只查|仅查|上周|去年|昨天|今天|第[一二三\d]|[\d一二三四五六七八九十]+[年月日]", topic)):
                return None
            return topic
    return None


def _rows(conn, agent, topic, primary, origin):
    # Prefer indexed literal matches over whichever room filled the regular top K.
    # A two-character phrase cannot use trigram. Reuse already returned IDs only.
    scope, params = visible_record_rowids_query(conn, agent)
    if len(topic) >= 3:
        match = "r.id IN (SELECT rowid FROM records_v1_fts WHERE records_v1_fts MATCH ?)"
        args = ['"' + topic + '"']
    else:
        if not primary:
            return []
        match = "r.record_id IN (" + ",".join("?" for _ in primary) + ")"
        args = list(primary)
    # Sample metadata across time before materializing any long originals.
    # UTC timestamps are normalized at import, including optional fractions.
    return conn.execute(f"""
        WITH ranked AS (
            SELECT r.id, row_number() OVER (ORDER BY julianday(r.created_at), r.id) AS n,
                   count(*) OVER () AS total
            FROM records_v1 r WHERE {match} AND r.id IN ({scope})
            AND r.role IN ('user','assistant')
        )
        SELECT h.total, r.*
        FROM ranked h JOIN records_v1 r ON r.id=h.id
        WHERE CASE WHEN ? THEN h.n<=32
                   ELSE h.n<=8 OR h.n>h.total-8 OR h.n % max(1,(h.total+15)/16)=0 END
        ORDER BY h.n
    """, [*args, *params, origin]).fetchall()


def _candidates(conn, rows, topic):
    # Never splice divergent branches in one room, or invent an order for a tie.
    branches, blocked = {}, set()
    groups = defaultdict(list)
    # "Echoes" is not a mention of "Echo". Chinese text may touch a Latin name.
    left = r"(?<![a-z0-9_])" if topic[0].isascii() else ""
    right = r"(?![a-z0-9_])" if topic[-1].isascii() else ""
    literal = re.compile(left + re.escape(topic) + right, re.IGNORECASE | re.ASCII)
    for row in rows:
        source, room = row["source_kind"], row["conversation_id"]
        key = source, room
        if row["conflict_group_id"] or not has_locator(dict(row)):
            blocked.add(key)
            continue
        memberships = {m[0] for m in conn.execute(
            "SELECT branch_id FROM records_v1_branch_memberships WHERE record_rowid=?", (row["id"],))}
        branches.setdefault(key, memberships.copy()).intersection_update(memberships)
        rid, text = row["record_id"], row["content"]
        hit = literal.search(text)
        if re.fullmatch(r"[\s\u2066-\u2069]*(?:已使用|Used\b)[^\n]{0,120}", text):
            continue
        if (not hit or not 0 < len(rid) <= MAX_RECORD_ID_CHARS or json_bytes(rid) > 512
                or content_hash(text) != row["content_sha256"]):
            continue
        start = max(0, hit.start() - 32)
        preview = text[start:start + 96]
        stamp = datetime.fromisoformat(row["created_at"].replace("Z", "+00:00"))
        facets = classify_mention_types(preview, row["role"])
        item = dict(mentioned_at=row["created_at"], role=row["role"],
                    phase=_content_phase(source, row["source_ref"]), preview=preview,
                    mention_types=facets, expand=dict(record_id=rid, expected_content_sha256=row["content_sha256"],
                                                    offset=start, length=len(preview)))
        groups[source].append((stamp, room, item))
    for source, group in groups.items():
        usable = [x for x in group if (source, x[1]) not in blocked and branches[source, x[1]]]
        yield source, sorted(usable, key=lambda x: x[0])


def _pick(group, cap, *, origin=False):
    # Keep both ends, then prioritize changes and coverage of different rooms.
    seen, entries = set(), []
    for stamp, room, item in group:
        fingerprint = item["expand"]["expected_content_sha256"]
        if fingerprint in seen:
            continue
        seen.add(fingerprint)
        entries.append((stamp, room, item))
    if len({x[1] for x in entries}) < 2:
        return []
    chosen = {0, len(entries) - 1}
    if origin:
        chosen = {0}

    def priority(i):
        _, room, item = entries[i]
        quote = item["preview"]
        change = re.search(r"改到|改成|改为|取消|推迟|延期|撤回|更正|说错|记错|改口", quote)
        decision = re.search(r"决定|定了|约好|定在|开始|做完|办完|完成|拿回来|上线|确认|定下来|打算", quote)
        if origin:
            return (all(entries[j][1] != room for j in chosen), -i)
        return (bool(change), all(entries[j][1] != room for j in chosen),
                bool(decision), item["phase"] in (None, "final_answer"),
                min(abs(j-i) for j in chosen), i)
    while len(chosen) < min(cap, len(entries)):
        chosen.add(max(set(range(len(entries))) - chosen, key=priority))
    if len({entries[i][1] for i in chosen}) < 2:
        return []
    rooms, result = {}, []
    for i in sorted(chosen):
        _, room, item = entries[i]
        result.append(dict(item, room=rooms.setdefault(room, len(rooms)+1)))
    return result


def adjacent_correction(conn, agent, item):
    """Only point at an unambiguous next turn, without asserting a decision."""
    rows = conn.execute("""
        SELECT DISTINCT b.*
        FROM records_v1 a JOIN records_v1_branch_memberships x ON x.record_rowid=a.id
        JOIN records_v1_branch_memberships y ON y.branch_id=x.branch_id AND y.position=x.position+1
        JOIN records_v1 b ON b.id=y.record_rowid AND b.conversation_id=a.conversation_id
                          AND b.source_kind=a.source_kind
        WHERE a.record_id=? LIMIT 2
    """, (item["expand"]["record_id"],)).fetchall()
    if len(rows) != 1 or not can_read_record(conn, agent, rows[0]["id"]):
        return None
    row = rows[0]
    rid = row["record_id"]
    self_change = row["role"] == item["role"] and starts_correction(row["content"])
    reply = (item["role"] == "assistant" and row["role"] == "user"
             and item.get("phase") in (None, "final_answer")
             and _content_phase(row["source_kind"], row["source_ref"]) in (None, "final_answer")
             and reply_replaces_preview(item.get("preview") or item.get("text", ""), row["content"]))
    if not row["conflict_group_id"] and (self_change or reply):
        if (not has_locator(dict(row)) or not 0 < len(rid) <= MAX_RECORD_ID_CHARS
                or json_bytes(rid) > 512 or content_hash(row["content"]) != row["content_sha256"]):
            raise ValueError("cannot trace the correction")
        return dict(record_id=rid, expected_content_sha256=row["content_sha256"])


def _related(packet, conn, db_path, agent, topic, source, group, rows, limit):
    """Keep similarity outside the literal timeline, including when only one room matched."""
    if len(topic) < 3 or SCOPED_QUERY.search(topic) or not group:
        return
    path = story_neighbors.configured()
    if not path:
        return
    indexed = {r["record_id"]: r for r in rows}
    anchors = {}
    for _, room, item in group:
        row = indexed[item["expand"]["record_id"]]
        if item["phase"] not in (None, "final_answer") or len(item["preview"]) < 10:
            continue
        offset = item["preview"].casefold().find(topic.casefold())
        if offset < 0:
            continue
        start = item["expand"]["offset"] + offset
        anchors[row["id"]] = (start, start + len(topic), room, item)
    if not anchors:
        return
    keys = list(anchors)
    seeds = {k: anchors[k] for k in (keys[0], keys[len(keys)//2], keys[-1])}
    neighbors = story_neighbors.nearest(path, db_path, agent, seeds)
    occupied = {r["conversation_id"] for r in rows if r["source_kind"] == source}
    seen = {r["content_sha256"] for r in rows}
    excluded = {m["record_id"] for m in packet["memories"]}
    hints = dict(status="similarity_only", same_person_confirmed=False, same_event_confirmed=False,
                 source_kind=source, pairs=[], notice="Separate rooms. Check both originals and corrections. "
                 "Similarity cannot establish an alias, identity, chronology or event.")
    for _, key, start, end, anchor in neighbors:
        if not can_read_record(conn, agent, key):
            continue
        r = conn.execute("SELECT * FROM records_v1 WHERE id=?", (key,)).fetchone()
        if (not r or r["source_kind"] != source or r["conversation_id"] in occupied
                or r["record_id"] in excluded or r["content_sha256"] in seen
                or not has_locator(dict(r)) or r["conflict_group_id"] or r["role"] not in ("user", "assistant")
                or _content_phase(source, r["source_ref"]) not in (None, "final_answer")
                or not 0 < len(r["record_id"]) <= MAX_RECORD_ID_CHARS or json_bytes(r["record_id"]) > 512):
            continue
        text = r["content"]
        if (not 0 <= start < end <= len(text) or topic.casefold() in text.casefold()
                or content_hash(text) != r["content_sha256"]
                or not conn.execute("SELECT 1 FROM records_v1_branch_memberships WHERE record_rowid=? AND branch_id=?",
                                    (key, r["branch_id"])).fetchone()):
            continue
        seed = anchors[anchor][3]
        preview = text[start:min(end, start + 96)]
        if not story_neighbors.shared_detail(seed["preview"], preview, topic):
            continue
        hit = dict(mentioned_at=r["created_at"], role=r["role"], preview=preview,
                   expand=dict(record_id=r["record_id"], expected_content_sha256=r["content_sha256"],
                               offset=start, length=len(preview)))
        pair = dict(anchor=dict(seed), candidate=hit)
        for side in pair.values():
            correction = adjacent_correction(conn, agent, side)
            if correction:
                side["possible_correction"] = correction
        hints["pairs"].append(pair)
        if not _fits_brief({**packet, "story_neighbors": hints}):
            hints["pairs"].pop()
            break
        seen.add(r["content_sha256"])
        occupied.add(r["conversation_id"])
        if len(hints["pairs"]) >= min(2, limit - 1):
            break
    if hints["pairs"]:
        packet["story_neighbors"] = hints


def add_story_trail(packet, query, db_path, agent_id, limit, *, whole_group=False):
    if (limit < 2 or packet.get("metadata_incomplete")
            or packet.get("temporal_scope", {}).get("status") != "not_requested"
            or packet.get("record_time_filter", {}).get("applied")
            or any(packet.get(k) for k in ("event_collection", "named_collection", "query_clarification"))):
        return
    topic = story_topic(query)
    if not topic:
        return
    try:
        with closing(_connect_readonly(db_path)) as conn:
            conn.execute("BEGIN")
            origin = "当初怎么" in query
            rows = _rows(conn, agent_id, topic, [m["record_id"] for m in packet["memories"]], origin)
            # A host may inject a small complete set of literal matches, never a
            # selection from a long history or a clipped sentence.
            if whole_group and (not rows or len(topic) < 3 or rows[0]["total"] > limit
                                or any(len(row["content"]) > 96 for row in rows)):
                return
            if rows and rows[0]["total"] > 32 and re.fullmatch("[a-zA-Z0-9]+", topic):
                hint = dict(status="needs_narrower_topic", topic=topic,
                            notice="Try the full name or a more specific phrase. Do not infer a shared origin.")
                if _fits_brief({**packet, "story_trail": hint}):
                    packet["story_trail"] = hint
                return
            groups = sorted(_candidates(conn, rows, topic), key=lambda pair: -len({x[1] for x in pair[1]}))
            # One source only. Do not count cross-source mirrors as corroboration.
            for source, group in groups:
                mentions = _pick(group, min(limit, 5), origin=origin)
                if not mentions:
                    continue
                if whole_group and len(mentions) != len(rows):
                    return
                ids = {m["expand"]["record_id"] for m in mentions}
                for item in mentions:
                    follow = adjacent_correction(conn, agent_id, item)
                    if follow and follow["record_id"] not in ids:
                        item["possible_correction"] = follow
                trail = dict(topic=topic, source_kind=source, status="candidate_mentions_only",
                             exhaustive=False, same_event_confirmed=False, same_person_confirmed=False,
                             mentions=mentions,
                             notice="Message times only. Equal times are unordered. Room numbers are local aliases. "
                                    "Shared names or topics do not establish identity. Check originals and corrections. "
                                    "Leave uncertain links unresolved for human review.")
                if _fits_brief({**packet, "story_trail": trail}):
                    packet["story_trail"] = trail
                    if not whole_group:
                        _related(packet, conn, db_path, agent_id, topic, source, group, rows, limit)
                return
            if not whole_group and len(groups) == 1:
                _related(packet, conn, db_path, agent_id, topic, *groups[0], rows, limit)
    except (sqlite3.Error, ValueError, OSError, RuntimeError, KeyError, TypeError, OverflowError):
        return  # Optional evidence must never take down ordinary recall.
