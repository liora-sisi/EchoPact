"""Local, one-turn handoff between two independent brief recalls. No MCP session state."""
from __future__ import annotations

from contextlib import closing
import re
import sqlite3
from typing import NamedTuple

from backend.mcp.recall_packets import _fits_brief
from backend.memory import reviewed_topics as topics
from backend.memory.recent_handoff import NO_LOOKUP
from backend.memory.records_v1 import _connect_readonly, _focused_query_segments


# Only a request for the continuation. New qualifiers, dates and named scopes
# must be resolved by normal recall, not by attaching the last available story.
_UNIT = r"[件个枚条本只张幅份双把支套盒杯盏台款盆顶座辆家封组册]"
_NEXT = re.compile(
    rf"(?:老公|老婆)?[，,]*(?:就)?(?:[这那](?:几{_UNIT}|些|{_UNIT})(?P<noun>[\u3400-\u9fff]{{1,10}}?)[，,。]*)?"
    r"(?:那|再)?(?:后来|之后|接着|然后|结果)(?:怎样了?|怎么样了?|怎么了)?[呢呀啊嘛嘞哇？?。！!]*"
)
_COUNTED = re.compile(rf"[那这几零一二两三四五六七八九十百\d]+{_UNIT}([\u3400-\u9fff]{{1,10}})$")


class _Anchor(NamedTuple):
    window: int
    event: int
    nouns: frozenset[str]


def _anchor(index, query, hint):
    """Keep just the previous hit's coordinates and named objects, not the conversation."""
    match = topics._find_topic(index, query)
    if not match:
        return None
    window, event, _ = match
    change = event.get("change")
    if not change or hint["topic"] != event["topic"] or hint["source_kind"] != window["source"]:
        return None
    # The earlier side of the change must actually have been offered to the reader.
    for i, start, size in change["before"]:
        rid, digest = window["members"][i]
        if not any(p["record_id"] == rid and p["expected_content_sha256"] == digest
                   and p["offset"] <= start and start + size <= p["offset"] + p["length"]
                   for p in (o["expand"] for o in hint["originals"])):
            return None
    nouns = frozenset(m[1] for part in _focused_query_segments(query) if (m := _COUNTED.search(part)))
    if len(nouns) > 1:
        return None
    return _Anchor(index["windows"].index(window), window["events"].index(event), nouns)


def _change_hint(gateway, index, anchor, noun):
    window = index["windows"][anchor.window]
    old = window["events"][anchor.event]
    change = old["change"]
    target = change["target"]
    if (type(target) is not int or target == anchor.event or not 0 <= target < len(window["events"])
            or change["kind"] not in ("corrects", "updates")):
        return None
    new = window["events"][target]
    before, after = change["before"], change["after"]
    if not before or not after or len(before) + len(after) > 5 or new.get("change"):
        return None
    scope = window["branch"], window["room"], window["source"]
    originals = []
    named = not noun
    found_title = False
    with closing(_connect_readonly(gateway.db_path)) as conn:
        conn.execute("BEGIN")
        if topics._checked_window(conn, gateway.agent_id, window) is None:
            return None
        last = None
        for event, spans, side in ((old, before, "before"), (new, after, "after")):
            for span in spans:
                i, offset, size = span
                if (type(i) is not int or not 0 <= i < len(window["members"]) or span not in event["spans"]
                        or (last and (i, offset) < last) or (side == "after" and i <= before[-1][0])):
                    return None
                rid, digest = window["members"][i]
                point = (window["start"] + i, rid, digest, offset, size)
                body, role = topics._checked_passage(conn, gateway.agent_id, scope, point)
                passage = body[offset:offset+size]
                if side == "before" and noun in passage:
                    named = True
                if side == "after" and new["topic"] in passage:
                    found_title = True
                last = i, offset + size
                originals.append(dict(role=role, reason=side, expand=dict(
                    record_id=rid, expected_content_sha256=digest, offset=offset, length=size)))
    if named and found_title:
        return dict(topic=new["topic"], source_kind=window["source"], reason="previous_reviewed_topic",
                    relation=change["kind"], originals=originals)
    return None


class BriefDialogue:
    """One host-owned dialogue. Supply the actual user-turn number, even after skipped turns."""

    def __init__(self, gateway):
        self._gateway = gateway
        self._previous = None

    def ask(self, query, *, room, branch, turn, limit=5):
        """Return the usual brief plus an optional complete pair, or None for an explicit opt-out."""
        prior, self._previous = self._previous, None
        if (not all(isinstance(x, str) and x.strip() for x in (room, branch, query))
                or type(turn) is not int or turn < 0):
            raise ValueError("room, branch, turn number and query required")
        if NO_LOOKUP.search(query):
            return None
        gateway = self._gateway
        packet = gateway.recall(dict(query=query, detail="brief", limit=limit))
        path = gateway.reviewed_topic_index
        if not path or len(query) > 400:
            return packet
        follow = _NEXT.fullmatch(re.sub(r"\s+", "", query))
        direct = packet.get("reviewed_topic")
        eligibility = packet
        if not direct:
            if not follow or not prior or prior[0] != (room, branch, turn, path):
                return packet
            anchor, noun = prior[1], follow["noun"] or ""
            if noun:
                if anchor.nouns != {noun}:
                    return packet
                # The inventory route also fires on demonstratives such as 那几本.
                # The whole question asks what happened next to this same object.
                # Keep its independent inventory intact, alongside the pair.
                eligibility = {**packet, "named_collection": None}
        try:
            index = topics.load_for_brief(path, gateway.agent_id, eligibility)
            if not index or not index["windows"]:
                return packet
            if direct:
                anchor = _anchor(index, query, direct)
                if anchor:
                    self._previous = ((room, branch, turn + 1, path), anchor)
            elif topics._ordinary_plan(query):
                hint = _change_hint(gateway, index, anchor, noun)
                if hint and _fits_brief({**packet, "reviewed_topic": hint}):
                    packet["reviewed_topic"] = hint
        except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError, OverflowError, sqlite3.Error):
            # Any stale or unusable link leaves this turn's independent results intact.
            pass
        return packet
