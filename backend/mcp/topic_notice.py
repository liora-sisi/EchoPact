"""A quiet lookup in reviewed topics. Optional local encoder, no chat storage."""
from __future__ import annotations

from collections import Counter
from contextlib import closing
import hashlib
import re

from backend.memory import reviewed_topics as topics
from backend.memory.dialogue_reference import declines_lookup
from backend.memory.event_timeline import calendar_quote, resolve_query_calendar_scope
from backend.memory.quote_window import starts_correction
from backend.memory.records_v1 import _connect_readonly


# Address, reactions, and vague references don't identify an object. These are
# excluded only from unsolicited hints. Explicit recall always sees the full text.
_SOCIAL = topics._cues("老公 老婆 哈哈哈 嘿嘿嘿 辛苦啦 谢谢你 亲亲你 抱抱你 我爱你 我们 这个 那个 "
                       "一起 之前 以前 刚刚 想起来 突然 说过 记得 感觉 时候 好喜欢 我觉得")
_STOP = re.compile(r"(?:别|不想|不用|不许|不要|不再|先不|不必|停止).{0,12}(?:聊|提|说|想起|找|搜|回忆|讲|翻|查|回顾|提醒)"
                   r"|(?:换[个一下]*话题|到此为止|别打岔|别打扰|忘掉|忘了这件事|说错了|记错了|更正一下)")


def _distinct(cues):
    # One short name can give two overlapping bigrams. Don't count those as
    # two independent reasons for bringing something up.
    return len(cues) >= 3 and any(set(a).isdisjoint(b) for a in cues for b in cues)


class CommonClues:
    """A dialogue-local stop set. No input chat, raw words or answers are retained."""

    def __init__(self):
        self._scope = None
        self._frequent = frozenset()

    @staticmethod
    def _key(clue):
        return hashlib.sha256(clue.encode()).digest()

    def filter(self, conn, gateway, index, signals):
        scope = gateway.db_path, gateway.agent_id, gateway.reviewed_topic_index
        if self._scope != scope:
            # Learn from the earlier reviewed sources only, never the utterances
            # being replayed. Count a record once, even in overlapping windows.
            vocab = set().union(*(topics._cues(e["topic"]) for w in index["windows"] for e in w["events"]))
            frequency, seen = Counter(), set()
            for window in index["windows"]:
                checked = topics._checked_window(conn, gateway.agent_id, window)
                if not checked:
                    return set()
                for row, body in zip(*checked, strict=True):
                    if row["record_id"] in seen:
                        continue
                    seen.add(row["record_id"])
                    frequency.update(vocab & topics._cues(body))
            # This is a conservative hint filter, never a change to raw recall.
            cutoff = max(2, len(seen) // 32)
            self._frequent = frozenset(self._key(k) for k, v in frequency.items() if v > cutoff)
            self._scope = scope
        return {s for s in signals if self._key(s) not in self._frequent}


def _single_match(index, text):
    """A title suggests where to check. It cannot vouch for its own contents."""
    match = topics._find_topic(index, text)
    if not match:
        return None
    window, event, cues = match
    cues = (cues & topics._cues(text)) - _SOCIAL
    if not _distinct(cues & topics._cues(event["topic"])):
        return None
    mentions = Counter()
    for w in index["windows"]:
        for e in w["events"]:
            overlap = topics._cues(e["topic"]) & cues
            if e is not event and _distinct(overlap):
                return None
            mentions.update(overlap)
    signals = {c for c in topics._cues(event["topic"]) if mentions[c] == 1}
    if _distinct(signals):
        return window, event, signals


def _passage(conn, agent, window, span):
    member, offset, size = span
    if type(member) is not int or not 0 <= member < len(window["members"]):
        raise ValueError("invalid original position")
    rid, digest = window["members"][member]
    scope = (window["branch"], window["room"], window["source"])
    position = (window["start"] + member, rid, digest, offset, size)
    body, role = topics._checked_passage(conn, agent, scope, position)
    return body[offset:offset+size], dict(role=role, expand=dict(
        record_id=rid, expected_content_sha256=digest, offset=offset, length=size))


def qualifies(index, points):
    """A known correction must never be detached from the earlier statement."""
    for before, _ in index.get("corrections", {}).get("pairs", ()):
        for p in points:
            _, rid, _, start, length = before
            if rid == p["record_id"] and start < p["offset"] + p["length"] and p["offset"] < start + length:
                # Explicit searches still have their own pair-aware expansion.
                return False
    return True


def _exchange(hits, rows):
    """Keep two voices only for one ordered exchange within the same reviewed event."""
    ordered = sorted(hits)
    if len(ordered) == 1:
        return [hits[ordered[0]][1]]
    if len(ordered) != 2:
        return None
    first, last = ordered
    if rows[first]["role"] != "user" or any(rows[i]["role"] != "assistant" for i in range(first + 1, last + 1)):
        return None
    return [hits[first][1], hits[last][1]]


def notice(gateway, text, common, *, semantic=None):
    """Find one checked source passage. The caller must also handle cross-event changes."""
    if (declines_lookup(text) or _STOP.search(text) or starts_correction(text) or calendar_quote(text)
            or resolve_query_calendar_scope(text, None, None)["status"] != "not_requested"):
        return None
    index = topics.load_index(gateway.reviewed_topic_index, gateway.agent_id, strict_corrections=True)
    match = _single_match(index, text) if index else None
    if not match:
        if not index or semantic is None:
            return None
        # Don't use semantic similarity to overrule a competing or vetoed title.
        cues = topics._cues(text) - _SOCIAL
        if any(_distinct(cues & topics._cues(e["topic"])) for w in index["windows"] for e in w["events"]):
            return None
        result = semantic.suggest(gateway, index, text)
        if result:
            wi, ei, hint = result
            return index, hint, (wi, ei)
        return None
    window, event, signals = match
    with closing(_connect_readonly(gateway.db_path)) as conn:
        conn.execute("BEGIN")
        signals = common.filter(conn, gateway, index, signals)
        if not _distinct(signals):
            return None
        checked = topics._checked_window(conn, gateway.agent_id, window)
        if not checked:
            return None
        rows, bodies = checked
        # Validate only passages that could carry this mention. In particular,
        # folded notes elsewhere in a window are not spoken evidence.
        hits = {}
        for span in event["spans"]:
            member, offset, size = span
            if not _distinct(signals & topics._cues(bodies[member][offset:offset+size])):
                continue
            passage, point = _passage(conn, gateway.agent_id, window, span)
            evidence = signals & topics._cues(passage)
            if _distinct(evidence) and (member not in hits or len(evidence) > hits[member][0]):
                hits[member] = len(evidence), point
        if not hits:
            return None
        best = max(hits.values(), key=lambda hit: hit[0])
        originals = [best[1]] if "change" in event or "followup" in event else _exchange(hits, rows)
        if not originals:
            return None
        if "followup" in event:
            if "change" in event:
                return None
            linked = topics._followup_pointer(event, rows, originals)
            if not linked:
                return None
            _, follow = _passage(conn, gateway.agent_id, window, event["followup"]["span"])
            if follow["expand"] != linked["expand"] or follow["role"] != linked["role"]:
                return None
            originals.append(linked)
        if not qualifies(index, [p["expand"] for p in originals]):
            return None
        return index, dict(topic=event["topic"], source_kind=window["source"],
                           reason="reviewed_mention", matched_clues=best[0], originals=originals,
                           use="prior_words_only"), None
