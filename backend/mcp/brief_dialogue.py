"""Carry one reviewed topic through brief acknowledgements. No MCP session state."""
from __future__ import annotations

from contextlib import closing
from copy import deepcopy
import re
import sqlite3
from typing import NamedTuple

from backend.mcp import topic_notice
from backend.mcp.recall_packets import _fits_brief
from backend.memory import reviewed_topics as topics
from backend.memory.recent_handoff import ACK, NO_LOOKUP
from backend.memory.records_v1 import _connect_readonly, _focused_query_segments
from backend.memory.room_evidence import MAX_CHARS


# Only a request for the continuation. New qualifiers, dates and named scopes
# must be resolved by normal recall, not by attaching the last available story.
_UNIT = r"[件个枚条本只张幅份双把支套盒杯盏台款盆顶座辆家封组册]"
_LATER = r"(?:那|再)?(?:后来|之后|接着|然后|结果)(?:怎样了?|怎么样了?|怎么了)?"
_NEXT = re.compile(
    rf"(?:老公|老婆)?[，,]*(?:就)?(?:[这那](?:几{_UNIT}|些|{_UNIT})(?P<noun>[\u3400-\u9fff]{{1,10}}?)[，,。]*)?"
    rf"{_LATER}[呢呀啊嘛嘞哇？?。！!]*"
)
_BACK = re.compile(
    r"(?:老公|老婆)?(?:就那个|(?:就|还是|说回)?(?:刚才|刚刚)(?:我们)?"
    r"(?:(?:说|聊|提到)(?:过)?的)?(?:那个|那件事(?:情)?|那回事))"
    rf"[呀啊嘛]*(?P<later>{_LATER})?[呢呀啊嘛嘞哇？?]*"
)
_COUNTED = re.compile(rf"[那这几零一二两三四五六七八九十百\d]+{_UNIT}([\u3400-\u9fff]{{1,10}})$")

MAX_ASIDES = 3
MAX_ASIDE_CHARS = 48
_PAUSES = re.compile(r"[\s，,。.!！、～~…]+")
_CLOSING = re.compile(r"(?:好[的啦]?|老公|老婆)*(?:晚安|回头聊|先不聊了|先不说了|先到这[里儿]?|改天聊|再见)[啦呀哦]*")
# Consume complete phrases only. A laugh followed by a new fact is not an aside.
_REACTION = re.compile(
    r"老公|老婆|谢谢你?|辛苦(?:你)?了|知道了|明白了|懂了|好[的啦嘞呀啊]?|"
    r"笑死(?:我)?了|我在听|我听着呢|你(?:继续|接着说)吧?|"
    r"亲亲你?|抱抱你?|木嘛|[嗯哦哈嘿嘻噗]|[😂🤣😄😁😆🤭😊😘🥰❤]\ufe0f?"
)


def _aside(text):
    if len(text) > MAX_ASIDE_CHARS:
        return False
    compact = _PAUSES.sub("", text)
    return bool(compact) and (ACK.fullmatch(compact) is not None or not _REACTION.sub("", compact))


def _followup_text(text):
    """Remove only whole social clauses for pointer matching, never for the underlying search."""
    compact = re.sub(r"\s+", "", text)
    start = 0
    for pause in _PAUSES.finditer(compact):
        if pause.end() > MAX_ASIDE_CHARS or not _aside(compact[:pause.start()]):
            break
        start = pause.end()
    return compact[start:]


class _Anchor(NamedTuple):
    window: int
    event: int
    nouns: frozenset[str]
    offered: tuple


class _Focus(NamedTuple):
    scope: tuple
    turn: int
    anchor: _Anchor
    skipped: int = 0
    resumed: bool = False
    noticed: bool = False
    semantic: bool = False


def _request(prior, query):
    if not prior:
        return None
    text = _followup_text(query)
    follow = _NEXT.fullmatch(text)
    back = _BACK.fullmatch(_PAUSES.sub("", text))
    if not (follow or back):
        return None
    resume = back is not None and not back["later"]
    noun = (follow["noun"] or "") if follow else ""
    if (resume and prior.resumed) or (noun and prior.anchor.nouns != {noun}):
        return None
    return resume, noun


def _anchor(index, query, hint):
    """Keep just the previous hit's coordinates and named objects, not the conversation."""
    match = topics._find_topic(index, query)
    if not match:
        return None
    window, event, _ = match
    if hint["topic"] != event["topic"] or hint["source_kind"] != window["source"]:
        return None
    # The earlier side of the change must actually have been offered to the reader.
    for i, start, size in event.get("change", {}).get("before", ()):
        rid, digest = window["members"][i]
        if not any(p["record_id"] == rid and p["expected_content_sha256"] == digest
                   and p["offset"] <= start and start + size <= p["offset"] + p["length"]
                   for p in (o["expand"] for o in hint["originals"])):
            return None
    nouns = frozenset(m[1] for part in _focused_query_segments(query) if (m := _COUNTED.search(part)))
    if len(nouns) > 1:
        return None
    return _Anchor(index["windows"].index(window), window["events"].index(event), nouns,
                   tuple(deepcopy(hint["originals"])))


def _resume_hint(gateway, index, anchor):
    """Reopen exactly what was offered, without interpreting a pronoun as a request for an outcome."""
    window = index["windows"][anchor.window]
    event = window["events"][anchor.event]
    with closing(_connect_readonly(gateway.db_path)) as conn:
        conn.execute("BEGIN")
        checked = topics._checked_window(conn, gateway.agent_id, window)
        if not checked:
            return None
        rows, bodies = checked
        for point in anchor.offered:
            p = point["expand"]
            i = window["members"].index([p["record_id"], p["expected_content_sha256"]])
            if (rows[i]["role"] != point["role"] or p["offset"] < 0
                    or not 0 < p["length"] <= min(480, len(bodies[i]) - p["offset"])):
                return None
    hint = dict(topic=event["topic"], source_kind=window["source"], reason="resume_reviewed_topic",
                originals=deepcopy(list(anchor.offered)))
    if event.get("change"):
        hint["change_available"] = True
    return hint


def _change_hint(gateway, index, anchor, noun):
    window = index["windows"][anchor.window]
    old = window["events"][anchor.event]
    change = old.get("change")
    if not change:
        return None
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

    def __init__(self, gateway, *, semantic=None):
        self._gateway = gateway
        self._semantic = semantic
        self._previous = None
        self._common = topic_notice.CommonClues()

    def clear(self):
        """The host can end a topic, including when its own reply changes the subject."""
        self._previous = None
        self._common = topic_notice.CommonClues()

    def _begin(self, query, room, branch, turn):
        prior, self._previous = self._previous, None
        if (not all(isinstance(x, str) and x.strip() for x in (room, branch, query))
                or type(turn) is not int or turn < 0):
            raise ValueError("room, branch, turn number and query required")
        if NO_LOOKUP.search(query) or (len(query) <= MAX_ASIDE_CHARS and _CLOSING.fullmatch(_PAUSES.sub("", query))):
            return None
        gateway = self._gateway
        path = gateway.reviewed_topic_index
        scope = (room, branch, gateway.db_path, gateway.agent_id, path)
        if prior and (prior.scope != scope or prior.turn + 1 != turn):
            prior = None
        if _aside(query):
            if prior and prior.skipped < MAX_ASIDES:
                self._previous = prior._replace(turn=turn, skipped=prior.skipped + 1)
            return None
        return scope, prior

    def listen(self, text, *, room, branch, turn, suppress_repeat=True):
        """Optional conversational turn. Return pointers only. Use ask for deliberate searches."""
        state = self._begin(text, room, branch, turn)
        if not state or not self._gateway.reviewed_topic_index or len(text) > MAX_CHARS:
            return None
        scope, prior = state
        try:
            request = _request(prior, text) if prior and prior.noticed else None
            if request:
                resume, noun = request
                gateway = self._gateway
                index = topics.load_index(gateway.reviewed_topic_index, gateway.agent_id, strict_corrections=True)
                if not index or not topics._ordinary_plan(text):
                    return None
                if prior.semantic and not self._semantic.bound(gateway, index):
                    return None
                hint = (_resume_hint(gateway, index, prior.anchor) if resume
                        else _change_hint(gateway, index, prior.anchor, noun))
                if not hint or not topic_notice.qualifies(index, [p["expand"] for p in hint["originals"]]):
                    return None
                del hint["topic"]
                hint["use"] = "prior_words_only"
                if prior.skipped:
                    hint["intervening_asides"] = prior.skipped
                if not _fits_brief(hint):
                    return None
                if resume and hint.get("change_available"):
                    self._previous = prior._replace(turn=turn, resumed=True)
                return hint
            found = topic_notice.notice(self._gateway, text, self._common, semantic=self._semantic)
            if not found:
                return None
            index, hint, paired = found
            anchor = (_Anchor(*paired, frozenset(), tuple(deepcopy(hint["originals"]))) if paired
                      else _anchor(index, text, hint))
            if not anchor:
                return None
            event = index["windows"][anchor.window]["events"][anchor.event]
            anchor = anchor._replace(nouns=frozenset(n for n in anchor.nouns if n in event["topic"]))
            if "change" in event:
                change = _change_hint(self._gateway, index, anchor, "")
                if not change or not topic_notice.qualifies(index, [p["expand"] for p in change["originals"]]):
                    return None
                hint.update(relation=change["relation"], originals=change["originals"])
                anchor = anchor._replace(offered=tuple(deepcopy(hint["originals"])))
            # A title is a way in, never an assertion to insert into the chat.
            hint.pop("topic", None)
            if not _fits_brief(hint):
                return None
            self._previous = _Focus(scope, turn, anchor, noticed=True, semantic=paired is not None)
            if (suppress_repeat and prior and (not prior.semantic or paired is not None)
                    and (prior.anchor.window, prior.anchor.event) == (anchor.window, anchor.event)):
                return None
            return hint
        except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError, OverflowError, sqlite3.Error,
                RuntimeError, ImportError):
            return None

    def ask(self, query, *, room, branch, turn, limit=5):
        """Return an ordinary brief with optional pointers. Opt-outs and social asides do no search."""
        state = self._begin(query, room, branch, turn)
        if not state:
            return None
        scope, prior = state
        gateway = self._gateway
        if prior and prior.semantic:
            prior = None  # An unsolicited similarity is never a premise for an explicit search.
        path = gateway.reviewed_topic_index
        packet = gateway.recall(dict(query=query, detail="brief", limit=limit))
        if not path or len(query) > MAX_CHARS:
            return packet
        direct = packet.get("reviewed_topic")
        eligibility = packet
        if not direct:
            request = _request(prior, query)
            if not request:
                return packet
            resume, noun = request
            anchor = prior.anchor
            if noun:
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
                    self._previous = _Focus(scope, turn, anchor)
            elif topics._ordinary_plan(query):
                hint = (_resume_hint(gateway, index, anchor) if resume
                        else _change_hint(gateway, index, anchor, noun))
                if not hint:
                    return packet
                if prior.skipped:
                    hint["intervening_asides"] = prior.skipped
                if _fits_brief({**packet, "reviewed_topic": hint}):
                    packet["reviewed_topic"] = hint
                    if resume and hint.get("change_available"):
                        self._previous = prior._replace(turn=turn, resumed=True)
        except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError, OverflowError, sqlite3.Error):
            # Any stale or unusable link leaves this turn's independent results intact.
            pass
        return packet
