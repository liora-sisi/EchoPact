"""Opt-in, local recall of a speaker's recent words, without a list of life events.

Only the host chooses an archived room, branch and cutoff. A handoff contains
ordered pointers, not summaries or instructions. A hit supplies quotations to
reason about; it never changes a task or asserts that a plan actually happened.
"""
from __future__ import annotations

from contextlib import closing
from dataclasses import replace
import re

from .event_timeline import classify_mention_types
from .projection import _canonical_hash
from .records_v1 import _connect_readonly, _focused_query_segments
from .reviewed_topics import BRANCH_ROWS, _cues
from .room_evidence import MAX_TURNS, RECORD_FIELDS, SELF_CORRECTION, EvidenceRoom, _store


RULE = "local-recent-room-v1"
MAX_ROOMS = 4
MAX_QUOTES = 3
LOOK_BACK = re.compile(r"上次|上回|那次|那回|当时|之前|后来|最后|先前|原来|原先|说过|来着|还记得|记不记得")
FORGOT = re.compile(r"忘了|忘记了|记不清|想不起来")
QUESTION = re.compile(r"[?？]|怎么|为什么|为啥|什么|哪|几|多少|谁|了吗|来着|记不记得|还记得")
FOLLOW_UP = re.compile(
    r"(?:那|后来|最后|到底|当时|所以|它|这个|那个|我|我们|又|还|是|[，,\s])*"
    r"[\u3400-\u9fff]?(?:哪[儿里天个边种]|几[点次号]|什么时候|什么|为什么|怎么|谁|多少|为啥)"
    r"(?:来着|了|的|呀|呢|啊|[？?。\s])*"
)
FILLER = re.compile(r"老公|老婆|我们|[那这][个家天次件]|到底|好像|还是|我说|我记得|来着|一下|我|你")
SPEAKER = re.compile(r"([我你])(?:上次|上回|那次|那天|当时|之前|后来|原来|刚才)?(?:说|提到|讲|建议|回答|告诉)")
ACK = re.compile(r"(?:嗯|哦|好[的呀啊]?|我在听|我听着呢|你继续|[，,。.！!\s])+")


def _clues(text):
    text = FILLER.sub(" ", FORGOT.sub(" ", LOOK_BACK.sub(" ", text)))
    return _cues(" ".join(_focused_query_segments(text)) or text)


def _groups(turns):
    """Only bind an explicit self-correction to an uninterrupted preceding statement."""
    groups = []
    previous = None
    for turn in turns:
        text = turn["content"].strip()
        labels = classify_mention_types(text, turn["role"])
        if (turn["role"] not in {"user", "assistant"} or turn["conflict_group_id"]
                or "question_or_prompt" in labels or "quoted_or_original_wording" in labels
                or "retelling_or_recollection" in labels or FORGOT.search(text) or ACK.fullmatch(text)):
            previous = None
            continue
        if (previous and previous["role"] == turn["role"] and previous["position"] + 1 == turn["position"]
                and "correction_or_denial" in labels and SELF_CORRECTION.match(text)):
            groups[-1].append(turn["record_id"])
        else:
            groups.append([turn["record_id"]])
        previous = turn
    return groups


def _revision(rows):
    return _canonical_hash([[r[k] for k in ("position", "record_id", "role", "created_at",
                                             "source_ref", "content_sha256", "conflict_group_id")]
                            for r in rows])


def _matches(conn, groups, clues, role):
    # Let SQLite compare only the eligible, already permission-checked IDs.
    # Never put an entire old room into the outgoing message.
    ids = [rid for group in groups for rid in group]
    if not ids or not 2 <= len(clues) <= 64:
        return []
    values = ",".join("(?)" for _ in clues)
    slots = ",".join("?" for _ in ids)
    rows = conn.execute(
        f"WITH cues(cue) AS (VALUES {values}) "
        f"SELECT r.record_id,c.cue FROM records_v1 r JOIN cues c ON instr(lower(r.content),c.cue)>0 "
        f"WHERE r.role=? AND r.record_id IN ({slots})", [*clues, role, *ids])
    found = {}
    for rid, cue in rows:
        found.setdefault(rid, set()).add(cue)
    # A longer old statement can outscore a short later change. Do not use
    # lexical rank as authority when two independent statements both match.
    return [group for group in groups if any(len(found.get(rid, ())) >= 2 for rid in group)]


class RecentRoom(EvidenceRoom):
    """A host passes the opaque result of leave() to the next room, never a topic list."""

    rules = (RULE,)

    def _rows_through(self, conn, record_id, limit=MAX_TURNS):
        # Unlike a state replay from the beginning of a task, a recent window
        # can roll forward. Pin the cutoff before reading, even in a long room.
        scope = self.branch, self.room, self.source
        anchor = conn.execute("SELECT b.position " + BRANCH_ROWS + " AND r.record_id=?",
                              (*scope, record_id)).fetchone()
        if anchor is None or anchor["position"] is None:
            raise ValueError("近况需要本房分支中有明确发言顺序的记录")
        rows = conn.execute(
            "SELECT b.position," + RECORD_FIELDS + " " + BRANCH_ROWS +
            " AND b.position<=? ORDER BY b.position DESC LIMIT ?",
            (*scope, anchor["position"], limit + 1)).fetchall()
        if any(a["position"] == b["position"] for a, b in zip(rows, rows[1:])):
            raise ValueError("近况中有先后不明的发言")
        return [dict(row) for row in reversed(rows[:limit])]

    def _history(self, conn):
        if self.incoming is None:
            return []
        _, payload, linked = self._claim(conn, self.incoming)
        windows = payload["windows"]
        if payload["source"] != self.source or not 1 <= len(windows) <= MAX_ROOMS:
            raise ValueError("近况来源不可用")
        seen = set()
        for window in windows:
            old = replace(self, room=window["room"], branch=window["branch"], incoming=None)
            if old.room == self.room:
                raise ValueError("本房不能使用自己的未来记录")
            rows = old._rows_through(conn, window["through"])
            if _revision(rows) != window["revision"]:
                raise ValueError("近况的原话或发言顺序已变")
            members = [rid for group in window["groups"] for rid in group]
            member_ids = set(members)
            expected = [r["record_id"] for r in rows if r["record_id"] in member_ids]
            if expected != members or seen.intersection(members):
                raise ValueError("近况的原话顺序或出处不一致")
            seen.update(members)
        if seen != linked:
            raise ValueError("近况与原话出处不一致")
        return windows

    def leave(self, record_id):
        """Freeze a prefix on room change; later imports cannot leak into this view."""
        with closing(_connect_readonly(self.db_path)) as conn:
            conn.execute("BEGIN")
            windows = self._history(conn)
            turns = self._turns_through(conn, record_id)
            groups = _groups(turns)
            if not groups:
                return self.incoming
            windows.append({"room": self.room, "branch": self.branch, "through": record_id,
                            "revision": _revision(turns), "groups": groups})
        windows = windows[-MAX_ROOMS:]
        evidence = [rid for win in windows for group in win["groups"] for rid in group]
        return _store(self.db_path, self.agent_id, "note", RULE,
                      {"source": self.source, "windows": windows}, evidence)

    def receive(self, record_id):
        """Decide from the archived utterance alone; no search terms from the caller."""
        trace = {"turn": record_id, "action": "skip", "reason": "这句可以就着眼前的话接。", "evidence": []}
        result = {"trace": trace, "receipt": None, "evidence": []}
        with closing(_connect_readonly(self.db_path)) as conn:
            conn.execute("BEGIN")
            turns = self._rows_through(conn, record_id, limit=3)
            row = turns[-1]
            text = self._read_body(conn, row).strip()
            needs_history = FORGOT.search(text) or (LOOK_BACK.search(text) and QUESTION.search(text))
            if row["role"] != "user" or row["conflict_group_id"] or not needs_history:
                return result
            if FOLLOW_UP.fullmatch(text):
                context = turns[:-1]
                if context and context[-1]["role"] == "assistant":
                    ack = context[-1]
                    if not ack["conflict_group_id"] and ACK.fullmatch(self._read_body(conn, ack).strip()):
                        trace["acknowledgement"] = ack["record_id"]
                        context = context[:-1]
                if (not context or context[-1]["role"] != "user" or context[-1]["conflict_group_id"]
                        or row["position"] - context[-1]["position"] != 1 + int("acknowledgement" in trace)):
                    trace.update(action="clarify", reason="这句省略了对象，前面还没有明确的话题。")
                    return result
                text = self._read_body(conn, context[-1])
                trace["antecedent"] = context[-1]["record_id"]
            speakers = set(SPEAKER.findall(text))
            if len(speakers) > 1:
                trace.update(action="clarify", reason="这句问到了双方的话，需要分清是谁说的。")
                return result
            role = "assistant" if "你" in speakers else "user"
            groups = [group for win in self._history(conn) for group in win["groups"]]
            matches = _matches(conn, groups, _clues(text), role)
            if not matches:
                trace.update(action="miss", reason="近况里没有足够线索，仍可走完整原文检索。")
                return result
            if len(matches) > 1:
                trace.update(action="clarify", reason="有几段话需要区分，先问清指的是哪一次。")
                return result
            if len(matches[0]) > MAX_QUOTES:
                trace.update(action="miss", reason="几次改口连在一起，需要展开完整经过。")
                return result
            ids = matches[0]
            result["evidence"] = list(self._quotes(conn, ids).values())
            reason = "本房上句点明的话题" if "antecedent" in trace else "这句里提到的话题"
            reason += "在近况里有一处最吻合的原话。"
            if len(ids) > 1:
                reason += "连着的改口一并带回。"
            trace.update(action="recall", reason=reason, evidence=ids, role=role)
        support = [record_id, *ids]
        support.extend(trace[key] for key in ("antecedent", "acknowledgement") if key in trace)
        result["receipt"] = _store(self.db_path, self.agent_id, "note", RULE + "-recall", trace, support)
        return result
