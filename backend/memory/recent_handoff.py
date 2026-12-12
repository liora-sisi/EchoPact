"""Opt-in, local recall of a speaker's recent words, without a list of life events.

Only the host chooses an archived room, branch and cutoff. A handoff contains
ordered pointers, not summaries or instructions. A hit supplies quotations to
reason about; it never changes a task or asserts that a plan actually happened.
"""
from __future__ import annotations

from contextlib import closing
from dataclasses import replace
from datetime import datetime
import re

from .earlier_words import MAX_QUOTES, earlier_matches, in_range, quote
from .event_timeline import calendar_quote, classify_mention_types, resolve_query_calendar_scope
from .projection import _canonical_hash, _sha256_text
from .quote_window import query_cues
from .records_v1 import _connect_readonly, _content_phase
from .reviewed_topics import BRANCH_ROWS, branch_fingerprint
from .room_evidence import MAX_CHARS, MAX_TURNS, RECORD_FIELDS, EvidenceRoom, _store, starts_correction


RULE = "local-recent-room-v1"
MAX_ROOMS = 4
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
NO_LOOKUP = re.compile(r"(?:不用|别|不要|不必|不想|不许)\s*(?:再|去|帮我|给我|拿|用|\s)*(?:翻|查|搜|回忆|找|提起|echo)", re.I)
# In an omitted-object follow-up, keep the noun phrase before a separate
# evaluation. The same compliment can apply to many unrelated things.
COMMENT = re.compile(r"(?:[我你他她它们]+(?:还|也|都)?|[还也都真]?)(?:挺|很|蛮|太|特别|比较|有点|真是)")
DEMONSTRATIVE = re.compile(r"[这那](?:一|两)?[个件枚条本只张幅份双把支套盒杯盏台款盆顶座辆家]")


def _clues(text, *, follow_up=False):
    if follow_up:
        phrase = DEMONSTRATIVE.search(text)
        start = phrase.end() if phrase else 0
        comment = COMMENT.search(text, start + 2)
        if comment:
            # Never use the evaluation as a second witness for the subject.
            text = text[start:comment.start()]
    text = FILLER.sub(" ", FORGOT.sub(" ", LOOK_BACK.sub(" ", text)))
    return query_cues(text)


def _eligible(turn):
    text = turn["content"].strip()
    labels = classify_mention_types(text, turn["role"])
    return (turn["role"] in {"user", "assistant"} and not turn["conflict_group_id"]
            and not {"question_or_prompt", "quoted_or_original_wording", "retelling_or_recollection"}.intersection(labels)
            and not FORGOT.search(text) and not ACK.fullmatch(text))


def _groups(turns):
    """Only bind an explicit self-correction to an uninterrupted preceding statement."""
    groups = []
    previous = None
    for turn in turns:
        if not _eligible(turn):
            previous = None
            continue
        if (previous and previous["role"] == turn["role"] and previous["position"] + 1 == turn["position"]
                and starts_correction(turn["content"])):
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
            if "earlier" in window:
                before = window["earlier"]["before"]
                if type(before) is not int or not 0 < before <= rows[-1]["position"] + 1:
                    raise ValueError("旧房回查范围不正确")
                if not members:
                    members = [window["through"]]
            member_ids = set(members)
            expected = [r["record_id"] for r in rows if r["record_id"] in member_ids]
            if expected != members or seen.intersection(members):
                raise ValueError("近况的原话顺序或出处不一致")
            seen.update(members)
        if seen != linked:
            raise ValueError("近况与原话出处不一致")
        return windows

    def _partition(self, conn, rows):
        """Keep the short suffix cheap. Pin earlier/long messages by metadata only."""
        turns = []
        for row in reversed(rows):
            length = conn.execute("SELECT length(content) FROM records_v1 WHERE id=?", (row["id"],)).fetchone()[0]
            if length > MAX_CHARS or _content_phase(self.source, row["source_ref"]) not in (None, "final_answer"):
                break
            turns.append(dict(row, content=self._read_body(conn, row)))
        turns.reverse()
        # A correction at the left edge belongs with its earlier statement.
        while turns and starts_correction(turns[0]["content"]):
            turns.pop(0)
        before = turns[0]["position"] if turns else rows[-1]["position"] + 1
        scope = self.branch, self.room, self.source
        if not conn.execute("SELECT 1 " + BRANCH_ROWS + " AND b.position<? LIMIT 1",
                            (*scope, before)).fetchone():
            return turns, {}
        pin = {"before": before, "revision": branch_fingerprint(conn, scope, before=before)}
        return turns, {"earlier": pin}

    def leave(self, record_id, *, include_earlier=False):
        """Freeze a prefix on room change; later imports cannot leak into this view."""
        if type(include_earlier) is not bool:
            raise ValueError("需由房间明确选择是否回查早期原话")
        with closing(_connect_readonly(self.db_path)) as conn:
            conn.execute("BEGIN")
            windows = self._history(conn)
            if include_earlier:
                rows = self._rows_through(conn, record_id)
                turns, extra = self._partition(conn, rows)
            else:
                rows = turns = self._turns_through(conn, record_id)
                extra = {}
            groups = _groups(turns)
            if not groups and not extra:
                return self.incoming
            windows.append({"room": self.room, "branch": self.branch, "through": record_id,
                            "revision": _revision(rows), "groups": groups, **extra})
        windows = windows[-MAX_ROOMS:]
        evidence = [rid for win in windows for group in (win["groups"] or [[win["through"]]]) for rid in group]
        return _store(self.db_path, self.agent_id, "note", RULE,
                      {"source": self.source, "windows": windows}, evidence)

    def preview(self, query, *, previous="", as_of=None):
        """Read-only host path. A new message need not be written to the archive."""
        if not all(isinstance(v, str) and len(v) <= MAX_CHARS and "\0" not in v
                   for v in (query, previous)) or not query.strip():
            raise ValueError("需要两句以内的短对话")
        with closing(_connect_readonly(self.db_path)) as conn:
            conn.execute("BEGIN")
            return self._decide(conn, query.strip(), as_of, previous=previous.strip())

    def receive(self, record_id):
        """An archived turn can additionally produce a durable, source-linked receipt."""
        with closing(_connect_readonly(self.db_path)) as conn:
            conn.execute("BEGIN")
            turns = self._rows_through(conn, record_id, limit=3)
            row = turns[-1]
            text = self._read_body(conn, row).strip()
            if row["role"] != "user" or row["conflict_group_id"]:
                text = ""
            result = self._decide(conn, text, row["created_at"], turns=turns)
        trace = result["trace"]
        if trace["action"] == "recall":
            support = [record_id, *trace["evidence"]]
            support.extend(trace[key] for key in ("antecedent", "acknowledgement") if key in trace)
            result["receipt"] = _store(self.db_path, self.agent_id, "note", RULE + "-recall", trace, support)
        return result

    def _decide(self, conn, text, as_of, *, previous="", turns=()):
        trace = {"action": "skip", "reason": "这句可以就着眼前的话接。", "evidence": []}
        if turns:
            trace["turn"] = turns[-1]["record_id"]
        result = {"trace": trace, "receipt": None, "evidence": []}
        if not text or NO_LOOKUP.search(text):
            return result
        follow_up = FOLLOW_UP.fullmatch(text)
        needs_history = FORGOT.search(text) or LOOK_BACK.search(text) and QUESTION.search(text)
        if not needs_history and not QUESTION.search(text):
            return result
        if follow_up:
            context = turns[:-1]
            if context and context[-1]["role"] == "assistant":
                ack = context[-1]
                if not ack["conflict_group_id"] and ACK.fullmatch(self._read_body(conn, ack).strip()):
                    trace["acknowledgement"] = ack["record_id"]
                    context = context[:-1]
            if (context and context[-1]["role"] == "user" and not context[-1]["conflict_group_id"]
                    and turns[-1]["position"] - context[-1]["position"] == 1 + int("acknowledgement" in trace)):
                previous = self._read_body(conn, context[-1])
                trace["antecedent"] = context[-1]["record_id"]
            if not previous or NO_LOOKUP.search(previous):
                trace.update(action="clarify", reason="这句省略了对象，前面还没有明确的话题。")
                return result
            text = previous
        if calendar_quote(text):
            return result  # Only a literal reader may ignore dates inside a quotation.
        clock = resolve_query_calendar_scope(text, as_of, "conversation", used_for_record_filtering=True)
        if not needs_history and clock["status"] == "not_requested":
            return result
        if clock["status"].startswith("unresolved_"):
            trace.update(action="clarify", reason="留言日期还不明确，先问清再找。")
            return result
        bounds = None
        if clock["used_for_record_filtering"]:
            bounds = tuple(datetime.fromisoformat(clock[k].replace("Z", "+00:00"))
                           for k in ("filter_start_at", "filter_end_at_exclusive"))
            trace["message_date"] = clock["matched_expression"]
            text = text.replace(clock["matched_expression"], "")
        speakers = set(SPEAKER.findall(text))
        if len(speakers) > 1:
            trace.update(action="clarify", reason="这句问到了双方的话，需要分清是谁说的。")
            return result
        role = "assistant" if "你" in speakers else "user"
        cues = _clues(text, follow_up=bool(follow_up))
        if not 2 <= len(cues) <= 64:
            trace.update(action="miss", reason="线索不足或太分散，没有展开旧话。")
            return result
        windows = self._history(conn)
        groups = [group for win in windows for group in win["groups"]]
        matches = _matches(conn, groups, cues, role)
        trace["route"] = "recent"
        if bounds:
            scoped = []
            for group in matches:
                inside = [in_range(conn.execute("SELECT created_at FROM records_v1 WHERE record_id=?",
                                                (rid,)).fetchone()[0], bounds) for rid in group]
                if any(inside) and not all(inside):
                    trace.update(action="miss", reason="原话和改口跨过了指定日期，不能只拿一半。")
                    return result
                if all(inside):
                    scoped.append(group)
            matches = scoped

        if not matches and any("earlier" in win for win in windows):
            trace["route"] = "earlier"
            matches = earlier_matches(conn, self.agent_id, self.source, windows, cues, role, bounds, _eligible)
        if matches is None or (len(matches) == 1 and len(matches[0]) > MAX_QUOTES):
            trace.update(action="miss", reason="不能在本次范围内递齐相关原话，需要核对完整经过。")
            return result
        if not matches:
            trace.update(action="miss", reason="这次交接范围里没有找到足够的线索。")
            return result
        if len(matches) > 1:
            trace.update(action="clarify", reason="有几段话需要区分，先问清指的是哪一次。")
            return result
        reason = "本房上句点明的话题" if follow_up else "这句里提到的话题"
        if trace["route"] == "earlier":
            result["evidence"] = [quote(row, cues) for row in matches[0]]
            reason += "没在近况里找到，沿交接回查找到一组旧房原话。"
        else:
            result["evidence"] = list(self._quotes(conn, matches[0]).values())
            for item in result["evidence"]:
                item.update(offset=0, content_chars=len(item["quote"]), content_sha256=_sha256_text(item["quote"]))
            reason += "在近况里有一处最吻合的原话。"
        ids = [r["record_id"] for r in result["evidence"]]
        if len(ids) > 1:
            reason += "连着的改口一并带回。"
        trace.update(action="recall", reason=reason, evidence=ids, role=role)
        return result
