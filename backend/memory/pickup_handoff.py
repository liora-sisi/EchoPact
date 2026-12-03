"""Local continuity trial for one pickup arrangement across room branches.

The caller carries an opaque task Claim to the next room. A turn starts with
that handoff and replays only the current room up to the incoming utterance.
Both handoffs and recall receipts use the existing evidence-linked projections.
"""

from __future__ import annotations

import json
import re
from contextlib import closing
from dataclasses import asdict, dataclass, field

from .event_timeline import classify_mention_types
from .identity import IdentityError, can_read_record, require_all_claim_evidence_visible
from .projection import _canonical_hash, _claim_id, _sha256_text, build_projection
from .recall_projection import _claim_freshness, _conflict_annotations
from .records_v1 import _connect_readonly
from .reviewed_topics import BRANCH_ROWS


RULE = "local-pickup-handoff-v1"
MAX_TURNS = 32
MAX_CHARS = 400
RECORD_FIELDS = "r.id,r.record_id,r.role,r.source_ref,r.created_at,r.content_sha256,r.conflict_group_id"
DAY = r"(?:周|星期|礼拜)([一二三四五六日天])"
WEEKDAY = re.compile(DAY)
CHANGE = re.compile(r"(?:改约|改期|改)(?:到|成|在|为)?了?\s*" + DAY)
PICK = r"(?:领取|拿|取|领)"
DETERMINER = r"(?:(?:这|那|一)[本份件个张袋套])?"
OBJECT = r"(?P<item>《[^》]{1,24}》|[\u3400-\u9fffA-Za-z0-9]{1,16}?)"
AFTER_VERB = re.compile(PICK + DETERMINER + OBJECT + r"(?=改|定在|约在|安排在|[吧哦啦呀啊]?$|周|星期|礼拜)")
BEFORE_VERB = re.compile(r"(?:这|那)[本份件个张袋套]" + OBJECT + r"(?=[，,]|(?:是|定在|约在)?" + DAY + ")")
UNCERTAIN = re.compile(r"也许|可能|要不|或许|好像|如果|打算改|考虑|还没定|没定|不确定|想改|听说|[“”「」]|说过|她说|他说")
NEGATED_ACTION = re.compile(r"(?:不再|不想|不能|不用|不去|没去|还没|没有|尚未|没[取拿领]|取消|别去|不取|不拿|不领)")
DENIED_CHANGE = re.compile(r"(?:不|没|并非|不是)(?:是|有|说过?|打算|要){0,2}改")
CHANGE_QUESTION = re.compile(r"为什么|为啥|怎么.*改|改期的原因")
PICKUP_CUE = re.compile(r"顺路|原约|约的|原定|改期|改到|哪天|几号|什么时候|去[领取拿]|[领取拿]回来|[领取拿]到了")
IMPLICIT_PICKUP = re.compile(r"(?:那|我|就|再|今天|明天|后天|到时候|顺路|顺便|[，,\s])*(?:去)?[领取拿](?:吧|啦|哦)?[。！!？?]?")
IMPLICIT_WHY = re.compile(r"(?:那|我们|当时|后来|之前|上次|到底)*(?:为什么|为啥|怎么)(?:要|会|又|临时)?改(?:期|时间|日子)(?:来着|了|呀|啊|呢)*[？?。]?")
CHANGE_LEAD = re.compile(r"(?:(?:因为|由于|我)[^，,。；;]{1,80}[，,])?(?:那|所以|我们|就|时间)*")
SELF_CORRECTION = re.compile(
    r"^(?:(?:不对|等等|(?:我(?:刚才|刚刚|刚|之前)?|(?:刚才|刚刚|之前)我?)?"
    r"(?:说错了|记错了)|(?:我)?更正一下)[，,。！!：:\s]*){1,2}"
)
SCHEDULE_STAGES = ("original", "change", "uncertain")
ALL_STAGES = (*SCHEDULE_STAGES, "retracted_done", "completion_correction", "done")


@dataclass
class Pickup:
    item: str
    original_day: str
    day: str
    links: dict[str, str] = field(default_factory=dict)

    @property
    def status(self):
        if "done" in self.links:
            return "已办完"
        return "待确认" if "uncertain" in self.links else "待取"


def _store(db_path, agent_id, kind, rule, payload, evidence):
    # Immutable snapshots let a retried or earlier turn keep its own branch.
    body = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    evidence = sorted(set(evidence))
    key = rule + ":" + _canonical_hash([body, evidence])
    build_projection([{"claim_key": key, "claim_kind": kind, "content": body,
                       "evidence_record_ids": evidence}],
                     agent_id=agent_id, rule_id=rule, db_path=db_path)
    return _claim_id(agent_id, key)


def _new_plan(text):
    for clause in re.split(r"[，,。；;！!]", text):
        days = WEEKDAY.findall(clause)
        if len(days) != 1 or not re.search(PICK, clause):
            continue
        match = AFTER_VERB.search(clause) or BEFORE_VERB.search(clause)
        if match and match["item"] not in {"回来", "回去", "回来了", "回来啦", "到了", "了"}:
            return match["item"], "周" + days[0].replace("天", "日")
    return None


def _completed(text, item):
    # A direct report binds the object to the completed action. A question,
    # another speaker's report, or a plan to collect it must not close it.
    return re.fullmatch(
        r"(?:我(?:已经|刚刚|刚)?把|我把)?" + DETERMINER + re.escape(item)
        + r"(?:我)?(?:已经|刚刚|刚)?(?:拿|取|领)(?:回来|到手|到)了[啦哦呀！!。.]?",
        text.strip(),
    ) is not None


def _denies_completion(text, item):
    # Match the whole present-tense report. A negation about yesterday, another
    # person or another object in the same message cannot retract a completion.
    report = SELF_CORRECTION.sub("", text.strip(), count=1)
    obj = DETERMINER + re.escape(item)
    negative = r"(?:(?:还|并)?没(?:有)?|尚未)"
    outcome = PICK + r"(?:回来|到手|到)"
    object_first = rf"{obj}[，,]?\s*(?:我)?(?:其实)?{negative}{outcome}"
    speaker_first = rf"(?:我)?(?:其实)?{negative}(?:把{obj}{outcome}|{PICK}(?:回|到){obj})"
    return re.fullmatch(rf"(?:其实)?(?:{object_first}|{speaker_first})[。！!.]?", report) is not None


def _mentions_item(text, item):
    noun = re.escape(item)
    # A bare character inside an unrelated noun (e.g. 书 in 书店) is
    # insufficient. Bind it to a demonstrative, an action or a clause edge.
    return bool(re.search(
        r"(?:(?:这|那|一)[本份件个张袋套]|" + PICK + r"|(?:^|[，,。])(?:我把)?)" + noun
        + r"(?=$|[，,。！!？?、]|改|原|当时|后来|我|已经|还|拿|取|领|是|也|的|留|放|为什么|为啥|哪天|[呢和跟])",
        text,
    ) or (item.startswith("《") and item in text))


def _evidence_ids(note, *, history=False):
    stages = SCHEDULE_STAGES if history else ALL_STAGES
    return [note.links[key] for key in stages if key in note.links]


def _implicit_turn(text, change):
    if change:
        lead = text[:change.start()]
        return CHANGE_LEAD.fullmatch(lead) is not None and not re.search(PICK, lead)
    return bool(IMPLICIT_PICKUP.fullmatch(text) or IMPLICIT_WHY.fullmatch(text))


def _advance(note, row, focus):
    text, rid = row["content"], row["record_id"]
    if row["role"] not in {"user", "assistant"}:
        return note, "skip", "这条记录不是对话发言。", [], None
    personal_statement = (row["role"] == "user" and not row["conflict_group_id"]
                          and "question_or_prompt" not in classify_mention_types(text, row["role"])
                          and not UNCERTAIN.search(text))
    direct = personal_statement and not NEGATED_ACTION.search(text)
    plan = _new_plan(text)
    change = CHANGE.search(text)
    if note is None:
        if direct and plan and not change:
            item, day = plan
            return Pickup(item, day, day, {"original": rid}), "update", "原话明确约定了取物日。", [rid], rid
        return None, "skip", "还没有能核实的取物约定。", [], None

    named = _mentions_item(text, note.item)
    if named and re.search(re.escape(note.item) + r"(?:和|跟|还是|或者|、)", text):
        return note, "clarify", "这句有多个对象，需要先分清说的是哪件。", [], None
    implicit = _implicit_turn(text, change)
    refers = named or (focus is not None and implicit)
    next_focus = rid if named else None
    if personal_statement and "done" in note.links and _denies_completion(text, note.item):
        previous = note.links.pop("done")
        note.links["retracted_done"] = previous
        note.links["completion_correction"] = rid
        return note, "update", "本人说这件物品还没拿回，先前报过的完成状态已撤回。", [previous, rid], rid
    if direct and _completed(text, note.item):
        note.links.setdefault("done", rid)
        return note, "update", "本人明确说这件物品已拿回来。", [note.links["done"]], rid
    if change and refers and "done" not in note.links and not DENIED_CHANGE.search(text):
        if direct and len(CHANGE.findall(text)) == 1:
            note.day = "周" + change.group(1).replace("天", "日")
            note.links["change"] = rid
            note.links.pop("uncertain", None)
            return note, "update", "本人明确改期，原约仍有出处。", [rid], rid
        if row["role"] == "user" and not CHANGE_QUESTION.search(text):
            note.links["uncertain"] = rid
            return note, "clarify", "提到了另一天，尚缺明确的改期确认。", [rid], next_focus
    if named and direct and plan and plan[0] == note.item and plan[1] != note.day:
        note.links["uncertain"] = rid
        return note, "clarify", "出现另一日期，原话没有说明替换原约。", [rid], next_focus
    history = CHANGE_QUESTION.search(text) is not None and "改" in text
    if row["role"] == "user" and refers and (PICKUP_CUE.search(text) or history):
        why = f"这句话提到了「{note.item}」" if named else f"本房上一句提到了「{note.item}」"
        why += "，现在问到改期的缘由。" if history else "，现在又说到这次取物安排。"
        return note, "recall", why, _evidence_ids(note, history=history), next_focus
    if row["role"] == "user" and implicit:
        return note, "clarify", "这句省略了取物对象，本房前话也没指明。", [], None
    return note, "skip", "眼前的话可以直接接，不需要翻取物约定。", [], next_focus


@dataclass(frozen=True)
class PickupRoom:
    db_path: str
    agent_id: str
    source: str
    room: str
    branch: str
    incoming: str | None = None

    def _incoming(self, conn):
        if self.incoming is None:
            return None
        claim = conn.execute(
            "SELECT id,content,source_hash,claim_version FROM projection_claims "
            "WHERE claim_id=? AND agent_id=? AND rule_id=? AND status='active'",
            (self.incoming, self.agent_id, RULE),
        ).fetchone()
        if not claim:
            raise ValueError("换房便笺不可用")
        try:
            require_all_claim_evidence_visible(conn, self.agent_id, claim["id"])
        except IdentityError:
            raise ValueError("换房便笺不可用") from None
        if _claim_freshness(conn, claim["id"], claim["source_hash"])["freshness"] != "fresh":
            raise ValueError("便笺所引的原话发生了变化")
        # A reported reschedule is a new event. A formal disagreement over
        # this Claim follows Echo's existing explicit-adjudication history.
        for conflict in _conflict_annotations(conn, self.agent_id, claim["id"]):
            decision = conflict.get("latest_decision") or {}
            target = {"claim_id": self.incoming, "claim_version": claim["claim_version"]}
            if decision.get("decision") != "confirm_claim" or decision.get("target_claim") != target:
                raise ValueError("这份便笺有争议，尚不能采用单一结论")
        note = Pickup(**json.loads(claim["content"]))
        linked = conn.execute("SELECT r.record_id FROM claim_evidence e JOIN records_v1 r "
                              "ON r.id=e.record_rowid WHERE e.claim_rowid=?", (claim["id"],))
        if set(note.links.values()) != {row["record_id"] for row in linked}:
            raise ValueError("便笺与原话出处不一致")
        return note

    def _read_body(self, conn, row):
        if not can_read_record(conn, self.agent_id, row["id"]):
            raise ValueError("本轮需要的短对话不可用")
        body = conn.execute("SELECT CASE WHEN length(content)<=? THEN content END FROM records_v1 WHERE id=?",
                            (MAX_CHARS, row["id"])).fetchone()[0]
        if body is None or _sha256_text(body) != row["content_sha256"]:
            raise ValueError("这句原话超出试用长度或与归档指纹不一致")
        return body

    def _quotes(self, conn, record_ids, turns=()):
        known = {r["record_id"]: r for r in turns}
        quotes = {}
        for rid in record_ids:
            if rid in known:
                row = known[rid]
                body = row["content"]
            else:
                row = conn.execute("SELECT " + RECORD_FIELDS + " FROM records_v1 r WHERE r.record_id=?",
                                   (rid,)).fetchone()
                if row is None:
                    raise ValueError("便笺的出处不可用")
                body = self._read_body(conn, row)
            quotes[rid] = {"record_id": rid, "source_ref": row["source_ref"], "quote": body,
                           "role": row["role"], "created_at": row["created_at"]}
        return quotes

    def opening_note(self):
        with closing(_connect_readonly(self.db_path)) as conn:
            conn.execute("BEGIN")
            note = self._incoming(conn)
            if note is None:
                return None
            sources = self._quotes(conn, note.links.values())
            return {"item": note.item, "original_day": note.original_day, "current_day": note.day,
                    "status": note.status, "evidence": {
                        key: sources[note.links[key]] for key in ALL_STAGES
                        if key in note.links}}

    def _turns_through(self, conn, record_id):
        rows = conn.execute(
            "SELECT b.position," + RECORD_FIELDS + " " + BRANCH_ROWS + " ORDER BY b.position,r.created_at,r.id LIMIT ?",
            (self.branch, self.room, self.source, MAX_TURNS + 1),
        ).fetchall()
        turns = []
        for i, row in enumerate(rows[:MAX_TURNS]):
            if i + 1 < len(rows):
                following = rows[i + 1]
                if (row["position"] is None) != (following["position"] is None):
                    raise ValueError("这段记录混用了两种发言顺序")
                key = "created_at" if row["position"] is None else "position"
                if row[key] == following[key]:
                    raise ValueError("无法确定这段记录的发言先后")
            turns.append({**dict(row), "content": self._read_body(conn, row)})
            if row["record_id"] == record_id:
                return turns
        raise ValueError("本房限定范围内没有这条发言")

    def receive(self, record_id):
        """Handle an ordinary archived turn; the caller supplies no search query."""
        with closing(_connect_readonly(self.db_path)) as conn:
            conn.execute("BEGIN")
            note = self._incoming(conn)
            prior = asdict(note) if note else None
            focus = None
            turns = self._turns_through(conn, record_id)
            for row in turns:
                antecedent = focus
                note, action, reason, selected, focus = _advance(note, row, focus)
            sources = self._quotes(conn, selected, turns)
        handle = self.incoming
        if note and asdict(note) != prior:
            handle = _store(self.db_path, self.agent_id, "task", RULE, asdict(note), note.links.values())
        trace = {"turn": record_id, "action": action, "reason": reason, "evidence": selected}
        receipt = None
        reminder = None
        if action == "recall":
            support = [record_id, *selected]
            if antecedent and not _mentions_item(row["content"], note.item):
                trace["antecedent"] = antecedent
                support.append(antecedent)
            receipt = _store(self.db_path, self.agent_id, "note", RULE + "-recall", trace, support)
            reminder = {"item": note.item, "original_day": note.original_day,
                        "current_day": note.day, "status": note.status}
        return {"handoff": handle, "trace": trace, "receipt": receipt, "reminder": reminder,
                "evidence": [sources[rid] for rid in selected]}
