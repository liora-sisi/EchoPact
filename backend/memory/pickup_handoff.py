"""Local continuity trial for source-linked pickup arrangements across rooms.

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
BUNDLE_RULE = "local-pickup-bundle-v1"
MAX_TURNS = 32
MAX_CHARS = 400
MAX_ITEMS = 2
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
BEFORE_CHANGE = re.compile(
    r"(?:的?(?:取件时间|领取时间|时间|安排|日期|日子))?"
    r"(?:(?:我们|已经|也许|可能|打算|临时|还是|我|都|要|也|就|想|又|先|再|不|没))*\s*$"
)
JOINED = r"(?:和|跟|还是|或者|、|以及|还有)"
SELF_CORRECTION = re.compile(
    r"^(?:(?:不对|等等|(?:我(?:刚才|刚刚|刚|之前)?|(?:刚才|刚刚|之前)我?)?"
    r"(?:说错了|记错了)|(?:我)?更正一下)[，,。！!：:\s]*){1,2}"
)
SCHEDULE_STAGES = ("original", "change", "change_context", "uncertain", "uncertain_context")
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

    def summary(self):
        return {"item": self.item, "original_day": self.original_day, "current_day": self.day,
                "status": self.status}

    def link_date(self, stage, record_id, subject_record):
        self.links[stage] = record_id
        self.links.pop(stage + "_context", None)
        if subject_record and subject_record != self.links["original"]:
            self.links[stage + "_context"] = subject_record


@dataclass
class _Turn:
    action: str
    reason: str
    note: Pickup | None = None
    evidence: list[str] = field(default_factory=list)
    focus: str | None = None       # Where the item was named, for the next turn only.
    antecedent: str | None = None  # Context needed to audit this turn's decision.
    choices: tuple[str, ...] = ()
    question: dict | None = None   # Unresolved utterance in this replay, never in the handoff.


def _store(db_path, agent_id, kind, rule, payload, evidence):
    # Immutable snapshots let a retried or earlier turn keep its own branch.
    body = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    evidence = sorted(set(evidence))
    key = rule + ":" + _canonical_hash([body, evidence])
    build_projection([{"claim_key": key, "claim_kind": kind, "content": body,
                       "evidence_record_ids": evidence}],
                     agent_id=agent_id, rule_id=rule, db_path=db_path)
    return _claim_id(agent_id, key)


def _plans(text):
    plans = []
    for clause in re.split(r"[，,。；;！!]", text):
        days = WEEKDAY.findall(clause)
        if len(days) != 1 or not re.search(PICK, clause):
            continue
        match = AFTER_VERB.search(clause) or BEFORE_VERB.search(clause)
        if match and match["item"] not in {"回来", "回去", "回来了", "回来啦", "到了", "了"}:
            plans.append((match["item"], "周" + days[0].replace("天", "日")))
    return plans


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
        r"(?:(?:这|那|一)[本份件个张袋套]|" + PICK + r"|(?:说|指)的是|和|跟|还是|或者|还有|以及|(?:^|[，,。、])(?:我把)?)" + noun
        + r"(?=$|[，,。！!？?、]|改|原|当时|后来|我|其实|已经|还|拿|取|领|是|也|都|的|留|放|为什么|为啥|哪天|或者|[呢呀啊和跟])",
        text,
    ) or (item.startswith("《") and item in text))


def _evidence_ids(note, *, history=False):
    stages = SCHEDULE_STAGES if history else ALL_STAGES
    return list(dict.fromkeys(note.links[key] for key in stages if key in note.links))


def _implicit_turn(text, change):
    if change:
        lead = text[:change.start()]
        return CHANGE_LEAD.fullmatch(lead) is not None and not re.search(PICK, lead)
    return bool(IMPLICIT_PICKUP.fullmatch(text) or IMPLICIT_WHY.fullmatch(text))


def _personal_statement(row):
    text = row["content"]
    return (row["role"] == "user" and not row["conflict_group_id"]
            and "question_or_prompt" not in classify_mention_types(text, row["role"])
            and not UNCERTAIN.search(text))


def _history_question(text):
    return "改" in text and CHANGE_QUESTION.search(text) is not None


def _apply_turn(note, row, plan, change, *, named, subject_record=None):
    """The object was resolved before entry. Only this one arrangement may change."""
    text, rid = row["content"], row["record_id"]
    personal_statement = _personal_statement(row)
    direct = personal_statement and not NEGATED_ACTION.search(text)
    next_focus = rid if named else None
    if personal_statement and "done" in note.links and _denies_completion(text, note.item):
        previous = note.links.pop("done")
        note.links["retracted_done"] = previous
        note.links["completion_correction"] = rid
        return _Turn("update", "本人说这件物品还没拿回，先前报过的完成状态已撤回。", note, [previous, rid], rid)
    if direct and _completed(text, note.item):
        note.links.setdefault("done", rid)
        return _Turn("update", "本人明确说这件物品已拿回来。", note, [note.links["done"]], rid)
    if change and "done" not in note.links and not DENIED_CHANGE.search(text):
        support = [rid] + ([subject_record] if subject_record else [])
        if direct and len(CHANGE.findall(text)) == 1:
            note.day = "周" + change.group(1).replace("天", "日")
            note.link_date("change", rid, subject_record)
            note.links.pop("uncertain", None)
            note.links.pop("uncertain_context", None)
            return _Turn("update", "本人明确改期，原约仍有出处。", note, support, rid, subject_record)
        if row["role"] == "user" and not CHANGE_QUESTION.search(text):
            note.link_date("uncertain", rid, subject_record)
            return _Turn("clarify", "提到了另一天，尚缺明确的改期确认。", note, support, next_focus, subject_record)
    if named and direct and plan and plan[0] == note.item and plan[1] != note.day:
        note.link_date("uncertain", rid, None)
        return _Turn("clarify", "出现另一日期，原话没有说明替换原约。", note, [rid], next_focus)
    history = _history_question(text)
    if row["role"] == "user" and (PICKUP_CUE.search(text) or history or (subject_record and not change)):
        why = f"这句话提到了「{note.item}」" if named else f"本房上一句谈的是「{note.item}」"
        why += "，现在问到改期的缘由。" if history else "，现在又说到这次取物安排。"
        return _Turn("recall", why, note, _evidence_ids(note, history=history), next_focus, subject_record)
    return _Turn("skip", "眼前的话可以直接接，不需要翻取物约定。", note, focus=next_focus)


def _choice_reply(text, name):
    return re.fullmatch(r"(?:我(?:说|指)的是|我是说|是)?" + DETERMINER + re.escape(name)
                        + r"(?:呀|啊|啦)?[。！!.]?", text.strip()) is not None


def _repeats_choice(text, previous):
    text = text.strip().removeprefix("这句省略了对象，")
    prompt = re.fullmatch(r"(?:你(?:说|指)的是|你是说|是)?(.+?)(?:呢|吗|呀)?[？?]?", text)
    if not prompt:
        return False
    offered = [word.strip(" 「」“”") for word in prompt.group(1).split("还是")]
    return len(offered) == len(previous.choices) and set(offered) == set(previous.choices)


def _resolve_choice(notes, row, previous):
    question = previous.question
    text = row["content"]
    if row["role"] == "assistant":
        # A host may archive its spoken clarification between the two user turns.
        if not row["conflict_group_id"] and _repeats_choice(text, previous):
            return _Turn("skip", "仍在等对方说明是哪件物品。", choices=previous.choices, question=question)
        return None
    choices = [name for name in previous.choices if _choice_reply(text, name)]
    if len(choices) != 1 or row["conflict_group_id"]:
        return None
    note = notes[choices[0]]
    change = CHANGE.search(question["content"])
    if change and not _history_question(question["content"]):
        result = _apply_turn(note, question, None, change, named=False, subject_record=row["record_id"])
        result.focus = row["record_id"]
        result.antecedent = question["record_id"]
        result.reason = f"这句点明了「{note.item}」。" + result.reason
        return result
    return _Turn("recall", f"上句的取物对象未定，这句点明了「{note.item}」。", note,
                 _evidence_ids(note, history=_history_question(question["content"])),
                 row["record_id"], question["record_id"])


def _ask_which(names, row):
    names = tuple(names)
    if len(names) == 1:
        reason = f"这句省略了对象，你说的是「{names[0]}」吗？"
    else:
        reason = "你说的是" + "还是".join(f"「{name}」" for name in names) + "？"
    return _Turn("clarify", reason, choices=names, question=row)


def _change_topic(text, change, names):
    # Bind a changed day to the subject immediately before the verb in this
    # clause. An object in a different clause may merely be an aside.
    clauses = re.split(r"[，,。；;！!？?]", text[:change.start()])
    subject = BEFORE_CHANGE.sub("", clauses[-1], count=1).strip()
    if not subject and len(clauses) > 1:
        # "那本书，改到周六" names the topic. "因为那本书，改到周六" only gives a reason.
        if any(_choice_reply(clauses[-2], name) for name in names):
            return clauses[-2].strip()
    return subject


def _advance(notes, row, previous):
    text, rid = row["content"], row["record_id"]
    if row["role"] not in {"user", "assistant"}:
        return _Turn("skip", "这条记录不是对话发言。")
    if previous and previous.question:
        resolved = _resolve_choice(notes, row, previous)
        if resolved:
            return resolved
    plans = _plans(text)
    plan = plans[0] if plans else None
    change = None if _history_question(text) else CHANGE.search(text)
    if (len(plans) > 1 or (change and len(CHANGE.findall(text)) > 1)
            or (plan and not plan[0].startswith("《") and re.search(r".+" + JOINED + r".+", plan[0]))):
        return _Turn("clarify", "同一句提到了几项取物安排，各自的物品和日子要分清。")
    if change:
        topic = _change_topic(text, change, notes)
        named = [name for name in notes if _mentions_item(topic, name)]
        if not any(topic.endswith(name) for name in named):
            named = []
    else:
        topic = text
        named = [name for name in notes if _mentions_item(text, name) or _completed(text, name)
                 or _denies_completion(text, name) or (plan and plan[0] == name)]
    if len(named) > 1 or any(re.search(re.escape(name) + JOINED, topic) for name in named):
        if change:
            return _Turn("clarify", "这句改期提到了多个对象，要分别说清哪件改到哪天。")
        if row["role"] == "user" and (PICKUP_CUE.search(text) or _history_question(text)):
            if len(named) > 1:
                return _ask_which(named, row)
            return _Turn("clarify", "这句有多个对象，需要先分清说的是哪件。")
        return _Turn("skip", "前话涉及多个对象，还没有单独指向其中一件。")
    if plan and plan[0] not in notes and not change:
        if _personal_statement(row) and not NEGATED_ACTION.search(text):
            if len(notes) >= MAX_ITEMS:
                return _Turn("skip", "这张试用便笺已经带着两件，新增约定保留在原话中。")
            name, day = plan
            note = Pickup(name, day, day, {"original": rid})
            notes[name] = note
            return _Turn("update", "原话明确约定了取物日。", note, [rid], rid)
    if named:
        return _apply_turn(notes[named[0]], row, plan, change, named=True)
    if notes and _implicit_turn(text, change):
        competing_subject = change and any(_mentions_item(text, name) for name in notes)
        if previous and previous.focus and not competing_subject:
            return _apply_turn(previous.note, row, plan, change, named=False, subject_record=previous.focus)
        if row["role"] == "user":
            return _ask_which(notes, row)
    return _Turn("skip", "眼前的话可以直接接，不需要翻取物约定。")


@dataclass(frozen=True)
class PickupRoom:
    db_path: str
    agent_id: str
    source: str
    room: str
    branch: str
    incoming: str | None = None

    def _claim(self, conn, handle):
        claim = conn.execute(
            "SELECT id,content,source_hash,claim_version,rule_id FROM projection_claims "
            "WHERE claim_id=? AND agent_id=? AND rule_id IN (?,?) AND status='active'",
            (handle, self.agent_id, RULE, BUNDLE_RULE),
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
            target = {"claim_id": handle, "claim_version": claim["claim_version"]}
            if decision.get("decision") != "confirm_claim" or decision.get("target_claim") != target:
                raise ValueError("这份便笺有争议，尚不能采用单一结论")
        linked = conn.execute("SELECT r.record_id FROM claim_evidence e JOIN records_v1 r "
                              "ON r.id=e.record_rowid WHERE e.claim_rowid=?", (claim["id"],))
        return claim["rule_id"], json.loads(claim["content"]), {row["record_id"] for row in linked}

    def _incoming(self, conn):
        if self.incoming is None:
            return {}
        rule, payload, evidence = self._claim(conn, self.incoming)
        if rule == RULE:
            members = [(self.incoming, (rule, payload, evidence))]
        else:
            handles = payload.get("members") if isinstance(payload, dict) else None
            if (not isinstance(handles, list) or not 2 <= len(handles) <= MAX_ITEMS
                    or not all(isinstance(h, str) for h in handles) or len(set(handles)) != len(handles)):
                raise ValueError("换房便笺中的物品列表不可用")
            members = [(handle, self._claim(conn, handle)) for handle in handles]
        notes = {}
        member_evidence = set()
        for handle, (member_rule, body, linked) in members:
            if member_rule != RULE:
                raise ValueError("换房便笺不能嵌套物品列表")
            note = Pickup(**body)
            if set(note.links.values()) != linked or note.item in notes:
                raise ValueError("便笺与原话出处不一致")
            notes[note.item] = (handle, note)
            member_evidence.update(linked)
        if member_evidence != evidence:
            raise ValueError("便笺与原话出处不一致")
        return notes

    def _save_handoff(self, notes, prior):
        handles = []
        for name, note in notes.items():
            payload = asdict(note)
            if name in prior and prior[name][1] == payload:
                handles.append(prior[name][0])
            else:
                handles.append(_store(self.db_path, self.agent_id, "task", RULE, payload, note.links.values()))
        if handles == [handle for handle, _ in prior.values()]:
            return self.incoming
        if len(handles) == 1:
            return handles[0]
        evidence = [rid for note in notes.values() for rid in note.links.values()]
        return _store(self.db_path, self.agent_id, "task", BUNDLE_RULE, {"members": handles}, evidence)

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

    def opening_note(self, item=None):
        """Return a short menu for multiple items; expand the named item on demand."""
        with closing(_connect_readonly(self.db_path)) as conn:
            conn.execute("BEGIN")
            members = self._incoming(conn)
            if not members:
                return None
            if item is None:
                if len(members) > 1:
                    return {"items": [note.summary() for _, note in members.values()]}
                item = next(iter(members))
            if item not in members:
                raise ValueError("这份便笺中没有指定的物品")
            _, note = members[item]
            sources = self._quotes(conn, note.links.values())
            return {**note.summary(), "evidence": {
                key: sources[note.links[key]] for key in ALL_STAGES if key in note.links}}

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
            members = self._incoming(conn)
            prior = {name: (handle, asdict(note)) for name, (handle, note) in members.items()}
            notes = {name: note for name, (_, note) in members.items()}
            decision = None
            turns = self._turns_through(conn, record_id)
            for row in turns:
                decision = _advance(notes, row, decision)
            sources = self._quotes(conn, decision.evidence, turns)
        handle = self._save_handoff(notes, prior)
        trace = {"turn": record_id, "action": decision.action, "reason": decision.reason,
                 "evidence": decision.evidence}
        if decision.antecedent:
            trace["antecedent"] = decision.antecedent
        if decision.action == "clarify" and decision.choices:
            trace["choices"] = list(decision.choices)
        if len(notes) > 1 and decision.note:
            trace["item"] = decision.note.item
        receipt = None
        reminder = None
        if decision.action == "recall":
            support = [record_id, *decision.evidence]
            if decision.antecedent:
                support.append(decision.antecedent)
            receipt = _store(self.db_path, self.agent_id, "note", RULE + "-recall", trace, support)
            reminder = decision.note.summary()
        return {"handoff": handle, "trace": trace, "receipt": receipt, "reminder": reminder,
                "evidence": [sources[rid] for rid in decision.evidence]}
