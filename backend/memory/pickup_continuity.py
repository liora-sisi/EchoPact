"""Read-only, next-day rehearsal of a pickup in an authorized conversation.

Replay accepted utterances, never a draft or a model's retelling. Dates belong
to the utterance which established them. A preview only selects evidence for
the host. It cannot complete, cancel or persist a task.
"""
from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass, field, replace
from datetime import date, timedelta
import re

from .dialogue_reference import _UNIT, _followup_text, declines_lookup
from .event_timeline import _CHENGDU_TIMEZONE, _parse_aware_instant
from .identity import current_visibility
from .pickup_handoff import (
    DETERMINER, MAX_ITEMS, NEGATED_ACTION, OBJECT, PICK, UNCERTAIN, WEEKDAY,
    _completed, _denies_completion, _mentions_item, _personal_statement,
)
from .quote_window import SELF_CORRECTION
from .recent_handoff import RecentRoom
from .records_v1 import _connect_readonly, _content_phase
from .reviewed_topics import BRANCH_ROWS
from .room_evidence import MAX_CHARS


# The trial host accepts one complete group of at most four short lines.
MAX_LINES = 4
LINE_LIMIT = 160
WINDOW = 96
_DAY_WORD = re.compile(r"今天|明天|后天|[下本这]?(?:周|星期|礼拜)[一二三四五六日天]")
_WHEN = r"(?P<when>" + _DAY_WORD.pattern + ")"
_END = r"[了啦啊呀哦呢吧]*[。！!？?.]?"
_NOUN = r"(?:[这那一]" + _UNIT + r")?" + OBJECT
_GO = r"(?:我(?:们)?|咱们)?(?:约好|约|定好|定)?(?:了|在)?"
_PLACE = r"(?P<place>[\u3400-\u9fff]{1,8}(?:店|馆|站|处|局|点|铺|行|中心))"
_PLAN = re.compile(_GO + _WHEN + r"(?:我(?:们)?|咱们)?(?:要|再|就|得)?(?:去|到)?"
                   r"(?:" + _PLACE + r")?" + PICK + _NOUN + _END)
_OBJECT_PLAN = re.compile(_GO + PICK + _NOUN + r"(?:约|安排|定)(?:好|了)?在?" + _WHEN + _END)
_TODAY = re.compile(r"今天是?" + WEEKDAY.pattern)
_CONTACT = r"(?:刚刚|刚|已经)?(?:跟|和|同)" + _PLACE
_SELF = r"(?:我(?:们)?|咱们)"
_AGREED = re.compile(r"(?P<actor>" + _SELF + r")?" + _CONTACT + r"(?:约|定|说)好(?:了|啦)?")
_TOLD = re.compile(r"(?:我(?:们)?|咱们)?" + _CONTACT + r"(?:说|约|定|商量)(?:好|过)?了")
_BENEFICIARY = re.compile(r"(?:因为|由于)?我(?:" + _WHEN + r")?(?:要|得|需要)?(?:替|帮|给)(?:同事|朋友|别人|他|她|你)")
_CHANGE = re.compile(r"(?:改期|改约|改|挪|换)了?(?:到|成|在|为|回|好)?了?\s*" + _WHEN)
_COORDINATE = re.compile(_SELF + r"(?:就|已经|刚)?(?:跟|和|同)(?:[他她]|" + _PLACE + ")")
_DISCOURSE = re.compile(r"^(?:哎呀|哎|诶|欸|那个|对了)[啊呀]?[，,]")
_CANCEL = re.compile(r"(?:取消|作废|不去了|不取了|不拿了|不领了)")
_DONE = re.compile(r"(?:我(?:们)?)?(?:已经|刚刚|刚|总算|终于)?"
                   + PICK + r"(?:回来|到手|到)(?:了|啦)[哦啊呀！!。.]?")
_UNDO = re.compile(r"(?:我)?(?:其实)?(?:还没|没有|没|尚未)" + PICK + r"(?:回来|到手|到)[。！!.]?")
# A question may place the date slot before or after the verb. Consume
# only known question slots. A leftover noun might be another errand.
_QUESTION = re.compile(r"什么时候|什么时间|几点|哪一天|哪天|星期几|周几|礼拜几|能不能|可不可以|"
                       r"能否|要不要|该不该|行不行|是不是|会不会|为什么|为啥|怎么|吗|[？?]")
_SLOTS = re.compile(r"我们|我|咱们|当时|当初|那时|那天|那会儿?|那|现在|今天|明天|后天|最后|到底|之前|上次|后来|"
                    r"[今明][早晚]|[本这下]?(?:周|星期|礼拜)[一二三四五六日天]|一早|早上|上午|中午|下午|晚上|"
                    r"下了?班后?|因|把|往后|推迟|推|一天|吧|突然|"
                    r"原先|原来|原定|最初|约好|定好|约|定在|定|说好|说|的是|的|是|要|按|没|才|还|可以|能|会|"
                    r"应该|该|就|先|再|又|过去|去|顺路|顺便|临时|行|合适|来得及|太早|扑个?空|好|对|来着|时间|日子|"
                    r"改期|改到|改成|改|挪|期|了|[嘛呢呀啊，,。]")
_FINISHED_LEAD = re.compile(r"^(?:弄好|搞定|办完|办好|完成|取到|拿到)[了啦][，,。！!]\s*")
_OTHER = re.compile(r"另[一外]|别的|朋友|同事|别人|[你他她]|据说|说过|梦[见里]|假设|比如|转述|转告|"
                    r"我(?:的)?(?:家人|爸|妈|姐|哥|弟|妹|爱人|对象)|[「」“”\"‘’]")
_MULTIPLE = re.compile(r"和|还有|以及|或者|、|还是|顺便再")
_COMPETING = re.compile(r"约了|约好|改期|改到|撤回|作废|推迟|延期|改时间|另约|不去了|"
                       r"撤销|算了|不用了|改天|再说吧|作罢")


def _instant(value):
    stamp = _parse_aware_instant(value)
    if stamp is None:
        raise ValueError("隔天接续需要带时区的发言时间")
    return stamp.astimezone(_CHENGDU_TIMEZONE)


def _day(word, at):
    if word in ("今天", "明天", "后天"):
        return at + timedelta(days=("今天", "明天", "后天").index(word))
    index = "一二三四五六日".index(WEEKDAY.search(word)[1].replace("天", "日"))
    delta = index - at.weekday()
    if word.startswith("下"):
        delta += 7
    elif delta < 0:
        if word.startswith(("本", "这")):
            return None
        delta += 7
    return at + timedelta(days=delta)


@dataclass
class _Event:
    item: str
    original: date
    day: date
    entries: list = field(default_factory=list)
    status: str = "待取"
    moved: bool = False
    place: str | None = None

    def add(self, row, kind, status, *, day=None, when=None):
        self.entries.append((row, kind, when))
        self.status = status
        if day is not None:
            self.day = day
            self.moved = True

    def recent(self, today):
        last = _instant(self.entries[-1][0]["created_at"]).date()
        return (today - last).days <= 3 or (self.status == "待取" and self.day >= today)


def _action(text, item=None):
    """Recognize a whole anonymous utterance, never just its verb substring."""
    line = _followup_text(SELF_CORRECTION.sub("", text, count=1))
    line = _DISCOURSE.sub("", line, count=1)
    line = _FINISHED_LEAD.sub("", line, count=1)
    if item:
        if _completed(line, item):
            return "done"
        if _denies_completion(line, item):
            return "undo"
        line = re.sub(DETERMINER + re.escape(item) + r"[，,]?", "", line, count=1)
    if _DONE.fullmatch(line):
        return "done"
    if _UNDO.fullmatch(line):
        return "undo"
    if not _QUESTION.search(line):
        return None
    line = re.sub(r"取货(?=的?(?:日子|时间))", "取", line)
    verbs = re.findall(PICK, line)
    if len(verbs) > 1 or _SLOTS.sub("", _QUESTION.sub("", re.sub(PICK, "", line))):
        return None
    if re.search(r"怎么|为什么|为啥", line) and re.search(r"改|挪|推|没按|原定", line):
        return "history"
    if verbs and (not re.search(r"改|挪", line) or re.search(r"几|哪天|什么时候", line)):
        return "ask"
    return None


def _schedule(text):
    change = _CHANGE.search(text)
    if change:
        if (len(_CHANGE.findall(text)) != 1 or _CANCEL.search(text)
                or not re.fullmatch(r"(?:再?去" + PICK + r")?" + _END, text[change.end():])):
            return "unclear", None
        return "move", change
    if _CANCEL.search(text):
        if not re.fullmatch(_END, text[_CANCEL.search(text).end():]):
            return "unclear", None
        return "cancel", None
    return None, None


def _targets(events, text):
    return [e for e in events.values() if _mentions_item(text, e.item)
            or _completed(text, e.item) or _denies_completion(text, e.item)]


def _appointment(text, at):
    """Parse the action clause without treating its introduction as an errand."""
    if _OTHER.search(text) or NEGATED_ACTION.search(text):
        return None
    *lead, action = [s.strip() for s in re.split(r"[，,。；;]", text.removesuffix("。"))]
    plan = _PLAN.fullmatch(action) or _OBJECT_PLAN.fullmatch(action)
    if not plan or _action(action) or _COMPETING.search(plan["item"]):
        return None
    place = plan.groupdict().get("place")
    if lead and (today := _TODAY.fullmatch(lead[0])):
        if _day("周" + today[1], at) != at:
            return None
        lead.pop(0)
    if lead:
        contact = _AGREED.fullmatch(lead[0])
        if len(lead) != 1 or not contact or (place and place != contact["place"]):
            return None
        if not contact["actor"] and not re.match(_SELF, action):
            return None
        place = contact["place"]
    return plan, place


def _unbound(text, event, change):
    """Keep a second venue or speaker from taking over an anonymous errand."""
    if not change:
        return bool(_OTHER.search(text))
    parts = [s.strip() for s in re.split(r"[，,。；;]", text[:change.start()])]
    contacts = [m for part in parts if (m := _TOLD.fullmatch(part))]
    if contacts and (len(contacts) != 1 or contacts[0]["place"] != event.place):
        return True
    # A counterparty is not the speaker. Accept the same named venue, or
    # my explicit change of the pickup itself without identifying a pronoun.
    if participant := _COORDINATE.fullmatch(parts[-1]):
        context = "".join(parts[:-1])
        if _OTHER.search(context) or re.search(PICK + r"|改|约|取消", context):
            return True
        if participant["place"]:
            return participant["place"] != event.place
        return not (event.place and re.search(PICK, text[change.end():]))
    if not _OTHER.search(text):
        return False
    # Only a first-person reason, explicit contact with the same venue and a
    # separate rescheduling clause can disambiguate this otherwise unsafe case.
    if len(parts) != 3 or parts[-1] or not _TOLD.fullmatch(parts[1]):
        return True
    reason = parts[0]
    beneficiary = _BENEFICIARY.match(reason)
    return not (beneficiary
                and not _OTHER.search(reason[beneficiary.end():])
                and not re.search(PICK + r"|说|转述|改|约|取消", reason)
                and not _OTHER.search(text[change.start():]))


def _binds_change(text, event, change):
    # Other clauses can explain a move, but cannot supply an arbitrary subject.
    start = change.start() if change else _CANCEL.search(text).start()
    lead = re.split(r"[，,。；;]", text[:start])[-1].strip()
    if change and _COORDINATE.fullmatch(lead):
        return True
    return bool(re.fullmatch(r"(?:那|所以)?(?:我(?:们)?|咱们)?(?:把)?(?:要不|可能|考虑|打算|想)?"
                             r"(?:(?:" + PICK + r")?" + DETERMINER + re.escape(event.item) +
                             r"(?:的)?(?:时间|安排|日期|日子)?)?(?:就|又|也|临时|已经|先|还是|要不|可能)?", lead))


def _replay(rows):
    events = {}
    ambiguous = False
    unparsed_pickup = False
    for row in rows:
        text = row["content"].strip()
        at = _instant(row["created_at"]).date()
        appointment = _appointment(text, at)
        if appointment and _personal_statement(row):
            # A more easily parsed later errand must not win by default.
            ambiguous |= unparsed_pickup
            plan, place = appointment
            name, when = plan["item"], _day(plan["when"], at)
            if (not when or _MULTIPLE.search(name) or
                    name in events or len(events) >= MAX_ITEMS):
                ambiguous = True
                continue
            event = events[name] = _Event(name, when, when, place=place)
            event.add(row, "计划", "待取", when=plan["when"])
            continue
        if not events:
            if re.search(PICK, text) and _DAY_WORD.search(text) and not _action(text):
                unparsed_pickup = True
            continue
        named = _targets(events, text)
        matches = named or [e for e in events.values() if e.recent(at)]
        schedule, change = _schedule(text)
        if len(matches) != 1 or _unbound(text, matches[0], change) or _MULTIPLE.search(text):
            if schedule or _action(text) in ("done", "undo") or re.search(PICK, text) or _COMPETING.search(text):
                ambiguous = True
            continue
        event = matches[0]
        action = _action(text, event.item if named else None)
        if action in ("ask", "history"):
            continue
        if schedule:
            if schedule == "unclear" or not _binds_change(text, event, change):
                ambiguous = True
                continue
            when = _day(change["when"], at) if change else None
            # A problem in the reason ("还没干透") is not a denial of the
            # change. Keep the full sentence for proposals and attribution.
            clause = re.split(r"[，,。；;]", text)[-1]
            if (not _personal_statement(row) or (change and (not when or NEGATED_ACTION.search(clause)))
                    or re.search(r"不取消|没取消|未取消|别取消", text)):
                event.add(row, "原话", "待确认")
            elif change and event.status != "已办完":
                event.add(row, "更正", "待取", day=when, when=change["when"])
            elif not change and event.status != "已办完":
                event.add(row, "取消", "已取消")
            else:
                event.add(row, "原话", "待确认")
        elif action == "done" and _personal_statement(row):
            if named or (not ambiguous and event.day == at and event.status == "待取"):
                event.add(row, "完成", "已办完")
            else:
                ambiguous = True
        elif action == "undo" and _personal_statement(row) and event.status == "已办完":
            event.add(row, "更正", "待取")
        elif re.search(PICK, text) or _COMPETING.search(text) or SELF_CORRECTION.match(text):
            # A second errand or an unsupported correction breaks bare reference.
            ambiguous = True
    return events, ambiguous


def _quiet(reason, action="skip"):
    return {"action": action, "reason": reason, "event": None, "evidence": []}


# A date and two adjacent direct statements can be worth reading even when
# they are not enough to normalize an item, its time of day or its status.
# This path never emits an event, a deadline, or a completion label.
# Match the entire first-person clause. "我" by itself might be the first
# character of a relationship, a report or a request to someone else.
_PERIOD = r"(?:早上|上午|中午|下午|晚上|下了?班后?)?"
_DATE_SLOT = r"(?:" + _DAY_WORD.pattern + r"){1,2}"
_DIRECT_PLAN = re.compile(
    r"(?:" + _SELF + _DATE_SLOT + _PERIOD + "|" + _DATE_SLOT + r"[，,]?" + _PERIOD + _SELF + ")"
    + r"去(?:" + _PLACE + r")?" + PICK + _NOUN + _END)
_DATE_CHANGE = re.compile(
    r"我(?:们)?(?:也|就|已经)?(?:把)?(?:(?:跟|和)[他她](?:约好|说好)了?|"
    + PICK + r"(?:货|件)?(?:的)?(?:时间|日期|日子)?)?" + _CHANGE.pattern + r"(?:去" + PICK + r")?" + _END)
_RESULT = re.compile(r"(?:我)?(?:已经|刚刚|刚|终于)?" + PICK + r"(?:回来|回家|到手|到)[了啦]" + _END)
_UNSAFE = re.compile(r"取件码|提货码|密码|验证码|口令|身份证|https?://|@|\d{6}|转述|据说|说过|听说|"
                     r"代取|帮我|帮忙|另外|别的|其他|其实|不过|但是|好像|据称|不要|不再|[「」“”‘’\"？?]")


def _quotes_only(rows, query, now):
    """Recover a unique contiguous exchange, not a new claim about the item."""
    if (len(query) > 50 or _action(query) not in ("ask", "history")
            or len(rows) < 2 or _UNSAFE.search(query.rstrip("？?"))):
        return None
    relevant = []
    for i, row in enumerate(rows):
        text = row["content"].strip()
        if _action(text) in ("ask", "history"):
            continue
        if (re.search(PICK, text) or _COMPETING.search(text) or _CHANGE.search(text)
                or _CANCEL.search(text) or SELF_CORRECTION.match(text)):
            if (len(text) > LINE_LIMIT or _UNSAFE.search(text) or not _personal_statement(row)
                    or _MULTIPLE.search(text) or _CANCEL.search(text) or NEGATED_ACTION.search(text)):
                return None
            relevant.append((i, row, text, _instant(row["created_at"]).date()))
    if len(relevant) not in (2, 3):
        return None
    i, first, plan, day = relevant[0]
    j, second, move, revised = relevant[1]
    if (j != i + 1 or day != revised or (now - day).days > 3 or _OTHER.search(plan)
            or len(re.findall(PICK, plan)) != 1 or not _DIRECT_PLAN.fullmatch(plan)
            or _CHANGE.search(plan) or _COMPETING.search(plan)):
        return None
    dates = {_day(word, day) for word in _DAY_WORD.findall(plan)}
    if len(dates) != 1 or None in dates or len(_CHANGE.findall(move)) != 1:
        return None
    parts = re.split(r"[，,。；;]", move.rstrip("。"))
    changed = [part for part in parts if _DATE_CHANGE.fullmatch(part)]
    if len(changed) != 1 or not re.search(PICK, changed[0]):
        return None
    for part in parts:
        if part != changed[0] and (_OTHER.search(part) or _COMPETING.search(part) or re.search(PICK, part)):
            return None
    if any(_COMPETING.search(line) for _, _, line, _ in relevant[2:]):
        return None
    target = _day(_CHANGE.search(changed[0])["when"], day)
    if target is None or target in dates or not _day_consistent(query, target, now):
        return None
    originals = [first, second]
    if len(relevant) == 3:
        _, last, line, at = relevant[2]
        lead, *tail = re.split(r"[，,。；;]", line.rstrip("。"))
        if (at != target or not _RESULT.fullmatch(lead) or _OTHER.search(line)
                or len(re.findall(PICK, line)) != 1 or _CHANGE.search(line)
                or re.search(r"不|没|错|并非|可惜|还要|又去", "".join(tail))):
            return None
        originals.append(last)
    if sum(len(r["content"]) for r in originals) > MAX_CHARS:
        return None
    return originals


def _day_consistent(text, target, now):
    proposed = _CHANGE.search(text)
    if not proposed:
        return True
    word = proposed["when"]
    # A bare weekday may refer to a past change, not next week.
    return _day(word, target if WEEKDAY.fullmatch(word) else now) == target


class PickupContinuity(RecentRoom):
    """A bounded view of the last saved turn. No implicit cross-room reads."""

    def _saved(self, conn, through, *, allowed=None):
        tail = conn.execute("SELECT r.record_id " + BRANCH_ROWS + " ORDER BY b.position DESC LIMIT 1",
                            (self.branch, self.room, self.source)).fetchone()
        if (tail[0] if tail else None) != through:
            raise ValueError("归档尚未对齐本房最新发言")
        if not tail:
            return []
        rows = self._rows_through(conn, through, limit=WINDOW)
        if allowed is not None and any(r["role"] == "user" and r["record_id"] not in allowed for r in rows):
            raise ValueError("换房便笺不能确认整组更正")
        if any(b["position"] != a["position"] + 1 for a, b in zip(rows, rows[1:])):
            raise ValueError("近况发言顺序有缺口")
        if any(row["conflict_group_id"] or _content_phase(self.source, row["source_ref"])
               not in (None, "final_answer") for row in rows):
            raise ValueError("原话有争议或缺少同轮正文")
        speakers = [r for r in rows if r["role"] == "user"]
        # A grant to read someone else's words does not make them mine.
        if any(current_visibility(conn, r["id"])["owner"] != self.agent_id for r in speakers):
            raise ValueError("共享材料不能代替本人确认取物约定")
        return [{**r, "content": self._read_body(conn, r)} for r in speakers]

    def follow(self, query, *, through, as_of, allow_quotes=False):
        """Resolve the draft using only committed words through the host's cutoff."""
        if not isinstance(query, str) or not query.strip() or len(query) > MAX_CHARS or "\0" in query:
            raise ValueError("需要一句短话")
        now = _instant(as_of)
        text = query.strip()
        if declines_lookup(text) or _OTHER.search(text) or UNCERTAIN.search(text) or _MULTIPLE.search(text):
            return _quiet("这句没有单独指向本人的取物约定。")
        with closing(_connect_readonly(self.db_path)) as conn:
            conn.execute("BEGIN")
            rows = []
            for w in self._history(conn):
                prior = replace(self, room=w["room"], branch=w["branch"], incoming=None)
                allowed = {rid for group in w["groups"] for rid in group}
                rows.extend(prior._saved(conn, w["through"], allowed=allowed))
            rows.extend(self._saved(conn, through))
            times = [_instant(r["created_at"]) for r in rows] + [now]
            if any(a > b for a, b in zip(times, times[1:])):
                raise ValueError("发言时间与顺序不符")
            events, ambiguous = _replay(rows)
            named = _targets(events, text)
            action = _action(text, named[0].item if len(named) == 1 else None)
            if (allow_quotes is True and not self.incoming and not events and not ambiguous
                    and (originals := _quotes_only(rows, text, now.date()))):
                ids = [r["record_id"] for r in originals]
                quotes = self._quotes(conn, ids, originals)
                return {"action": "quotes", "reason": "只回看原话，不推定事项状态。", "event": None,
                        "evidence": [dict(quotes[rid], kind="原话", when=None) for rid in ids]}
            if not action or not events:
                return _quiet("本句不需要这段旧话。")
            options = named or [e for e in events.values() if e.recent(now.date())]
            if ambiguous or len(options) != 1:
                return _quiet("缺少唯一的近期取物对象。", "clarify")
            event = options[0]
            if action in ("done", "undo"):
                return _quiet("完成或撤回只从保存后的原话认定。")
            if action == "history" and not event.moved and event.status != "待确认":
                return _quiet("没有可确认的改期经过。", "clarify")
            if action == "history" and not _day_consistent(text, event.day, now.date()):
                return _quiet("问起的改期日与已有约定不一致。", "clarify")
            if (len(event.entries) > MAX_LINES or
                    any(len(r["content"]) > LINE_LIMIT for r, _, _ in event.entries) or
                    sum(len(r["content"]) for r, _, _ in event.entries) > MAX_CHARS):
                return _quiet("更正整组放不下，保留原话供回看。", "clarify")
            selected = [r["record_id"] for r, _, _ in event.entries]
            quotes = self._quotes(conn, selected, rows)
        uncertain = event.status == "待确认"
        return {
            "action": "clarify" if uncertain else "recall",
            "reason": "改动没有定下，先核对本人意思。" if uncertain else (
                "追问改期经过" if action == "history" else "核对取物安排"),
            "event": {"item": event.item, "original_day": event.original.isoformat(),
                      "day": event.day.isoformat(), "status": event.status,
                      "days_from_today": (event.day - now.date()).days},
            "evidence": [dict(quotes[r["record_id"]], kind=kind, when=when)
                         for r, kind, when in event.entries],
        }
