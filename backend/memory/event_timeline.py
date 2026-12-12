"""Deterministic query-time event and retelling timeline annotations.

This module does not mutate the evidence store and does not assert that two
similar messages describe the same real-world event.  It exposes a bounded
chronology of the evidence already selected by recall, with explicit clock and
scope semantics so callers can reason about an original mention, later
retellings, corrections, and quoted wording without confusing archive time
with event time.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from calendar import monthrange
from datetime import date, datetime, timedelta, timezone
from typing import Any, Dict, List, Mapping, NamedTuple, Optional, Sequence


EVENT_TIMELINE_SCHEMA_VERSION = "echo-pact-event-timeline-v1"
EVENT_TIMELINE_GENERATOR_VERSION = "event-timeline-query-time-v1.3"
MAX_ORDINARY_TIMELINE_NODES = 12
MAX_TIMELINE_EXCERPT_CHARS = 480
CHENGDU_TIMEZONE_NAME = "Asia/Shanghai"
_CHENGDU_TIMEZONE = timezone(timedelta(hours=8), CHENGDU_TIMEZONE_NAME)

_RETELLING_MARKERS = (
    "后来回忆",
    "后来复盘",
    "后来提起",
    "后来又提",
    "再说起",
    "重新说起",
    "回想起来",
)
_HISTORICAL_REFERENCE_MARKERS = (
    "还记得",
    "记不记得",
    "那次",
    "当时",
    "第一次",
)
_QUOTATION_MARKERS = (
    "原话",
    "原文",
    "逐字",
    "亲口说",
    "说过",
    "当时说",
)
_CORRECTION_OR_DENIAL_MARKERS = (
    "更正",
    "纠正",
    "说错",
    "记错",
    "不是",
    "并不是",
    "并非",
    "没有发生",
    "没发生",
    "不对",
)
_DETAIL_ADDITION_MARKERS = (
    "补充一个细节",
    "再补充",
    "还有个细节",
    "还有一个细节",
    "补一句",
    "再补一句",
)
_SUMMARY_MARKERS = ("总结一下", "概括一下", "归纳一下", "简单总结")
_PLAN_MARKERS = (
    "计划",
    "打算",
    "准备以后",
    "将来想",
    "以后想",
    "等以后",
)
_QUESTION_MARKERS = ("吗", "么", "呢", "为什么", "什么时候", "哪天", "哪次")

_RELATIVE_QUERY_MARKERS = (
    "今天",
    "昨天",
    "前天",
    "昨晚",
    "上周",
    "上星期",
    "最近一个月",
    "过去一个月",
    "上个月",
)

# Named lunar-calendar days are intentionally explicit and fail closed outside
# a verified year.  The 2026 Mid-Autumn date is published in the State Council
# holiday notice (国办发明电〔2025〕7号).  Do not guess another year's lunar date
# from this table.
_NAMED_CALENDAR_DATES = {
    2026: {
        "中秋节": date(2026, 9, 25),
        "中秋": date(2026, 9, 25),
    },
}
_NAMED_CALENDAR_MARKERS = tuple(
    sorted(
        {
            marker
            for year_dates in _NAMED_CALENDAR_DATES.values()
            for marker in year_dates
        },
        key=len,
        reverse=True,
    )
)
_WEEKDAY_INDEX = {
    "一": 0,
    "二": 1,
    "三": 2,
    "四": 3,
    "五": 4,
    "六": 5,
    "日": 6,
    "天": 6,
}

_AWARE_ISO_RE = re.compile(
    r"(?<!\d)(?P<value>20\d{2}-\d{2}-\d{2}[T ]\d{2}:\d{2}"
    r"(?::\d{2}(?:\.\d{1,6})?)?(?:Z|[+-]\d{2}:?\d{2}))(?!\d)",
    re.IGNORECASE,
)
_FULL_DATE_RE = re.compile(
    r"(?<!\d)(?P<year>20\d{2})[-/.年](?P<month>\d{1,2})[-/.月]"
    r"(?P<day>\d{1,2})(?:日|号)?(?!\d)"
)
_MONTH_DAY_RE = re.compile(
    r"(?<![\dA-Za-z_.])(?P<month>\d{1,2})[-/.月](?P<day>\d{1,2})"
    r"(?:日|号)?(?!\d)"
)
_CJK_MONTH_DAY_RE = re.compile(
    r"(?P<month>[一二三四五六七八九十]{1,2})月"
    r"(?P<day>[一二三四五六七八九十]{1,3})(?:日|号)"
)
_AROUND_DATE_MARKERS = ("前后", "左右", "附近", "那几天")
_CLOCK_CLAUSE = re.compile(r"[^，,。；;！？!?\r\n]+")
_CLOCK_VALUE = re.compile(_AWARE_ISO_RE.pattern + "|" + _FULL_DATE_RE.pattern, re.I)
_EVENT_PREFIX = re.compile(r"(?:发生[在于]|(?:事情|事件)发生[：:]|(?:时间|日期)(?:是|为|[：:]))[：:\s“「]*$")
_EVENT_SUFFIX = re.compile(r"^[\s”」]*(?:是|为)(?:这件事|事情|事件)发生的?(?:时间|日期)")
_RECORD_TIME = re.compile(
    r"(?:发送|发言|留言|记录|记下|落款|入库|导出|补写|补记|保存|创建|写入)的?(?:时间|日期)"
)
_UNCONFIRMED_TIME = re.compile(r"不是|并非|不代表|不等于|并不表示|没有发生|没发生|计划|预计|可能|大约|也许|如果")
_TIME_BOUNDARY = re.compile(r"^\s*(?:[~～—–]|到|至|或|左右|前后|附近|之[前后]|以[前后])")


def _normalize_text(value: Any) -> str:
    return re.sub(
        r"\s+", " ", unicodedata.normalize("NFKC", str(value or ""))
    ).strip()


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def _sha256(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _parse_aware_instant(value: Any) -> Optional[datetime]:
    if not isinstance(value, str) or not value.strip():
        return None
    candidate = value.strip()
    if candidate.endswith(("Z", "z")):
        candidate = candidate[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(candidate)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return None
    return parsed.astimezone(timezone.utc)


def _utc_iso(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _local_iso(value: datetime) -> str:
    return value.astimezone(_CHENGDU_TIMEZONE).isoformat()


_DAY_QUESTION = re.compile(
    r"(?:诶|哎|老公|老婆|帮我看看|帮我想想|你还记得)*(?:我们|咱们|我俩|我们俩)?"
    r"(?P<date>(?P<month>这个月|本月|上个月|上月)?"
    r"(?P<day>\d{1,2}|[一二三四五六七八九十]{1,3})[号日])"
    r"(?:那一天|那天|当天|这天)?(?:我们|咱们|我俩|我们俩)?(?:都|大概)?"
    r"(?:在干嘛|干嘛了|干了什么|在做什么|做了什么|做了些什么|做了哪些事|"
    r"聊了什么|说了什么|发生了什么|干了啥|做了啥|聊了啥)[了呀呢啊嘛吗哟来着]*"
)


def short_day_question(compact: str):
    """Only a standalone day review. Room numbers and named objects aren't dates."""
    if re.search(r"[0-9一二三四五六七八九十][，,。？！?!～~]", compact):
        return None
    return _DAY_QUESTION.fullmatch(re.sub(r"[\s，,。？！?!～~]", "", compact))


def query_uses_relative_time(query: Any) -> bool:
    """Return whether query scope needs a current Chengdu calendar anchor."""

    compact = re.sub(r"\s+", "", _normalize_text(calendar_frame(query)))
    if any(marker in compact for marker in _RELATIVE_QUERY_MARKERS):
        return True
    if any(marker in compact for marker in _NAMED_CALENDAR_MARKERS):
        return True
    if _FULL_DATE_RE.search(compact):
        return False
    return bool(
        _MONTH_DAY_RE.search(compact) or _CJK_MONTH_DAY_RE.search(compact)
        or short_day_question(compact)
    )


def _previous_calendar_month_same_day(value):
    year = value.year if value.month > 1 else value.year - 1
    month = value.month - 1 if value.month > 1 else 12
    return value.replace(
        year=year,
        month=month,
        day=min(value.day, monthrange(year, month)[1]),
    )


def _small_cjk_number(value: str) -> Optional[int]:
    """Parse a Chinese-written month/day from one through thirty-one."""

    digits = {
        "一": 1,
        "二": 2,
        "三": 3,
        "四": 4,
        "五": 5,
        "六": 6,
        "七": 7,
        "八": 8,
        "九": 9,
    }
    if value in digits:
        return digits[value]
    if value == "十":
        return 10
    if value.startswith("十") and len(value) == 2:
        return 10 + digits.get(value[1], 0)
    if value.endswith("十") and len(value) == 2:
        return digits.get(value[0], 0) * 10
    if len(value) == 3 and value[1] == "十":
        return digits.get(value[0], 0) * 10 + digits.get(value[2], 0)
    return None


def _absolute_query_date(
    compact: str,
    reference_date: Optional[date],
) -> tuple[Optional[date], Optional[str]]:
    """Return a caller-written date without treating it as event evidence."""

    full_match = _FULL_DATE_RE.search(compact)
    if full_match:
        try:
            return (
                datetime(
                    int(full_match.group("year")),
                    int(full_match.group("month")),
                    int(full_match.group("day")),
                ).date(),
                full_match.group(0),
            )
        except ValueError:
            return None, full_match.group(0)
    numeric_match = _MONTH_DAY_RE.search(compact)
    cjk_match = _CJK_MONTH_DAY_RE.search(compact)
    if numeric_match:
        month = int(numeric_match.group("month"))
        day = int(numeric_match.group("day"))
        match = numeric_match
    elif cjk_match:
        month = _small_cjk_number(cjk_match.group("month"))
        day = _small_cjk_number(cjk_match.group("day"))
        match = cjk_match
        if month is None or day is None:
            return None, None
    else:
        return None, None
    year, matched = _calendar_year(compact, match, reference_date)
    if year is None:
        return None, matched
    try:
        return datetime(year, month, day).date(), matched
    except ValueError:
        return None, matched


def _calendar_year(
    compact: str, match: re.Match[str], reference_date: Optional[date],
) -> tuple[Optional[int], str]:
    """Keep a source-written year attached to its month/day or named day."""

    prefix = compact[:match.start()]
    explicit = re.search(r"(20\d{2})年$", prefix)
    if explicit:
        return int(explicit.group(1)), explicit.group(0) + match.group(0)
    relative = re.search(r"(前年|去年|今年|明年)$", prefix)
    if relative:
        offset = {"前年": -2, "去年": -1, "今年": 0, "明年": 1}[relative.group(1)]
        year = reference_date.year + offset if reference_date else None
        return year, relative.group(0) + match.group(0)
    return (reference_date.year if reference_date else None), match.group(0)


def _calendar_expressions(compact: str) -> List[str]:
    """Detect multiple scopes before any first-match parser discards one.

    Ranges and compound date questions need a planner; until supported, preserve
    every date and request clarification rather than silently choosing one.
    """

    spans: List[tuple[int, int]] = []
    expressions: List[str] = []
    patterns = (
        _FULL_DATE_RE, _MONTH_DAY_RE, _CJK_MONTH_DAY_RE,
        re.compile("|".join(re.escape(item) for item in _NAMED_CALENDAR_MARKERS)),
        re.compile(r"最近一个月|过去一个月|上个月|上(?:周|星期)[一二三四五六日天]?|今天|昨天|前天|昨晚"),
    )
    for pattern in patterns:
        for match in pattern.finditer(compact):
            if any(match.start() < end and start < match.end() for start, end in spans):
                continue
            spans.append(match.span())
            _, expression = _calendar_year(compact, match, None)
            if expression not in expressions:
                expressions.append(expression)
    return expressions


class CalendarQuote(NamedTuple):
    phrase: str
    frame: str


_QUOTES = {"“": "”", "「": "」", "『": "』", '"': '"'}
_QUOTE_MARKS = re.compile(r'[“”「」『』"]')


def calendar_quote(query: Any) -> Optional[CalendarQuote]:
    """Separate the requested words from the date of the message containing them.

    Require one complete quotation with a wording cue, or an explicit literal
    command. Never reinterpret an ordinary date question just because it missed.
    """
    if not isinstance(query, str) or not any(c in query for c in '“「『"：:'):
        return None
    marks = list(_QUOTE_MARKS.finditer(query))
    if len(marks) == 2 and _QUOTES.get(marks[0][0]) == marks[1][0]:
        left, right = marks
        before, after = query[:left.start()], query[right.end():]
        if not (re.search(r"(?:原话|原句|[那这]一?句|(?:说|写)过?的)[，,：:\s]*$", before)
                or re.match(r"[，,\s]*(?:[那这]一?句|原话|原句)", after)):
            return None
        phrase = query[left.end():right.start()].strip()
        # Keep a separator so numbers on either side cannot form a new date.
        frame = before + "，" + after
    elif not marks:
        command = re.fullmatch(
            r"\s*(?:帮我|我想)?(?:查|搜|翻|找)?(?:一下)?(?:原话|原句)\s*[:：]\s*([^\r\n]+)", query
        )
        if not command:
            return None
        phrase, frame = command[1].strip(), ""
    else:
        return None
    if not 3 <= len(phrase) <= 120 or "\x00" in phrase:
        return None
    compact = re.sub(r"\s+", "", _normalize_text(phrase))
    if not _calendar_expressions(compact) and not short_day_question(compact):
        return None
    return CalendarQuote(phrase, frame)


def calendar_frame(query: Any) -> Any:
    quote = calendar_quote(query)
    return quote.frame if quote else query


def _named_calendar_expression(compact: str) -> Optional[str]:
    return next(
        (marker for marker in _NAMED_CALENDAR_MARKERS if marker in compact),
        None,
    )


def _named_calendar_date(
    compact: str,
    reference_date: Optional[date],
) -> tuple[Optional[date], Optional[str]]:
    marker = _named_calendar_expression(compact)
    if marker is None:
        return None, None
    match = re.search(re.escape(marker), compact)
    year, expression = _calendar_year(compact, match, reference_date)
    return _NAMED_CALENDAR_DATES.get(year, {}).get(marker), expression


def resolve_query_calendar_scope(
    query: str,
    reference_instant: Optional[str],
    reference_source: Optional[str],
    *,
    used_for_record_filtering: bool = False,
) -> Dict[str, Any]:
    """Resolve a small explicit calendar-date vocabulary against Chengdu.

    This only describes the caller's requested calendar scope. It never turns
    a message timestamp into an event timestamp and does not claim that the
    recalled evidence actually belongs to the resolved date.
    """

    compact = re.sub(r"\s+", "", _normalize_text(calendar_frame(query)))
    markers = [marker for marker in _RELATIVE_QUERY_MARKERS if marker in compact]
    parsed = _parse_aware_instant(reference_instant)
    local_reference = (
        parsed.astimezone(_CHENGDU_TIMEZONE) if parsed is not None else None
    )
    reference_date = local_reference.date() if local_reference else None
    expressions = _calendar_expressions(compact)
    short_day = short_day_question(compact)
    if short_day:
        expressions = [short_day["date"]]

    def unresolved(status: str, expression: Optional[str]) -> Dict[str, Any]:
        return {
            "status": status,
            "reference_at": _utc_iso(parsed) if parsed else None,
            "reference_at_local": local_reference.isoformat() if local_reference else None,
            "reference_source": reference_source,
            "display_timezone": CHENGDU_TIMEZONE_NAME,
            "matched_expression": expression,
            "detected_expressions": expressions,
            "resolved_on": None,
            "resolved_start_on": None,
            "resolved_end_on": None,
            "filter_start_at": None,
            "filter_end_at_exclusive": None,
            "used_for_record_filtering": False,
        }

    if len(expressions) > 1:
        return unresolved("unresolved_multiple_calendar_scopes", " / ".join(expressions))
    absolute_date, absolute_expression = _absolute_query_date(
        compact, reference_date
    )
    if short_day:
        absolute_expression = short_day["date"]
        if reference_date is None:
            return unresolved("unresolved_missing_timezone_aware_reference", absolute_expression)
        base = reference_date.replace(day=1)
        if short_day["month"] in ("上个月", "上月"):
            base -= timedelta(days=1)
        token = short_day["day"]
        day = int(token) if token.isdecimal() else _small_cjk_number(token)
        if not token.isdecimal() and not re.fullmatch(
            r"[一二三四五六七八九]|(?:十|二十)[一二三四五六七八九]?|三十一?", token
        ):
            return unresolved("unresolved_invalid_calendar_date", absolute_expression)
        try:
            absolute_date = base.replace(day=day)
        except ValueError:
            return unresolved("unresolved_invalid_calendar_date", absolute_expression)
        if not short_day["month"] and absolute_date > reference_date:
            return unresolved("unresolved_month_for_day", absolute_expression)
    named_date, named_expression = _named_calendar_date(compact, reference_date)
    if absolute_date is None and named_date is not None:
        absolute_date = named_date
        absolute_expression = named_expression
    if not markers and absolute_expression is None and named_expression is None:
        return {
            "status": "not_requested",
            "reference_at": None,
            "reference_at_local": None,
            "reference_source": None,
            "matched_expression": None,
            "resolved_on": None,
            "resolved_start_on": None,
            "resolved_end_on": None,
            "filter_start_at": None,
            "filter_end_at_exclusive": None,
            "used_for_record_filtering": False,
        }

    expression = absolute_expression or named_expression or markers[0]
    if parsed is None and absolute_date is None and not re.match(r"20\d{2}[年/.-]", expression):
        return unresolved("unresolved_missing_timezone_aware_reference", expression)

    if named_expression is not None and absolute_date is None:
        return unresolved("unresolved_unsupported_named_calendar_year", named_expression)

    if absolute_expression is not None and absolute_date is None:
        return unresolved("unresolved_invalid_calendar_date", absolute_expression)

    resolved_on = None
    resolved_start = None
    resolved_end = None
    matched_expression = absolute_expression or markers[0]
    precision = "named_calendar_day" if named_expression else "day"

    weekday_match = re.search(r"上(?:周|星期)([一二三四五六日天])", compact)
    if absolute_date is not None:
        around_absolute_date = bool(
            absolute_expression
            and any(
                f"{absolute_expression}{marker}" in compact
                or f"{marker}{absolute_expression}" in compact
                for marker in _AROUND_DATE_MARKERS
            )
        )
        if around_absolute_date:
            resolved_start = absolute_date - timedelta(days=1)
            resolved_end = absolute_date + timedelta(days=1)
            precision = "day_window"
        else:
            resolved_on = absolute_date
    elif weekday_match:
        previous_monday = reference_date - timedelta(
            days=reference_date.weekday() + 7
        )
        resolved_on = previous_monday + timedelta(
            days=_WEEKDAY_INDEX[weekday_match.group(1)]
        )
        matched_expression = weekday_match.group(0)
    elif "最近一个月" in compact or "过去一个月" in compact:
        resolved_start = _previous_calendar_month_same_day(reference_date)
        resolved_end = reference_date
        matched_expression = (
            "最近一个月" if "最近一个月" in compact else "过去一个月"
        )
        precision = "rolling_calendar_month"
    elif "上个月" in compact:
        current_month_start = reference_date.replace(day=1)
        resolved_end = current_month_start - timedelta(days=1)
        resolved_start = resolved_end.replace(day=1)
        matched_expression = "上个月"
        precision = "month"
    elif "上周" in compact or "上星期" in compact:
        current_monday = reference_date - timedelta(days=reference_date.weekday())
        resolved_start = current_monday - timedelta(days=7)
        resolved_end = current_monday - timedelta(days=1)
        matched_expression = "上星期" if "上星期" in compact else "上周"
        precision = "week"
    elif "前天" in compact:
        resolved_on = reference_date - timedelta(days=2)
        matched_expression = "前天"
    elif "昨晚" in compact:
        resolved_on = reference_date - timedelta(days=1)
        matched_expression = "昨晚"
        precision = "part_of_day"
    elif "昨天" in compact:
        resolved_on = reference_date - timedelta(days=1)
        matched_expression = "昨天"
    elif "今天" in compact:
        resolved_on = reference_date
        matched_expression = "今天"

    range_start = resolved_on or resolved_start
    range_end = resolved_on or resolved_end
    filter_start_at = None
    filter_end_at_exclusive = None
    if range_start is not None and range_end is not None:
        start_local = datetime.combine(
            range_start,
            datetime.min.time(),
            tzinfo=_CHENGDU_TIMEZONE,
        )
        end_local = datetime.combine(
            range_end + timedelta(days=1),
            datetime.min.time(),
            tzinfo=_CHENGDU_TIMEZONE,
        )
        filter_start_at = _utc_iso(start_local)
        filter_end_at_exclusive = _utc_iso(end_local)

    filtering_applied = bool(
        used_for_record_filtering and filter_start_at and filter_end_at_exclusive
    )
    return {
        "status": "resolved_calendar_scope",
        "reference_at": _utc_iso(parsed) if parsed is not None else None,
        "reference_at_local": (
            _local_iso(parsed) if parsed is not None else None
        ),
        "reference_source": (
            (reference_source or "caller_supplied")
            if parsed is not None
            else None
        ),
        "display_timezone": CHENGDU_TIMEZONE_NAME,
        "matched_expression": matched_expression,
        **({"month_inferred": not short_day["month"]} if short_day else {}),
        "precision": precision,
        "resolved_on": resolved_on.isoformat() if resolved_on else None,
        "resolved_start_on": (
            resolved_start.isoformat() if resolved_start else None
        ),
        "resolved_end_on": resolved_end.isoformat() if resolved_end else None,
        "filter_start_at": filter_start_at,
        "filter_end_at_exclusive": filter_end_at_exclusive,
        "used_for_record_filtering": filtering_applied,
        "evidence_rule": (
            "primary recalled records are restricted to the resolved calendar "
            "scope; separately labelled later retellings never become primary "
            "in-range evidence"
            if filtering_applied
            else "calendar scope is a query aid only; recalled evidence must "
            "still support the event"
        ),
    }


def day_overview(packet: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """Index the final, visible excerpts only. Positions refer to this packet."""
    scope = packet.get("temporal_scope") or {}
    if (packet.get("recall_mode") != "sqlite_calendar_scope_overview"
            or not scope.get("resolved_on") or scope.get("precision") not in ("day", "named_calendar_day")
            or not (packet.get("record_time_filter") or {}).get("applied")):
        return None
    labels = ("凌晨", "上午", "下午", "晚上")
    periods = {name: [] for name in labels}
    for n, item in enumerate(packet.get("memories") or [], 1):
        instant = _parse_aware_instant(item.get("created_at"))
        if not instant:
            continue
        local = instant.astimezone(_CHENGDU_TIMEZONE)
        if local.date().isoformat() != scope["resolved_on"]:
            continue
        text = item.get("content_preview", item.get("content")) or ""
        flags = set(classify_mention_types(text, item.get("role")))
        hints = []
        if "correction_or_denial" in flags or item.get("possible_corrections"):
            hints.append("核对更正或否定")
        if "future_plan" in flags or re.search(r"明天|后天|下周|下个月|改到|改成", text):
            hints.append("可能是计划")
        if flags.intersection({"historical_reference", "retelling_or_recollection"}) or re.search(
            r"昨天|前天|上次|上周|上个月|去年", text
        ):
            hints.append("可能是回顾")
        node = {"memory": n, "time": local.strftime("%H:%M")}
        if hints:
            node["check"] = hints
        periods[labels[local.hour // 6]].append(node)
    if not any(periods.values()):
        return None
    latest = _parse_aware_instant((packet.get("coverage") or {}).get("latest_imported_record_at"))
    last_day = latest and latest.astimezone(_CHENGDU_TIMEZONE).date().isoformat() == scope["resolved_on"]
    return {
        "date": scope["resolved_on"], "month_inferred": bool(scope.get("month_inferred")),
        **({"latest_visible_message_local": _local_iso(latest),
            "coverage_note": "这是当前可见记录的最后一天，之后的时段未知。"} if last_day else {}),
        "exhaustive": False,
        "notice": "成都发言时间，序号从1起对应本次原话。仅为抽样，区分当天经历、计划和回顾，核对更正后再归纳。",
        "periods": {p: sorted(rows, key=lambda x: x["time"]) for p, rows in periods.items() if rows},
    }


def explicit_event_clock(content: str, *, include_source_span: bool = False) -> Dict[str, Any]:
    """A record-level clock needs one unambiguous, explicitly dated event clause."""
    unknown = {
        "occurred_at": None,
        "occurred_at_local": None,
        "occurred_on": None,
        "occurred_at_status": "unknown",
        "occurred_at_precision": None,
    }
    found = None
    source_span = None
    for clause in _CLOCK_CLAUSE.finditer(content):
        line = clause.group()
        ending = content[clause.end():clause.end() + 1]
        if ending in ("?", "？") or _RECORD_TIME.search(line) or _UNCONFIRMED_TIME.search(line):
            continue
        matches = _CLOCK_VALUE.finditer(line)
        match = next(matches, None)
        if match is None:
            continue
        suffix = line[match.end():]
        if not (_EVENT_PREFIX.search(line[:match.start()]) or _EVENT_SUFFIX.match(suffix)):
            continue
        # An interval, alternative or second dated event cannot be reduced to one clock.
        if _TIME_BOUNDARY.match(suffix) or next(matches, None) is not None:
            return unknown
        if match["value"]:
            instant = _parse_aware_instant(match["value"])
            if instant is None:
                continue
            clock = {**unknown, "occurred_at": _utc_iso(instant), "occurred_at_local": _local_iso(instant),
                     "occurred_at_status": "explicit_timezone_aware_source_time", "occurred_at_precision": "instant"}
        else:
            try:
                day = date(int(match["year"]), int(match["month"]), int(match["day"]))
            except ValueError:
                continue
            clock = {**unknown, "occurred_on": day.isoformat(),
                     "occurred_at_status": "calendar_date_without_reliable_timezone", "occurred_at_precision": "day"}
        if found is not None and clock != found:
            return unknown
        if found is None:
            found, source_span = clock, clause.span()
    if found is not None and include_source_span:
        found["source_span"] = list(source_span)
    return found if found is not None else unknown


def classify_mention_types(content: Any, role: Any = None) -> List[str]:
    """Return stable multi-label mention facets from explicit source wording."""

    normalized = _normalize_text(content)
    compact = re.sub(r"\s+", "", normalized)
    labels: List[str] = []
    if any(marker in compact for marker in _RETELLING_MARKERS) or re.search(
        r"后来.{0,4}(?:回忆|复盘|提起|提到|说起)", compact
    ):
        labels.append("retelling_or_recollection")
    if any(marker in compact for marker in _HISTORICAL_REFERENCE_MARKERS):
        labels.append("historical_reference")
    if (
        any(marker in compact for marker in _QUOTATION_MARKERS)
        or ("“" in normalized and "”" in normalized)
        or ('"' in normalized and normalized.count('"') >= 2)
    ):
        labels.append("quoted_or_original_wording")
    if any(marker in compact for marker in _CORRECTION_OR_DENIAL_MARKERS):
        labels.append("correction_or_denial")
    if any(marker in compact for marker in _DETAIL_ADDITION_MARKERS):
        labels.append("explicit_detail_addition")
    if any(marker in compact for marker in _SUMMARY_MARKERS):
        labels.append("summary")
    if any(marker in compact for marker in _PLAN_MARKERS):
        labels.append("future_plan")
    if (
        "?" in normalized
        or "？" in normalized
        or (str(role or "").casefold() == "user" and any(
            marker in compact for marker in _QUESTION_MARKERS
        ))
    ):
        labels.append("question_or_prompt")
    if not labels:
        labels.append("direct_mention")
    return labels


def _excerpt(content: str) -> str:
    if len(content) <= MAX_TIMELINE_EXCERPT_CHARS:
        return content
    return content[:MAX_TIMELINE_EXCERPT_CHARS] + "…"


def _timeline_node(memory: Mapping[str, Any]) -> Dict[str, Any]:
    content = str(memory.get("content") or "")
    mention_types = classify_mention_types(content, memory.get("role"))
    mentioned = _parse_aware_instant(memory.get("created_at"))
    event_clock = explicit_event_clock(content)
    record_id = str(memory.get("record_id") or "")
    branch_ids = list(memory.get("branch_ids") or [])
    if not branch_ids and memory.get("branch_id"):
        branch_ids = [memory.get("branch_id")]
    node = {
        "node_id": "mention_" + hashlib.sha256(record_id.encode("utf-8")).hexdigest()[:20],
        "record_id": record_id,
        "conversation_id": memory.get("conversation_id"),
        "branch_ids": branch_ids,
        "message_id": memory.get("message_id"),
        "role": memory.get("role"),
        "evidence_origin": memory.get(
            "_timeline_evidence_origin", "recall_match"
        ),
        "content_excerpt": _excerpt(content),
        "mention_types": mention_types,
        "mentioned_at": _utc_iso(mentioned) if mentioned else None,
        "mentioned_at_local": _local_iso(mentioned) if mentioned else None,
        "mentioned_at_status": (
            "source_message_time_normalized_to_utc"
            if mentioned
            else "missing_or_invalid"
        ),
        **event_clock,
        "source_kind": memory.get("source_kind"),
        "source_ref": memory.get("source_ref"),
        "verified": bool(memory.get("verified")),
        "authority": memory.get("authority"),
        "conflict_group_id": memory.get("conflict_group_id"),
        "same_event_as": None,
        "same_event_status": "not_automatically_asserted",
    }
    node["preserve_even_when_ordinary_limit_reached"] = bool(
        node["conflict_group_id"]
        or "correction_or_denial" in mention_types
    )
    return node


def _deduplicate_memories(
    memories: Sequence[Mapping[str, Any]],
) -> List[Mapping[str, Any]]:
    seen = set()
    result: List[Mapping[str, Any]] = []
    for memory in memories:
        record_id = str(memory.get("record_id") or "")
        if not record_id or record_id in seen:
            continue
        seen.add(record_id)
        result.append(memory)
    return result


def _expand_recalled_evidence(
    memories: Sequence[Mapping[str, Any]],
) -> List[Mapping[str, Any]]:
    """Include bounded shared-event context without treating it as a merge."""

    expanded: List[Mapping[str, Any]] = []
    for memory in memories:
        primary = dict(memory)
        primary["_timeline_evidence_origin"] = "recall_match"
        expanded.append(primary)
    for memory in memories:
        for evidence in memory.get("event_evidence") or []:
            if not isinstance(evidence, Mapping):
                continue
            context = dict(evidence)
            context["_timeline_evidence_origin"] = "shared_event_context"
            expanded.append(context)
    return _deduplicate_memories(expanded)


def _select_nodes(nodes: Sequence[Dict[str, Any]]) -> tuple[List[Dict[str, Any]], bool]:
    protected = [
        node
        for node in nodes
        if node["preserve_even_when_ordinary_limit_reached"]
    ]
    protected_ids = {node["record_id"] for node in protected}
    ordinary = [node for node in nodes if node["record_id"] not in protected_ids]
    if len(ordinary) <= MAX_ORDINARY_TIMELINE_NODES:
        selected = list(nodes)
        return selected, False

    # Keep both ends of the bounded chronology. Conflict, correction, and
    # denial nodes are added independently and therefore never disappear just
    # because the ordinary-node budget is exhausted.
    first_count = (MAX_ORDINARY_TIMELINE_NODES + 1) // 2
    last_count = MAX_ORDINARY_TIMELINE_NODES - first_count
    kept_ordinary = ordinary[:first_count]
    if last_count:
        kept_ordinary += ordinary[-last_count:]
    selected_ids = {
        node["record_id"] for node in kept_ordinary + protected
    }
    selected = [node for node in nodes if node["record_id"] in selected_ids]
    return selected, len(selected) < len(nodes)


def build_event_timeline(
    query: str,
    memories: Sequence[Mapping[str, Any]],
    *,
    reference_instant: Optional[str] = None,
    reference_source: Optional[str] = None,
    record_filtering_applied: bool = False,
) -> Dict[str, Any]:
    """Build a deterministic, read-only chronology from recalled evidence."""

    unique_memories = _expand_recalled_evidence(memories)
    nodes = [_timeline_node(memory) for memory in unique_memories]
    def mention_sort_key(node: Mapping[str, Any]):
        parsed = _parse_aware_instant(node.get("mentioned_at"))
        return (
            parsed is None,
            parsed or datetime.max.replace(tzinfo=timezone.utc),
            str(node.get("record_id") or ""),
        )

    nodes.sort(key=mention_sort_key)
    selected, truncated = _select_nodes(nodes)
    known_mentions = [
        parsed
        for node in nodes
        if (parsed := _parse_aware_instant(node.get("mentioned_at")))
        is not None
    ]
    archive_first = _utc_iso(min(known_mentions)) if known_mentions else None
    archive_first_local = None
    if archive_first:
        parsed_first = _parse_aware_instant(archive_first)
        archive_first_local = _local_iso(parsed_first) if parsed_first else None

    input_material = {
        "query": _normalize_text(query),
        "reference_instant": reference_instant,
        "reference_source": reference_source,
        "record_filtering_applied": record_filtering_applied,
        "records": sorted(
            [
            {
                "record_id": str(memory.get("record_id") or ""),
                "created_at": memory.get("created_at"),
                "content_sha256": hashlib.sha256(
                    str(memory.get("content") or "").encode("utf-8")
                ).hexdigest(),
                "conflict_group_id": memory.get("conflict_group_id"),
            }
            for memory in unique_memories
            ],
            key=lambda item: item["record_id"],
        ),
    }
    input_hash = _sha256(input_material)
    packet: Dict[str, Any] = {
        "schema_version": EVENT_TIMELINE_SCHEMA_VERSION,
        "status": (
            "no_evidence"
            if not nodes
            else "single_mention"
            if len(nodes) == 1
            else "bounded_timeline"
        ),
        "timeline_id": "timeline_" + input_hash[:24],
        "generator": {
            "name": "Echo Pact query-time event timeline",
            "version": EVENT_TIMELINE_GENERATOR_VERSION,
            "input_sha256": input_hash,
            "storage": "rebuildable_response_annotation_only",
        },
        "clock_policy": {
            "stored_instant": "UTC",
            "display_timezone": CHENGDU_TIMEZONE_NAME,
            "mentioned_at": "source message time normalized to UTC",
            "occurred_at": (
                "only an explicit timezone-aware source instant; otherwise null"
            ),
            "occurred_on": (
                "an explicit source calendar date without inventing a timezone"
            ),
            "relative_time": (
                "resolved only against a reliable timezone-aware reference; "
                "never inferred from message time"
            ),
        },
        "query_clock": resolve_query_calendar_scope(
            query,
            reference_instant,
            reference_source,
            used_for_record_filtering=record_filtering_applied,
        ),
        "archive_first_mentioned_at": archive_first,
        "archive_first_mentioned_at_local": archive_first_local,
        "archive_first_scope": {
            "kind": "bounded_recalled_evidence",
            "exhaustive": False,
            "claim": "earliest observed in this packet, not an absolute archive first",
        },
        "mention_count": {
            "value": len(nodes),
            "semantics": "at_least",
            "returned_nodes": len(selected),
            "ordinary_node_limit": MAX_ORDINARY_TIMELINE_NODES,
            "truncated": truncated,
        },
        "linkage_policy": {
            "automatic_event_merge": False,
            "same_day_similarity_is_not_identity": True,
            "cross_conversation_auto_link": False,
            "lexical_novelty_is_not_detail_addition": True,
            "conflict_and_denial_nodes_preserved": True,
        },
        "mentions": selected,
    }
    packet["semantic_payload_sha256"] = _sha256(packet)
    return packet


def suppress_event_timeline_for_coverage_gap(
    packet: Mapping[str, Any],
) -> Dict[str, Any]:
    """Return a non-leaking marker when a dated query is outside coverage."""

    suppressed = {
        "schema_version": packet.get(
            "schema_version", EVENT_TIMELINE_SCHEMA_VERSION
        ),
        "status": "suppressed_outside_imported_coverage",
        "mentions": [],
        "mention_count": {
            "value": 0,
            "semantics": "at_least",
            "returned_nodes": 0,
            "truncated": False,
        },
        "reason": (
            "Older lexical matches cannot establish a dated event outside the "
            "imported archive boundary."
        ),
    }
    suppressed["semantic_payload_sha256"] = _sha256(suppressed)
    return suppressed
