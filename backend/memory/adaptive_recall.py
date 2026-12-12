"""Bounded, deterministic orchestration for one-call memory recall.

The public MCP contract should not require a model to spend dozens of tool
calls discovering how to phrase the same memory question. This module keeps
the existing evidence search untouched and coordinates a small number of
source-neutral follow-up passes when the first pass is predictably weak.

No model, network service, private-data dictionary, or persistent index is
used. Every pass remains inside the existing identity-filtered, read-only
SQLite recall path.
"""

from __future__ import annotations

import copy
import re
import unicodedata
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from typing import Any, Dict, List, Mapping, Optional, Sequence

from .event_collection import (
    MAX_COLLECTION_INTERNAL_RESULT_LIMIT,
    build_event_collection,
    plan_event_collection_passes,
)
from .event_timeline import (
    build_event_timeline,
    calendar_frame,
    calendar_quote,
    day_overview,
    query_uses_relative_time,
    resolve_query_calendar_scope,
    short_day_question,
    suppress_event_timeline_for_coverage_gap,
)
from .named_collection import (
    MAX_NAMED_COLLECTION_INTERNAL_RESULT_LIMIT,
    build_named_collection,
    plan_named_collection_passes,
)
from .recall_projection import recall_with_projection
from .records_v1 import (
    RECALL_SCHEMA_VERSION,
    _connect_readonly,
    _explicit_query_anchors,
    _focused_query_segments,
    _natural_scene_query_anchors,
    recall_records,
)
from .speech_query_rescue import (
    SpeechQueryRescuePolicy,
    annotate_speech_query_rescue_matches,
    complete_speech_query_rescue_trace,
    plan_speech_query_rescue,
)
from .source_provenance import (
    select_public_memories_by_support_unit,
    source_channel_for_kind,
)


ADAPTIVE_RECALL_SCHEMA_VERSION = "echo-pact-adaptive-recall-v1"
RECALL_DEBUG_SCHEMA_VERSION = "echo-pact-recall-debug-v1"
TEMPORAL_COVERAGE_SCHEMA_VERSION = "echo-pact-query-time-coverage-v1"
MAX_ADAPTIVE_QUERY_PASSES = 4
# The public MCP limit is at most ten support units. The ordinary path reads at
# most two raw candidates per requested unit so one ChatGPT/Codex mirror pair
# cannot exhaust the candidate window before support-unit compaction.
MAX_INTERNAL_RESULT_LIMIT = 20
MAX_MEANING_INTERNAL_RESULT_LIMIT = 32
MAX_EXPLICIT_SUBQUESTIONS = 3

_EARLIEST_MARKERS = (
    "第一次",
    "第一回",
    "第一件",
    "第一个",
    "最早",
    "最初",
    "从什么时候开始",
    "什么时候开始",
)
_LATEST_MARKERS = (
    "最近一次",
    "最近那次",
    "上一次",
    "上一回",
    "上次",
    "前一次",
)
_MEANING_MARKERS = (
    "有什么意思",
    "是什么意思",
    "什么含义",
    "代表什么",
    "象征什么",
)
_ORIGIN_MARKERS = ("怎么来的", "怎样来的", "来历", "起源", "由来")
_ORIGINAL_MARKERS = ("原始消息", "原始记录", "原话", "原文", "逐字", "亲口说")
_RETELLING_MARKERS = (
    "后来怎么复盘",
    "后来怎样复盘",
    "后来怎么回忆",
    "后来怎样回忆",
)
_RETELLING_EVIDENCE_MARKERS = (
    "后来",
    "回忆",
    "复盘",
    "提起",
    "重述",
    "复述",
    "再说起",
)
_GENERIC_MEAL_QUERY_MARKERS = (
    "吃东西",
    "吃饭",
    "吃了什么",
    "吃的什么",
)
_GENERIC_MEAL_RESCUE_QUERY = (
    "我们第一次一起吃饭 吃东西 食物 早餐 午饭 晚饭 夜宵 "
    "烧烤 火锅 外卖 零食 水果"
)
_NAME_ORIGIN_MARKERS = (
    "为什么叫",
    "名字怎么",
    "名字是怎么",
    "名字由来",
    "这个名字",
    "取名",
    "命名",
    "叫法",
)
_RELATIVE_SCOPE_MARKERS = (
    "最近一个月",
    "过去一个月",
    "上个月",
    "上星期",
    "上周",
    "前天",
    "昨天",
    "昨晚",
    "今天",
)
_CALENDAR_OVERVIEW_MARKERS = (
    "我们在做什么",
    "我们做了什么",
    "我们在干嘛",
    "我们干了什么",
    "那天在做什么",
    "那天做了什么",
    "那天在干嘛",
    "那天干了什么",
    "那天发生了什么",
    "那天聊了什么",
    "那天说了什么",
)
_NEGATIVE_EXPERIENCE_MARKERS = (
    "还没",
    "没有",
    "没一起",
    "未曾",
    "不曾",
)

# Source-neutral language used only to rank literal-subject evidence gathered
# for a meaning question.  These are relationship-to-evidence markers, not
# private synonyms or expected answers.
_MEANING_HISTORY_MARKERS = (
    "故事",
    "第一次",
    "最初",
    "开始",
    "来自",
    "取自",
    "起源",
    "由来",
    "后来",
    "变成",
    "成为",
    "又叫",
    "称作",
    "叫作",
    "做成",
    "买到",
    "收到",
    "挂件",
    "物件",
    "带出去",
    "带回家",
    "挑选",
    "选择",
    "含义",
    "意思",
    "象征",
    "代表",
    "比喻",
    "意象",
    "称呼",
    "昵称",
    "同类",
)
_GENERIC_MEANING_SUBJECTS = {
    "这个",
    "那个",
    "这件事",
    "那件事",
    "什么意思",
    "什么含义",
    "称呼",
    "昵称",
}


@dataclass(frozen=True)
class _ExpansionFamily:
    name: str
    markers: Sequence[str]
    terms: Sequence[str]


# General language families only: no private facts or expected answers.
_EXPANSION_FAMILIES = (
    _ExpansionFamily(
        "gift_language",
        ("礼物", "赠礼", "送给", "送我的", "送你的"),
        (
            "第一件",
            "最早",
            "礼物",
            "送给",
            "赠送",
            "收到",
            "挑选",
            "选择",
            "纪念物",
        ),
    ),
    _ExpansionFamily(
        "training_language",
        ("警校", "检校", "培训", "集训"),
        ("警校", "培训", "训练", "集训", "上课", "课堂", "考试", "作息", "食堂"),
    ),
    _ExpansionFamily(
        "proposal_language",
        ("求婚", "订婚"),
        ("求婚", "愿意", "嫁给", "娶你", "结婚", "丈夫", "妻子", "成家"),
    ),
    _ExpansionFamily(
        "artifact_origin_language",
        ("画", "插图", "配图", "照片"),
        ("画", "插图", "配图", "生成", "修改", "定稿", "挑选", "保留", "来源"),
    ),
)

# Public lexical equivalents that preserve the caller's complete sentence.
# Unlike the broader evidence-language expansions above, these passes replace
# one ordinary surface form with another so temporal and relationship wording
# such as ``上次`` or ``我们一起`` remains intact.  No private entity, date,
# place, or expected answer belongs here.
_LEXICAL_EQUIVALENT_FAMILIES = (
    _ExpansionFamily(
        "barbecue_lexical_equivalent",
        ("撸串", "烤串", "烧烤"),
        ("烧烤", "烤串", "撸串"),
    ),
)

_UNDERSPECIFIED_QUERY_SUBJECTS = {
    "这个",
    "那个",
    "这件事",
    "那件事",
    "这个事",
    "那个事",
    "这件事情",
    "那件事情",
    "这个事情",
    "那个事情",
    "这次",
    "那次",
    "当时的事",
    "之前那个事",
    "之前那件事",
}


def _normalize(value: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", value)).strip()


def _contains_any(value: str, markers: Sequence[str]) -> bool:
    return any(marker in value for marker in markers)


def _calendar_overview_requested(
    query: str,
    query_clock: Mapping[str, Any],
) -> bool:
    """Recognize a broad day question only after the date is resolved."""

    if query_clock.get("status") != "resolved_calendar_scope":
        return False
    if not (
        query_clock.get("filter_start_at")
        and query_clock.get("filter_end_at_exclusive")
    ):
        return False
    compact = re.sub(r"\s+", "", _normalize(query))
    return bool(short_day_question(compact)) or _contains_any(
        compact, _CALENDAR_OVERVIEW_MARKERS + (
            "我们都做了什么", "我们都干了什么", "我们做了些什么", "我们聊了什么",
            "我们都在干嘛", "我们做了啥", "我们干了啥", "我们都聊了什么",
        )
    )


def _unique_passes(passes: Sequence[tuple[str, str]]) -> List[tuple[str, str]]:
    seen = set()
    result: List[tuple[str, str]] = []
    for name, query in passes:
        normalized = _normalize(query)
        key = normalized.casefold()
        if not normalized or key in seen:
            continue
        seen.add(key)
        result.append((name, normalized))
        if len(result) >= MAX_ADAPTIVE_QUERY_PASSES - 1:
            break
    return result


def _lexical_equivalent_passes(query: str) -> List[tuple[str, str]]:
    """Return a tiny set of caller-preserving public synonym retries."""

    normalized = _normalize(query)
    result: List[tuple[str, str]] = []
    for family in _LEXICAL_EQUIVALENT_FAMILIES:
        source = next(
            (marker for marker in family.markers if marker in normalized),
            None,
        )
        if source is None:
            continue
        for equivalent in family.terms:
            if equivalent == source or equivalent in normalized:
                continue
            result.append(
                (
                    f"{family.name}_{equivalent}",
                    normalized.replace(source, equivalent),
                )
            )
    return _unique_passes(result)


def _filter_lexical_equivalent_result(
    original_query: str,
    result: Mapping[str, Any],
) -> Dict[str, Any]:
    """Keep temporal intent when a public synonym supplied the lexical hit."""

    filtered = copy.deepcopy(dict(result))
    memories = list(filtered.get("memories") or [])
    normalized = _normalize(original_query)
    reverse = _contains_any(normalized, _LATEST_MARKERS)
    earliest = _contains_any(normalized, _EARLIEST_MARKERS)
    if not reverse and not earliest:
        return filtered

    def time_key(memory: Mapping[str, Any]) -> datetime:
        return _parse_utc(memory.get("created_at")) or datetime.min.replace(
            tzinfo=timezone.utc
        )

    memories.sort(key=time_key, reverse=reverse)
    filtered["memories"] = memories
    return filtered


def _query_needs_clarification(query: str) -> bool:
    """Reject a pronoun-only archive search instead of guessing its topic."""

    value = _normalize(query)
    value = re.sub(
        r"^(?:(?:老公|老婆|宝贝|大宝贝)\s*[，,、。！？!?；;：:]?\s*)+",
        "",
        value,
    )
    value = re.sub(
        r"^(?:你还记得|还记得|记不记得|你记不记得|你知道|知道)",
        "",
        value,
    )
    value = re.sub(
        r"(?:是什么|怎么回事|怎么样|怎样|吗|嘛|呢|呀|啊|不|么)+$",
        "",
        value.strip("，,。！？!?；;：: "),
    )
    value = value.strip("，,。！？!?；;：: 的 ")
    return value in _UNDERSPECIFIED_QUERY_SUBJECTS


def _negative_meal_subject(query: str) -> Optional[str]:
    """Return only the caller-written food object in a negative meal query."""

    normalized = _normalize(query)
    if not _contains_any(
        normalized, _NEGATIVE_EXPERIENCE_MARKERS
    ) or re.search(r"吃(?:过|了)?", normalized) is None:
        return None
    match = re.search(
        r"(?:吃过|吃了|吃)(?P<subject>[0-9A-Za-z\u3400-\u9fff _-]{1,32})",
        normalized,
    )
    if not match:
        return None
    subject = re.sub(
        r"(?:是什么|什么|啥子|哪些|吗|嘛|么|呢|呀|啊|没有|没)+$",
        "",
        match.group("subject"),
    ).strip()
    if subject in {"东西", "饭", "食物"}:
        return None
    if len(re.findall(r"[0-9A-Za-z\u3400-\u9fff]", subject)) < 2:
        return None
    return subject


def _explicit_subquestions(query: str) -> List[str]:
    """Split only caller-written question boundaries, outside quoted text.

    This is deliberately narrower than sentence segmentation. Commas and
    natural-language conjunctions are left untouched so the recall layer does
    not invent a task decomposition the caller did not express. Question
    marks and semicolons provide an auditable boundary for a small number of
    deterministic internal passes.
    """

    normalized = _normalize(query)
    parts: List[str] = []
    current: List[str] = []
    quote_end: Optional[str] = None
    quote_pairs = {"“": "”", '"': '"', "'": "'", "《": "》"}
    for char in normalized:
        if quote_end is not None:
            current.append(char)
            if char == quote_end:
                quote_end = None
            continue
        if char in quote_pairs:
            quote_end = quote_pairs[char]
            current.append(char)
            continue
        if char in "？?；;":
            value = _normalize("".join(current).strip("，,。！!：: "))
            if value:
                parts.append(value)
            current = []
            continue
        current.append(char)
    value = _normalize("".join(current).strip("，,。！!：: "))
    if value:
        parts.append(value)

    unique: List[str] = []
    seen = set()
    for part in parts:
        key = part.casefold()
        if len(part) < 3 or key in seen:
            continue
        seen.add(key)
        unique.append(part)
        if len(unique) >= MAX_EXPLICIT_SUBQUESTIONS:
            break
    return unique if len(unique) >= 2 else []


def _subquestion_subject_hint(first_question: str) -> Optional[str]:
    """Keep a bounded literal subject for dependent later questions."""

    value = re.sub(
        r"^(?:老公|老婆|宝贝|大宝贝|你还记得|还记得|记不记得)\s*",
        "",
        _normalize(first_question),
    )
    title_match = re.search(r"《([^》]{2,48})》", value)
    if title_match:
        return title_match.group(1).strip()
    marker_positions = [
        position
        for marker in (
            "是什么",
            "为什么",
            "怎么样",
            "怎样",
            "怎么",
            "如何",
            "什么时候",
            "何时",
            "哪里",
            "哪儿",
            "是否",
            "有没有",
            "谁",
            "多少",
        )
        if (position := value.find(marker)) >= 2
    ]
    if marker_positions:
        value = value[: min(marker_positions)]
    value = re.sub(
        r"(?:最初|最后|当时|后来|原计划去?|计划去?|想|要|是在|在|是|的)+$",
        "",
        value.strip("，,。！？!?；;：: "),
    ).strip()
    value = re.sub(
        r"的?(?:几个|不同|这些|那些)?"
        r"(?:版本|方案|款式|候选|选项|记录|说法|阶段)$",
        "",
        value,
    ).strip()
    if not 2 <= len(value) <= 48:
        return None
    if len(re.findall(r"[0-9A-Za-z\u3400-\u9fff]", value)) < 2:
        return None
    if value in {
        "这件事",
        "那件事",
        "这个事",
        "那个事",
        "这次",
        "那次",
        "当时",
        "后来",
        "我们",
    }:
        return None
    return value


def _subquestion_passes(query: str) -> List[tuple[str, str]]:
    """Return bounded passes for an explicitly multi-part user question."""

    questions = _explicit_subquestions(query)
    if not questions:
        return []
    subject_hint = _subquestion_subject_hint(questions[0])
    dependent_markers = (
        "后来",
        "之后",
        "再后来",
        "当时",
        "那时",
        "那天",
        "最后",
        "结果",
        "实际",
        "接着",
        "随后",
        "然后",
        "中间",
        "里面",
        "其中",
        "上面",
        "下面",
        "左边",
        "右边",
        "这颗",
        "那颗",
        "这串",
        "那串",
        "这个",
        "那个",
        "它",
    )
    result: List[tuple[str, str]] = []
    has_independent_topic = False
    # The initial pass already represents the first question. Add a second
    # pass only when it is more focused than repeating the full prompt:
    # dependent wording gets the first question's literal subject, while a
    # genuinely independent question must expose its own non-pronominal
    # subject. Broad clauses such as "why did I move" stay with the initial
    # evidence instead of consuming result slots with an unanchored search.
    for index, question in enumerate(questions[1:], start=2):
        if question.startswith(dependent_markers):
            if subject_hint:
                result.append((f"subquestion_{index}_subject", subject_hint))
            continue
        own_subject = _subquestion_subject_hint(question)
        if (
            own_subject
            and len(own_subject) >= 4
            and not own_subject.startswith(
                ("我", "你", "他", "她", "它", "这", "那", "当时", "后来")
            )
        ):
            result.append((f"subquestion_{index}", question))
            has_independent_topic = True
    if has_independent_topic:
        result.insert(0, ("subquestion_1", questions[0]))
    return result


def _meaning_subject(query: str) -> Optional[str]:
    """Extract a literal subject from a natural-language meaning question."""

    normalized = _normalize(query)
    if not _contains_any(normalized, _MEANING_MARKERS):
        return None
    questions = _explicit_subquestions(normalized)
    meaning_question = next(
        (
            question
            for question in questions
            if _contains_any(question, _MEANING_MARKERS)
        ),
        normalized,
    )
    candidates = [
        segment.strip(" 　'\"“”《》()（）[]【】")
        for segment in _focused_query_segments(meaning_question)
    ]
    candidates = [
        candidate
        for candidate in candidates
        if 2 <= len(candidate) <= 48
        and candidate not in _GENERIC_MEANING_SUBJECTS
        and len(re.findall(r"[0-9A-Za-z\u3400-\u9fff]", candidate)) >= 2
    ]
    return max(candidates, key=len) if candidates else None


def _filter_meaning_origin_trace(result: Mapping[str, Any]) -> Dict[str, Any]:
    """Keep a tiny chronological doorway into the literal subject's origin."""

    filtered = copy.deepcopy(dict(result))
    filtered["memories"] = list(result.get("memories") or [])[:2]
    return filtered


def _filter_meaning_subject_mentions(result: Mapping[str, Any]) -> Dict[str, Any]:
    """Prefer bounded phase-bearing mentions over terse incidental repeats."""

    ranked: List[tuple[int, int, int, Dict[str, Any]]] = []
    for index, raw_memory in enumerate(result.get("memories") or []):
        memory = copy.deepcopy(dict(raw_memory))
        content = _normalize(str(memory.get("content") or ""))
        score = sum(marker in content for marker in _MEANING_HISTORY_MARKERS)
        if score <= 0:
            continue
        # Huge notebook/master dumps can mention many generic phase words while
        # being less useful than one local historical exchange.  They remain in
        # the immutable archive, but lose this bounded explanatory slot.
        oversized_penalty = 1 if len(content) > 2000 else 0
        ranked.append((oversized_penalty, -score, index, memory))
    ranked.sort(key=lambda item: item[:3])
    filtered = copy.deepcopy(dict(result))
    filtered["memories"] = [item[3] for item in ranked[:6]]
    return filtered


def _follow_up_passes(
    query: str,
    first: Mapping[str, Any],
) -> List[tuple[str, str]]:
    """Plan bounded evidence-neutral follow-up searches."""

    normalized = _normalize(query)
    memories = list(first.get("memories") or [])
    event_recall = first.get("event_recall")

    if _contains_any(
        normalized, _NEGATIVE_EXPERIENCE_MARKERS
    ) and re.search(r"吃(?:过|了)?", normalized):
        # The first pass has already been restricted to the caller-written
        # food object. A compact/category retry would erase that negated object
        # and reintroduce unrelated positive meal history.
        return []

    # Shared-event recall already performs a bounded candidate/window scan.
    # Generic retries are unsafe for negative controls such as landing on Mars.
    # Once the event window itself qualifies, one narrow pass may look for
    # explicit later retellings; an unsupported event still fails closed.
    if isinstance(event_recall, Mapping):
        passes: List[tuple[str, str]] = []
        if _contains_any(
            normalized, _GENERIC_MEAL_QUERY_MARKERS
        ) and not _contains_any(normalized, _NEGATIVE_EXPERIENCE_MARKERS):
            passes.append(("shared_event_food_trace", _GENERIC_MEAL_RESCUE_QUERY))
        if event_recall.get("status") not in {
            "partial_support",
            "earliest_supported_candidate",
        }:
            return _unique_passes(passes)
        subject = _subquestion_subject_hint(normalized) or normalized
        for marker in _EARLIEST_MARKERS + ("当时",):
            subject = subject.replace(marker, "")
        subject = _normalize(subject.strip("，,。！？!?；;：: "))
        if len(subject) >= 2:
            passes.append(
                (
                    "event_retelling_trace",
                    f"{subject} 后来回忆 后来复盘 后来提起",
                )
            )
        return _unique_passes(passes)

    collection_intent, collection_passes = plan_event_collection_passes(normalized)
    if collection_intent is not None:
        return _unique_passes(collection_passes)

    named_collection_intent, named_collection_passes = (
        plan_named_collection_passes(normalized)
    )
    if named_collection_intent is not None:
        return _unique_passes(named_collection_passes)

    natural_scene_anchors, _, _ = _natural_scene_query_anchors(normalized)
    passes: List[tuple[str, str]] = (
        [] if natural_scene_anchors else _subquestion_passes(normalized)
    )
    literal_anchors = (
        _explicit_query_anchors(normalized) or natural_scene_anchors
    )
    if not literal_anchors and not _contains_any(normalized, _ORIGINAL_MARKERS):
        passes.extend(_lexical_equivalent_passes(normalized))
    meaning_subject = _meaning_subject(normalized)
    if meaning_subject:
        # The compact initial pass answers "what does it mean" well, but a
        # large archive can let many short summaries hide the longer origin and
        # evolution evidence.  Two literal-subject passes restore those phases
        # without any private dictionary or generated synonym.
        passes.append(("meaning_origin_trace", f"最初 “{meaning_subject}”"))
        passes.append(("meaning_subject_mentions", f"“{meaning_subject}”"))
    name_subject = _name_origin_subject(normalized)
    if name_subject:
        passes.append(
            (
                "name_origin_language",
                f"{name_subject} 名字 取名 命名 叫法 由来 最初 当时",
            )
        )
    asks_for_retelling = _contains_any(normalized, _RETELLING_MARKERS)
    source_trace_sensitive = _contains_any(
        normalized,
        _EARLIEST_MARKERS
        + _ORIGIN_MARKERS
        + _ORIGINAL_MARKERS,
    )
    if source_trace_sensitive and not asks_for_retelling and not _contains_any(
        normalized, _ORIGINAL_MARKERS
    ):
        passes.append(("original_evidence_trace", f"只根据原始记录，{normalized}"))

    if not literal_anchors:
        for family in _EXPANSION_FAMILIES:
            if _contains_any(normalized, family.markers):
                passes.append((family.name, " ".join(family.terms)))

    if not memories:
        for index, anchor in enumerate(literal_anchors, start=1):
            passes.append((f"literal_anchor_{index}", anchor))
        compact = re.sub(
            r"(?:老公|老婆|宝贝|你还记得|还记得|记不记得|请告诉我|告诉我|"
            r"是什么时候|什么时候|怎么样|为什么|是什么|什么)",
            " ",
            normalized,
        )
        compact = re.sub(r"[，,。！？!?；;：:]", " ", compact)
        compact = _normalize(compact)
        if len(compact) >= 2 and compact != normalized:
            passes.append(("compact_retry", compact))

    return _unique_passes(passes)


def _name_origin_subject(query: str) -> Optional[str]:
    """Extract only the caller-written name for a generic origin rescue."""

    normalized = _normalize(query)
    if not _contains_any(normalized, _NAME_ORIGIN_MARKERS):
        return None
    candidates: List[str] = []
    candidates.extend(
        match.group(1)
        for match in re.finditer(r"[“\"《]([^”\"》]{2,32})[”\"》]", normalized)
    )
    for pattern in (
        r"([0-9A-Za-z\u3400-\u9fff_-]{2,24}?)(?:这个)?名字",
        r"([0-9A-Za-z\u3400-\u9fff_-]{2,24})为什么叫",
        r"(?:为什么)?叫([0-9A-Za-z\u3400-\u9fff_-]{2,24})",
    ):
        match = re.search(pattern, normalized)
        if match:
            candidates.append(match.group(1))
    hinted = _subquestion_subject_hint(normalized)
    if hinted:
        candidates.append(hinted)
    for candidate in candidates:
        value = re.sub(
            r"^(?:老公|老婆|宝贝|你还记得|还记得|记不记得)",
            "",
            candidate,
        )
        value = re.sub(r"(?:这个)?名字$|的名字$|这个$", "", value)
        value = value.strip("，,。！？!?；;：: 的")
        if not 2 <= len(value) <= 24:
            continue
        if value in {"这个", "那个", "名字", "我们", "为什么"}:
            continue
        if len(re.findall(r"[0-9A-Za-z\u3400-\u9fff]", value)) >= 2:
            return value
    return None


def _parse_utc(value: Any) -> Optional[datetime]:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return None
    return parsed.astimezone(timezone.utc)


def _temporal_retelling_query(query: str) -> Optional[str]:
    anchors = _explicit_query_anchors(query)
    if anchors:
        subject = " ".join(anchors[:3])
    else:
        subject = _normalize(query)
        for marker in _RELATIVE_SCOPE_MARKERS:
            subject = subject.replace(marker, " ")
        subject = re.sub(
            r"(?:我们|我和你|我跟你|做过|发生过|有哪些|哪些|什么|"
            r"什么时候|还记得|记不记得|呀|吗|呢)",
            " ",
            subject,
        )
        subject = re.sub(r"[，,。！？!?；;：:]", " ", subject)
        subject = _normalize(subject)
    if len(re.findall(r"[0-9A-Za-z\u3400-\u9fff]", subject)) < 2:
        return None
    return f"{subject} 后来回忆 后来复盘 后来提起"


def _filter_outside_scope_retellings(
    pass_query: str,
    response: Mapping[str, Any],
    *,
    start_at: str,
    end_at_exclusive: str,
) -> List[Dict[str, Any]]:
    topic_terms = _event_retelling_topic_terms(pass_query)
    start = _parse_utc(start_at)
    end = _parse_utc(end_at_exclusive)
    if not topic_terms or start is None or end is None:
        return []
    kept: List[Dict[str, Any]] = []
    for raw_memory in response.get("memories") or []:
        memory = dict(raw_memory)
        mentioned = _parse_utc(memory.get("created_at"))
        if mentioned is None or mentioned < end:
            continue
        compact = re.sub(
            r"\s+", "", _normalize(str(memory.get("content") or ""))
        )
        if not any(marker in compact for marker in _RETELLING_EVIDENCE_MARKERS):
            continue
        folded = compact.casefold()
        if not any(term.casefold() in folded for term in topic_terms):
            continue
        memory["temporal_evidence_role"] = (
            "later_retelling_outside_primary_scope"
        )
        kept.append(memory)
    return kept


def _event_retelling_topic_terms(pass_query: str) -> List[str]:
    subject = pass_query.split(" 后来回忆", 1)[0]
    compact = re.sub(r"\s+", "", _normalize(subject))
    for marker in (
        "我跟你",
        "我和你",
        "你跟我",
        "你和我",
        "我们俩",
        "我们两个",
        "我们",
        "咱们",
        "一起",
        "共同",
    ) + _EARLIEST_MARKERS:
        compact = compact.replace(marker, "")
    terms: List[str] = []
    for lexical in re.findall(r"[0-9A-Za-z]+|[\u3400-\u9fff]+", compact):
        if re.fullmatch(r"[\u3400-\u9fff]+", lexical):
            if len(lexical) == 2:
                terms.append(lexical)
            elif len(lexical) >= 3:
                terms.extend(
                    lexical[index : index + 3]
                    for index in range(len(lexical) - 2)
                )
        elif len(lexical) >= 2:
            terms.append(lexical.casefold())
    return list(dict.fromkeys(terms))[:16]


def _filter_event_retelling_trace(
    pass_query: str,
    response: Mapping[str, Any],
) -> Dict[str, Any]:
    """Keep the extra pass anchored to the qualifying event's literal topic."""

    filtered = copy.deepcopy(dict(response))
    topic_terms = _event_retelling_topic_terms(pass_query)
    if not topic_terms:
        filtered["memories"] = []
        return filtered
    kept = []
    for memory in response.get("memories") or []:
        content = _normalize(str(memory.get("content") or ""))
        compact = re.sub(r"\s+", "", content)
        if not any(marker in compact for marker in _RETELLING_EVIDENCE_MARKERS):
            continue
        folded = compact.casefold()
        if not any(term.casefold() in folded for term in topic_terms):
            continue
        kept.append(copy.deepcopy(dict(memory)))
    filtered["memories"] = kept
    return filtered


def _explicit_query_date(query: str) -> Optional[str]:
    """Return an explicit calendar date already present in the query."""

    normalized = _normalize(query)
    for pattern in (
        r"(?<!\d)(?P<year>20\d{2})[-/.年](?P<month>\d{1,2})[-/.月]"
        r"(?P<day>\d{1,2})(?:日|号)?(?!\d)",
    ):
        match = re.search(pattern, normalized)
        if not match:
            continue
        year = int(match.group("year"))
        month = int(match.group("month"))
        day = int(match.group("day"))
        try:
            # ISO's parser gives us calendar validation without introducing a
            # timezone guess.  Only strict later-day comparisons are made.
            return date(year, month, day).isoformat()
        except ValueError:
            return None
    return None


def _apply_temporal_coverage_guard(
    query: str, response: Dict[str, Any]
) -> Dict[str, Any]:
    """Fail closed when a dated event is newer than the imported archive."""

    requested_date = _explicit_query_date(calendar_frame(query))
    scope = response.get("temporal_scope") or {}
    if "month_inferred" in scope:
        requested_date = scope["resolved_on"]
    if requested_date is None:
        return response
    coverage = response.get("coverage")
    latest = (
        coverage.get("latest_imported_record_at")
        if isinstance(coverage, Mapping)
        else None
    )
    # Compare calendar dates in the same timezone. A late UTC record may already
    # belong to the following Chengdu day; slicing its UTC string hid that day.
    latest_instant = _parse_utc(latest)
    latest_date = (
        latest_instant.astimezone(timezone(timedelta(hours=8))).date().isoformat()
        if latest_instant else None
    )
    outside = bool(latest_date and requested_date > latest_date)
    response["temporal_coverage"] = {
        "schema_version": TEMPORAL_COVERAGE_SCHEMA_VERSION,
        "date_source": "reference_month" if scope.get("month_inferred") else "explicit_query_date",
        "requested_date": requested_date,
        "latest_imported_record_at": latest,
        "status": (
            "outside_imported_coverage"
            if outside
            else "not_proven_outside_imported_coverage"
        ),
        "coverage_gap": outside,
    }
    if outside:
        # Older records sharing words such as coffee or chocolate cannot
        # support a later dated event.  Returning none is safer than inviting
        # the caller to mistake lexical similarity for evidence.
        response["memories"] = []
        result_limit = response.get("adaptive_recall", {}).get("result_limit", 1)
        _, response["source_provenance"] = select_public_memories_by_support_unit(
            [],
            limit=result_limit if isinstance(result_limit, int) else 1,
        )
        response["recall_mode"] = "sqlite_temporal_coverage_guard"
        recall_debug = response.get("recall_debug")
        if isinstance(recall_debug, dict):
            prior_top_k = list(recall_debug.get("top_k") or [])
            recall_debug["top_k"] = []
            for item in prior_top_k:
                excluded = dict(item)
                excluded.pop("position", None)
                excluded.update(
                    {
                        "reason_code": "temporal_coverage_guard",
                        "reason": "查询日期超出当前已导入数据范围",
                        "merged_into_record_id": None,
                    }
                )
                recall_debug.setdefault("exclusions", []).append(excluded)
        timeline = response.get("event_timeline")
        if isinstance(timeline, Mapping):
            response["event_timeline"] = suppress_event_timeline_for_coverage_gap(
                timeline
            )
        if isinstance(coverage, dict):
            coverage["coverage_gap"] = True
            coverage["coverage_status"] = "outside_imported_coverage"
    return response


def _debug_memory_summary(memory: Mapping[str, Any]) -> Dict[str, Any]:
    content = str(memory.get("content") or "")
    preview = content if len(content) <= 240 else content[:237] + "..."
    supporting_phase_records = []
    for item in memory.get("supporting_phase_records") or []:
        supporting_content = str(item.get("content") or "")
        supporting_phase_records.append(
            {
                "record_id": str(item.get("record_id") or ""),
                "source_kind": item.get("source_kind"),
                "source_channel": source_channel_for_kind(
                    item.get("source_kind")
                ),
                "role": item.get("role"),
                "created_at": item.get("created_at"),
                "content_phase": item.get("content_phase"),
                "content_preview": (
                    supporting_content
                    if len(supporting_content) <= 240
                    else supporting_content[:237] + "..."
                ),
            }
        )
    return {
        "record_id": str(memory.get("record_id") or ""),
        "source_kind": memory.get("source_kind"),
        "source_channel": source_channel_for_kind(memory.get("source_kind")),
        "conversation_id": memory.get("conversation_id"),
        "role": memory.get("role"),
        "created_at": memory.get("created_at"),
        "confidence": memory.get("confidence"),
        "confidence_basis": list(memory.get("confidence_basis") or []),
        "adaptive_match_passes": list(
            memory.get("adaptive_match_passes") or []
        ),
        "retrieval_debug": copy.deepcopy(memory.get("retrieval_debug") or {}),
        "phase_bundle": copy.deepcopy(memory.get("phase_bundle") or {}),
        "supporting_phase_records": supporting_phase_records,
        "content_preview": preview,
    }


def _attach_recall_debug(
    response: Dict[str, Any],
    *,
    query: str,
    pass_results: Sequence[tuple[str, Mapping[str, Any]]],
    merged_candidates: Sequence[Mapping[str, Any]],
    duplicate_occurrences: Sequence[Mapping[str, Any]],
) -> None:
    """Attach a local-only explanation of the real records-v1 pipeline."""

    if not any(result.get("recall_debug_pass") for _, result in pass_results):
        return
    selected_memories = [
        memory
        for memory in response.get("memories") or []
        if isinstance(memory, Mapping)
    ]
    selected_ids = {
        str(memory.get("record_id") or "") for memory in selected_memories
    }
    selected_position_by_id = {
        str(memory.get("record_id") or ""): position
        for position, memory in enumerate(selected_memories, start=1)
    }
    provenance = response.get("source_provenance") or {}
    selection = provenance.get("selection") or {}
    compacted_ids = {
        str(record_id)
        for record_id in selection.get("compacted_mirror_record_ids") or []
    }
    representative_by_compacted: Dict[str, Optional[str]] = {}
    for group in provenance.get("exact_cross_source_mirror_groups") or []:
        representative = group.get("representative_record_id")
        for record_id in group.get("compacted_record_ids") or []:
            representative_by_compacted[str(record_id)] = (
                str(representative) if representative else None
            )

    exclusions: List[Dict[str, Any]] = []
    for memory in merged_candidates:
        record_id = str(memory.get("record_id") or "")
        if record_id in selected_ids:
            continue
        summary = _debug_memory_summary(memory)
        if record_id in compacted_ids:
            summary.update(
                {
                    "reason_code": "exact_mirror_compacted",
                    "reason": "同一条跨来源镜像已收敛到代表结果",
                    "merged_into_record_id": representative_by_compacted.get(
                        record_id
                    ),
                    "merged_into_position": selected_position_by_id.get(
                        str(representative_by_compacted.get(record_id) or "")
                    ),
                }
            )
        else:
            summary.update(
                {
                    "reason_code": "result_limit",
                    "reason": "候选进入了召回池，但排在本次 Top-K 之外",
                    "merged_into_record_id": None,
                    "merged_into_position": None,
                }
            )
        exclusions.append(summary)

    pass_debug = []
    for pass_name, result in pass_results:
        item = copy.deepcopy(result.get("recall_debug_pass") or {})
        if not item:
            continue
        item["pass"] = pass_name
        pass_debug.append(item)

    response["recall_debug"] = {
        "schema_version": RECALL_DEBUG_SCHEMA_VERSION,
        "query": query,
        "engine": {
            "path": "records_v1_adaptive_sqlite",
            "ranking_contract": (
                "deterministic lexical/intent tiers plus bounded adaptive "
                "passes and support-unit selection"
            ),
            "legacy_weight_formula_used": False,
            "legacy_weight_fields_not_used": [
                "semantic_score",
                "emotion",
                "importance",
                "decay",
                "saga",
            ],
            "confidence_is_final_weight": False,
        },
        "passes": pass_debug,
        "top_k": [
            {
                "position": position,
                **_debug_memory_summary(memory),
            }
            for position, memory in enumerate(selected_memories, start=1)
        ],
        "exclusions": exclusions + [dict(item) for item in duplicate_occurrences],
        "visibility_note": (
            "identity/source visibility is applied in SQL before ranking; "
            "hidden record bodies and identifiers are never exposed by debug"
        ),
    }


def _merge_results(
    query: str,
    limit: int,
    pass_results: Sequence[tuple[str, Mapping[str, Any]]],
    *,
    reference_instant: Optional[str] = None,
    reference_source: Optional[str] = None,
    record_filtering_applied: bool = False,
) -> Dict[str, Any]:
    first = copy.deepcopy(dict(pass_results[0][1]))
    normalized = _normalize(query)
    source_trace_sensitive = _contains_any(
        normalized,
        _EARLIEST_MARKERS
        + _ORIGIN_MARKERS
        + _ORIGINAL_MARKERS,
    ) and not _contains_any(normalized, _RETELLING_MARKERS)

    ordered_passes = list(pass_results)
    has_speech_rescue_pass = any(
        name.startswith("speech_query_rescue_") for name, _ in ordered_passes
    )
    has_subquestion_pass = any(
        name.startswith("subquestion_") for name, _ in ordered_passes
    )
    if has_speech_rescue_pass:
        # A rescue pass exists only because the initial rows did not support
        # the observed term. Keep its anchored evidence visible even when the
        # caller asks for a single result.
        ordered_passes.sort(
            key=lambda item: (
                0
                if item[0].startswith("speech_query_rescue_")
                else 1
                if item[0] == "original_evidence_trace"
                else 2
                if item[0].startswith("subquestion_")
                else 3
                if item[0] == "initial"
                else 4
            )
        )
    elif has_subquestion_pass:
        ordered_passes.sort(
            key=lambda item: (
                0
                if item[0] == "original_evidence_trace"
                else 1
                if item[0].startswith("subquestion_")
                else 2
                if item[0] == "initial"
                else 3
            )
        )
    elif source_trace_sensitive:
        ordered_passes.sort(
            key=lambda item: 0 if item[0] == "original_evidence_trace" else 1
        )

    merged: List[Dict[str, Any]] = []
    by_id: Dict[str, Dict[str, Any]] = {}
    pass_modes: List[Dict[str, Any]] = []
    duplicate_occurrences: List[Dict[str, Any]] = []
    for pass_name, response in ordered_passes:
        pass_modes.append(
            {
                "pass": pass_name,
                "recall_mode": response.get("recall_mode"),
                "result_count": len(response.get("memories") or []),
            }
        )
    # Take one item from each evidence pass in turn.  A broad first pass may
    # contain many plausible-but-weak rows; round-robin keeps a precise trace
    # or literal-anchor pass visible inside a small public result limit.
    positions = [0] * len(ordered_passes)
    while True:
        progressed = False
        for pass_index, (pass_name, response) in enumerate(ordered_passes):
            raw_memories = list(response.get("memories") or [])
            while positions[pass_index] < len(raw_memories):
                raw_memory = raw_memories[positions[pass_index]]
                positions[pass_index] += 1
                memory = copy.deepcopy(dict(raw_memory))
                record_id = str(memory.get("record_id") or "")
                if not record_id:
                    continue
                existing = by_id.get(record_id)
                if existing is not None:
                    matches = existing.setdefault("adaptive_match_passes", [])
                    if pass_name not in matches:
                        matches.append(pass_name)
                    duplicate_occurrences.append(
                        {
                            "record_id": record_id,
                            "reason_code": "duplicate_across_passes",
                            "reason": "同一记录已由更早的召回轮次收录",
                            "duplicate_pass": pass_name,
                            "kept_passes": list(matches),
                        }
                    )
                    continue
                memory["adaptive_match_passes"] = [pass_name]
                by_id[record_id] = memory
                merged.append(memory)
                progressed = True
                break
        if not progressed:
            break

    first["query"] = query
    public_memories, source_provenance = select_public_memories_by_support_unit(
        merged,
        limit=limit,
    )
    first["memories"] = public_memories
    first["source_provenance"] = source_provenance
    first["recall_mode"] = (
        "sqlite_adaptive_bounded"
        if len(pass_results) > 1
        else first.get("recall_mode")
    )
    first["adaptive_recall"] = {
        "schema_version": ADAPTIVE_RECALL_SCHEMA_VERSION,
        "external_tool_calls_required": 1,
        "query_passes_used": len(pass_results),
        "query_pass_budget": MAX_ADAPTIVE_QUERY_PASSES,
        "passes": pass_modes,
        "result_count_before_limit": len(merged),
        "support_unit_count_before_limit": source_provenance["selection"][
            "candidate_support_unit_count"
        ],
        "result_limit": limit,
        "result_limit_semantics": "distinct_support_units",
        "mirror_records_compacted": len(
            source_provenance["selection"]["compacted_mirror_record_ids"]
        ),
        "budget_exhausted": len(pass_results) >= MAX_ADAPTIVE_QUERY_PASSES,
        "safety": (
            "deterministic read-only expansion; no network, model-generated "
            "answers, embedded private-fact dictionary, or database writes"
        ),
    }
    _attach_recall_debug(
        first,
        query=query,
        pass_results=pass_results,
        merged_candidates=merged,
        duplicate_occurrences=duplicate_occurrences,
    )
    # This is a rebuildable response annotation over all evidence gathered by
    # the bounded internal plan, including rows that do not fit the caller's
    # ordinary memory limit. It never mutates records_v1 or asserts that two
    # similar mentions are the same real-world event.
    first["event_timeline"] = build_event_timeline(
        query,
        merged,
        reference_instant=reference_instant,
        reference_source=reference_source,
        record_filtering_applied=record_filtering_applied,
    )
    if first.get("recall_mode") == "sqlite_fts5_quoted_wording":
        return first  # Questions inside the quotation are not collection requests.
    event_collection = build_event_collection(query, merged)
    if event_collection is not None:
        first["event_collection"] = event_collection
    named_collection = build_named_collection(query, merged)
    if named_collection is not None:
        first["named_collection"] = named_collection
    return first


def adaptive_recall(
    query: str,
    *,
    agent_id: str,
    limit: int = 5,
    as_of: Optional[str] = None,
    db_path: Optional[str] = None,
    read_only: bool = False,
    include_projection: bool = True,
    reference_time_source: Optional[str] = None,
    speech_query_policy: Optional[SpeechQueryRescuePolicy] = None,
    debug: bool = False,
) -> Dict[str, Any]:
    """Return one bounded memory packet from a small internal recall plan."""

    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string")
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 100:
        raise ValueError("limit must be an integer between 1 and 100")
    if as_of is not None and _parse_utc(as_of) is None:
        raise ValueError("as_of must be a timezone-aware timestamp")

    # All entry points (MCP, Telegram, CLI, direct API) share this fallback.
    # Resolving only in the MCP wrapper left the Bot without a reference year.
    if as_of is None and query_uses_relative_time(query):
        as_of = datetime.now(timezone.utc).isoformat()
        reference_time_source = "recall_server_clock"

    collection_intent, _ = plan_event_collection_passes(query)
    named_collection_intent, _ = plan_named_collection_passes(query)
    meaning_subject = _meaning_subject(query)
    if collection_intent is not None:
        internal_ceiling = MAX_COLLECTION_INTERNAL_RESULT_LIMIT
        internal_floor = MAX_COLLECTION_INTERNAL_RESULT_LIMIT
    elif named_collection_intent is not None:
        internal_ceiling = MAX_NAMED_COLLECTION_INTERNAL_RESULT_LIMIT
        internal_floor = MAX_NAMED_COLLECTION_INTERNAL_RESULT_LIMIT
    elif meaning_subject is not None:
        internal_ceiling = MAX_MEANING_INTERNAL_RESULT_LIMIT
        internal_floor = MAX_MEANING_INTERNAL_RESULT_LIMIT
    else:
        internal_ceiling = MAX_INTERNAL_RESULT_LIMIT
        internal_floor = 8
    ordinary_recall = (
        collection_intent is None
        and named_collection_intent is None
        and meaning_subject is None
    )
    requested_candidate_limit = limit * 2 if ordinary_recall else limit
    internal_limit = min(
        internal_ceiling,
        max(requested_candidate_limit, internal_floor),
    )
    query_clock = resolve_query_calendar_scope(
        query,
        as_of,
        reference_time_source,
        used_for_record_filtering=True,
    )
    if str(query_clock.get("status", "")).startswith("unresolved_"):
        # No retrieval passes may escape an explicit but unresolved date scope.
        # Still validate the fixed identity and expose only its visible coverage.
        from .identity import visible_coverage

        conn = _connect_readonly(db_path)
        try:
            coverage = visible_coverage(conn, agent_id)
        finally:
            conn.close()
        return {
            "schema_version": RECALL_SCHEMA_VERSION,
            "query": query,
            "recall_mode": "sqlite_calendar_scope_unresolved",
            "coverage": coverage,
            "memories": [],
            "record_time_filter": {"applied": False},
            "temporal_scope": {**query_clock, "outside_scope_retellings": []},
            "query_clarification": {
                "status": "required",
                "reason": "calendar_scope_unresolved",
                "suggested_action": "provide one supported calendar date with its year",
                "message": (
                    "日期范围还没解释清楚，这次没有开始检索。"
                    "先限定为一个明确日期（哪年几月几日）；这不代表库里没有记录。"
                ),
            },
            "adaptive_recall": {
                "schema_version": ADAPTIVE_RECALL_SCHEMA_VERSION,
                "query_passes_used": 0,
                "query_pass_budget": MAX_ADAPTIVE_QUERY_PASSES,
                "passes": [],
                "budget_exhausted": False,
            },
            **({"recall_debug": {
                "schema_version": RECALL_DEBUG_SCHEMA_VERSION,
                "passes": [], "top_k": [], "exclusions": [],
                "stop_reason": query_clock["status"],
            }} if debug else {}),
        }
    scope_start = query_clock.get("filter_start_at")
    scope_end = query_clock.get("filter_end_at_exclusive")
    scope_applied = bool(
        query_clock.get("used_for_record_filtering")
        and scope_start
        and scope_end
    )
    quotation = calendar_quote(query)
    calendar_overview = not quotation and scope_applied and _calendar_overview_requested(
        query, query_clock
    )

    def run(
        pass_query: str,
        *,
        apply_scope: bool = True,
        use_calendar_overview: bool = False,
    ) -> Dict[str, Any]:
        created_at_start = scope_start if scope_applied and apply_scope else None
        created_at_end = scope_end if scope_applied and apply_scope else None
        recall = recall_with_projection if include_projection else recall_records
        return recall(
            pass_query,
            agent_id=agent_id,
            limit=internal_limit,
            as_of=as_of,
            created_at_start=created_at_start,
            created_at_end_exclusive=created_at_end,
            calendar_overview=use_calendar_overview,
            literal_only=quotation is not None,
            db_path=db_path,
            read_only=read_only,
            debug=debug,
        )

    if quotation:
        # A time word inside a requested quotation is content. Once it is
        # excluded from the date scope, never broaden the phrase or its scope.
        exact = run(quotation.phrase)
        result = _merge_results(
            query, limit, [("quoted_wording", exact)],
            reference_instant=as_of, reference_source=reference_time_source,
            record_filtering_applied=scope_applied,
        )
        result["temporal_scope"] = {
            **query_clock, "quoted_wording": True, "outside_scope_retellings": [],
            "primary_evidence_policy": "exact phrase, filtered by dates outside the quotation only",
        }
        return _apply_temporal_coverage_guard(query, result)

    first = run(query, use_calendar_overview=calendar_overview)
    normalized_query = _normalize(query)
    if _contains_any(
        normalized_query, _NEGATIVE_EXPERIENCE_MARKERS
    ) and re.search(r"吃(?:过|了)?", normalized_query):
        # A negative meal question must not inherit broad positive category
        # hits. Keep only caller-written item evidence; if the item is generic
        # or absent, fail closed rather than turning "not X?" into "some Y".
        subject = _negative_meal_subject(query)
        first["memories"] = [
            memory
            for memory in first.get("memories") or []
            if subject
            and subject.casefold()
            in _normalize(str(memory.get("content") or "")).casefold()
        ]
    if _query_needs_clarification(query):
        first["memories"] = []
        merged = _merge_results(
            query,
            limit,
            [("initial", first)],
            reference_instant=as_of,
            reference_source=reference_time_source,
            record_filtering_applied=scope_applied,
        )
        merged["recall_mode"] = "sqlite_query_clarification_required"
        merged["query_clarification"] = {
            "status": "required",
            "reason": "missing_explicit_topic",
            "suggested_action": (
                "ask for one literal topic, name, date, object, or phrase"
            ),
            "guessed_topic": None,
        }
        merged["temporal_scope"] = {
            **query_clock,
            "primary_evidence_policy": (
                "candidate rows suppressed without an explicit topic"
            ),
            "outside_scope_retellings_policy": (
                "not expanded without an explicit topic"
            ),
            "outside_scope_retellings": [],
        }
        if speech_query_policy is not None:
            _, speech_trace = plan_speech_query_rescue(
                query, first, speech_query_policy
            )
            speech_trace["triggered"] = False
            speech_trace["trigger_reason"] = "query_clarification_required"
            speech_trace["candidates"] = []
            merged["speech_query_rescue"] = speech_trace
        return _apply_temporal_coverage_guard(query, merged)
    pass_results: List[tuple[str, Mapping[str, Any]]] = [("initial", first)]
    follow_up_budget = MAX_ADAPTIVE_QUERY_PASSES - (1 if scope_applied else 0)
    speech_trace: Optional[Dict[str, Any]] = None
    speech_passes: List[tuple[str, str]] = []
    if speech_query_policy is not None:
        speech_passes, speech_trace = plan_speech_query_rescue(
            query, first, speech_query_policy
        )
    for pass_name, pass_query in speech_passes:
        if len(pass_results) >= follow_up_budget:
            break
        pass_results.append((pass_name, run(pass_query)))
    for pass_name, pass_query in _follow_up_passes(query, first):
        if len(pass_results) >= follow_up_budget:
            break
        result = run(pass_query)
        if pass_name == "event_retelling_trace":
            result = _filter_event_retelling_trace(pass_query, result)
        elif pass_name == "meaning_origin_trace":
            result = _filter_meaning_origin_trace(result)
        elif pass_name == "meaning_subject_mentions":
            result = _filter_meaning_subject_mentions(result)
        elif pass_name.startswith("barbecue_lexical_equivalent_"):
            result = _filter_lexical_equivalent_result(query, result)
        pass_results.append((pass_name, result))
    merged = _merge_results(
        query,
        limit,
        pass_results,
        reference_instant=as_of,
        reference_source=reference_time_source,
        record_filtering_applied=scope_applied,
    )
    if speech_trace is not None:
        annotate_speech_query_rescue_matches(
            speech_trace,
            merged.get("memories") or [],
        )
        merged["speech_query_rescue"] = complete_speech_query_rescue_trace(
            speech_trace,
            pass_results,
            merged.get("memories") or [],
        )
    outside_retellings: List[Dict[str, Any]] = []
    if scope_applied and len(pass_results) < MAX_ADAPTIVE_QUERY_PASSES:
        retelling_query = _temporal_retelling_query(query)
        if retelling_query:
            retelling_response = run(retelling_query, apply_scope=False)
            outside_retellings = _filter_outside_scope_retellings(
                retelling_query,
                retelling_response,
                start_at=str(scope_start),
                end_at_exclusive=str(scope_end),
            )[:3]
            merged["adaptive_recall"]["passes"].append(
                {
                    "pass": "outside_scope_retelling_trace",
                    "recall_mode": retelling_response.get("recall_mode"),
                    "result_count": len(outside_retellings),
                }
            )
            merged["adaptive_recall"]["query_passes_used"] += 1
            merged["adaptive_recall"]["budget_exhausted"] = (
                merged["adaptive_recall"]["query_passes_used"]
                >= MAX_ADAPTIVE_QUERY_PASSES
            )
    merged["temporal_scope"] = {
        **query_clock,
        "primary_evidence_policy": (
            "records inside the resolved half-open UTC interval only"
            if scope_applied
            else "no resolved record-time filter"
        ),
        "outside_scope_retellings_policy": (
            "separate labelled evidence; never primary in-range evidence"
        ),
        "outside_scope_retellings": outside_retellings,
    }
    merged = _apply_temporal_coverage_guard(query, merged)
    overview = day_overview(merged)
    if overview:
        merged["day_overview"] = overview
    return merged
