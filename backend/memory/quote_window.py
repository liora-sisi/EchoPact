"""Locate literal evidence in an original without rewriting it or ranking records."""
from __future__ import annotations

from collections import Counter, deque
import re

from .records_v1 import _focused_query_segments
from .reviewed_topics import _cues


MESSAGE_CLOCK = re.compile(
    r"\s*(?:(?:\*\*|__|\[)\s*)?(?:\d{4}-\d{1,2}-\d{1,2}|\d{4}年\d{1,2}月\d{1,2}日)"
    r"\s+\d{1,2}:\d{2}(?::\d{2})?(?:\s*[（(][^\r\n()（）]{1,24}[）)])?\s*(?:\*\*|__|\])?\s*")
SELF_CORRECTION = re.compile(
    r"^(?:(?:不对|等等|(?:我(?:刚才|刚刚|刚|之前)?|(?:刚才|刚刚|之前)我?)?"
    r"(?:说错了|记错了)|(?:我)?更正一下)[，,。！!：:\s]*){1,2}"
)
_WORDS = re.compile(r"(?=([\u3400-\u9fff]{2}))|([a-zA-Z0-9]{2,})")


def body_start(text):
    first, separator, rest = text.partition("\n")
    if separator and rest.strip() and MESSAGE_CLOCK.fullmatch(first):
        return len(first) + 1
    return 0


def starts_correction(text):
    return SELF_CORRECTION.match(text[body_start(text):].lstrip()) is not None


def query_cues(query):
    if not isinstance(query, str):
        return set()
    return _cues(" ".join(_focused_query_segments(query)) or query)


def quote_start(text, cues, width):
    """Maximize distinct nearby clues. Offsets always refer to the untouched string."""
    if not cues or width <= 0 or len(text) <= width:
        return 0
    # Preserve a little room on both sides. Repeating one word many times
    # should not hide a passage that mentions several different clues.
    margin = width // 6
    span = width - 2 * margin
    recent = deque()
    counts = Counter()
    best = start = 0
    for match in _WORDS.finditer(text, body_start(text)):
        term = (match[1] or match[2]).casefold()
        if term not in cues:
            continue
        pos = match.start()
        recent.append((pos, term))
        counts[term] += 1
        while len(recent) > 1 and pos + len(term) - recent[0][0] > span:
            _, expired = recent.popleft()
            counts[expired] -= 1
            if not counts[expired]:
                del counts[expired]
        if len(counts) > best:
            best = len(counts)
            start = max(0, min(recent[0][0] - margin, len(text) - width))
            if best == len(cues):
                break
    return start
