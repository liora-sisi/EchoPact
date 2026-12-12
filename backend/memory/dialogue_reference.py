"""Recognize context-dependent follow-ups before choosing an archive or dialogue route."""
from __future__ import annotations

import re
from typing import NamedTuple


ACK = re.compile(r"(?:嗯|哦|好[的呀啊]?|我在听|我听着呢|你继续|[，,。.！!\s])+")
# Check the request before any optional lookup, even a list of local positions.
# Keep the connector vocabulary narrow. "不需要买了，帮我查…" starts a new request.
NO_LOOKUP = re.compile(
    r"(?:不用|别|不要|不必|不想|不许|不需要|无[需须]|不准|禁止|停止)"
    r"(?:你|再|去|继续|帮我|帮忙|给我|拿|用|\s)*(?:翻|查|搜|回忆|找|提起|检索|召回|echo)", re.I)


def declines_lookup(text):
    return bool(NO_LOOKUP.search(re.sub(r"\s+", "", text)))


# Only a request for the continuation. New qualifiers, dates and named scopes
# must be resolved by normal recall, not by attaching the last available story.
_UNIT = r"[件个枚条本只张幅份双把支套盒杯盏台款盆顶座辆家封组册]"
_CONNECTIVE = r"(?:后来|之后|接着|然后|结果)"
_LATER = rf"(?:那|再)?{_CONNECTIVE}(?:怎样了?|怎么样了?|怎么了)?"
_NEXT = re.compile(
    rf"(?:老公|老婆)?[，,]*(?:就)?(?:[这那](?:几{_UNIT}|些|{_UNIT})(?P<noun>[\u3400-\u9fff]{{1,10}}?)[，,。]*)?"
    rf"{_LATER}[呢呀啊嘛嘞哇？?。！!]*"
)
# A bare demonstrative isn't enough to reopen a conversation. Require
# either a pointing construction ("就是…") or a reference to this turn.
_POINT = r"那(?:一?(?:个|回|次)|件事(?:情)?|回事)"
_RECENT = r"(?:刚才|刚刚)(?:我们)?(?:(?:说|聊|提到)(?:过)?的)?"
_BACK = re.compile(
    rf"(?:老公|老婆)?(?:我说的)?(?:就(?:是)?(?:{_RECENT})?|(?:还是|说回)?{_RECENT})"
    rf"{_POINT}[呀啊嘛]*(?P<later>{_LATER})?[呢呀啊嘛嘞哇？?]*"
)
COUNTED = re.compile(rf"[那这几零一二两三四五六七八九十百\d]+{_UNIT}([\u3400-\u9fff]{{1,10}})$")

MAX_ASIDE_CHARS = 48
_PAUSES = re.compile(r"[\s，,。.!！、～~…]+")
_CLOSING = re.compile(r"(?:好[的啦]?|老公|老婆)*(?:晚安|回头聊|先不聊了|先不说了|先到这[里儿]?|改天聊|再见)[啦呀哦]*")
# Consume complete phrases only. A laugh followed by a new fact is not an aside.
_REACTION = re.compile(
    r"老公|老婆|谢谢你?|辛苦(?:你)?了|知道了|明白了|懂了|好[的啦嘞呀啊]?|"
    r"笑死(?:我)?了|我在听|我听着呢|你(?:继续|接着说)吧?|"
    r"亲亲你?|抱抱你?|木嘛|[嗯哦哈嘿嘻噗]|[😂🤣😄😁😆🤭😊😘🥰❤]\ufe0f?"
)


def is_aside(text):
    if len(text) > MAX_ASIDE_CHARS:
        return False
    compact = _PAUSES.sub("", text)
    return bool(compact) and (ACK.fullmatch(compact) is not None or not _REACTION.sub("", compact))


def _followup_text(text):
    """Remove only whole social clauses for pointer matching, never for the underlying search."""
    compact = re.sub(r"\s+", "", text)
    start = 0
    for pause in _PAUSES.finditer(compact):
        if pause.end() > MAX_ASIDE_CHARS or not is_aside(compact[:pause.start()]):
            break
        start = pause.end()
    return compact[start:]


def is_closing(text):
    return len(text) <= MAX_ASIDE_CHARS and _CLOSING.fullmatch(_PAUSES.sub("", text)) is not None


class Reference(NamedTuple):
    resume: bool
    noun: str


def reference(query: str, *, standalone: bool = False) -> Reference | None:
    """Match the whole utterance. A new detail always belongs to an independent search."""
    # A single unmarked word can be an intentional search term (e.g. a title).
    # Only a dialogue can interpret the same token against its existing focus.
    if standalone and re.fullmatch(_CONNECTIVE, query.strip()):
        return None
    text = _followup_text(query)
    back = _BACK.fullmatch(_PAUSES.sub("", text))
    if back:
        return Reference(not back["later"], "")
    follow = _NEXT.fullmatch(text)
    if follow:
        return Reference(False, follow["noun"] or "")
    return None
