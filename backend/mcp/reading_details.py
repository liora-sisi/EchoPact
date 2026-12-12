"""Locate shared wording in one original. Never infer an event from a match."""
from __future__ import annotations

from difflib import SequenceMatcher
import re

from backend.memory.quote_window import query_cues
from backend.memory.recent_handoff import FORGOT
from backend.memory.reviewed_topics import _cues
from . import semantic_notice


LOOK_BACK = re.compile("|".join((semantic_notice.LOOK_BACK.pattern, FORGOT.pattern,
                                 "上次|上回|记不记得|说过|来着")))
_BOUNDARY = re.compile(r"[。！？!?；;]")


def _pairs(text, words, distance):
    # Match within a single sentence. The distance is in original characters.
    for sentence in _BOUNDARY.split(text):
        hits = [(i, sentence[i:i+2]) for i in range(len(sentence) - 1) if sentence[i:i+2] in words]
        for n, (i, a) in enumerate(hits):
            for k in range(n + 1, len(hits)):
                j, b = hits[k]
                if j - i > distance:
                    break
                if set(a).isdisjoint(b):
                    yield (a, b), "".join(sentence[i:j+2].split())


def retrospective(text):
    sentences = [s for s in _BOUNDARY.split(text) if LOOK_BACK.search(s)]
    if len(sentences) != 1:
        return ""
    sentence = sentences[0]
    return sentence[max(m.end() for m in LOOK_BACK.finditer(sentence)):]


def literal_spans(clause, body):
    """Only contiguous characters actually present in both texts qualify."""
    matcher = SequenceMatcher(a=clause, b=body, autojunk=False)
    for i, _, size in matcher.get_matching_blocks():
        if size >= 4:
            yield from re.findall(r"[\u3400-\u9fff]{4,}", clause[i:i + size])


def corroborated(text, rare, filler, originals):
    """A more specific match may dominate another. Never choose between ties."""
    clause = retrospective(text)
    if not clause:
        return []
    cues = (query_cues(text) & _cues(clause)) - filler
    words = {w for w in cues if len(w) == 2 and not rare.isdisjoint(w)}
    pairs = {}
    for key, span in _pairs(clause, words, 48):
        pairs.setdefault(key, set()).add(span)
    if not pairs:
        return []
    matches = []
    for quote in originals:
        body = quote["text"]
        compact = "".join(body.split())
        # Repeating the end of a name should not make the name two clues.
        found = {key for key, span in _pairs(body, words, 96) if key in pairs and len(span) > 4}
        shared = {key for key in found if not any(len(s) <= 4 or s in compact for s in pairs[key])}
        if shared:
            matches.append((shared, quote))
    required = set().union(*(shared for shared, _ in matches))
    best = [quote for shared, quote in matches if shared == required]
    return best if 1 <= len(best) <= 2 else []
