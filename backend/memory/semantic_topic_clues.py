"""Offline supplementary pointers from a small, already reviewed topic shelf."""
import re

from . import reviewed_topics as topics
from . import semantic_shadow as core


def _catalog(conn, agent, path):
    index = topics.load_index(path, agent, strict_corrections=True)
    if not index:
        raise ValueError("reviewed catalog unavailable")
    excluded = {point[1] for pair in index.get("corrections", {}).get("pairs", ())
                for point in pair}
    candidates = []
    for window in index["windows"]:
        if not topics._checked_window(conn, agent, window):
            raise ValueError("reviewed window unavailable")
        targets = {e["change"]["target"] for e in window["events"] if "change" in e}
        for i, event in enumerate(window["events"]):
            if i in targets or "change" in event or "followup" in event:
                excluded.update(window["members"][s[0]][0] for s in event["spans"])
            candidates.append((window, event))
    return candidates, excluded


def _pick(conn, agent, window, event, question, excluded):
    """Require actual spoken words matching the original, never just a generated hint."""
    scope = window["branch"], window["room"], window["source"]
    cues = topics._cues(question)
    # When alternatives are explicit, prefer a passage mentioning both sides.
    # These short literal cues only select where to read, never which side won.
    choices = re.findall(r"([\u4e00-\u9fff]{2})\s*(?:还是|或者)\s*([\u4e00-\u9fff]{2})", question)
    hits = []
    for i, offset, length in event["spans"]:
        if type(i) is not int or not 0 <= i < len(window["members"]):
            raise ValueError("invalid member")
        rid, digest = window["members"][i]
        if rid in excluded:
            continue
        point = (window["start"] + i, rid, digest, offset, length)
        try:
            body, role = topics._checked_passage(conn, agent, scope, point)
        except ValueError:
            continue
        text = body[offset:offset + length]
        overlap = cues & topics._cues(text)
        if overlap:
            contrast = any(left != right and left in text and right in text for left, right in choices)
            hits.append(((contrast, len(overlap), role == "assistant"), dict(
                record_id=rid, expected_content_sha256=digest, offset=offset, length=length)))
    return max(hits, key=lambda x: x[0])[1] if hits else None


def compare_titles(conn, agent, path, encoder, questions, original, covered):
    """Only consider the strongest title. Do not backfill a duplicate with a weak match."""
    import numpy as np

    catalog, excluded = _catalog(conn, agent, path)
    if not catalog:
        return []
    texts = [event["topic"] for _, event in catalog]
    if len(texts) > 256 or any(not isinstance(t, str) or not 1 <= len(t) <= 80 for t in texts):
        raise ValueError("invalid shadow shelf")
    vectors = core.normalized(encoder.documents(texts), encoder.dimensions)
    if len(vectors) != len(texts):
        raise ValueError("invalid title vector count")
    similarity = questions @ vectors.T
    cues = topics._cues(original)
    peaks = similarity.max(axis=0)
    n = int(peaks.argmax())
    window, event = catalog[n]
    if any(other is not window for i, (other, _) in enumerate(catalog) if peaks[i] == peaks[n]):
        return []
    if not cues.intersection(topics._cues(event["topic"])):
        return []
    point = _pick(conn, agent, window, event, original, excluded)
    if not point or point["record_id"] in covered:
        return []
    return [dict(anchor=0, pointers=[point], title_rank=1,
                 question_index=int(similarity[:, n].argmax()))]
