"""Optional local dialogue input. Only checked original quotations leave the reader."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from copy import deepcopy
from math import isqrt
import os
import re
import sqlite3

from backend.memory import evidence_selector, linked_reply, reviewed_topics as topics
from backend.memory.summary_correction_cues import locate as correction_cue
from backend.memory.summary_redaction import check_visible
from backend.memory.summary_window_trial import SECRET_MARKER
from backend.memory.passage_caretaker import question_guard
from backend.memory.quote_window import query_cues, starts_correction
from backend.memory.identity import can_read_record, visible_record_rowids_query
from backend.memory.records_v1 import _connect_readonly, _content_phase, _focused_query_segments
from backend.memory.query_caretaker import CONSTRAINT_CUES, assess_question, validate_question
from backend.memory.recent_handoff import DEMONSTRATIVE, FORGOT, LOOK_BACK
from backend.memory.dialogue_reference import NO_LOOKUP, is_aside, reference
from backend.memory.semantic_passages import LOCAL_VECTOR_MIB, PassageSearch, can_locate, comparison_terms
from . import brief_dialogue as dialogue, reading_details, semantic_notice, speaker_trace, topic_notice
from .story_trail import add_story_trail, adjacent_correction, story_topic
from .delivery import DeliveryScope
from .recall_packets import _fits_brief, has_locator


MAX_QUOTES = 3
MAX_TEXT = semantic_notice.MAX_EXCHANGE_CHARS
_ERRORS = (OSError, ValueError, TypeError, KeyError, IndexError, RuntimeError, sqlite3.Error, ImportError)
_FILLER = semantic_notice._GENERIC | topics._cues(
    "我又 又想 想起 起了 起来 那趟 记不 记得 还记 以前 上次 那次 来着 说起 说过 讨论 怎么 应该 还在")
_REVISIT = re.compile(
    r"^(?:老公[，,]?)?(?:我|我们)?(?:刚才|刚刚)?(?:又|再次)"
    r"(?:路过|经过|回到|看见|见到|看到|听到|吃到|买到|找到|翻到|收到|碰到|遇到|去了|买了)了?"
    r"(?:那[家本个把条件张座只])?(?P<topic>[\u3400-\u9fff]{3,12}?)(?:了)?[，,。！!、～~]+(?P<rest>.+)"
)
_NON_EVENT = re.compile(r"如果|假如|要是|比如|打算|计划|准备|可能|希望|想要|应该|还没|[没不吗呢谁哪？?]|说错|记错|纠正|改成")
_REMEMBER = re.compile(r"^(?:(?:老公|老婆)[，,\s]*)?你?(?:还)?记(?:不记)?得[，,\s]*")


def _cache_mib(default):
    """Only the trusted launch configuration can change the local RAM budget."""
    value = os.environ.get("ECHO_PACT_MCP_VECTOR_CACHE_MIB")
    if value is None:
        return default
    return min(int(value), LOCAL_VECTOR_MIB) if re.fullmatch(r"[0-9]{1,3}", value) else 0


def _result(reason, quotes=(), **audit):
    use = "context_only" if reason in ("lexical_and_vector", "resume_original", "search") else "prior_words_only"
    return dict(reason=reason, quotes=list(quotes), audit=audit, use=use)


def _literal_terms(text):
    # The existing parser also knows aliases. Only quote text actually spoken.
    terms = [s for s in _focused_query_segments(text)
             if 3 <= len(s) <= 20 and s in text and topics._cues(s) - _FILLER]
    return terms if 2 <= len(terms) <= 5 else []


def _independent_literals(terms, passage):
    hits = [s for s in terms if s in passage]
    return any(set(a).isdisjoint(b) for i, a in enumerate(hits) for b in hits[i + 1:])


def _subject(clause):
    # "你还记得我提议…" and "我又想起你提议…" have two different subjects.
    clause = re.sub(r"^[我你](?:又|突然|刚刚)?(?=还记得|想起|记起来)", "", clause.strip())
    return semantic_notice.LOOK_BACK.sub(" ", FORGOT.sub(" ", clause)).strip()


def _memory_subject(text, reasons):
    """Only the leading question frame can account for the negative marker.

    Recheck the complete remainder. Neither search sees a rewrite and the
    shared planner still blocks constrained questions at model boundaries.
    """
    prefix = _REMEMBER.match(text)
    if not prefix or (reasons and (reasons != ["negation_or_revision"] or "记不记得" not in prefix[0])):
        return None
    subject = text[prefix.end():].strip().rstrip("？?。！!").removesuffix("吗").removesuffix("呀").strip()
    if (len(subject) < 2 or not any(c.isalnum() for c in subject)
            or re.search(r"[我你他她它谁哪。，,；;！!]", subject) or _NON_EVENT.search(subject)
            or correction_cue(subject, "user")[0] is not None or speaker_trace.action_claim(text)
            or question_guard(subject, None)["decision"] != "eligible"
            or not topic_notice._distinct(query_cues(subject) - _FILLER - topic_notice._SOCIAL)):
        return None
    return subject


def _mentions_object(subject, body):
    """Keep an owner next to the object. A classifier can take the place of 的."""
    def wording(text):
        return DEMONSTRATIVE.sub(lambda m: "的" if len(m[0]) == 2 else m[0], text)

    return subject in body or wording(subject) in wording(body)


def _direct_original(quote):
    """An invitation alone cannot certify a disputed, clipped or reported line."""
    body = quote["text"]
    try:
        check_visible(body)
    except ValueError:
        return False
    return (not quote["excerpt"] and not SECRET_MARKER.search(body)
            and not _NON_EVENT.search(body) and speaker_trace.wording(body) == "other"
            and correction_cue(body, quote["role"])[0] is None)


def _covers_clauses(text, quotes):
    """A shared object can hide a different event. Check each substantive clause."""
    clauses = []
    for clause in re.split(r"[，,。！？!?；;]", text):
        if is_aside(clause):
            continue
        clause = _subject(clause)
        fragments = set()
        for term in _focused_query_segments(clause):
            if term in clause:
                fragments.update(term[i:i + 3] for i in range(len(term) - 2))
        fragments = {word for word in fragments if topics._cues(word) - _FILLER}
        if fragments:
            clauses.append(fragments)
    return len(clauses) < 2 or all(any(word in q["text"] for word in words for q in quotes)
                                   for words in clauses)


def _term_covered(term, body):
    if term.isascii():
        return term.casefold() in topics._cues(body)
    if term in body:
        return True
    # A fronted action can follow the intact predicate in the original
    # (写字要坐在窗前 / 要坐在窗前写). Require the verb right there, not
    # a single matching character elsewhere in the excerpt.
    if len(term) < 5 or term[2] not in "要想能会得":
        return False
    moved = re.escape(term[2:] + term[0])
    return re.search(moved + r"(?:$|[\s，,。！？!?；;])", body) is not None


def _covers_details(text, quotes, topic_span=None):
    """One witness per clause. Never stitch qualifiers together across quotes."""
    remembering = bool(re.search(r"想起|记起来", text))
    if topic_span and not speaker_trace.needs_witness(text, quotes):
        start, length = topic_span
        text = text[:start] + " " + text[start + length:]
    for clause in re.split(r"[，,。！？!?；;]", text):
        if is_aside(clause):
            continue
        subject = _subject(clause)
        if not speaker_trace.action_claim(subject):
            subject = DEMONSTRATIVE.sub(lambda m: " " if len(m[0]) == 2 else m[0], subject)
        if not any(_witnessed(claim, body) for q in quotes
                   for claim, body in speaker_trace.witnesses(subject, q, remembering=remembering)):
            return False
    return True


def _witnessed(claim, body):
    terms = [s.rstrip("了") for s in _focused_query_segments(claim) if s in claim]
    return all(_term_covered(s, body) for s in terms if topics._cues(s) - _FILLER)


def _read(gateway, pointer, role=None):
    if not pointer.get("expected_content_sha256") or not 0 < pointer["length"] <= MAX_TEXT:
        raise ValueError("unsafe excerpt")
    page = gateway.expand(pointer)
    row = page["record"]
    if (row["role"] not in ("user", "assistant") or role and role != row["role"]
            or row.get("conflict_group_id") or row.get("content_phase") not in (None, "final_answer")
            or len(page["content"]) != pointer["length"]
            or page["content_sha256"] != pointer["expected_content_sha256"]):
        raise ValueError("unsupported evidence")
    return dict(role=row["role"], recorded_at=row.get("created_at"), source=row["source_kind"],
                excerpt=bool(pointer["offset"] or page["content_chars"] > len(page["content"])),
                text=page["content"], expand=dict(pointer))


class _UnverifiedResponse(ValueError):
    """The occurrence is real but a following response cannot be safely linked."""


class _NeedsGroup(ValueError):
    """Keep a reply and its withdrawal together or omit them both."""

    def __init__(self, positions):
        super().__init__("response group required")
        self.positions = positions


def _followup(gateway, item):
    if item["source"] in speaker_trace.SOURCE_KINDS:
        response = speaker_trace.disputed_reply(gateway, item)
        if response is None:
            return None
        if not response:
            raise _UnverifiedResponse()
        if len(response) != 2:
            # The one-pointer format must not choose a fork or strip the
            # intervening agreement from an agreement-and-withdrawal group.
            raise _NeedsGroup(response)
        return response[1]["expand"]
    with closing(_connect_readonly(gateway.db_path)) as conn:
        conn.execute("BEGIN")
        return adjacent_correction(conn, gateway.agent_id, item)


def _reading_group(gateway, pointer, quote, rank, via, index):
    if not index or topic_notice.qualifies(index, [pointer]):
        parts = [(quote, 0, via)]
    else:
        pair = topics.reviewed_reading_pair(index, gateway.db_path, gateway.agent_id, pointer)
        if not pair or not topic_notice.qualifies(index, [pair[1][1]]):
            return []
        parts = [(_read(gateway, p, role), offset - p["offset"], label)
                 for (role, p, offset), label in zip(pair, ("before_change", "later_statement"), strict=True)]
    cards = []
    for q, start, label in parts:
        check_visible(q["text"])
        if SECRET_MARKER.search(q["text"]):
            return []
        start = max(0, min(start - 12, len(q["text"]) - 80))
        cards.append(dict(status="unverified_lead", group_rank=rank, role=q["role"], source=q["source"],
                          recorded_at=q["recorded_at"], preview=q["text"][start:start + 80],
                          expand=dict(q["expand"]), via=label))
    if len(cards) == 1 and via != "day_contrast":
        try:
            follow = _followup(gateway, quote)
        except _NeedsGroup as group:
            if via not in ("wording_match", "clause_match", "reviewed_reference"):
                return []
            return [_link(p, quote["source"], "check_reply", rank) for p in group.positions]
        except _UnverifiedResponse:
            # A prior wording hit remains independently readable. Its position
            # cannot become a preview, a quote, or a corroborating anchor.
            if via not in ("wording_match", "clause_match", "reviewed_reference"):
                return []
            cards[0].pop("preview")
            cards[0]["response_unverified"] = True
            return cards
        except ValueError:
            return []
        if follow:
            cards[0]["possible_correction"] = follow
    return cards


def _held_positions(gateway, text, held, packet, groups, index, *, subject=None):
    """Reopen a direct statement from either lane, without casting a vote.

    A retelling can outrank the original, and identical words may occur in
    multiple rooms. Keep the established list and the original hold. Never
    turn a new lookup or a clipped snippet into apparent corroboration. For
    simple object questions only the complete subject in a lexical hit counts.
    """
    links = list(held.get("reading_candidates", ()))
    seen = {link["expand"]["record_id"] for link in links}
    items = {m["record_id"]: m for m in packet["memories"]}
    points = {} if subject else {p["record_id"]: p for group in groups[:3] for p in group["pointers"]}
    via = "exact_subject" if subject else "speaker_wording"
    for rid, m in items.items():
        if subject and m.get("content_truncated") is False and subject not in m.get("content_preview", ""):
            continue
        if rid not in points and 0 < m.get("content_chars", 0) <= MAX_TEXT:
            points[rid] = dict(record_id=rid, expected_content_sha256=m["content_sha256"],
                               offset=0, length=m["content_chars"])
    for rid, p in points.items():
        if len(links) >= MAX_QUOTES:
            break
        m = items.get(rid)
        if rid in seen or p["offset"] or (index and not topic_notice.qualifies(index, [p])):
            continue
        if m and (m.get("possible_corrections") or m.get("conflict_group_id")
                  or m["content_sha256"] != p["expected_content_sha256"]):
            continue
        try:
            q = _read(gateway, p, m["role"] if m else None)
            if subject:
                if subject not in q["text"] or not _direct_original(q):
                    continue
                if not _unchanged(gateway, p, index):
                    continue
            if (q["excerpt"] or starts_correction(q["text"]) or not _covers_details(text, [q])
                    or not _covers_clauses(text, [q]) or speaker_trace.disputed_reply(gateway, q) is not None):
                continue
            rank = len(links) + 1
            parts = _reading_group(gateway, p, q, rank, via, index)
            if len(parts) != 1 or "possible_correction" in parts[0]:
                continue
            candidate = _link(q, q["source"], via, rank)
            if _fits_brief({**held, "reading_candidates": [*links, candidate]}):
                links.append(candidate)
        except _ERRORS:
            continue
    if links:
        held["reading_candidates"] = links


def _reading_cards(gateway, packet, groups, index, seen):
    """A manual reading list. An opening question can be more useful than its reply."""
    cards = []
    digests = {m.get("content_sha256") for m in packet["memories"]}
    for rank, group in enumerate(groups[:2], 1):
        anchor = group["anchor"]
        points = group["pointers"]
        for i in range(anchor, -1, -1):
            p = points[i]
            try:
                q = _read(gateway, p)
                if ((i == anchor or q["role"] == "user") and p["record_id"] not in seen
                        and p["expected_content_sha256"] not in digests):
                    group_cards = _reading_group(gateway, p, q, rank, "vector" if i == anchor else "nearby_prompt", index)
                    if (group_cards and len(cards) + len(group_cards) <= 3
                            and _fits_brief({**packet, "reading_candidates": [*cards, *group_cards]})):
                        cards.extend(group_cards)
                        seen.update(c["expand"]["record_id"] for c in group_cards)
                        digests.update(c["expand"]["expected_content_sha256"] for c in group_cards)
            except _ERRORS:
                break
            if len(cards) == 3:
                return cards
            if q["role"] == "user":
                break
    return cards


def _listed_ids(packet):
    seen = {m["record_id"] for m in packet["memories"]}
    seen.update(p["record_id"] for m in packet["memories"] for p in m.get("possible_corrections", ()))
    seen.update(p["expand"]["record_id"] for p in packet.get("reviewed_topic", {}).get("originals", ()))
    return seen


def _brief_ids(section):
    """Also cover nested speaker groups, story mentions and their corrections."""
    if isinstance(section, dict):
        if "record_id" in section:
            yield section["record_id"]
        for part in section.values():
            yield from _brief_ids(part)
    elif isinstance(section, (list, tuple)):
        for part in section:
            yield from _brief_ids(part)


def _link(point, source, via, rank=1):
    """A private reading position, never an offer or a dialogue anchor."""
    return dict(status="unverified_lead", via=via, group_rank=rank, role=point["role"],
                source=source, expand=dict(point["expand"]),
                **({"response_unverified": True} if point.get("response_unverified") else {}))


def _locatable(text, reasons):
    compact = re.sub(r"\s+", "", text)
    return (can_locate(text, reasons) and not topics.SCOPED_QUERY.search(compact)
            and not topic_notice._STOP.search(compact)
            and not starts_correction(compact))


def _mentions_title(index, signals):
    return index and any(topic_notice._distinct(signals & topics._cues(e["topic"]))
                         for w in index["windows"] for e in w["events"])


def _specific_matches(gateway, matches, *, max_records=None):
    """Rank the shared wording by how much it narrows this reader's archive."""
    if not matches:
        return
    with closing(_connect_readonly(gateway.db_path)) as conn:
        conn.execute("BEGIN")
        scope, params = visible_record_rowids_query(conn, gateway.agent_id)
        # A weak lead should supply at least half the information needed to
        # locate one record (log N - log df >= log N / 2). Test shared phrases
        # together. Two common descriptions can identify a distinctive event.
        # min(isqrt(N), k) is isqrt(min(N, k*k)). For a capped search,
        # counting beyond that point cannot change the decision.
        bound = -1 if max_records is None else max_records ** 2
        n, = conn.execute(f"SELECT COUNT(*) FROM ({scope} LIMIT ?)", [*params, bound]).fetchone()
        limit = isqrt(n)
        if not limit:
            return
        frequency = {}
        for shared, _ in matches:
            if shared in frequency:
                continue
            expression = " AND ".join('"' + s.replace('"', '""') + '"' for s in sorted(shared))
            # Count visible hits only. An extra hit suffices to reject a
            # common phrase without materialising the reader's entire archive.
            count, = conn.execute(f"""
                SELECT COUNT(*) FROM (
                    SELECT 1 FROM records_v1_fts
                    WHERE records_v1_fts MATCH ?
                      AND EXISTS (SELECT 1 FROM ({scope}) AS permitted
                                  WHERE permitted.id = records_v1_fts.rowid)
                    LIMIT ?
                )
            """, [expression, *params, limit + 1]).fetchone()
            frequency[shared] = count
    for shared, quote in sorted(matches, key=lambda m: frequency[m[0]]):
        if 0 < frequency[shared] <= limit:
            yield quote, "wording_match"


def _reading_hint(text, reasons):
    """One intact retrospective clause. Do not detach even a repeated constraint."""
    options = []
    for match in re.finditer(r"[^，,。！？!?；;]+", text):
        clause = match[0].strip()
        if not (LOOK_BACK.search(clause) or semantic_notice.LOOK_BACK.search(clause) or FORGOT.search(clause)):
            continue
        if (len(clause) * 2 > len(text) or not comparison_terms(clause)
                or question_guard(clause, None)["reasons"] != reasons):
            continue
        rest = (text[:match.start()] + " " + text[match.end():]).strip()
        if len(rest) >= 2 and any(c.isalnum() for c in rest) and not assess_question(rest, None)["reasons"]:
            options.append(clause)
    return tuple(options) if len(options) == 1 else ()


def _separate_phrases(hint, body, signals, width=3):
    """Consecutive matching pairs from a single phrase count as one clue."""
    overlap = signals & topics._cues(body)
    runs = []
    start = None
    for i in range(len(hint)):
        if hint[i:i + 2] in overlap:
            if start is None:
                start = i
        elif start is not None:
            runs.append(hint[start:i + 1])
            start = None
    return frozenset(run[i:i + width] for run in runs if any(set(run).isdisjoint(other) for other in runs)
                     for i in range(len(run) - width + 1) if run[i:i + width] in body)


def _hint_matches(gateway, hint, groups, seen):
    """A specific trigram and a separate cue in the same verified excerpt."""
    signals = query_cues(hint) & (topics._cues(hint) - _FILLER)
    matches = []
    for group in groups[:2]:
        choices = []
        for p in group["pointers"]:
            if p["record_id"] in seen:
                continue
            quote = _read(gateway, p)
            shared = _separate_phrases(hint, quote["text"], signals)
            if shared:
                choices.append((shared, quote))
        if choices:
            matches.append(max(choices, key=lambda item: len(item[0])))
    for quote, _ in _specific_matches(gateway, matches):
        yield quote, "clause_match"


def _reading_matches(gateway, text, get_groups, index, seen):
    """A reviewed mention limits the search to its own references, even when held."""
    raw = topics._cues(text) - _FILLER
    signals = query_cues(text) & raw
    if not topic_notice._distinct(signals):
        return
    if _mentions_title(index, raw):
        match = topics._find_topic(index, text)
        if not match:
            return
        window, event, _ = match
        target = window["events"].index(event)
        # Never split a linked change to make a new lead. The manual brief has
        # its own pair-aware reader, including when just one side was mentioned.
        if ("change" in event or "followup" in event or
                any(e.get("change", {}).get("target") == target for e in window["events"])):
            return
        with closing(_connect_readonly(gateway.db_path)) as conn:
            conn.execute("BEGIN")
            hint = topics._source_pointers(conn, gateway.agent_id, match)
        for point in (hint or {}).get("originals", ()):
            if point["expand"]["record_id"] in seen:
                continue
            quote = _read(gateway, point["expand"], point["role"])
            if topic_notice._distinct(signals & topics._cues(quote["text"])):
                yield quote, "reviewed_reference"
        return
    # Outside the catalog, compare the unchanged utterance. Require independent
    # adjacent cues from the original wording, not just a similar embedding.
    phrases = {text[i:i + 4] for i in range(len(text) - 3)
               if topic_notice._distinct(topics._cues(text[i:i + 4]) & signals)}
    if not phrases or not comparison_terms(text):
        return
    original, hints, extra = get_groups()
    matches = []
    for group in original[:3]:
        choices = (_read(gateway, p) for p in group["pointers"] if p["record_id"] not in seen)
        best = max(((frozenset(s for s in phrases if s in q["text"]), q) for q in choices),
                   default=None, key=lambda item: len(item[0]))
        if best and best[0]:
            matches.append(best)
    primary = list(_specific_matches(gateway, matches))
    if primary:
        yield from primary
    elif hints and extra:
        yield from _hint_matches(gateway, hints[0], extra, seen)


def _unfinished_phrase(text, passage):
    """A literal phrase cut short by the vector hit, plus an independent clue."""
    markers = [m.end() for pat in (LOOK_BACK, semantic_notice.LOOK_BACK, FORGOT) for m in pat.finditer(text)]
    if not markers:
        return None
    # A look-back does not govern the whole message. Keep the phrase in the
    # first clause. At most the immediately adjacent clause can add a detail.
    rest = re.sub(r"^了?[\s，,：:]*", "", text[max(markers):])
    sentence = re.split(r"[。！？!?；;]", rest, maxsplit=1)[0]
    clauses = re.split(r"[，,\s]+", sentence, maxsplit=2)
    hint = "，".join(clauses[:2])
    signals = query_cues(hint) & (topics._cues(hint) - _FILLER)
    # Voice transcription alternates spaces and punctuation at clause breaks.
    # The parser may drop particles or suggest aliases. Only intact words from
    # the same retrospective part of the utterance are eligible.
    first = clauses[0]
    terms = _focused_query_segments(first)
    fragments = {first[i:i+4] for i in range(len(first) - 3) if first[i:i+4] in passage
                 and topic_notice._distinct(topics._cues(first[i:i+4]) & signals)}
    anchors = {s for s in terms if 5 <= len(s) <= 20 and s in first and s not in passage
               and any(piece in s for piece in fragments)}
    if len(anchors) != 1:
        return None
    phrase, = anchors
    details = {hint[i:i+3] for i in range(len(hint) - 2) if set(phrase).isdisjoint(hint[i:i+3])
               and len(topics._cues(hint[i:i+3]) & signals) == 2}
    return (phrase, details) if details else None


def _complete_position(gateway, anchor, first, index):
    """Spend one spare reading slot, never a second embedding or a delivery."""
    phrase, details = anchor
    packet = gateway.recall(dict(query=f'"{phrase}"', detail="brief", limit=10,
                                 include_projection=False), manual=False)
    for m in packet["memories"]:
        if (m["record_id"] == first["expand"]["record_id"] or m["source_kind"] != first["source"]
                or m.get("conflict_group_id")
                or m.get("possible_corrections") or m.get("content_phase") not in (None, "final_answer")):
            continue
        body = m["content_preview"]
        if phrase not in body or not any(d in body for d in details):
            continue
        p = dict(record_id=m["record_id"], expected_content_sha256=m["content_sha256"],
                 offset=m["preview_start"], length=len(body))
        quote = _read(gateway, p, m["role"])
        if quote["text"] != body or starts_correction(body):
            continue
        parts = _reading_group(gateway, p, quote, 2, "full_phrase", index)
        if len(parts) == 1 and "possible_correction" not in parts[0]:
            return _link(quote, quote["source"], "full_phrase", 2)
    return None


def _checked_exchange(conn, gateway, point, index, *, allow_unanswered=False):
    """Include the next prompt in the veto, never in the matching words."""
    rows = linked_reply.for_verification(conn, gateway, point, allow_unanswered=allow_unanswered)
    if (not rows or rows[0]["phase"] not in (None, "final_answer")
            or any(correction_cue(r["content"], r["role"])[0] is not None
                   or speaker_trace.wording(r["content"]) == "dispute_or_revision" for r in rows)):
        return ()
    if index and not topic_notice.qualifies(index, [
            dict(record_id=r["record_id"], offset=0, length=len(r["content"])) for r in rows]):
        return ()
    return rows


def _unchanged(gateway, point, index):
    with closing(_connect_readonly(gateway.db_path)) as conn:
        conn.execute("BEGIN")
        return bool(_checked_exchange(conn, gateway, point, index, allow_unanswered=True))


def _exchanged_words(conn, gateway, point, role, first, index):
    """Verify that the other speaker used the words on this exact path."""
    rows = _checked_exchange(conn, gateway, point, index)
    if not rows:
        return ""
    if first:
        # A whole-message hit may be in the very next exchange. Require
        # an identical connecting prompt on every branch, not a similar title.
        other = _checked_exchange(conn, gateway, first["expand"], index)
        if not other or rows[0] not in other and other[0] not in rows:
            return ""
    parts = []
    for i, row in enumerate(rows):
        if i and row["role"] == "user":
            break
        if row["role"] != role and row["phase"] in (None, "final_answer"):
            parts.append(row["content"])
    return "\n".join(parts)


def _wording_position(gateway, text, index, seen, first):
    """Use a spare slot for an intact original that the whole-message vector missed.

    The full utterance has already set the constraints. One retrospective
    sentence can supply search terms, never a new question or permission.
    With no vector corroboration require two contiguous trigrams AND a
    separate detail, together in a single short, unquoted source. Its
    counterpart has to contain the same words in that very exchange.
    """
    if speaker_trace.action_claim(text) or _mentions_title(index, topics._cues(text) - _FILLER):
        return
    references = [s[m.end():] for s in re.split(r"[。！？!?；;]", text)
                  if (m := LOOK_BACK.search(s) or semantic_notice.LOOK_BACK.search(s) or FORGOT.search(s))]
    if len(references) != 1 or correction_cue(text, "user")[0] is not None:
        return
    sentence, = references
    if len(sentence.strip()) < 8 or "negation_or_revision" in assess_question(sentence, None)["reasons"]:
        return
    signals = (query_cues(sentence) & topics._cues(sentence)) - _FILLER - topic_notice._SOCIAL
    phrases = _separate_phrases(sentence, sentence, signals, width=6)
    if first:
        phrases = {term for term in phrases if term in first["text"]}
    if not phrases:
        return
    expression = " OR ".join('"' + term.replace('"', '""') + '"' for term in sorted(phrases))
    match = None
    with closing(_connect_readonly(gateway.db_path)) as conn:
        conn.execute("BEGIN")
        keys = conn.execute("SELECT rowid FROM records_v1_fts WHERE records_v1_fts MATCH ?", (expression,))
        inspected = 0
        for key, in keys:
            if not can_read_record(conn, gateway.agent_id, key):
                continue
            inspected += 1
            if inspected > 24:
                return  # Do not rank a truncated pool or trawl common expressions.
            row = conn.execute("SELECT * FROM records_v1 WHERE id=? AND length(content) BETWEEN 1 AND ?",
                               (key, MAX_TEXT)).fetchone()
            if (not row or row["role"] not in ("user", "assistant") or row["conflict_group_id"]
                    or _content_phase(row["source_kind"], row["source_ref"]) not in (None, "final_answer")
                    or first and (row["source_kind"] != first["source"] or row["role"] == first["role"])):
                continue
            body = row["content"]
            shared = phrases.intersection(_separate_phrases(sentence, body, signals, width=6))
            if (not shared or speaker_trace.wording(body) in
                    ("reported_or_quoted", "dispute_or_revision", "question_or_condition")):
                continue
            if match or row["record_id"] in seen or not has_locator(dict(row)):
                return
            match = row
            point = dict(record_id=row["record_id"], expected_content_sha256=row["content_sha256"],
                         offset=0, length=len(body))
            counterpart = _exchanged_words(conn, gateway, point, row["role"], first, index)
            both = signals & topics._cues(counterpart)
            if not any(term in counterpart for term in shared & _separate_phrases(sentence, body, both, width=6)):
                return
    if not match:
        return
    quote = _read(gateway, point, match["role"])
    if (quote["excerpt"] or quote["text"] != match["content"] or quote["source"] != match["source_kind"]
            or speaker_trace.disputed_reply(gateway, quote) is not None):
        return
    rank = 2 if first else 1
    parts = _reading_group(gateway, point, quote, rank, "literal_detail", index)
    if len(parts) == 1 and "possible_correction" not in parts[0]:
        return _link(quote, quote["source"], "literal_detail", rank)


def _reading_positions(gateway, text, get_groups, index, packet, *, constraints=()):
    seen = _listed_ids(packet) if "memories" in packet else set()
    cards = []
    first = None
    for rank, (quote, via) in enumerate(_reading_matches(gateway, text, get_groups, index, seen), 1):
        parts = _reading_group(gateway, quote["expand"], quote, rank, via, index)
        if not parts or len(cards) + len(parts) > MAX_QUOTES or any(
                c["expand"]["record_id"] in seen for c in parts):
            continue
        if not cards and len(parts) == 1 and via == "wording_match" and not parts[0].get("response_unverified"):
            first = quote
        for part in parts:
            link = _link(part, part["source"], part["via"], part["group_rank"])
            if "possible_correction" in part:
                link["possible_correction"] = part["possible_correction"]
            cards.append(link)
            seen.add(link["expand"]["record_id"])
        if len(cards) >= 2:
            break
    if cards and not _fits_brief({**packet, "reading_candidates": cards}):
        return []
    if not cards or (first and len(cards) == 1 and "possible_correction" not in cards[0]):
        try:
            extra = None
            anchor = (first and packet.get("audit", {}).get("reason_for_hold") == "scoped_question"
                      and _unfinished_phrase(text, first["text"]))
            if anchor:
                extra = _complete_position(gateway, anchor, first, index)
            elif constraints and not set(constraints) - {"negation_or_revision", "order_or_count"}:
                extra = _wording_position(gateway, text, index, seen, first)
            if extra and _fits_brief({**packet, "reading_candidates": [*cards, extra]}):
                cards.append(extra)
        except _ERRORS:
            pass  # A broken supplement never erases an existing position.
    return cards


def _unverified_positions(gateway, index, matches, via):
    """A shared phrase or detail can only authorize re-reading its source."""
    cards = []
    for rank, q in enumerate(matches, 1):
        cue = speaker_trace.wording(q["text"])
        if (cue == "dispute_or_revision" or correction_cue(q["text"], q["role"])[0] is not None
                or q["excerpt"] and q["source"] not in speaker_trace.SOURCE_KINDS):
            return []
        parts = _reading_group(gateway, q["expand"], q, rank, via, index)
        if len(parts) != 1 or parts[0]["via"] != via:
            return []
        link = _link(q, q["source"], via, rank)
        # An old question or retelling can locate a discussion, never witness
        # who did what. Only flag caution, not a guessed actor or status.
        if cue in ("question_or_condition", "reported_or_quoted"):
            link["wording_cue"] = cue
        elif any(word in q["text"] for word in CONSTRAINT_CUES["negation_or_revision"]):
            link["wording_cue"] = "possible_negation_or_revision"
        if q["excerpt"]:
            link["context_incomplete"] = True
        if "possible_correction" in parts[0]:
            link["possible_correction"] = parts[0]["possible_correction"]
        cards.append(link)
    return cards


def _detail_positions(gateway, text, index, groups, rare):
    """Last resort in a local rehearsal. Never widen a reviewer or host request."""
    if (len(rare) < 2 or speaker_trace.action_claim(text)
            or correction_cue(text, "user")[0] is not None):
        return []
    originals = (_read(gateway, pointer) for group in groups for pointer in group["pointers"])
    matches = reading_details.corroborated(text, rare, _FILLER, originals)
    return _unverified_positions(gateway, index, matches, "shared_details")


_MIXED_DAYS = re.compile(
    r"(?:老公[，,]?)?(?:上回|上次|那次)?(?:你|我|我们)?(?:把|将)?"
    r"([\u3400-\u9fff]{2,10}?)那天(?:和|跟|与|、)([\u3400-\u9fff]{2,10}?)那天"
    r"(?:给)?(?:记混|弄混|搞混|记反|搞反|混淆|弄反)了?(?:[，,。？！?!].*)?"
)
_DAYS = ("前天", "昨天", "今天", "明天", "后天", "那天", "当天", "隔天", "次日", "第二天")
_DAY = re.compile("|".join(_DAYS))
_CORRECT_DAY = re.compile(r"(?<!是)不是(?:" + _DAY.pattern + ")")


def _day_activities(text, packet):
    """Recognize a comparison of two unnamed days, never relax an actual date filter."""
    if len(text) > 300:
        return None
    match = _MIXED_DAYS.fullmatch(text)
    if (not match or match[1] == match[2] or text.count("那天") != 2
            or packet.get("record_time_filter", {}).get("applied")
            or any(packet.get(k) for k in ("query_clarification", "event_collection", "named_collection"))
            or packet.get("temporal_scope", {}).get("status") != "not_requested"):
        return None
    # Only the two demonstratives and an introductory conversational cue are
    # accounted for here. All other constraints, including superlatives, stand.
    rest = re.sub(r"^(?:老公[，,]?)?(?:上回|上次)", "", text)
    rest = rest.replace("那天", "", 2)
    if question_guard(rest, None)["decision"] == "eligible":
        return match.groups()
    return None


def _day_cards(gateway, packet, activities, index):
    """One bounded literal lookup for a speaker contrasting two days in one message."""
    expression = " OR ".join(f'"不是{day}"' for day in _DAYS)
    fragments = [f"%{a[0]}%{a[1:]}%" for a in activities]
    with closing(_connect_readonly(gateway.db_path)) as conn:
        conn.execute("BEGIN")
        scope, params = visible_record_rowids_query(conn, gateway.agent_id)
        rows = conn.execute(f"""
            SELECT r.record_id, r.content_sha256, r.content
            FROM records_v1_fts JOIN records_v1 r ON r.id=records_v1_fts.rowid
            WHERE records_v1_fts MATCH ? AND r.id IN ({scope})
              AND r.role='user' AND r.conflict_group_id IS NULL
              AND length(r.content) BETWEEN 1 AND ?
              AND (r.content LIKE ? OR r.content LIKE ?)
            LIMIT 17
        """, [expression, *params, MAX_TEXT, *fragments]).fetchall()
    if len(rows) > 16:
        return []
    # Allow a short form with one intervening Han character. Keep the actual
    # spelling visible and leave the other activity unresolved.
    patterns = [re.compile(term[0] + r"[\u3400-\u9fff]?" + term[1:]) for term in activities]
    leads = []
    for rid, digest, body in rows:
        correction = _CORRECT_DAY.search(body)
        if not correction:
            continue
        # The reader must see both day cues alongside the match in one preview.
        start = max(0, min(correction.start() - 28, len(body) - 80))
        preview = body[start:start + 80]
        if len(set(_DAY.findall(preview))) < 2:
            continue
        hits = [p.search(preview) for p in patterns]
        if any(hits):
            leads.append((rid, digest, len(body), hits, start))
    complete = [lead for lead in leads if all(lead[3])]
    if complete:
        leads = complete
    if len(leads) != 1:
        return []
    rid, digest, size, hits, start = leads[0]
    point = dict(record_id=rid, expected_content_sha256=digest, offset=0, length=size)
    if (rid in _listed_ids(packet) or any(m["content_sha256"] == digest for m in packet["memories"])
            or index and not topic_notice.qualifies(index, [point])):
        return []
    quote = _read(gateway, point, "user")
    cards = _reading_group(gateway, point, quote, 1, "day_contrast", index)
    if cards:
        cards[0]["preview"] = quote["text"][start:start + 80]
        cards[0]["matched_phrases"] = [hit[0] for hit in hits if hit]
        cards[0]["unmatched_activities"] = [a for a, hit in zip(activities, hits) if not hit]
    return cards if _fits_brief({**packet, "reading_candidates": cards}) else []


class ManualReadingIndex:
    """Optional, process-local supplement to deliberate MCP brief requests."""

    def __init__(self, gateway, index_path, model_directory):
        self.gateway = gateway
        self.index_path = index_path
        self.model_directory = model_directory
        self.search = None

    def _search(self):
        if self.search is None:
            from backend.memory.semantic_shadow import LocalEncoder
            self.search = PassageSearch(self.gateway.db_path, self.gateway.agent_id,
                                        self.index_path, LocalEncoder(self.model_directory),
                                        cache_mib=_cache_mib(0))
        return self.search

    def _located(self, text, packet, index):
        """Skip a speculative search only when the first page has a usable source."""
        hint = packet.get("reviewed_topic")
        match = hint and index and topic_notice._single_match(index, text)
        if not match or hint.get("topic") != match[1]["topic"]:
            return False
        points = hint["originals"]
        if not topic_notice.qualifies(index, [p["expand"] for p in points]):
            return False
        # A title alone is never evidence. Extra details outside this topic
        # still warrant a search unless the same citation contains them.
        terms = topics._cues(semantic_notice.LOOK_BACK.sub(" ", text)) - _FILLER
        other = terms - topics._cues(hint["topic"])
        for point in points:
            try:
                quote = _read(self.gateway, point["expand"], point["role"])
            except ValueError:
                # A process-only citation cannot stand in for a visible reply.
                continue
            words = topics._cues(quote["text"])
            if topic_notice._distinct(match[2] & words) and other <= words:
                return True
        return False

    def _more_wording(self, text, packet, index, reserve):
        """On explicit request, look past the first page for a rare verbatim span."""
        clause = reading_details.retrospective(text)
        if (not clause or speaker_trace.action_claim(text) or correction_cue(text, "user")[0] is not None
                or packet.get("reviewed_topic")):
            return []
        seen = set(_brief_ids(packet))
        signals = query_cues(text) & (topics._cues(clause) - _FILLER)
        matches = []
        for group in reserve:
            for point in group["pointers"]:
                if point["record_id"] in seen:
                    continue
                q = _read(self.gateway, point)
                for span in reading_details.literal_spans(clause, q["text"]):
                    if topic_notice._distinct(topics._cues(span) & signals):
                        # Each literal must qualify on its own. Never pool weak
                        # matches from different parts of a long answer.
                        matches.append(((span,), q))
        unique = {}
        for q, _ in _specific_matches(self.gateway, matches, max_records=10):
            unique.setdefault(q["expand"]["record_id"], q)
            if len(unique) > 2:
                return []
        return _unverified_positions(self.gateway, index, unique.values(), "rare_phrase")

    def supplement(self, packet, arguments, *, more=False, trace=None):
        text = arguments["query"]
        try:
            compact = re.sub(r"\s+", "", text)
            if (arguments.get("as_of") is not None or arguments.get("include_projection") is False
                    or packet.get("temporal_scope", {}).get("quoted_wording")
                    or packet.get("query_clarification") or packet.get("event_collection")
                    or packet.get("named_collection") or NO_LOOKUP.search(compact) or topic_notice._STOP.search(compact)):
                return
            activities = _day_activities(text, packet)
            guard = question_guard(text, None)
            held = guard["decision"] != "eligible"
            if not activities and not _locatable(text, guard["reasons"]):
                return
            path = self.gateway.reviewed_topic_index
            index = topics.load_index(path, self.gateway.agent_id, strict_corrections=True) if path else None
            if path and not index:
                return
            if activities:
                cards = _day_cards(self.gateway, packet, activities, index)
                if cards:
                    packet["reading_candidates"] = cards
                return
            if held:
                reserve = ()

                def groups():
                    nonlocal reserve
                    if more:
                        try:
                            hits = self._search().compare_many(text, (), 10)["original"]
                            reserve = hits[3:]
                            return hits[:3], (), ()
                        except _ERRORS:
                            pass  # An unavailable extra hit must not cost the first page.
                    return self._search().compare_many(text, (), 3)["original"], (), ()

                cards = _reading_positions(self.gateway, text, groups, index, packet, constraints=guard["reasons"])
                if not cards and reserve:
                    previous = {**packet, "speaker_trace": trace} if trace else packet
                    cards = self._more_wording(text, previous, index, reserve)
                    if not _fits_brief({**previous, "reading_candidates": cards}):
                        return
                if cards:
                    packet["reading_candidates"] = cards
                return
            if not comparison_terms(text) or (not more and self._located(text, packet, index)):
                return
            groups = self._search().compare_many(text, (), 5)["original"]
            cards = _reading_cards(self.gateway, packet, groups, index, _listed_ids(packet))
            if cards:
                packet["reading_candidates"] = cards
        except _ERRORS:
            return  # The original brief is independently usable.


def _reviewed(gateway, hint):
    refs = hint["originals"]
    # Never clip the end of an update, even if the older statement fits.
    if not 1 <= len(refs) <= MAX_QUOTES or sum(p["expand"]["length"] for p in refs) > MAX_TEXT:
        return _result("open_originals", reason_for_hold="whole_change_exceeds_budget")
    quotes = [_read(gateway, p["expand"], p["role"]) for p in refs]
    return _result(hint["reason"], quotes, relation=hint.get("relation"))


class EverydayRecall:
    """One conversation. Local only unless the host explicitly supplies a reviewer."""

    def __init__(self, gateway, *, search=None, semantic=None, reviewer=None, story_turns=False, delivery=None):
        if delivery is not None and not isinstance(delivery, DeliveryScope):
            raise ValueError("invalid delivery scope")
        self.delivery = delivery
        self.story_turns = story_turns
        self.gateway = gateway
        self.chat = dialogue.BriefDialogue(gateway, semantic=semantic)
        self.search = search
        self.reviewer = reviewer
        self._last = None

    @classmethod
    def local(cls, gateway, index, encoder, *, reviewer=None, story_turns=False, delivery=None):
        # A handheld trial can have one process per conversation. Avoid multiplying
        # the memory budget by the number of destinations.
        search = PassageSearch(gateway.db_path, gateway.agent_id, index, encoder,
                               cache_mib=_cache_mib(LOCAL_VECTOR_MIB) if delivery is None else 0)
        semantic = None
        if gateway.reviewed_topic_index:
            try:
                semantic = semantic_notice.ReviewedExchanges(gateway, encoder, complete_index=index)
            except _ERRORS:
                pass  # A stale optional shelf cannot disable original searches.
        return cls(gateway, search=search, semantic=semantic, reviewer=reviewer,
                   story_turns=story_turns, delivery=delivery)

    def accepts(self, room, branch):
        if self.delivery is None:
            return not self.story_turns  # Legacy standalone rehearsal only. The host pipe requires binding.
        return self.delivery.accepts(self.gateway, room, branch)

    def _story_turn(self, text):
        """Local opt-in. Keep the whole set or let the speaker open the originals."""
        held = _result("open_originals", reason_for_hold="story_needs_review")
        if self.reviewer is not None or question_guard(text, None)["decision"] != "eligible":
            return held
        packet = self.gateway.recall(dict(query=text, detail="brief", limit=MAX_QUOTES), manual=False)
        if packet.get("reviewed_topic") or any(m.get("possible_corrections") for m in packet["memories"]):
            return held
        add_story_trail(packet, text, self.gateway.db_path, self.gateway.agent_id, MAX_QUOTES, whole_group=True)
        items = packet.get("story_trail", {}).get("mentions", [])
        if not items or any(m.get("possible_correction") for m in items):
            return held
        path = self.gateway.reviewed_topic_index
        index = topics.load_index(path, self.gateway.agent_id, strict_corrections=True) if path else None
        if path and (not index or not topic_notice.qualifies(index, [m["expand"] for m in items])):
            return held
        quotes = []
        for item in items:
            pointer = item["expand"]
            quote = _read(self.gateway, pointer, item["role"])
            if (quote["excerpt"] or SECRET_MARKER.search(quote["text"])
                    or self.gateway.expand(pointer, with_links=True).get("same_turn")):
                return held
            check_visible(quote["text"])
            quotes.append(quote)
        return _result("story_mentions", quotes, same_event_confirmed=False, same_person_confirmed=False,
                       exhaustive=False)

    def _review(self, text, result):
        """Filter only new leads. No model prose, IDs or offsets are trusted."""
        quotes = result["quotes"]
        if self.reviewer is None or not quotes:
            return result
        result["quotes"] = []
        audit = result["audit"]
        if question_guard(text, None)["decision"] != "eligible":
            audit.update(review="skipped", reason_for_hold="scoped_question")
            if "original" not in result:
                result.update(reason="open_originals", use="prior_words_only")
            return result
        try:
            validate_question(text)
            check_visible(text)
            if SECRET_MARKER.search(text) or len(quotes) > 2 or sum(len(q["text"]) for q in quotes) > MAX_TEXT:
                raise ValueError("unsafe review")
            local, cards = {}, []
            for n, q in enumerate(quotes, 1):
                source = _read(self.gateway, q["expand"], q["role"])
                if (any(q[key] != value for key, value in source.items())
                        or len(source["text"]) > evidence_selector.MAX_EXCERPT_CHARS
                        or SECRET_MARKER.search(source["text"])):
                    raise ValueError("unsafe source")
                check_visible(source["text"])
                cid = f"c{n}"
                local[cid] = source
                cards.append(dict(candidate_id=cid, role=source["role"], source_kind=source["source"],
                                  text=source["text"], excerpt_incomplete=source["excerpt"]))
            request = dict(question=text, candidates=cards)
            draft = self.reviewer(deepcopy(request))
            checked = evidence_selector.validate_selection(draft, dict(request=request, local=local))
            judgments = {j["candidate_id"]: j for j in checked["judgments"]}
            selected = []
            for q, (cid, source) in zip(quotes, local.items(), strict=True):
                if _read(self.gateway, source["expand"], source["role"]) != source:
                    raise ValueError("source changed")
                row = judgments[cid]
                if checked["sufficiency"] == "sufficient" and row["relation"] == "answers":
                    exact, offset, _ = evidence_selector.resolve_quote(source["text"], row["quote"])
                    # Keep the surrounding words, including any qualification or negation.
                    selected.append(dict(q, support=dict(offset=offset, length=len(exact))))
            audit.update(review=checked["sufficiency"], gap=checked["gap"],
                         relations=[judgments[c]["relation"] for c in local])
            # A local update during review can add a response without
            # changing the selected record's own digest.
            if speaker_trace.unresolved_reply(self.gateway, selected) is not None:
                raise ValueError("response changed during review")
            result["quotes"] = selected
        except Exception:
            # An optional provider may raise arbitrary exceptions with private payloads.
            audit.update(review="unavailable")
        if not result["quotes"] and "original" not in result:
            result.update(reason="open_originals", use="prior_words_only")
        return result

    def open_turn(self, pointer):
        """Explicit local expansion only. Recheck access to the whole interleaved reply."""
        if self.delivery is not None:
            return None  # The delivery policy only authorizes the checked excerpts.
        # A reading link for a whole record intentionally contains no excerpt.
        # Check its role, content phase, access and digest before following it.
        if set(pointer) == {"record_id", "expected_content_sha256"}:
            _read(self.gateway, dict(pointer, offset=0, length=1))
        else:
            _read(self.gateway, pointer)
        return linked_reply.read_turn(self.gateway, pointer)

    def clear(self):
        """Discard the conversation focus, keeping the read-only search resources."""
        self._last = None
        self.chat.clear()

    def _reading_only(self, text, result, packet=None, *, compared=None):
        """A hold cannot authorize a model request, a send, or a follow-up."""
        if self.delivery is not None or self.reviewer is not None:
            return result
        try:
            if not _locatable(text, result["audit"].get("constraints", ())):
                return result
            path = self.gateway.reviewed_topic_index
            index = topics.load_index(path, self.gateway.agent_id, strict_corrections=True) if path else None
            if path and not index:
                return result

            reserve = None

            def groups():
                nonlocal reserve
                if compared is not None or not self.search:
                    return compared or (), (), ()
                # Keep manual requests, reviewed references and the original
                # ranking intact. Only the local dialogue can inspect backups.
                hints = (_reading_hint(text, result["audit"]["constraints"])
                         if packet is None and result["audit"].get("constraints") else ())
                local = (packet is None and result["audit"].get("reason_for_hold") == "scoped_question"
                         and hasattr(self.search, "compare_for_reading"))
                if local:
                    try:
                        data, rare = self.search.compare_for_reading(text, hints)
                        reserve = data["original"], rare
                        return data["original"][:3], hints, data.get("extra", ())
                    except _ERRORS:
                        # The extra slots or alternate clause may have been the
                        # only failure. Retry the original first page just once.
                        return self.search.compare_many(text, (), 3)["original"], (), ()
                try:
                    data = self.search.compare_many(text, hints, 3)
                except _ERRORS:
                    if not hints:
                        raise
                    # Only the optional batch failed. Preserve unassisted lookup.
                    return self.search.compare_many(text, (), 3)["original"], (), ()
                return data["original"], hints, data.get("extra", ())

            cards = _reading_positions(self.gateway, text, groups, index, packet or result,
                                       constraints=result["audit"].get("constraints", ()))
            if not cards and reserve:
                cards = _detail_positions(self.gateway, text, index, *reserve)
                if not _fits_brief({**result, "reading_candidates": cards}):
                    return result
            if cards:
                result["reading_candidates"] = cards
        except _ERRORS:
            pass  # A broken supplement leaves the original decision untouched.
        return result

    def _partial(self, result, reason):
        """Retain already checked positions, without initiating a second search."""
        self.clear()
        held = _result("open_originals", **result["audit"], reason_for_hold=reason)
        if self.delivery is None and self.reviewer is None:
            links = [_link(q, q["source"], "partial_context") for q in result["quotes"]]
            if _fits_brief({**held, "reading_candidates": links}):
                held["reading_candidates"] = links
        return held

    def _check_replies(self, result):
        """An unpaired withdrawal cannot enter a review, receipt, or later reference."""
        pending = speaker_trace.unresolved_reply(self.gateway, result["quotes"])
        if pending is None:
            return result
        quote, disputed = pending
        self.clear()
        held = _result("open_originals", reason_for_hold="reply_needs_review", **result["audit"])
        if disputed and self.delivery is None and self.reviewer is None:
            links = [_link(p, quote["source"], "check_reply") for p in disputed]
            if _fits_brief({**held, "reading_candidates": links}):
                held["reading_candidates"] = links
        return held

    def ask(self, text, *, room, branch, turn, limit=5):
        """Deliberate search. Keep the independent brief intact, add at most two original leads."""
        # A restricted host must not bypass its source list by requesting the raw manual brief.
        if self.delivery is not None or not self.accepts(room, branch):
            self.clear()
            return _result("quiet", reason_for_hold="manual_search_separate")
        self._last = None
        compact = re.sub(r"\s+", "", text)
        if not compact or NO_LOOKUP.search(compact) or topic_notice._STOP.search(compact):
            self.chat.clear()
            return _result("quiet")
        packet = self.chat.ask(text, room=room, branch=branch, turn=turn, limit=limit)
        if packet is None:
            return _result("quiet")
        result = dict(_result("search"), original=packet)
        try:
            if not self.search or packet.get("query_clarification") or packet.get("temporal_scope", {}).get("quoted_wording"):
                return result
            activities = _day_activities(text, packet) if self.reviewer is None else None
            guard = question_guard(text, None)
            if not activities and guard["decision"] != "eligible":
                result["audit"]["constraints"] = guard["reasons"]
                return self._reading_only(text, result, packet)
            path = self.gateway.reviewed_topic_index
            index = topics.load_index(path, self.gateway.agent_id, strict_corrections=True) if path else None
            if path and not index:
                return result
            if activities:
                cards = _day_cards(self.gateway, packet, activities, index)
                if cards:
                    result["reading_candidates"] = cards
                return result
            vectors = self.search.compare_many(text, (), 5, reviewed_index=path)
            result["audit"].update(titles=vectors["topics"], vector_checked=bool(vectors["lanes"]))
            seen = _listed_ids(packet)
            signals = topics._cues(text) - _FILLER
            candidates = [(group["pointers"][group["anchor"]], "title") for group in vectors["extra"]]
            if vectors["focus"]:
                candidates.append((vectors["focus"]["pointer"], "title"))
            candidates.extend((group["pointers"][group["anchor"]], "vector") for group in vectors["original"])
            remaining = MAX_TEXT
            for p, via in candidates:
                if p["record_id"] in seen or p["length"] > remaining or index and not topic_notice.qualifies(index, [p]):
                    continue
                quote = _read(self.gateway, p)
                matches = signals & topics._cues(quote["text"])
                if not any(set(a).isdisjoint(b) for a in matches for b in matches):
                    continue
                try:
                    follow = _followup(self.gateway, quote)
                except ValueError:
                    continue
                if follow:
                    if self.reviewer is not None:
                        continue  # A reviewer sees excerpts only, never their attached pointers.
                    quote["possible_correction"] = follow
                result["quotes"].append(dict(quote, via=via))
                seen.add(p["record_id"])
                remaining -= p["length"]
                if len(result["quotes"]) == 2:
                    break
            if self.reviewer is None:
                cards = _reading_cards(self.gateway, packet, vectors["original"], index, seen)
                if cards:
                    result["reading_candidates"] = cards
        except _ERRORS:
            result.update(quotes=[], audit={"supplement": "unavailable"})
        return self._review(text, result)

    def turn(self, text, *, room, branch, turn, suppress_repeat=True):
        if not self.accepts(room, branch):
            self.clear()
            return _result("quiet", reason_for_hold="destination_not_bound")
        if self.delivery is None:
            return self._turn(text, room=room, branch=branch, turn=turn, suppress_repeat=suppress_repeat)
        # Never send snippets to a reviewer before checking source-room permissions.
        if self.reviewer is None:
            try:
                result = self._turn(text, room=room, branch=branch, turn=turn, suppress_repeat=suppress_repeat)
                if self.delivery.permits(self.gateway, result["quotes"]):
                    return result
            except _ERRORS:
                pass
        self.clear()
        return _result("quiet", reason_for_hold="delivery_unavailable")

    def _turn(self, text, *, room, branch, turn, suppress_repeat):
        """The host supplies every user utterance, including asides and topic changes."""
        scope = room, branch, self.gateway.agent_id, self.gateway.db_path, self.gateway.reviewed_topic_index
        last, self._last = self._last, None
        if last and (scope != last[0] or turn != last[1] + 1):
            last = None
        text = re.sub(r"[\r\n\t]+", " ", text).strip()
        compact = re.sub(r"\s+", "", text)
        if (NO_LOOKUP.search(compact) or topic_notice._STOP.search(compact) or starts_correction(text)
                or len(text) > dialogue.MAX_CHARS or not compact):
            self.chat.clear()
            return _result("quiet")
        if not is_aside(text):
            try:
                validate_question(text)
            except ValueError:
                self.chat.clear()
                return _result("quiet")
        allow_reading = self.delivery is None and self.reviewer is None
        notice = self.chat.listen(text, room=room, branch=branch, turn=turn,
                                  suppress_repeat=suppress_repeat, allow_reading=allow_reading)
        reading = notice if notice and notice.get("use") == "manual_reading_only" else None
        if notice and not reading:
            try:
                result = self._check_replies(_reviewed(self.gateway, notice))
                if not result["quotes"]:
                    self.chat.clear()
                    return result
                check = (result["reason"] == "reviewed_mention" and not result["audit"].get("relation")
                         and (semantic_notice.LOOK_BACK.search(text) or "记不记得" in text))
                if ((check or speaker_trace.needs_witness(text, result["quotes"]))
                        and (not _covers_clauses(text, result["quotes"])
                             or not _covers_details(text, result["quotes"], notice.get("topic_span")))):
                    return self._partial(result, "reviewed_missing_detail")
                return result
            except _ERRORS:
                self.chat.clear()
                return _result("open_originals")
        if is_aside(text):
            if last and last[3] < dialogue.MAX_ASIDES:
                self._last = scope, turn, last[2], last[3] + 1, last[4]
            return _result("quiet")
        if self.story_turns and story_topic(text):
            try:
                return self._check_replies(self._story_turn(text))
            except _ERRORS:
                return _result("open_originals", reason_for_hold="story_unavailable")
        follow = reference(text)
        if follow and not follow.noun:
            if not last or not follow.resume:
                return _result("quiet")
            try:
                return self._check_replies(_result("resume_original", [_read(self.gateway, last[2])]))
            except _ERRORS:
                return _result("open_originals")
        revisit = None
        if not reading_details.LOOK_BACK.search(text):
            # A recurrence is not a request to run an external reviewer. A
            # concrete subject AND a second detail must survive in one source.
            if self.reviewer is not None or not self.search or _NON_EVENT.search(compact):
                return _result("quiet")
            revisit = _REVISIT.fullmatch(compact)
            if not revisit or len(topics._cues(revisit["rest"]) - _FILLER - topics._cues(revisit["topic"])) < 2:
                return _result("quiet")
        guard = question_guard(text, None)
        subject = _memory_subject(text, guard["reasons"]) if allow_reading and self.search and not revisit else None
        if guard["decision"] != "eligible" and not subject:
            return self._reading_only(text, _result("open_originals", reason_for_hold="scoped_question",
                                                    constraints=guard["reasons"]))
        signals = topics._cues(text) - _FILLER
        if not any(set(a).isdisjoint(b) for a in signals for b in signals):
            return _result("quiet")
        # Do not undo an ambiguous, vetoed or deliberately suppressed reviewed notice.
        path = self.gateway.reviewed_topic_index
        index = topics.load_index(path, self.gateway.agent_id, strict_corrections=True) if path else None
        if path and not index:
            return _result("open_originals", reason_for_hold="stale_shelf")
        if _mentions_title(index, signals):
            return self._reading_only(text, _result("quiet", reason_for_hold="reviewed_overlap"))
        try:
            outcome = self._find(text, signals, index, revisit=revisit, subject=subject)
        except _ERRORS:
            return _result("open_originals", reason_for_hold="unavailable")
        if outcome["quotes"]:
            pointer = outcome["quotes"][0]["expand"]
            if suppress_repeat and last and last[2] == pointer and (self.reviewer is None or last[4] == text):
                self._last = scope, turn, pointer, 0, text
                return _result("quiet")
            outcome = self._review(text, outcome)
            if outcome["quotes"]:
                if not revisit and not subject and not _covers_details(text, outcome["quotes"]):
                    return self._partial(outcome, "missing_detail")
                self._last = scope, turn, pointer, 0, text
        elif (reading and allow_reading and outcome["reason"] == "open_originals"
              and outcome["audit"].get("reason_for_hold") in {
                  "no_shared_record", "no_qualifying_excerpt", "no_vector_lane"}):
            # A local reading list must not displace a valid ordinary result
            # or enter a reviewer, delivery receipt, or conversation focus.
            cards = [_link(p, reading["source_kind"], "long_exchange") for p in reading["originals"]]
            if _fits_brief({**outcome, "reading_candidates": cards}):
                outcome["reading_candidates"] = cards
        return outcome

    def _find(self, text, signals, index, *, revisit=None, subject=None):
        gateway = self.gateway
        query = revisit["topic"] if revisit else text
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(gateway.recall, dict(query=query, detail="brief", limit=10), manual=False)
            vectors = None
            if self.search is not None:
                try:
                    vectors = self.search.compare_many(text, (), 5, reviewed_index=gateway.reviewed_topic_index)
                except _ERRORS:
                    pass
            packet = future.result()
        outcome = self._check_replies(self._choose(text, signals, index, packet, vectors, revisit))
        quotes = outcome["quotes"]
        if subject and quotes and not all(_direct_original(q) for q in quotes):
            self.clear()
            outcome = _result("open_originals", reason_for_hold="invitation_needs_review")
        elif quotes and ((not revisit and not _covers_clauses(text, quotes))
                         or (subject and not all(_mentions_object(subject, q["text"]) for q in quotes))
                         or ((subject or speaker_trace.needs_witness(text, quotes)) and not _covers_details(text, quotes))):
            outcome = self._partial(outcome, "missing_detail")
        elif subject and quotes:
            if all(_unchanged(gateway, q["expand"], index) for q in quotes):
                outcome["audit"]["trigger"] = "direct_memory_question"
            else:
                self.clear()
                return _result("open_originals", reason_for_hold="exchange_needs_review")
        elif subject and outcome["reason"] == "ambiguous":
            # Preserve the old scoped reading positions without picking a winner.
            return self._reading_only(text, outcome, compared=vectors["original"])
        if (self.delivery is None and self.reviewer is None and not revisit and not outcome["quotes"]
                and (outcome["reason"] == "ambiguous" or outcome["audit"].get("reason_for_hold") in
                     {"no_shared_record", "missing_detail", "invitation_needs_review"})
                and (subject or speaker_trace.action_claim(text))):
            try:
                _held_positions(gateway, text, outcome, packet, vectors["original"], index, subject=subject)
            except _ERRORS:
                pass  # Preserve a valid hold and its previous reading positions.
        return outcome

    def _choose(self, text, signals, index, packet, vectors, revisit):
        gateway = self.gateway
        items = packet["memories"]
        lexical = {m["record_id"]: m for m in items}
        audit = dict(lexical_count=len(lexical), vector_checked=bool(vectors and vectors["lanes"]),
                     titles=vectors["topics"] if vectors else "unavailable")
        if revisit:
            audit["trigger"] = "repeated_experience"
            details = topics._cues(revisit["rest"]) - _FILLER - topics._cues(revisit["topic"])
        if not vectors or not vectors["lanes"]:
            return _result("open_originals", reason_for_hold="no_vector_lane", **audit)
        vector_ids = {p["record_id"] for group in vectors["original"] for p in group["pointers"]}
        terms = []
        if (vector_ids and vector_ids.isdisjoint(lexical) and not revisit and self.reviewer is None
                and not packet.get("reviewed_topic")
                and not any(m.get("possible_corrections") or m.get("conflict_group_id") for m in items)):
            terms = _literal_terms(text)
            if terms:
                lookup = " ".join(f'"{s}"' for s in terms)
                extra = gateway.recall(dict(query=lookup, detail="brief", limit=10), manual=False)
                extra_items = extra["memories"]
                if extra.get("reviewed_topic") or any(m.get("possible_corrections") or m.get("conflict_group_id")
                                                      for m in extra_items):
                    return _result("open_originals", reason_for_hold="literal_needs_review", **audit)
                lexical = {m["record_id"]: m for m in extra_items}
                audit["literal_count"] = len(lexical)
        choices = {}
        focus = vectors.get("focus")
        titles = {focus["pointer"]["record_id"]} if focus else set()
        for extra, route in zip(vectors.get("extra", ()), vectors.get("extra_routes", ()), strict=True):
            if route[0] == 0:
                titles.add(extra["pointers"][extra["anchor"]]["record_id"])
        shared_records = set()
        for rank, group in enumerate(vectors["original"]):
            for p in group["pointers"]:
                rid = p["record_id"]
                match = lexical.get(rid)
                if not match:
                    continue
                shared_records.add(rid)
                if match.get("possible_corrections") or match.get("conflict_group_id"):
                    continue
                if match["content_sha256"] != p["expected_content_sha256"]:
                    continue
                if index and not topic_notice.qualifies(index, [p]):
                    continue
                quote = _read(gateway, p, match["role"])
                if terms and (not _independent_literals(terms, quote["text"]) or not _covers_clauses(text, [quote])):
                    continue
                clues = signals & topics._cues(quote["text"])
                if revisit and (revisit["topic"] not in quote["text"] or len(clues.intersection(details)) < 2):
                    continue
                if not topic_notice._distinct(clues) or starts_correction(quote["text"]):
                    continue
                choices[rid] = (len(clues), rank, quote)
        audit["shared_records"] = len(shared_records)
        if not choices:
            reason = "no_shared_record" if not shared_records else "no_qualifying_excerpt"
            held = _result("open_originals", reason_for_hold=reason, **audit)
            # A disagreement is not an invalid citation. Reuse the same
            # original groups for local inspection, never a second search.
            # Do not rehabilitate a shared record that failed verification.
            if not shared_records and not revisit:
                return self._reading_only(text, held, packet, compared=vectors["original"])
            return held
        if len(choices) > 1 and not terms and speaker_trace.action_claim(text):
            # The retelling often repeats more of the question than the
            # speaker's own words. Only a unique direct witness can resolve it.
            top = [v for v in choices.values() if _covers_details(text, [v[2]])]
        else:
            best = max(v[0] for v in choices.values())
            top = [v for v in choices.values() if v[0] == best]
        if len(top) != 1 or (terms and len(choices) != 1):
            return _result("ambiguous", **audit)
        best, rank, quote = top[0]
        return _result("lexical_and_vector", [quote], **audit, matched_clues=best, vector_rank=rank + 1,
                       title_agrees=quote["expand"]["record_id"] in titles)
