"""Local review only. Hints can add one citation, never replace an original hit."""
from __future__ import annotations

from collections import Counter
from math import log
import re

from . import summary_window_trial as trial
from . import linked_reply
from .caretaker_summary import SummaryError
from .quote_window import query_cues, quote_start, starts_correction
from .reviewed_topics import _cues, _ordinary_plan

MAX_WINDOWS = 2048


def _distinct(terms):
    return any(set(a).isdisjoint(b) for a in terms for b in terms)


def _phrase_targets(queries, cues):
    """Collect exact original anchors before excluding disputed summary events."""
    wanted = {}
    for i, (query, terms) in enumerate(zip(queries, cues)):
        if any(t.isdigit() for t in terms):
            continue  # Preserve strict number constraints on the existing path.
        for phrase in re.findall(r"(?=([\u3400-\u9fff]{4}))", query):
            if all(phrase[k:k + 2] in terms for k in range(3)):
                wanted.setdefault(phrase, set()).add((i, phrase))
        if (re.fullmatch(r"[\u3400-\u9fff]{5,120}", query)
                and all(query[k:k + 2] in terms for k in range(len(query) - 1))):
            wanted.setdefault(query[:4], set()).add((i, query))
    return wanted


def _index_original(text, link, wanted, cues, matches):
    # Retain locations only, even for a window with no usable summary.
    for start in range(len(text) - 3):
        for i, phrase in wanted.get(text[start:start + 4], ()):
            if not text.startswith(phrase, start):
                continue
            found = matches[i].setdefault(phrase, {})
            if len(found) < 2 and link["record_id"] not in found:
                nearby = text[max(0, start - 58):start + 62]
                support = len(cues[i] & _cues(nearby))
                pointer = dict(record_id=link["record_id"], expected_content_sha256=link["sha256"],
                               offset=start, length=len(phrase))
                found[link["record_id"]] = (support, pointer)


def _rank(window, answer, cues, frequency, count, required, clauses):
    records = {r["record_id"]: r for r in window[1]}
    catalog = window[2]["catalog"]
    # Keep corrections, disputed claims and changed plans on the full evidence path.
    if any(starts_correction(r["content"]) for r in records.values()):
        return
    disputed = {rel[k] for rel in answer["relations"] if rel["kind"] != "related"
                for k in ("from_event", "to_event")}
    for event in answer["events"]:
        if event["event_id"] in disputed or any(
                f["statement_role"] == "correction" or f["supersedes"]
                or f["event"].get("plan_scope") == "historical" for f in event["facts"]):
            continue
        title = _cues(event["topic"])
        for n, fact in enumerate(event["facts"], 1):
            if fact["statement_role"] != "direct":
                continue
            matched = cues & (title | _cues(fact["text"]))
            if not _distinct(matched):
                continue
            for sid in fact["evidence_ids"]:
                span = catalog[sid]
                r = records[span["record_id"]]
                if trial.process_record_kind(r) is not None:
                    continue
                # A number or explicit object can occur near the end of a long
                # citation. Prefer that passage over a more repetitive opening.
                anchor = required or cues
                offset = quote_start(span["quote"], anchor, 120)
                preview = span["quote"][offset:offset + 120]
                nearby = cues & _cues(preview)
                supported = cues & _cues(span["quote"])
                # An omnipresent name plus a filler like "我们" is not corroboration.
                rare = {t for t in supported if frequency[t] <= max(1, count // 10)}
                if (not rare or not _distinct(nearby) or not matched.intersection(nearby) or not required <= nearby
                        or any(not part.intersection(nearby) for part in clauses)
                        or not rare.intersection(nearby) or trial.SECRET_MARKER.search(preview)
                        or re.search(r"https?://|sandbox:/|file://", preview, re.I)):
                    continue
                start = span["start"] + offset
                if r["content"][start:start + len(preview)] != preview:
                    raise SummaryError("summary_hint_quote_changed")
                link = window[0]["links"][span["record_id"]]
                rank = (len(nearby), sum(log((count + 1) / (frequency[t] + 1)) for t in sorted(nearby)),
                        len(matched & nearby), len(title & supported))
                yield rank, dict(item=f"{event['event_id']}.f{n}", role=r["role"],
                                 quote=preview, record_id=link["record_id"],
                                 expected_content_sha256=link["sha256"], offset=start, length=len(preview))


def _literal_targets(queries, cues):
    targets = _phrase_targets(queries, cues)
    for i, (query, terms) in enumerate(zip(queries, cues, strict=True)):
        # A literal fragment may contain common words suppressed by the cue
        # tokenizer. Check the complete string before considering loose pieces.
        if terms and re.fullmatch(r"[\u3400-\u9fff]{6,120}", query):
            targets.setdefault(query[:4], set()).add((i, query))
    return targets


def _process_pointer(query, hits):
    """Only an unambiguous literal location, never a claim about an event."""
    if query in hits:
        hits = {query: hits[query]}
    unique = [next(iter(refs.values())) for refs in hits.values() if len(refs) == 1]
    if not unique:
        return None
    best = max(score for score, _ in unique)
    records = {p["record_id"]: p for score, p in unique if score == best}
    return next(iter(records.values())) if len(records) == 1 else None


def compare(snapshot, cases, queries, *, include_draft=None, lookup_route=None):
    """Evaluate a bounded set in one read transaction. Never return draft prose as proof."""
    if not 1 <= len(queries) <= 64 or any(not isinstance(q, str) or not 1 <= len(q) <= 500 for q in queries):
        raise SummaryError("invalid_summary_questions")
    if not snapshot.conn.in_transaction:
        raise SummaryError("original_window_unavailable")
    cues = [query_cues(q) if _ordinary_plan(q) and not re.search(r"还是|或者|究竟哪|到底哪", q)
            else set() for q in queries]
    matches = [{} for _ in queries]
    # Both halves need the same literal fallback, but keep their matches separate.
    phrases = _literal_targets(queries, cues)
    original_hits = [{} for _ in queries]
    process_hits = [{} for _ in queries]
    split_groups = 0
    checked = 0
    skipped = 0
    inventory = []
    frequency = Counter()
    count = 0
    wanted = set().union(*cues)
    for number, case in enumerate(cases):
        if number >= MAX_WINDOWS:
            raise SummaryError("too_many_review_windows")
        window = trial.current(snapshot.gateway, case, snapshot=snapshot)
        relevant = False
        for r in window[1]:
            kind = trial.process_record_kind(r)
            if kind is not None:
                if kind == "process_text" and phrases:
                    link = window[0]["links"][r["record_id"]]
                    _index_original(r["content"], link, phrases, cues, process_hits)
                continue
            link = window[0]["links"][r["record_id"]]
            if phrases:
                _index_original(r["content"], link, phrases, cues, original_hits)
            terms = wanted & _cues(r["content"])
            frequency.update(terms)
            count += 1
            # _rank requires two distinct cues in the same original.
            if not relevant and len(terms) >= 2:
                relevant = any(_distinct(terms & q) for q in cues)
        revised = (case / "revised-answer.json").is_file()
        if not revised and not (case / "first-answer.json").is_file():
            skipped += 1
            continue
        try:
            assessment = trial.checked_answer(case, window, revised=revised)
            receipt, _, _, _, ok = assessment
            partial = False
            if lookup_route is not None:
                route, _, aliases = lookup_route(case, window, revised, assessment)
                ok, partial = route != "original", bool(aliases)
        except SummaryError:
            ok = False
        if not ok or (include_draft and not include_draft(case, window, revised, receipt)):
            skipped += 1
            continue
        checked += 1
        split_groups += int(partial)
        if relevant:
            # Do not keep prompts, schemas, or attachments for the ranking pass.
            slim = ({"links": window[0]["links"]}, window[1], {"catalog": window[2]["catalog"]})
            inventory.append((slim, {"window": receipt["window"], "answer": receipt["answer"]}))
    requirements = []
    for query, terms in zip(queries, cues, strict=True):
        anchors = {t for t in terms if t.isdigit()}
        # An object following 的 is often the distinction between several
        # conversations about the same person. Require it only when indexed.
        anchors.update(t for t in re.findall(r"的([\u3400-\u9fff]{2})", query)
                       if t in terms and frequency[t])
        # Require a rare action only if the phrase occurs literally. Common
        # auxiliaries should not replace the object someone asked about.
        anchors.update(t for t in terms if t.endswith("着") and 0 < frequency[t] <= 3)
        clauses = []
        for part in re.split(r"[，,。？！?!；;\n]", query):
            distinctive = {t for t in _cues(part) & terms if 0 < frequency[t] <= max(1, count // 10)}
            if distinctive:
                clauses.append(distinctive)
        requirements.append((anchors, clauses))
    sources = {}
    for window, receipt in inventory:
        sources[receipt["window"]] = {link["record_id"] for link in window[0]["links"].values()}
        for terms, hits, (anchors, clauses) in zip(cues, matches, requirements, strict=True):
            if not _distinct(terms):
                continue
            for rank, point in _rank(window, receipt["answer"], terms, frequency, count, anchors, clauses):
                key = (receipt["window"], point["record_id"], point["offset"])
                if key not in hits or hits[key][0] < rank:
                    hits[key] = (rank, dict(point, window=receipt["window"]))
    results, context = [], []
    for query, hits, fragments in zip(queries, matches, original_hits, strict=True):
        # Repeated four-character pieces can all be ambiguous even though a
        # longer literal match exists. Never substitute a weaker paraphrase.
        if query in fragments:
            hits = {k: v for k, v in hits.items() if query in v[1]["quote"]}
            fragments = {query: fragments[query]}
            if len(fragments[query]) > 1:
                hits = {}
        # Do not promote a weaker match when a correction or update hid the
        # only occurrence of a distinctive phrase. Return a location, not a verdict.
        unique = {term: next(iter(refs.values())) for term, refs in fragments.items() if len(refs) == 1}
        strongest = max((score for score, _ in unique.values()), default=0)
        anchors = {term: p for term, (score, p) in unique.items() if score == strongest}
        if unique:
            hits = {key: item for key, item in hits.items()
                    if any(term in item[1]["quote"] for term in anchors)}
        order = sorted(hits.values(), key=lambda x: x[0], reverse=True)
        if not order or (len(order) > 1 and order[0][0] == order[1][0]):
            results.append(None)
            by_record = {p["record_id"]: p for p in anchors.values()}
            context.append(next(iter(by_record.values())) if len(by_record) == 1 else None)
        else:
            point = order[0][1]
            # A historical draft may know only the middle of an interleaved
            # exchange. Keep the match as a local route back to the full turn.
            turn = linked_reply._read(snapshot, point, None)
            if turn and (turn[-1].get("ending") or
                         any(r["record_id"] not in sources[point["window"]] for r in turn)):
                point = dict(point, whole_turn_required=True)
            results.append(point)
            context.append(None)
    return dict(checked=checked, skipped=skipped, suggestions=results, context_pointers=context,
                split_groups=split_groups,
                process_pointers=[_process_pointer(q, hits) for q, hits in zip(queries, process_hits)],
                original_recall_required=True, semantic_approval_granted=False)
