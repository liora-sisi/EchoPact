"""Offline review candidates, derived from first drafts and dialogue only.

Keep source positions, not chat text. The reviewed answer key is read separately
after the candidate list has been built. No result here authorizes publication.
"""
from __future__ import annotations

from collections import Counter, deque
from datetime import datetime, timedelta, timezone
import re

from . import summary_window_trial as trial
from . import summary_correction_cues as cues
from .caretaker_summary import SummaryError
from .caretaker_summary_v2 import _explicit_dates
from .quote_window import MESSAGE_CLOCK
from .summary_faithfulness import referenced_dates


LOOKBACK = 3
LOOKAHEAD = 2
CHENGDU = timezone(timedelta(hours=8))


def verified_clock_pair(row, span, mentioned):
    """Verify an explicit clock on this exact message, never infer an event date."""
    if (row["role"] != "assistant" or span["record_id"] != row["record_id"] or span["start"] != 0
            or not row["content"].startswith(span["quote"])):
        return False
    try:
        instant = datetime.fromisoformat(row["recorded_at"].replace("Z", "+00:00"))
        if instant.tzinfo is None:
            return False
        local = instant.astimezone(CHENGDU)
    except (AttributeError, ValueError, OverflowError):
        return False
    pair = {instant.date().isoformat(), local.date().isoformat()}
    label, newline, rest = row["content"].partition("\n")
    if len(pair) != 2 or pair != mentioned or not newline or not rest.strip() or not span["quote"].startswith(label):
        return False
    stamp = local.strftime("%Y-%m-%d %H:%M")
    return re.fullmatch(r"(?:\*\*)?" + stamp + r"（(?:成都|北京|上海)(?:时间)?）(?:\*\*)?", label.strip()) is not None


def _clock_kind(mentioned, missing, cited, dates):
    """A message clock can explain a warning, never establish the date of an event."""
    if not missing or not mentioned.isdisjoint(dates):
        return "check_date_source"
    clocks, recorded, rollovers = set(), set(), set()
    for row in cited:
        local_labels = set()
        line = row["content"].lstrip().partition("\n")[0]
        if MESSAGE_CLOCK.fullmatch(line):
            local_labels.update(_explicit_dates(line))
        clocks.update(local_labels)
        try:
            stamp = datetime.fromisoformat(row["recorded_at"].replace("Z", "+00:00"))
        except (ValueError, AttributeError):
            continue
        if stamp.tzinfo is None:
            continue
        date = stamp.date().isoformat()
        local = stamp.astimezone(CHENGDU).date().isoformat()
        recorded.add(date)
        if date != local and local in local_labels:
            rollovers.add((date, local))
    if not mentioned <= clocks | recorded:
        return "check_date_source"
    if any({a, b} == mentioned for a, b in rollovers):
        return "possible_timezone_rollover"
    return "message_dates_only"


def _date_flags(draft, prepared, records, diagnostics):
    """Separate unsupported uncertainty dates from claims about the underlying event."""
    errors = [e for e in diagnostics["text_dates"] if e["code"] == "uncertainty_date_without_evidence"]
    if not errors:
        return []
    sources = {row["record_id"]: row for row in records}
    dates = {d["date"] for d in prepared["date_catalog"].values()}
    events = {event["event_id"]: event for event in draft["events"]}
    flags = []
    for error in errors:
        entry = events[error["event_id"]] if "event_id" in error else draft
        unknown = entry["uncertainties"][error["uncertainty_index"]]
        refs = unknown["evidence_ids"]
        mentioned = _explicit_dates(unknown["text"])
        missing = mentioned - referenced_dates(prepared["catalog"], refs, join_contiguous=True)
        members = {prepared["catalog"][sid]["record_id"] for sid in refs}
        kind = _clock_kind(mentioned, missing, [sources[rid] for rid in members], dates)
        flag = dict(kind=kind, event=error.get("event_id"), index=error["uncertainty_index"], refs=refs)
        if kind == "possible_timezone_rollover" and len(refs) == 1:
            span = prepared["catalog"][refs[0]]
            if verified_clock_pair(sources[span["record_id"]], span, mentioned):
                flag["same_minute"] = True
        flags.append(flag)
    return flags


class SourceChecks:
    """One chronological pass, with a bounded, branch-local lookback."""

    def __init__(self):
        self.recent = deque(maxlen=LOOKBACK)
        self.history = cues.DialogueHistory()
        self.pending = deque(maxlen=LOOKAHEAD)
        self.cards = []
        self.flags = []
        self.direct = set()
        self.next_position = None
        self.scope = None
        self.dialogue = 0

    def observe(self, window, row, audit, diagnostics):
        manifest, records, prepared = window
        selector = manifest["selector"]
        scope = (manifest["principal"], selector["source"], selector["room"],
                 selector["branch"], manifest["branch_sha256"])
        start = selector["start"]
        if (self.scope is not None and self.scope != scope) or self.next_position not in (None, start):
            raise SummaryError("review_assist_scope_changed")
        self.scope = scope
        self.next_position = start + len(records)
        links = manifest["links"]
        dialogue = {links[r["record_id"]]["position"]: r for r in records
                    if r["role"] in ("user", "assistant") and trial.process_record_kind(r) is None}

        def positions(refs):
            return {links[prepared["catalog"][ref]["record_id"]]["position"] for ref in refs} & dialogue.keys()

        marked, draft_offsets = {}, {}
        if audit is not None:
            draft = audit["draft"]
            flags = _date_flags(draft, prepared, records, diagnostics)
            if row["issues"] or flags:
                self.flags.append(dict(start=start, issues=row["issues"], dates=flags))
            for event in draft["events"]:
                for fact in event["facts"]:
                    if fact["statement_role"] != "correction":
                        continue
                    displaced = (fact["supersedes"] or {}).get("evidence_ids", [])
                    old = positions(displaced)
                    current = positions(fact["evidence_ids"])
                    for ref in [*displaced, *fact["evidence_ids"]]:
                        span = prepared["catalog"][ref]
                        target = links[span["record_id"]]["position"]
                        # Center the cited span, not its first character. A 240-character
                        # citation must remain readable all the way to its final word.
                        draft_offsets.setdefault(target, (span["start"] + span["end"]) // 2)
                    for pos in current - old or current:
                        earlier = {p for p in old if p < pos}
                        self.direct.update((p, pos) for p in earlier)
                        marked.setdefault(pos, set()).update(earlier)

        for pos, record in dialogue.items():
            self.dialogue += 1
            # A draft may cite the acknowledgement or the mistake rather than
            # the actual correction. Show both sides, without making a new claim.
            for pending in self.pending:
                if pending is not None:
                    pending["following"].append(pos)
            text = record["content"]
            focus, split, replaced = cues.locate(text, record["role"])
            card = None
            if focus is not None or pos in marked:
                cited = sorted(marked.get(pos, ()), reverse=True)
                prior = list(dict.fromkeys([*cited, *reversed(self.recent)]))[:LOOKBACK]
                center = focus if focus is not None else draft_offsets.get(pos, 0)
                extra = self.history.find(text, center, replaced, prior)
                offsets = {str(p): cues.excerpt_start(len(dialogue[p]["content"]), draft_offsets[p])
                           for p in prior if p in draft_offsets}
                offsets[str(pos)] = cues.excerpt_start(len(text), split if split is not None else center)
                offsets.update({str(e["position"]): e["offset"] for e in extra})
                card = dict(position=pos, earlier=prior, following=[], source_cue=focus is not None,
                            draft=pos in marked, split=split, offsets=offsets,
                            alternatives=self.history.alternatives(text, prior, offsets),
                            further=[e["position"] for e in extra])
                self.cards.append(card)
            self.pending.append(card)
            self.recent.append(pos)
            self.history.add(pos, text)

    def report(self, audit):
        positions = {p for card in self.cards for p in card_positions(card)}
        totals = dict(dialogue=self.dialogue, cards=len(self.cards), positions=len(positions),
                      inline_cues=sum(c["split"] is not None for c in self.cards),
                      further=sum(len(c["further"]) for c in self.cards),
                      alternatives=sum(len(c["alternatives"]) for c in self.cards),
                      source_only=sum(not c["draft"] for c in self.cards),
                      dates=dict(Counter(f["kind"] for row in self.flags for f in row["dates"])))
        return dict(schema="echo-room-source-checks-v3", plan=audit["plan"], audit=trial.fingerprint(audit),
                    totals=totals, cards=self.cards, direct=sorted(map(list, self.direct)), flags=self.flags,
                    semantic_approval_granted=False)


def card_positions(card):
    return sorted({card["position"], *card["earlier"], *card["following"], *card.get("further", [])})


def _shown(card, point, *, alternate=False):
    key = str(point[0])
    start = card.get("offsets", {}).get(key, 0)
    if alternate:
        start = card.get("alternatives", {}).get(key, start)
    return len(point) == 5 and start <= point[3] and point[3] + point[4] <= start + cues.WIDTH


def compare(report, review):
    """Measure source-record coverage only. A neighbouring record is not a verified correction."""
    cards = {card["position"]: card for card in report["cards"]}
    nearby = {}
    for pos, card in cards.items():
        for p in card_positions(card):
            nearby.setdefault(p, set()).add(pos)
    direct = {tuple(pair) for pair in report["direct"]}
    paired = unpaired = cited = 0
    ranks = Counter()
    missed, context_only, inline, further, visible, second = [], [], [], [], [], []
    for i, case in enumerate(review["cases"]):
        if len(case["passages"]) != 2:
            unpaired += 1
            continue
        left, right = case["passages"]
        a, b = left[0], right[0]
        paired += 1
        cited += (a, b) in direct
        card = cards.get(b, {})
        choices = card.get("earlier", [])
        shared = nearby.get(a, set()) & nearby.get(b, set())
        if a != b and any(_shown(cards[p], left) and _shown(cards[p], right) for p in shared):
            visible.append(i)
        elif a != b and any(all(_shown(cards[p], point) or _shown(cards[p], point, alternate=True)
                                for point in (left, right)) for p in shared):
            second.append(i)
        if a != b and a in choices:
            ranks[str(choices.index(a) + 1)] += 1
        elif a != b and a in card.get("further", []):
            further.append(i)
        elif (a == b and card.get("split") is not None and _shown(card, left) and _shown(card, right)
              and left[3] + left[4] <= card["split"] <= right[3]):
            inline.append(i)
            visible.append(i)
        elif a != b and shared:
            context_only.append(dict(case=i, position=min(shared)))
        else:
            reason = "same_message" if a == b else ("no_cue" if b not in cards else "outside_shortlist")
            missed.append(dict(case=i, reason=reason))
    return dict(schema="echo-room-source-check-comparison-v3", report=trial.fingerprint(report),
                review=trial.fingerprint(review), paired=paired, unpaired=unpaired, direct=cited,
                in_shortlist=sum(ranks.values()), by_rank=dict(ranks), context_only=context_only, missed=missed,
                further=further, inline=inline, both_excerpts_visible=visible, with_alternate_only=second,
                semantic_approval_granted=False)
