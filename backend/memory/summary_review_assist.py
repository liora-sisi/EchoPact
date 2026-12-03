"""Offline review candidates, derived from first drafts and dialogue only.

Keep source positions, not chat text. The reviewed answer key is read separately
after the candidate list has been built. No result here authorizes publication.
"""
from __future__ import annotations

from collections import Counter, deque
from datetime import datetime, timedelta, timezone
import re

from . import summary_window_trial as trial
from .caretaker_summary import SummaryError
from .caretaker_summary_v2 import _explicit_dates
from .quote_window import MESSAGE_CLOCK, body_start, starts_correction
from .summary_faithfulness import referenced_dates


# These are reading cues, never verdicts. Prefer a short look back over
# classifying an arbitrary negation in a long conversation as a correction.
CLARIFY = re.compile(
    r"(?:我|你|刚才|刚刚|这里|前面)(?:刚才|刚刚|好像|可能|又|自己|给)?"
    r"(?:记错|说错|写错|打错|看错|听错|弄错|搞错|认错|理解错|说反|弄反|搞反|口误|收回)"
    r"|(?:更正|纠正|改口)(?:一下|刚才|前面)|(?:原来|刚才|前面)说的.{0,12}不对")
LOOKBACK = 3
LOOKAHEAD = 2
CHENGDU = timezone(timedelta(hours=8))


def _clock_kind(mentioned, missing, cited, dates):
    """A message clock can explain a warning, never establish the date of an event."""
    if not missing or not mentioned.isdisjoint(dates):
        return "check_date_source"
    clocks, recorded, rollovers = set(), set(), set()
    for row in cited:
        local_labels = set()
        for line in row["content"].splitlines():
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
        flags.append(dict(kind=kind, event=error.get("event_id"), index=error["uncertainty_index"], refs=refs))
    return flags


class SourceChecks:
    """One chronological pass. Only keep positions, not the full room's text."""

    def __init__(self):
        self.recent = deque(maxlen=LOOKBACK)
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

        marked = {}
        if audit is not None:
            draft = audit["draft"]
            flags = _date_flags(draft, prepared, records, diagnostics)
            if row["issues"] or flags:
                self.flags.append(dict(start=start, issues=row["issues"], dates=flags))
            for event in draft["events"]:
                for fact in event["facts"]:
                    if fact["statement_role"] != "correction":
                        continue
                    old = positions((fact["supersedes"] or {}).get("evidence_ids", []))
                    current = positions(fact["evidence_ids"])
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
            offset = body_start(text)
            cue = starts_correction(text) or bool(CLARIFY.search(text[offset:offset + 120]))
            card = None
            if cue or pos in marked:
                cited = sorted(marked.get(pos, ()), reverse=True)
                prior = list(dict.fromkeys([*cited, *reversed(self.recent)]))[:LOOKBACK]
                card = dict(position=pos, earlier=prior, following=[], source_cue=cue, draft=pos in marked)
                self.cards.append(card)
            self.pending.append(card)
            self.recent.append(pos)

    def report(self, audit):
        positions = {p for card in self.cards for p in (card["position"], *card["earlier"], *card["following"])}
        totals = dict(dialogue=self.dialogue, cards=len(self.cards), positions=len(positions),
                      source_only=sum(not c["draft"] for c in self.cards),
                      dates=dict(Counter(f["kind"] for row in self.flags for f in row["dates"])))
        return dict(schema="echo-room-source-checks-v2", plan=audit["plan"], audit=trial.fingerprint(audit),
                    totals=totals, cards=self.cards, direct=sorted(map(list, self.direct)), flags=self.flags,
                    semantic_approval_granted=False)


def compare(report, review):
    """Measure source-record coverage only. A neighbouring record is not a verified correction."""
    cards = {card["position"]: card for card in report["cards"]}
    nearby = {}
    for pos, card in cards.items():
        for p in [pos, *card["earlier"], *card["following"]]:
            nearby.setdefault(p, set()).add(pos)
    direct = {tuple(pair) for pair in report["direct"]}
    paired = unpaired = cited = 0
    ranks = Counter()
    missed, context_only = [], []
    for i, case in enumerate(review["cases"]):
        if len(case["passages"]) != 2:
            unpaired += 1
            continue
        a, b = [p[0] for p in case["passages"]]
        paired += 1
        cited += (a, b) in direct
        choices = cards.get(b, {}).get("earlier", [])
        if a != b and a in choices:
            ranks[str(choices.index(a) + 1)] += 1
        elif a != b and (shared := nearby.get(a, set()) & nearby.get(b, set())):
            context_only.append(dict(case=i, position=min(shared)))
        else:
            reason = "same_message" if a == b else ("no_cue" if b not in cards else "outside_shortlist")
            missed.append(dict(case=i, reason=reason))
    return dict(schema="echo-room-source-check-comparison-v2", report=trial.fingerprint(report),
                review=trial.fingerprint(review), paired=paired, unpaired=unpaired, direct=cited,
                in_shortlist=sum(ranks.values()), by_rank=dict(ranks), context_only=context_only, missed=missed,
                semantic_approval_granted=False)
