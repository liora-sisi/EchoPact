"""Choose a first reading pass. A quiet window is still an unreviewed draft."""
from __future__ import annotations

from collections import Counter, defaultdict
import re

from . import summary_review_assist as checks
from . import summary_window_trial as trial
from .caretaker_summary import SummaryError
from .quote_window import MESSAGE_CLOCK
from .summary_correction_cues import QUOTED, WIDTH, excerpt_start


SCHEMA = "echo-local-review-sweep-v1"
BAND = 20
# Only a whole official activity badge qualifies. This classification is for
# reading order only. It never changes a frozen prompt or waives a citation.
_TOOL = re.compile(
    r"ran (?:[0-9]{1,3} )?commands?|searched the web|explored files|"
    r"used (?:Library|GitHub|Notion|Personal Context|Echo Pact(?: Private MCP)?)", re.ASCII | re.I)
_TITLE = re.compile(r"《([^《》\n]{1,48})》")


def _badge(record):
    if (record["role"] != "assistant" or record["phase"] != "thoughts"
            or record["source_kind"] != "chatgpt-official-export-v1"):
        return False
    text = record["content"].strip().replace("\u2068", "").replace("\u2069", "")
    if text.startswith("获取了") and trial.CLOCK_LOOKUP.fullmatch("获取" + text[3:]):
        return True
    entries = re.split("[、和]", text)
    return 1 <= len(entries) <= 6 and all(_TOOL.fullmatch(item) for item in entries)


def _other_speaker(fact, spans, sources, positions):
    """Find contradictory attribution clues, never transfer a quote between speakers."""
    history = fact["supersedes"]
    if not history:
        return
    old = {spans[s]["record_id"] for s in history["evidence_ids"]}
    new = {spans[s]["record_id"] for s in fact["evidence_ids"]} - old
    roles = {sources[r]["role"] for r in old}
    if (not new or len(roles) != 1 or not roles <= {"assistant", "user"}
            or any(trial.process_record_kind(sources[r]) for r in old)):
        return
    before = min(positions[r] for r in new)
    words = sorted(set(_TITLE.findall(history["text"]) + QUOTED.findall(history["text"])))
    for word in words:
        if not word.strip() or any(word in sources[r]["content"] for r in old):
            continue
        for rid, record in sources.items():
            if (positions[rid] >= before or record["role"] in roles or record["role"] not in ("user", "assistant")
                    or trial.process_record_kind(record)):
                continue
            offset = record["content"].find(word)
            if offset >= 0:
                yield dict(position=positions[rid], offset=excerpt_start(len(record["content"]), offset),
                           cited=sorted(positions[r] for r in old))


class Sweep(checks.SourceChecks):
    """Use the same checked records for the source cards, first draft and blind spots."""

    def __init__(self):
        super().__init__()
        self.starts = {}
        self.findings = defaultdict(list)
        self.badges = set()
        self.awaiting_dialogue = []
        self.pointers = {}

    def observe(self, window, row, audit, diagnostics):
        super().observe(window, row, audit, diagnostics)
        manifest, records, prepared = window
        start = row["start"]
        links = manifest["links"]
        sources = {r["record_id"]: r for r in records}
        positions = {key: link["position"] for key, link in links.items()}
        for key, pos in positions.items():
            self.starts[pos] = start
            self.pointers[pos] = dict(record_id=links[key]["record_id"], expected_content_sha256=links[key]["sha256"],
                                      offset=0, length=min(WIDTH, len(sources[key]["content"])))

        if audit is not None:
            gaps = diagnostics["uncited_records"]
            if gaps and all(_badge(sources[rid]) for rid in gaps):
                self.badges.add(start)
            spans = prepared["catalog"]
            # One cited paragraph cannot vouch for an uncited part of the same message.
            for sid in audit["review"]["uncited_spans"]:
                span = spans[sid]
                rid = span["record_id"]
                if (rid not in audit["review"]["uncited_records"] and trial.process_record_kind(sources[rid]) is None
                        and any(ch.isalnum() for ch in span["quote"]) and not MESSAGE_CLOCK.fullmatch(span["quote"])):
                    self.findings[start].append(dict(kind="partial_dialogue", position=positions[rid],
                                                     offset=span["start"], length=span["end"] - span["start"]))

            for event in audit["draft"]["events"]:
                for i, fact in enumerate(event["facts"], 1):
                    item = f"{event['event_id']}.f{i}"
                    for clue in _other_speaker(fact, spans, sources, positions):
                        self.findings[start].append(dict(kind="check_speaker", item=item, **clue))
                    ids = {spans[sid]["record_id"] for sid in fact["evidence_ids"]}
                    if (fact["event_status"] != "happened" or not ids
                            or not all(trial.process_record_kind(sources[key]) for key in ids)):
                        continue
                    finding = dict(kind="process_only_outcome", item=item,
                                   positions=sorted(positions[key] for key in ids), next_dialogue=None)
                    self.findings[start].append(finding)
                    self.awaiting_dialogue.append(finding)

        # An adjacent statement may contradict or confirm the activity. It is
        # only a reading pointer, never automatically added to the citation.
        for record in records:
            pos = positions[record["record_id"]]
            if record["role"] in ("user", "assistant") and trial.process_record_kind(record) is None:
                for finding in self.awaiting_dialogue:
                    if finding["positions"][-1] < pos:
                        finding["next_dialogue"] = pos
            self.awaiting_dialogue = [f for f in self.awaiting_dialogue
                                      if f["next_dialogue"] is None and pos - f["positions"][-1] < trial.MAX_WINDOW_RECORDS]

    def build(self, queue, report, *, rotation=0):
        """Keep each pending group intact, including any previously reviewed context."""
        if (queue["plan"] != report["plan"] or queue["audit"] != report["audit"]
                or type(rotation) is not int or rotation < 0):
            raise SummaryError("review_sweep_mismatch")
        card_positions = defaultdict(list)
        for card in report["cards"]:
            pos = card["position"]
            card_positions[self.starts[pos]].append(pos)
        dates = {row["start"]: [d["kind"] for d in row["dates"]] for row in report["flags"] if row["dates"]}
        order = {start: i for i, start in enumerate(dict.fromkeys(self.starts.values()))}
        focus, pools = [], defaultdict(list)
        for group in queue["groups"]:
            windows = group["windows"]
            starts = [w["start"] for w in windows]
            reasons = set()
            details = []
            for w in windows:
                start = w["start"]
                reasons.update(set(w["reasons"]) - {"ordinary_review"})
                points = card_positions.get(start, [])
                if points:
                    reasons.add("check_correction")
                if start in dates:
                    reasons.add("check_date")
                findings = self.findings.get(start, [])
                reasons.update(f["kind"] for f in findings)
                if points or findings or start in dates:
                    details.append(dict(start=start, cards=points, dates=dates.get(start, []), findings=findings))
            item = dict(starts=starts, reviewed_context=group["reviewed_context"], reasons=sorted(reasons),
                        details=details)
            if reasons == {"process_gap"} and all(start in self.badges for start in starts):
                item["pool"] = "display_only"
            elif not reasons:
                item["pool"] = "ordinary"
            else:
                focus.append(item)
                continue
            item["band"] = order[starts[0]] // BAND
            pools[item["band"], item["pool"]].append(item)

        # Each chronological band has its own controls. Reruns are stable;
        # rotating a frozen pool visits all of it before repeating any item.
        sample, deferred = [], []
        for _, candidates in sorted(pools.items()):
            candidates.sort(key=lambda item: trial.fingerprint([SCHEMA, queue["plan"], item["starts"]]))
            pick = rotation % len(candidates)
            sample.append(candidates[pick])
            deferred.extend(item for i, item in enumerate(candidates) if i != pick)
        lanes = dict(focus=focus, sample=sample, deferred=deferred)
        counts = {k: sum(len(item["starts"]) for item in items) for k, items in lanes.items()}
        pending = [s for items in lanes.values() for item in items for s in item["starts"]]
        credited = [w["start"] for w in queue["reviewed"]]
        if (len(pending) != queue["totals"]["remaining_windows"]
                or sorted(pending + credited) != sorted(order)):
            raise SummaryError("review_sweep_coverage_changed")
        totals = dict(windows=len(order), reviewed=len(credited), pending=len(pending), **counts,
                      first_read=counts["focus"] + counts["sample"],
                      reasons_by_group=dict(Counter(k for item in focus for k in item["reasons"])),
                      sample_by_pool=dict(Counter(item["pool"] for item in sample)))
        return dict(schema=SCHEMA, plan=queue["plan"], audit=queue["audit"], queue=trial.fingerprint(queue),
                    checks=trial.fingerprint(report), band_size=BAND, rotation=rotation, totals=totals,
                    **lanes, semantic_approval_granted=False)

    def evidence(self, result, start):
        """Resolve only the selected group's new findings, never the body of any message."""
        group = next((g for g in result["focus"] if start in g["starts"]), None)
        if group is None:
            raise SummaryError("review_focus_not_found")
        points, linked = [], defaultdict(list)
        for detail in group["details"]:
            for finding in detail["findings"]:
                ref = dict(start=detail["start"], item=finding.get("item"))
                if finding["kind"] == "partial_dialogue":
                    pos = finding["position"]
                    exact = dict(self.pointers[pos], offset=finding["offset"], length=finding["length"])
                    points.append(dict(kind=finding["kind"], position=pos, expand=exact))
                elif finding["kind"] == "check_speaker":
                    for pos in finding["cited"]:
                        linked["cited_history", pos].append(ref)
                    pos = finding["position"]
                    points.append(dict(kind="other_speaker", items=[ref], position=pos,
                                       expand=dict(self.pointers[pos], offset=finding["offset"])))
                elif finding["kind"] == "process_only_outcome":
                    for pos in finding["positions"]:
                        linked[finding["kind"], pos].append(ref)
                    pos = finding["next_dialogue"]
                    if pos is not None:
                        linked["next_dialogue", pos].append(ref)
        for (kind, pos), refs in linked.items():
            points.append(dict(kind=kind, items=refs, position=pos, expand=self.pointers[pos]))
        return dict(group=group, points=points)
