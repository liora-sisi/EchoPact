"""Small reading groups for checking who said what. Never assign a decision to a person."""
from __future__ import annotations

from contextlib import closing
from datetime import datetime
import re
import sqlite3

from backend.memory.identity import IdentityError, filter_visible_records
from backend.memory.quote_window import body_start, starts_correction
from backend.memory.records_v1 import _connect_readonly, _content_phase
from backend.memory.reply_parts import MAX_MEMBERSHIPS, SECRET_MARKER, process_record_kind
from backend.memory.reviewed_topics import BRANCH_ROWS
from backend.memory.summary_correction_cues import CLARIFY
from .recall_packets import MAX_RECORD_ID_CHARS, _fits_brief, content_hash, json_bytes


MAX_TRACE_BYTES = 2_000
MAX_GROUPS = 3
MAX_REPLY_CHARS = 96
_ACTION = r"(?:提议|提出|提的|建议|主意|要求|交代|安排|拍板|决定|选的|定的|同意|说的|让[你我]|做的|写的|取的)"
_WHO = re.compile(r"(?:谁|是[你我]|我还是你|你还是我).{0,10}" + _ACTION + "|" + _ACTION + r".{0,8}谁")
_ATTRIBUTED = re.compile(r"[你我他她](?:之前|当初|当时|先|自己|让我|让你|给我|给你){0,2}" + _ACTION)
_QUOTE = re.compile(
    r'[“”「」『』"‘’]|(?:^|\n)[ \t]*(?:>|~~~|```|(?:[*#-]+[ \t]*)?(?:user|assistant|用户|助手)[ \t]*[:：])'
    r"|转述|转发|转给|原话|引用|留言", re.I,
)
_REPORT = re.compile(
    r"[他她你](?:当时|之前|以前|曾经|先|自己|刚刚)?"
    r"(?:说|建议|提议|决定|安排|要求|交代|让我|提的)|(?:说|写道|建议|回复|提议)[：:]",
    re.I,
)
_REVISE = re.compile(r"收回|撤回|取消|否决|反对|不同意|不答应|并非|不是我|没(?:有)?(?:说|让|提|同意|决定)")
_ACK = r"(?:(?:好(?:的|啦|呀|啊|吧)?|嗯+|行(?:吧|啊)?|可以)[，,。\s]*)?"
_ASSENT = re.compile(_ACK + r"那?就?(?:(?:按照?|照)你说的[来办做]?|听你的|这么办|这样办|我?同意|我赞成)[吧啦呀啊了]?")
_PASS = re.compile(_ACK + r"那?就?(?:交给你[啦了]?[，,。\s]*)?(?:你(?:自己|来)?(?:决定|定|安排|看着办)|由你决定)[吧啦呀啊]?|"
                   + _ACK + r"那?就?交给你[了啦吧]?")
_SHORT = re.compile(_ACK + r"[！!~～。]*")
_INITIATIVE = {"request", "proposal", "decision", "delegation"}
_REPLIES = {"assent", "delegation", "acknowledgement", "dispute_or_revision",
            "decision", "intention_to_act", "completion_report"}
_FIRST = (
    ("request", re.compile(r"我(?:要求|希望你|想请你)|麻烦你")),
    ("proposal", re.compile(r"我(?:提议|建议)|不如|要不(?:然)?(?:咱们|我们|先)")),
    ("decision", re.compile(r"我(?:决定|选定|定下|拍板)(?!不了|的|权)")),
    ("intention_to_act", re.compile(r"我(?:来|负责)(?:做|弄|改|写|处理|安排|执行|落实)")),
    ("completion_report", re.compile(
        r"我(?:这边)?(?:已经|刚刚|刚)?(?:把[^，。！？\n]{1,24})?(?:[换写做改办弄装修]好了|做完了|完成了|办完了)")),
)


def wording(content):
    """Cues describe literal wording only. Avoid reading a quoted 'I' as the sender."""
    text = content[body_start(content):].strip()
    if _QUOTE.search(text):
        return "reported_or_quoted"
    if starts_correction(content) or CLARIFY.search(text) or _REVISE.search(text):
        return "dispute_or_revision"
    # "按你说的办" and "你自己决定吧" are replies, "你说的 / 你自己决定的" are reports.
    plain = text.rstrip("。！!~～ ")
    if _ASSENT.fullmatch(plain):
        return "assent"
    if _PASS.fullmatch(plain):
        return "delegation"
    if _REPORT.search(text):
        return "reported_or_quoted"
    if re.search(r"[？?]|如果|假如|要是|是不是|(?:吗|么)[。！!]*$", text):
        return "question_or_condition"
    if text and text[0].isalnum() and _SHORT.fullmatch(text):
        return "acknowledgement"
    return next((name for name, pattern in _FIRST if pattern.match(text)), "other")


def _eligible(row, raw):
    rid, content = row.get("record_id"), row.get("content")
    if (row.get("role") not in ("user", "assistant") or row.get("conflict_group_id")
            or not isinstance(rid, str) or not 0 < len(rid) <= MAX_RECORD_ID_CHARS or json_bytes(rid) > 512
            or not isinstance(content, str) or len(content) > 32_000
            or not content.strip() or SECRET_MARKER.search(content)):
        return False
    bounds = raw.get("record_time_filter") or {}
    cutoff = (raw.get("coverage") or {}).get("requested_as_of")
    try:
        stamp = datetime.fromisoformat(row["created_at"].replace("Z", "+00:00"))
        if stamp.tzinfo is None or cutoff and stamp > datetime.fromisoformat(cutoff.replace("Z", "+00:00")):
            return False
        if bounds.get("applied"):
            start, end = (datetime.fromisoformat(bounds[k].replace("Z", "+00:00"))
                          for k in ("created_at_start", "created_at_end_exclusive"))
            return start <= stamp < end
        return True
    except (KeyError, TypeError, ValueError, AttributeError):
        return False


def _same_path(conn, agent, anchor, group):
    """A shared prefix must have this exact exchange on every path, with no tied positions."""
    places = anchor.get("branch_memberships") or ()
    if not 1 <= len(places) <= MAX_MEMBERSHIPS:
        return False
    expected = [(r["record_id"], r["role"], content_hash(r["content"])) for r, _ in group]
    offset = next(i for i, (r, _) in enumerate(group) if r is anchor)
    size = len(group)
    for place in places:
        pos = place.get("position")
        if type(pos) is not int:
            return False
        start = pos - offset
        rows = conn.execute("SELECT b.position,r.id,r.record_id,r.role,r.content_sha256 " + BRANCH_ROWS
                            + " AND b.position BETWEEN ? AND ? ORDER BY b.position LIMIT ?",
                            (place["branch_id"], anchor["conversation_id"], anchor["source_kind"],
                             start, start + size - 1, size + 1)).fetchall()
        if len(rows) != size or any(r[0] != start + i or r[2:] != expected[i] for i, r in enumerate(rows)):
            return False
    # Every branch resolved the same record IDs. Recheck access once in this snapshot.
    return len(filter_visible_records(conn, agent, [r[1] for r in rows])) == size


def _cue(row):
    phase = _content_phase(row.get("source_kind"), row.get("source_ref"))
    if phase in (None, "final_answer"):
        return wording(row["content"])
    kind = process_record_kind(dict(row, phase=phase))
    return "display" if kind in ("elapsed_time", "activity_label") else "supporting_part"


def _neighbours(anchor, raw):
    places = {p["branch_id"]: p["position"] for p in anchor.get("branch_memberships") or ()
              if type(p.get("position")) is int}
    nearby = {}
    for row in anchor.get("conversation_context") or ():
        if any(not anchor.get(k) or anchor[k] != row.get(k) for k in ("conversation_id", "source_kind")):
            continue
        for place in row.get("branch_memberships") or ():
            branch, pos = place.get("branch_id"), place.get("position")
            if branch in places and type(pos) is int:
                step = pos - places[branch]
                if step in (-1, 1, 2) and _eligible(row, raw):
                    nearby[step] = row, _cue(row)
    return nearby


def _group(conn, agent, row, cue, raw, asked, seen):
    """When attribution is at issue, read across a speaker change even without a cue."""
    group = [(row, cue)]
    near = _neighbours(row, raw)
    if -1 in near:
        previous, label = near[-1]
        if previous["record_id"] not in seen and (
                (asked and previous["role"] != row["role"] and label not in ("supporting_part", "display"))
                or (cue not in ("reported_or_quoted", "question_or_condition")
                    and (label in _INITIATIVE or label == "assent"))):
            group.insert(0, near[-1])
    for step in (1, 2):
        if step not in near:
            break
        follow, label = near[step]
        # Never step past an actual message to reach the next speaker. A display
        # label must pass the same path, visibility and time checks as a message.
        if step == 1 and label == "display" and 2 in near:
            group.append(near[step])
            continue
        first_reply = step == 1 or group[-1][1] == "display"
        changed = follow["role"] != row["role"]
        if label in ("supporting_part", "display") or follow["record_id"] in seen:
            break
        across = changed and (asked or cue in _INITIATIVE)
        if label not in _REPLIES and not (first_reply and (across or cue == "supporting_part")):
            break
        group.append(near[step])
    if group[-1][1] == "display":
        group.pop()
    if len(group) > 1 and not _same_path(conn, agent, row, group):
        return [(row, cue)]
    return [(r, label) for r, label in group if label != "display"]


def _point(row, cue, primary):
    rid, text = row["record_id"], row["content"]
    p = dict(role=row["role"], cue=cue, expand=dict(record_id=rid, expected_content_sha256=content_hash(text)))
    # Never turn a partial reply (e.g. "好呀 ... 不对") into an apparent endorsement.
    if rid not in primary and len(text) <= MAX_REPLY_CHARS and (cue in _INITIATIVE or cue in _REPLIES):
        p["preview"] = text
    return p


def add_speaker_trace(packet, raw, query, gateway):
    """Use only already visible records. Keep the normal hits, ranking and corrections intact."""
    primary = {m["record_id"] for m in packet.get("memories", ())}
    if not primary or packet.get("metadata_incomplete") or packet.get("query_clarification"):
        return
    asked = bool(_WHO.search(query))
    candidates = []
    for row in raw["memories"]:
        if row["record_id"] not in primary or not _eligible(row, raw):
            continue
        cue = _cue(row)
        if cue == "display":
            continue
        if asked or cue in _INITIATIVE or (
                cue == "reported_or_quoted" and _ATTRIBUTED.search(row["content"][:160])):
            candidates.append((row, cue))
    if not candidates:
        return
    trace = dict(attribution_confirmed=False, exhaustive=False,
                 notice="role 只标发言人。组内按原文顺序，邻近未必有关。核对引用、提议、赞同、决定、执行和改口。转述、点头和折叠片段不能单独证明归属。",
                 groups=[])
    seen = set()
    try:
        with closing(_connect_readonly(gateway.db_path)) as conn:
            conn.execute("BEGIN")
            # Reserve space for first-person wording before spending it on retellings.
            # This is a reading order only. The underlying hit list stays untouched.
            for row, cue in sorted(candidates, key=lambda pair: pair[1] not in _INITIATIVE):
                if row["record_id"] in seen:
                    continue
                group = _group(conn, gateway.agent_id, row, cue, raw, asked, seen)
                points = [_point(r, label, primary) for r, label in group]
                trace["groups"].append(points)
                if json_bytes(trace) > MAX_TRACE_BYTES or (
                        packet.get("detail") == "brief" and not _fits_brief({**packet, "speaker_trace": trace})):
                    trace["groups"].pop()
                    continue
                seen.update(r["record_id"] for r, _ in group)
                if len(trace["groups"]) == MAX_GROUPS:
                    break
    except (IdentityError, sqlite3.Error):
        return
    if trace["groups"]:
        packet["speaker_trace"] = trace
