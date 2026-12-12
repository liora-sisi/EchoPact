"""Small reading groups for checking who said what. Never assign a decision to a person."""
from __future__ import annotations

from contextlib import closing
from datetime import datetime
import re
import sqlite3

from backend.memory import linked_reply
from backend.memory.identity import IdentityError, filter_visible_records
from backend.memory.quote_window import body_start, starts_correction
from backend.memory.records_v1 import _connect_readonly, _content_phase, _quoted_wording_anchors
from backend.memory.reply_parts import MAX_MEMBERSHIPS, SECRET_MARKER, SOURCE_KINDS, process_record_kind
from backend.memory.reviewed_topics import BRANCH_ROWS
from backend.memory.summary_correction_cues import CLARIFY, QUOTED, locate, reply_replaces_preview
from .recall_packets import MAX_RECORD_ID_CHARS, _fits_brief, content_hash, json_bytes


MAX_TRACE_BYTES = 2_000
MAX_GROUPS = 3
MAX_REPLY_CHARS = 96
_ACTION = r"(?:提议|提出|提的|建议|主意|要求|交代|安排|拍板|决定|选的|定的|同意|说的|让[你我]|做的|写的|[取起][的哒]|[取起]名)"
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
_WITHDRAW = re.compile(r"^我(?:现在|刚才|刚刚|要|先|还是|决定)?(?:收回|撤回)")
_ACK = r"(?:(?:好(?:的|啦|呀|啊|吧)?|嗯+|行(?:吧|啊)?|可以)[，,。\s]*)?"
_ASSENT = re.compile(_ACK + r"那?就?(?:(?:按照?|照)你说的[来办做]?|听你的|这么办|这样办|我?同意|我赞成)[吧啦呀啊了]?")
_PASS = re.compile(_ACK + r"那?就?(?:交给你[啦了]?[，,。\s]*)?(?:你(?:自己|来)?(?:决定|定|安排|看着办)|由你决定)[吧啦呀啊]?|"
                   + _ACK + r"那?就?交给你[了啦吧]?")
_SHORT = re.compile(_ACK + r"[！!~～。]*")
# Naming oneself, using a name and later assigning credit are different acts.
# This is a wording cue, never a claim of priority or an alias binding.
_SELF_NAMING = re.compile(
    r"我给自己[取起](?:了?(?:一个|个)?(?:外号|绰号|昵称|小名|名字)|名)"
    r"[，,：:\s]*(?:就)?叫(?!谁|什么|啥|哪)[\u3400-\u9fffA-Za-z0-9]{1,16}(?<![吧呢])[。！!~～]*")
_NAME_REPORT = re.compile(
    r"(?:是|名字|绰号|昵称|外号|小名)[你我他她](?:当初|自己|给[我你他她]|给自己){0,2}"
    r"[取起][的哒][呀啊哦啦嘛]?(?=$|[，,。！？!?~～\s]|名字|绰号|昵称|外号|小名)")
_INITIATIVE = {"request", "proposal", "decision", "delegation", "self_naming"}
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

# An incoming turn and an archived reply have different "I"s. Only a
# speaker's own unquoted statement can support one of these attributions.
_PERSONAL_ACTION = re.compile(
    r"(?P<who>我们|你们|他们|她们|[我你他她谁])(?:之前|当初|当时|后来|自己|亲自|已经|曾经|先|曾){0,2}"
    r"(?P<action>提议|建议|决定|选定|定下|拍板|要求|同意|赞成|提出|安排)(?!不了|权)")
_JOKE = re.compile(r"开玩笑|闹着玩")
_POSSIBILITY = re.compile(
    r"如果|假如|假设|(?<!主)要是|也许|说不定|可能|希望|但愿|打算|准备把|计划把|想要|"
    r"要不|不如|没|(?:尚|还|从|并)?未(?:能|曾|[把做办换改])|并非|不曾|能否|是否|[？?]|(?:吗|么)[。！!]*$")
_INTENT = re.compile(r"讨论|商量|提议|建议|决定|安排|拍板|计划|准备把|提出|约好|打算|先把|等到|以后")
_COMPLETED = re.compile(r"已经|做完|办完|完成|落实了|办好了|做好了")
_PAST = re.compile(r"[了过][呀啊呢嘛吧啦哟哦~～\s]*$")


def action_claim(clause):
    """Recognize a claimed speaker before query tokenization drops pronouns."""
    return _PERSONAL_ACTION.search(re.sub(r"\s+", "", clause))


def needs_witness(text, quotes):
    """Check high-risk claims even where a short title would normally suffice."""
    if action_claim(text):
        return True
    # A past particle may describe today's surroundings, not the older event
    # ("我又路过展厅了，那两本相册…"). Require wording from that same clause.
    past = {c[i:i+3] for c in re.split(r"[，,。！？!?；;]", text) if _PAST.search(c)
            for i in range(len(c) - 2)}
    for q in quotes:
        body = q["text"]
        if (q.get("excerpt") or _POSSIBILITY.search(body) or _INTENT.search(body)
                or _JOKE.search(body) or _REVISE.search(body)):
            if _COMPLETED.search(text) or any(term in body for term in past):
                return True
    return False


def witnesses(clause, quote, *, remembering=False):
    """Yield (claim, source) pairs for a literal detail check, never for display.

    Bind the action and its object to one assertion. A conditional in another
    sentence need not veto an independent fact, but a comma must not sever a
    condition from its consequence. Do not infer a speaker from clipped words.
    """
    claim = action_claim(clause)
    body = quote["text"]
    if claim:
        expected = {"我": "user", "你": "assistant"}.get(claim["who"])
        if (not expected or quote.get("role") != expected or quote.get("excerpt")
                or _QUOTE.search(body) or _QUOTE.search(clause) or _REPORT.search(body)
                or _REVISE.search(body)):
            return
        compact = re.sub(r"\s+", "", clause)
        if len(_PERSONAL_ACTION.findall(compact)) != 1:
            return
        # No global pronoun substitution. Check only the matched predicate
        # after proving that the sender actually used it in the first person.
        direct = "我" + claim["action"]
        if (compact[:claim.start()] not in ("", "是", "当时", "当初")
                or re.search(r"[你我他她]", compact[claim.end():])):
            return
        clause = direct + compact[claim.end():]
    elif not (_COMPLETED.search(clause) or _PAST.search(clause)) or _POSSIBILITY.search(clause):
        yield clause, body
        return
    elif quote.get("excerpt") and (not remembering or _COMPLETED.search(clause)):
        # A fixed vector span may begin one character after a condition. Never
        # silently extend the permitted excerpt to prove a change of state.
        return
    if _JOKE.search(body):
        return

    for sentence in re.findall(r"[^。！？!?；;]+[。！？!?；;]*", body[body_start(body):]):
        sentence = sentence.strip()
        if _POSSIBILITY.search(sentence) or _REVISE.search(sentence):
            continue
        if claim:
            if not sentence.startswith(direct) or _PERSONAL_ACTION.search(sentence, len(direct)):
                continue
        # In "我又想起…了" the final particle can modify remembering. An
        # old proposal is still relevant, unless the turn claims completion.
        elif (_INTENT.search(sentence) and not _INTENT.search(clause)
              and (not remembering or _COMPLETED.search(clause))):
            continue
        yield clause, sentence


def wording(content):
    """Cues describe literal wording only. Avoid reading a quoted 'I' as the sender."""
    text = content[body_start(content):].strip()
    # A withdrawal can name the quoted words it is retracting. Never use
    # a first person inside that quotation as evidence of who withdrew it.
    if _WITHDRAW.match(text) and not re.search(r"[？?]|(?:吗|么)[。！!]*$", text):
        return "dispute_or_revision"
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
    if _REPORT.search(text) or _NAME_REPORT.search(text):
        return "reported_or_quoted"
    if re.search(r"[？?]|如果|假如|要是|是不是|(?:吗|么)[。！!]*$", text):
        return "question_or_condition"
    if text and text[0].isalnum() and _SHORT.fullmatch(text):
        return "acknowledgement"
    if _SELF_NAMING.fullmatch(text) and not _POSSIBILITY.search(text):
        return "self_naming"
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
    phase = row["phase"] if "phase" in row else _content_phase(row.get("source_kind"), row.get("source_ref"))
    if phase in (None, "final_answer"):
        return wording(row["content"])
    kind = process_record_kind(dict(row, phase=phase))
    return "display" if kind in ("elapsed_time", "activity_label") else "supporting_part"


def _exchange(conn, gateway, point, raw, *, from_response=False):
    """Check an entire reply, including display-only parts, before crossing to the next speaker."""
    rows = linked_reply.with_responses(conn, gateway, point, from_response=from_response)
    if not rows or any(not _eligible(dict(r, created_at=r["recorded_at"]), raw) for r in rows):
        return None
    group = [(r, _cue(r)) for r in rows]
    visible = [(r, label) for r, label in group if label != "display"]
    last = max(i for i, (r, _) in enumerate(visible) if r["role"] == "assistant")
    if visible[last][0]["phase"] != "final_answer":
        return None
    return visible[:last+1], visible[last+1:]


def _referenced_in(group):
    """Protect earlier words challenged or quoted in a subsequent response."""
    parts, required = [], set()
    for row, _ in group:
        if row["role"] == "assistant":
            parts.append(row)
        elif parts:
            text = row["content"]
            required.update(p["record_id"] for p in parts if reply_replaces_preview(p["content"], text))
            for phrase in _quoted_wording_anchors(text)[:4]:
                if len(phrase) < 3:
                    continue
                matches = [p["record_id"] for p in parts if phrase in p["content"]]
                if len(matches) == 1:
                    required.add(matches[0])
    return required


def _split_group(conn, gateway, row, cue, raw, asked):
    if (row.get("source_kind") not in SOURCE_KINDS or
            not asked and cue not in _INITIATIVE):
        return None
    point = dict(record_id=row["record_id"], expected_content_sha256=content_hash(row["content"]))
    if asked and row["role"] == "user":
        # A remembered reply may be the only search hit. Start at the prior
        # answer in that case, without treating a new answer as its cause.
        previous = _exchange(conn, gateway, point, raw, from_response=True)
        if previous:
            reply, following = previous
            response = cue in {"assent", "acknowledgement", "dispute_or_revision", "delegation"}
            if following and ((response and following[0][1] in _REPLIES) or _referenced_in(reply + following)):
                return reply + following
    exchange = _exchange(conn, gateway, point, raw)
    if not exchange:
        # In particular, a fork or long run of replies may hide a withdrawal
        # beyond the ordinary two neighbours. Do not present a partial yes.
        return [(row, cue)]
    reply, following = exchange
    if len(reply) < 3:
        return None
    # The next user turn may change the subject. Cross the boundary only for
    # a recognizable response to an initiative, never just because it is next.
    if following and (
            (following[0][1] in _REPLIES and (asked or any(label in _INITIATIVE for _, label in reply[1:])))
            or (row["role"] == "assistant" and row["record_id"] in _referenced_in(reply + following))):
        reply.extend(following)
    return reply


def _objections(anchor, reply, following, initiative):
    """Match the target first. Adjacency alone cannot overrule a named target."""
    first, first_cue = following[0]
    agreement = first_cue in {"acknowledgement", "assent", "delegation"}
    related = []
    for i, (row, cue) in enumerate(following):
        body = row["content"]
        plain = body[body_start(body):].strip()
        replaced = reply_replaces_preview(anchor["content"], body)
        # A later sentence can quote the replacement instead of the target.
        opening = re.split(r"[。！？!?；;]", plain, maxsplit=1)[0]
        terms = set(_quoted_wording_anchors(opening))
        terms.update(m[1] for m in QUOTED.finditer(opening))
        cited = any(len(word) >= 2 and word in anchor["content"] for word in terms)
        cites_agreement = i and agreement and any(word in first["content"] for word in terms)
        if terms and not (replaced or cited or cites_agreement):
            continue
        own = anchor["role"] == "user" and not i
        retracts = (own and cue == "dispute_or_revision" and
                    (_WITHDRAW.match(plain) or plain.startswith("我") and CLARIFY.match(plain)))
        if retracts and not cited and any(label != "acknowledgement" for _, label in reply):
            return None  # The answer may have introduced another statement.
        direct = own and not reply and starts_correction(body)
        responds = (initiative and not i) or (i and agreement)
        if starts_correction(body) and not (direct or cited or replaced or retracts):
            if own or not responds:
                return None  # A bare objection could address either speaker.
        if replaced or retracts or direct or (cue == "dispute_or_revision" and (cited or responds)):
            if i and agreement:
                related.append(first)
            related.append(row)
    return related


def disputed_reply(gateway, quote):
    """None permits a quote, [] withholds it, a list links the disputed words.

    Either speaker can be the source of an obsolete statement. An intervening
    assistant reply, even a long one, is not proof the user stood by it.
    """
    if quote.get("source") not in SOURCE_KINDS:
        return None
    with closing(_connect_readonly(gateway.db_path)) as conn:
        conn.execute("BEGIN")
        rows = linked_reply.response_window(conn, gateway, quote["expand"])
    if (not rows or rows[0]["role"] != quote["role"]
            or any(not _eligible(dict(r, created_at=r["recorded_at"]), {}) for r in rows)):
        return []  # A gap, split history or inaccessible response might conceal a correction.
    anchor = rows[0]
    if quote.get("excerpt") and (locate(anchor["content"], anchor["role"])[0] is not None
                                 or _cue(anchor) == "dispute_or_revision"):
        return []  # A partial hit may omit the correction in this very message.
    after = next((i for i, r in enumerate(rows[1:], 1) if r["role"] == "user"), len(rows))
    reply = [(r, cue) for r in rows[1:after] if (cue := _cue(r)) != "display"]
    following = [(r, _cue(r)) for r in rows[after:]]
    if reply and reply[-1][0]["phase"] != "final_answer":
        return []
    initiative = wording(quote["text"]) in _INITIATIVE
    if initiative and _cue(anchor) not in _INITIATIVE:
        return []  # The excerpt may have cut the speaker's quotation or condition.
    changes = [r for r, label in reply if r["phase"] == "final_answer" and (
        reply_replaces_preview(anchor["content"], r["content"])
        or (anchor["role"] == "assistant" and label == "dispute_or_revision"
            and (initiative or starts_correction(r["content"]))))]
    if following:
        related = _objections(anchor, reply, following, initiative)
        if related is None:
            return []
        changes.extend(related)
    if not changes:
        return None
    if len(changes) > 2:
        return []
    return [dict(role=r["role"], expand=dict(record_id=r["record_id"],
                                             expected_content_sha256=r["expected_content_sha256"]))
            for r in [anchor, *changes]]


def unresolved_reply(gateway, quotes):
    """A correction must follow the original, in full, in the same group."""
    for start, quote in enumerate(quotes):
        required = disputed_reply(gateway, quote)
        if required is None:
            continue
        group = quotes[start:start + len(required)]
        if not required or len(group) != len(required) or any(
                q["excerpt"] or q["source"] != quote["source"] or q["role"] != p["role"]
                or any(q["expand"][key] != value for key, value in p["expand"].items())
                for q, p in zip(group, required, strict=True)):
            return quote, required
    return None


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


def _choices(group, primary, *, linked):
    """Full to compact. Only fold parts reachable by expanding the same turn."""
    full = [_point(r, cue, primary) for r, cue in group]
    links = [{k: v for k, v in p.items() if k != "preview"} for p in full]
    yield full
    if links != full:
        yield links
    if not linked or sum(p["role"] == "assistant" for p in links) < 2:
        return
    required = primary | _referenced_in(group)
    spoken = [p for p in links if p["cue"] != "supporting_part" or p["expand"]["record_id"] in required]
    if len(spoken) < len(links):
        yield spoken
    # The initial prompt and other parts of the assistant reply can be opened
    # via same_turn. Never trim a response or hide an explicit change of mind.
    essential = [p for i, p in enumerate(spoken)
                 if p["expand"]["record_id"] in required or p["cue"] in _INITIATIVE | _REPLIES
                 or (i and p["role"] == "user")]
    if len(essential) < len(spoken) and any(p["role"] == "assistant" for p in essential):
        yield essential


def _pack(trace, packet, options):
    """Reserve whole exchanges first, then spend the spare bytes in ranking order."""
    groups = [variants[-1] for variants in options]

    def fits():
        result = dict(trace, groups=groups)
        return json_bytes(result) <= MAX_TRACE_BYTES and (
            packet.get("detail") != "brief" or _fits_brief({**packet, "speaker_trace": result}))

    if not fits():
        return None
    for i, variants in enumerate(options):
        for candidate in variants:
            groups[i] = candidate
            if fits():
                break
    return groups


def add_speaker_trace(packet, raw, query, gateway):
    """Use only already visible records. Keep the normal hits, ranking and corrections intact."""
    primary = {m["record_id"] for m in packet.get("memories", ())}
    if not primary or packet.get("metadata_incomplete") or packet.get("query_clarification"):
        return
    asked = bool(_WHO.search(query) or _NAME_REPORT.search(query))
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
                 notice="role 只标发言人。组内按原文顺序，邻近未必有关。展开看同轮、引用、提议、同意、决定、执行和改口。转述、同意和折叠片段不能单独证明归属。",
                 groups=[])
    seen, options = set(), []
    try:
        with closing(_connect_readonly(gateway.db_path)) as conn:
            conn.execute("BEGIN")
            # Reserve space for first-person wording before spending it on retellings.
            # This is a reading order only. The underlying hit list stays untouched.
            for row, cue in sorted(candidates, key=lambda pair: pair[1] not in _INITIATIVE):
                if row["record_id"] in seen:
                    continue
                group = _split_group(conn, gateway, row, cue, raw, asked)
                linked = group is not None and len(group) > 1
                if group is None:
                    group = _group(conn, gateway.agent_id, row, cue, raw, asked, seen)
                if any(r["record_id"] in seen for r, _ in group):
                    continue
                versions = list(_choices(group, primary, linked=linked))
                groups = _pack(trace, packet, [*options, versions])
                if not groups:
                    continue
                options.append(versions)
                trace["groups"] = groups
                seen.update(r["record_id"] for r, _ in group)
                if len(trace["groups"]) == MAX_GROUPS:
                    break
    except (IdentityError, sqlite3.Error):
        return
    if trace["groups"]:
        packet["speaker_trace"] = trace
