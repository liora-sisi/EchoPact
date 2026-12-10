"""Read a consecutive, permission-checked window into a separate local trial.

Only the selector, fingerprints, the first author response and its review are
persisted. Every preview reopens the original under the currently bound identity.
"""
from __future__ import annotations

from contextlib import closing, contextmanager, nullcontext
from copy import deepcopy
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile

from . import summary_event_author_v2 as evidence_author
from . import summary_event_author_v4 as date_author
from . import summary_event_author_v5 as author
from . import summary_event_booklet as book
from . import summary_sparse as sparse
from . import summary_speaker
from . import summary_redaction
from .caretaker_summary import SummaryError
from .caretaker_summary_v2 import _explicit_dates
from .identity import IdentityError, can_read_record
from .quote_window import MESSAGE_CLOCK
from .records_v1 import _connect_readonly, _content_phase
from .reviewed_topics import BRANCH_ROWS, branch_fingerprint, ends_turn
from .summary_reading_card import compact, fingerprint

FIRST_EDITION = "private-contiguous-event-trial-v1"
BODY_DATES_EDITION = "private-contiguous-event-trial-v2"
CLOCKS_EDITION = "private-contiguous-event-trial-v3"
DISPLAY_EDITION = "private-contiguous-event-trial-v4"
NOTES_EDITION = "private-contiguous-event-trial-v5"
CUTOFF_EDITION = "private-contiguous-event-trial-v6"
TURN_EDITION = "private-contiguous-event-trial-v7"
TABLE_EDITION = "private-contiguous-event-trial-v8"
EDITION = sparse.EDITION
TURN_EDITIONS = (TURN_EDITION, TABLE_EDITION, *sparse.EDITIONS)
BRIEF_EDITIONS = (TABLE_EDITION, *sparse.EDITIONS)
NOTES_EDITIONS = {NOTES_EDITION, CUTOFF_EDITION, *TURN_EDITIONS}
FIRST_JOINED_EDITION = "private-contiguous-event-trial-joined-v1"
JOINED_EDITION = "private-contiguous-event-trial-joined-v2"
JOINED_EDITIONS = {FIRST_JOINED_EDITION, JOINED_EDITION}
MAX_WINDOW_RECORDS = 8
MAX_TURN_RECORDS = MAX_WINDOW_RECORDS + 2
MAX_SINGLE_REPLY_RECORDS = 64
MAX_JOINED_WINDOWS = 3
SOURCE_KINDS = {"chatgpt-official-export-v1", "codex-app-server-v1"}
MAX_SOURCE_CHARS = 8000
PROCESS_PHASES = {"thoughts", "reasoning_recap", "commentary"}
PROCESS_PAGE_CHARS = 400
_DURATION_NUMBER = r"(?:几|\d+(?:\.\d+)?)"
DURATION_BADGE = re.compile(
    rf"(?:已?思考了?\s*{_DURATION_NUMBER}\s*(?:(?:分钟|m)(?:\s*{_DURATION_NUMBER}\s*(?:秒钟?|s))?|秒钟?|s)"
    r"|thought for\s+\d+(?:\.\d+)?\s*(?:(?:minutes?|m)(?:\s*\d+(?:\.\d+)?\s*(?:seconds?|s))?|seconds?|s))[。.]?", re.I)
# Full, single-purpose display labels only. A clock value, second clause or
# unknown tool description belongs to the reviewable text.
CLOCK_LOOKUP = re.compile(
    r"(?:获取|查询|检查)(?:(?:上海|北京|成都|本地)?当前|当前(?:上海|北京|成都|本地))"
    r"(?:时间(?:信息)?|日期[与和]?时间)")
TOOL_ACTIVITY = re.compile(r"(?:ran (?:[0-9]{1,3} )?commands?|searched the web)", re.I | re.ASCII)
_CN_NUMBER = r"(?:[一二两三四五六七八九]|[一二三四五六七八九]?十[一二三四五六七八九]?)"
_CN_DURATION = re.compile(rf"已?思考了?\s*{_CN_NUMBER}\s*(?:分钟(?:\s*{_CN_NUMBER}\s*秒钟?)?|秒钟?)[。.]?")
_CLOCK_BADGE = re.compile(
    r"(?:核对|查询|获取|检查)了?(?:(?:上海|北京|成都|本地)?当前|当前(?:上海|北京|成都|本地))"
    r"(?:时间(?:戳|信息)?|日期[与和]?时间)")
_APP = r"(?:Echo Pact(?: Private MCP)?|Personal Context|GitHub|Library|Notion)"
_APP_BADGE = re.compile(rf"used {_APP}(?:[、和](?:used )?{_APP}){{0,5}}(?:[、和]searched the web)?", re.I | re.ASCII)
SECRET_MARKER = re.compile(
    r"sk-[A-Za-z0-9_-]{12,}|VENICE_INFERENCE_KEY_\w+|Bearer\s+[\w./+=-]{8,}|"
    r"-----BEGIN (?:[A-Z ]+ )?PRIVATE KEY-----|gh[pousr]_[\w]{20,}|github_pat_\w+|"
    r"\b\d{6,12}:[\w-]{28,}|(?:password|api[_ -]?key|access[_ -]?token)\s*[:=]\s*[^\s]{8,}", re.I)


def _publish(path, value):
    """Publish a complete JSON file once, including under concurrent writers."""
    if path.exists():
        return False
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(compact(value))
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            stream.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        if os.name == "nt":
            # On Windows rename atomically refuses an existing destination.
            os.rename(temporary, path)
        else:
            os.link(temporary, path)
        return True
    except FileExistsError:
        return False
    finally:
        temporary.unlink(missing_ok=True)


def _read(path):
    value = json.loads(path.read_bytes())
    if path.name == "first-answer.json" and isinstance(value, dict) and value.get("schema") == sparse.LINK:
        return sparse.linked_receipt(path.parent, value)
    return value


def _is_message_clock(body, offset):
    line = body[body.rfind("\n", 0, offset)+1:].split("\n", 1)[0]
    return MESSAGE_CLOCK.fullmatch(line) is not None


def _event_uses_clock(body, offset):
    # Preserve the frozen author's date index. A byline can support prose about
    # the signature, never the event date of everything described above it.
    line = body[body.rfind("\n", 0, offset)+1:].split("\n", 1)[0]
    normalized = re.sub(r"\s*[｜|]\s*((?:成都|北京|上海)(?:时间)?)", r"（\1）", line)
    return MESSAGE_CLOCK.fullmatch(normalized) is not None


_COVERAGE_LABEL = re.compile(r"(?:已核验的?)?(?:记忆|记录|资料|数据)覆盖截止时间[：:]?")
_COVERAGE_STAMP = re.compile(r"\d{4}-\d{2}-\d{2} (?:[01]\d|2[0-3]):[0-5]\d（成都）")


def _coverage_dates(records, catalog, dates):
    """Recover only a paired label and value within one original, including split spans."""
    bodies = {r["record_id"]: r["content"] for r in records}
    result = {}
    for tid, entry in dates.items():
        rid = entry["record_id"]
        body = bodies[rid]
        offset = entry["date_start"]
        line_start = body.rfind("\n", 0, offset) + 1
        if not line_start:
            continue
        start = body.rfind("\n", 0, line_start - 1) + 1
        label = body[start:line_start].strip()
        if label.startswith("<caption>") and label.endswith("</caption>"):
            label = label[len("<caption>"):-len("</caption>")].strip()
        if not _COVERAGE_LABEL.fullmatch(label):
            continue
        line = body[line_start:].split("\n", 1)[0].strip()
        if line.startswith("**") and line.endswith("**"):
            line = line[2:-2].strip()
        if not _COVERAGE_STAMP.fullmatch(line) or not body.startswith(line, offset):
            continue
        end = offset + len(line)
        refs = [sid for sid, span in catalog.items() if span["record_id"] == rid
                and span["start"] < end and span["end"] > start]
        result[tid] = dict(entry, start=start, end=end, quote=body[start:end], evidence_ids=refs,
                           context_truncated=False, kind="coverage_cutoff")
    return result


def _with_cutoffs(prepared, cutoffs):
    """Only current prose can cite these. Timeline and superseded-date enums stay closed."""
    if not cutoffs:
        return prepared
    dates = {**prepared["date_catalog"], **cutoffs}
    schema = deepcopy(prepared["response_schema"])
    fact = schema["properties"]["events"]["items"]["properties"]["facts"]["items"]
    evidence = fact["properties"]["time_evidence"]
    evidence["items"]["enum"] = list(dates)
    evidence["maxItems"] = 6
    return dict(prepared, date_catalog=dates, response_schema=schema)


def _label_leading_clock(spans, record):
    if record["role"] != "assistant":
        return
    content = record["content"]
    first_line, separator, rest = content.lstrip().partition("\n")
    if not separator or not rest.strip() or not MESSAGE_CLOCK.fullmatch(first_line):
        return
    # Split only the writer's view. Each span retains its original ID and every character.
    remaining = len(content) - len(rest)
    for span in spans:
        text = span["text"]
        prefix = text[:remaining]
        span["leading_clock"] = prefix
        span["text"] = text[len(prefix):]
        remaining -= len(prefix)
        if not remaining:
            break


def process_record_kind(row, *, legacy=False):
    if row["role"] != "assistant" or row["phase"] not in PROCESS_PHASES:
        return None
    text = row["content"].strip()
    official = row["source_kind"] == "chatgpt-official-export-v1"
    if row["phase"] == "reasoning_recap" and (DURATION_BADGE.fullmatch(text)
            or (official and not legacy and _CN_DURATION.fullmatch(text))):
        return "elapsed_time"
    if official and row["phase"] == "thoughts":
        # The export sometimes isolates its English UI tokens for bidirectional display.
        label = text.replace("\u2068", "").replace("\u2069", "")
        if CLOCK_LOOKUP.fullmatch(label) or TOOL_ACTIVITY.fullmatch(label):
            return "activity_label"
        if not legacy and (_CLOCK_BADGE.fullmatch(label) or _APP_BADGE.fullmatch(label)):
            return "activity_label"
    return "process_text"


def process_originals(window, *, record=None, offset=0):
    """Read an original through an already permission- and fingerprint-checked window."""
    manifest, rows, _ = window
    if type(offset) is not int or offset < 0 or (record is None and offset):
        raise SummaryError("invalid_process_offset")
    entries = []
    for row in rows:
        kind = process_record_kind(row)
        if kind is None:
            continue
        alias, text = row["record_id"], row["content"]
        if record is None:
            entries.append({"id": alias, "kind": kind, "phase": row["phase"], "chars": len(text),
                            "preview": text[:48]})
        elif alias == record:
            if offset >= len(text):
                raise SummaryError("invalid_process_offset")
            end = min(offset + PROCESS_PAGE_CHARS, len(text))
            link = manifest["links"][alias]
            return {"status": "original_process_record", "id": alias, "kind": kind, "phase": row["phase"],
                    "role": row["role"], "recorded_at": row["recorded_at"], "record_id": link["record_id"],
                    "expected_content_sha256": link["sha256"], "offset": offset, "content": text[offset:end],
                    "next_offset": end if end < len(text) else None}
    if record is not None:
        raise SummaryError("process_record_unavailable")
    return {"status": "original_process_directory", "records": entries}


class _RoomSnapshot:
    """Cache only branch digests, scoped to one identity and one SQLite read transaction."""

    def __init__(self, gateway, conn):
        self.gateway = gateway
        self.conn = conn
        self._revisions = {}

    def revision(self, scope):
        if scope not in self._revisions:
            self._revisions[scope] = branch_fingerprint(self.conn, scope)
        return self._revisions[scope]


@contextmanager
def room_snapshot(gateway):
    """For local batch work only. Never keep a transaction across a model call."""
    with closing(_connect_readonly(gateway.db_path)) as conn:
        conn.execute("BEGIN")
        yield _RoomSnapshot(gateway, conn)


def ends_in_body(rows, source, *, edition=EDITION, view=None):
    """Ignore only verified duration badges immediately following a real answer."""
    for row in reversed(rows):
        phase = _content_phase(source, row["source_ref"])
        if row["role"] != "assistant":
            return False
        if phase == "final_answer":
            return True
        if edition != sparse.MASKED or view is None or phase != "reasoning_recap":
            return False
        body = view.conn.execute("SELECT content FROM records_v1 WHERE id=?", (row["id"],)).fetchone()[0]
        if process_record_kind(dict(source_kind=source, role="assistant", phase=phase, content=body)) != "elapsed_time":
            return False
    return False


def closes_reply(rows, source, *, edition=EDITION, view=None):
    """Keep legacy cuts. Only the whole-reply edition can extend a single long exchange."""
    if edition in sparse.WHOLE_EDITIONS and len(rows) > MAX_TURN_RECORDS:
        # The extra positions are for a single interleaved exchange only.
        if (source != "chatgpt-official-export-v1" or len(rows) > MAX_SINGLE_REPLY_RECORDS
                or rows[0]["role"] != "user" or any(r["role"] != "assistant" for r in rows[1:])):
            return False
        phases = {_content_phase(source, r["source_ref"]) for r in rows[1:]}
        return (phases <= PROCESS_PHASES | {"final_answer"} and bool(phases & PROCESS_PHASES)
                and ends_in_body(rows, source, edition=edition, view=view))
    if (source != "chatgpt-official-export-v1" or not MAX_WINDOW_RECORDS < len(rows) <= MAX_TURN_RECORDS
            or any(r["role"] != "assistant" for r in rows[MAX_WINDOW_RECORDS:])):
        return False
    last_user = next((i for i in range(MAX_WINDOW_RECORDS - 1, -1, -1) if rows[i]["role"] == "user"), None)
    if last_user is None or any(r["role"] != "assistant" for r in rows[last_user+1:]):
        return False
    phases = [_content_phase(source, r["source_ref"]) for r in rows if r["role"] == "assistant"]
    folds = sum(p in ("thoughts", "reasoning_recap") for p in phases)
    return (phases[-1] is None or ends_in_body(rows, source, edition=edition, view=view)) and len(rows) - folds <= MAX_WINDOW_RECORDS


def load_window(gateway, selector, *, edition=EDITION, snapshot=None):
    if edition not in {FIRST_EDITION, BODY_DATES_EDITION, CLOCKS_EDITION, DISPLAY_EDITION, *NOTES_EDITIONS, *JOINED_EDITIONS}:
        raise SummaryError("unknown_private_trial_edition")
    if set(selector) != {"source", "room", "branch", "start", "count"}:
        raise SummaryError("invalid_window_selector")
    source, room, branch, start, count = (selector[k] for k in ("source", "room", "branch", "start", "count"))
    max_count = MAX_WINDOW_RECORDS * MAX_JOINED_WINDOWS if edition in JOINED_EDITIONS else MAX_WINDOW_RECORDS
    if edition in TURN_EDITIONS:
        max_count = MAX_SINGLE_REPLY_RECORDS if edition in sparse.WHOLE_EDITIONS else MAX_TURN_RECORDS
    if (source not in SOURCE_KINDS or any(not isinstance(x, str) or not 1 <= len(x) <= 300 for x in (room, branch))
            or type(count) is not int or not 1 <= count <= max_count
            or type(start) is not int or not 0 <= start <= min(2**63-9, 2**63-count)):
        raise SummaryError("invalid_window_selector")
    with (room_snapshot(gateway) if snapshot is None else nullcontext(snapshot)) as view:
        if view.gateway is not gateway or not view.conn.in_transaction:
            raise SummaryError("original_window_unavailable")
        conn = view.conn
        rows = conn.execute("""SELECT b.position,r.id,r.record_id,r.role,r.source_ref,r.created_at,
            r.content_sha256,length(r.content) AS chars """ + BRANCH_ROWS +
            " AND b.position BETWEEN ? AND ? ORDER BY b.position,r.id",
            (branch, room, source, start, start+count-1)).fetchall()
        try:
            if ([r["position"] for r in rows] != list(range(start, start+count))
                    or not all(can_read_record(conn, gateway.agent_id, r["id"]) for r in rows)):
                raise SummaryError("original_window_unavailable")
            if edition in TURN_EDITIONS and count > MAX_WINDOW_RECORDS and (
                    not closes_reply(rows, source, edition=edition, view=view)
                    or not ends_turn(conn, gateway.agent_id, (branch, room, source), start + count - 1)):
                raise SummaryError("extended_window_must_finish_reply")
        except IdentityError:
            raise SummaryError("original_window_unavailable") from None
        if sum(r["chars"] for r in rows) > MAX_SOURCE_CHARS:
            raise SummaryError("whole_window_exceeds_trial_budget")
        # Original memberships and record bodies are append-only. A later change
        # in this branch can qualify an earlier fact even outside the four turns.
        revision = view.revision((branch, room, source))
        records, links = [], {}
        for i, row in enumerate(rows, 1):
            body = conn.execute("SELECT content FROM records_v1 WHERE id=?", (row["id"],)).fetchone()[0]
            if hashlib.sha256(body.encode()).hexdigest() != row["content_sha256"]:
                raise SummaryError("original_fingerprint_mismatch")
            if not body.strip() or SECRET_MARKER.search(body):
                raise SummaryError("whole_window_requires_private_inspection")
            alias = f"m{i}"
            phase = _content_phase(source, row["source_ref"])
            records.append({"record_id": alias, "source_kind": source, "role": row["role"],
                            "recorded_at": row["created_at"], "phase": phase, "content": body})
            links[alias] = {"record_id": row["record_id"], "sha256": row["content_sha256"],
                            "position": row["position"], "role": row["role"], "phase": phase}
    prepared = book._encode_window(records)
    date_rows = summary_redaction.redact(prepared, records) if edition == sparse.MASKED else records
    evidence_author.bind_evidence(prepared, records)
    dates = date_author.date_catalog(date_rows, prepared["catalog"])
    cutoffs = _coverage_dates(date_rows, prepared["catalog"], dates) if edition in {CUTOFF_EDITION, *TURN_EDITIONS} else {}
    if edition != FIRST_EDITION:
        bodies = {row["record_id"]: row["content"] for row in records}
        dates = {tid: entry for tid, entry in dates.items()
                 if not _is_message_clock(bodies[entry["record_id"]], entry["date_start"])}
    date_author.bind_dates(prepared, dates)
    author.bind_timeline(prepared)
    prepared = _with_cutoffs(prepared, cutoffs)
    if edition in BRIEF_EDITIONS:
        process_rule = ("逐条读 process_text，有独有信息才写入并引用，纯操作标题留在原文"
                        if edition in sparse.SPEAKER_EDITIONS else "逐条引 process_text")
        prepared["messages"][0]["content"] += (
            "\nrecorded_at、leading_clock 和落款另存，不要把它们的日期抄到事实或 uncertainties。"
            "事件日期只看正文，未说明就留空。"
            + ("每项必填 time_evidence 和 history_time_evidence，无则各填 []。" if edition == TABLE_EDITION else "")
            + "疑点分开写，各引1至5个 s。insufficient 时 gaps=[]。"
            "标题核主语，写明谁转述谁，问候非姓名，问句未定。"
            f"activity_label、elapsed_time 另存，{process_rule}，设想和工具标题不证明完成，结果引正文。")
    elif edition != FIRST_EDITION:
        prepared["messages"][0]["content"] += (
            "\n单独成行的消息落款只表示发言时间。原文说“你说过”时，保留谁在转述谁；"
            "区分问候语和人的名字。角色清楚时写出发言者或被指的人，不猜姓名。")
    split_clocks = edition in {CLOCKS_EDITION, DISPLAY_EDITION, *NOTES_EDITIONS, *JOINED_EDITIONS}
    label_process = edition in {DISPLAY_EDITION, *NOTES_EDITIONS, *JOINED_EDITIONS}
    if split_clocks and edition not in BRIEF_EDITIONS:
        prepared["messages"][0]["content"] += (
            "\nleading_clock 单列了发言开头的钟点，recorded_at 是消息记录时间。写事情发生在哪天，"
            "看 text 里怎样交代。只有留言时间时，事件日期留空，事实句直接写谁做了什么。同一天在正文另有明确依据时，"
            "照常引用正文。")
    if edition in NOTES_EDITIONS and edition not in BRIEF_EDITIONS:
        prepared["messages"][0]["content"] += (
            "\nactivity_label、elapsed_time 留在原文附页。逐条核对 process_text 的 s 编号，"
            "保留原意和出处，同一意图可合引，不硬凑。设想、拟稿、工具标题不能证明已完成，"
            "结果另引正文。标题核对主语，转述标明归属，问句保留未定。")
    elif label_process and edition not in BRIEF_EDITIONS:
        prepared["messages"][0]["content"] += (
            "\n标记为 activity_label 或 elapsed_time 的显示记录可以从原文附页查看，可略写。"
            "工具标题只能说明界面显示了这条活动。其余有字的过程记录仍须读到、保留重要内容及出处。"
            "事件标题也核对谁做了什么。引述另一人的发言标为转述，问句保留未确认的意思。"
            "已经发生与准备去做的事分成两条事实。")
    if cutoffs:
        prepared["messages"][0]["content"] += (
            "\ncoverage_cutoff 仅表示资料覆盖截止时间。原样保留日期和钟点，单列为 not_applicable，"
            "只用 time_evidence 引用，同时引标题和值。不能用作事件日期。")
    if edition in JOINED_EDITIONS:
        prepared["messages"][0]["content"] += (
            "\n这是按发言顺序接在一起的相邻原文。先读到末尾，再按事情写一份短摘要。"
            "遇到改口，用更正后的主体和动作拟标题。分清谁提出要求、谁实际做了什么、动作指向谁。"
            "旧话在前面出现过时，supersedes.evidence_ids 引前面真正说错的那句；"
            "本条 evidence_ids 同时列那句和后来明确改口的原文。把被纠正的说法留在更正历史里。"
            "别人的猜测和某人一闪而过的念头各归其主，分清想过、说过、做过。"
            "合并重复描述，保留双方说法、关键感受、状态和末尾的变化；疑点记一次。"
            "路径或附件名可随出处展开，标题和事实用自然语言概括。")
    if edition == JOINED_EDITION:
        event_schema = prepared["response_schema"]["properties"]["events"]["items"]
        event_schema["properties"]["topic_ref"] = {"type": "string", "enum": list(prepared["catalog"])}
        event_schema["required"].append("topic_ref")
        event_schema["properties"]["topic"].update(minLength=4, maxLength=48)
        prepared["messages"][0]["content"] += (
            "\n本次 topic 直接摘 4 到 48 字有辨识度、连续的原话，并给出 topic_ref。"
            "在支持该事件事实的一个 s 片段内照抄，保留人称、空格与标点，不加引号或省略号。"
            "先核对最终说法，再选能代表它的原句。每个事件通常写一到三条简短事实，"
            "可以把同一经过的多个出处合在一条里。显示活动只记成一条简短说明并合引。"
            "只在确有疑点的事件内记一次，留足位置写到末尾。")
        prepared["max_output_tokens"] = 4200
    # The writer only sees temporary IDs. Do not repeat source text in the date index.
    payload = json.loads(prepared["messages"][1]["content"])
    for row, original in zip(payload["records"], records, strict=True):
        if split_clocks:
            _label_leading_clock(row["spans"], original)
        # Previously funded requests and joined windows must replay byte for byte.
        if label_process and (kind := process_record_kind(original, legacy=edition not in NOTES_EDITIONS)) is not None:
            row["process_kind"] = kind
        del row["source_kind"]
        if row["phase"]:
            row["role"] += "/" + row["phase"]
        del row["phase"]
    payload["date_catalog"].update(deepcopy(cutoffs))
    for entry in payload["date_catalog"].values():
        del entry["quote"]
    prepared["messages"][1]["content"] = json.dumps(payload, ensure_ascii=False)
    if edition == sparse.MASKED:
        summary_redaction.check_visible(prepared["messages"][1]["content"])
    if edition in sparse.EDITIONS:
        sparse.configure(prepared, sum(r["chars"] for r in rows), edition=edition)
    manifest = {"edition": edition, "selector": selector, "principal": gateway.agent_id,
                "branch_sha256": revision, "links": links, "source_chars": sum(r["chars"] for r in rows),
                "recipe": author.RECIPE, "input_sha256": fingerprint(prepared["messages"]),
                "contract_sha256": fingerprint(prepared["response_schema"])}
    if edition in sparse.EDITIONS:
        manifest["wire_sha256"] = fingerprint([sparse.system_text(prepared["messages"][0]["content"]),
                                               prepared["sparse_schema"]])
    if edition == JOINED_EDITION:
        manifest["max_output_tokens"] = prepared["max_output_tokens"]
    return manifest, records, prepared


def freeze(gateway, directory, selector):
    path = directory / "window.json"
    edition = _read(path)["edition"] if path.is_file() else EDITION
    manifest, _, _ = load_window(gateway, selector, edition=edition)
    directory.mkdir(parents=True, exist_ok=True)
    created = _publish(path, manifest)
    if not created and _read(path) != manifest:
        raise SummaryError("trial_already_bound_to_another_window")
    return {"window": fingerprint(manifest), "records": len(manifest["links"]),
            "source_chars": manifest["source_chars"], "reused": not created}


def current(gateway, directory, *, snapshot=None):
    saved = _read(directory / "window.json")
    if saved["principal"] != gateway.agent_id:
        raise SummaryError("original_window_unavailable")
    manifest, records, prepared = load_window(gateway, saved["selector"], edition=saved["edition"], snapshot=snapshot)
    if manifest != saved:
        raise SummaryError("window_changed_use_original_recall")
    return manifest, records, prepared


def _failed_parent(directory, manifest):
    """Only a recorded terminal failure can stand in for a missing first answer."""
    stamp = fingerprint(manifest)
    invalid = "terminal_failure_receipt_required"
    if (directory / "first-answer.json").exists():
        raise SummaryError(invalid)
    try:
        attempt = _read(directory / "model-attempt.json")
        result = _read(directory / "room-result.json")
        run = attempt["run_id"]
        prefix, model, bound = run.split(":")
        if (attempt["provider"] != "deepseek" or prefix != manifest["edition"] or not model
                or bound != stamp or result["window"] != stamp):
            raise SummaryError(invalid)
        final = directory / "deepseek-final.json"
        error = directory / "deepseek-error.json"
        if final.exists() == error.exists():
            raise SummaryError(invalid)
        source = _read(final if final.exists() else error)
        if source["run_id"] != run:
            raise SummaryError(invalid)
        if final.exists():
            if (source["final"]["finish"] != "incomplete" or result["state"] != "requires_repair"
                    or result["reason"] != "first_response_incomplete_use_original_recall"):
                raise SummaryError(invalid)
        elif (result["state"] != "attempt_without_answer" or result["reason"] != "provider_invalid_json"
              or source["code"] != result["reason"]):
            raise SummaryError(invalid)
    except (OSError, KeyError, ValueError, TypeError, AttributeError):
        raise SummaryError(invalid) from None
    identity = dict(schema="echo-terminal-summary-attempt-v1", window=stamp,
                    attempt=fingerprint(attempt), result=fingerprint(result), response=fingerprint(source))
    return fingerprint(identity)


def submit(directory, manifest, *, window, provider, model, answer, revision_of=None, link_response=False):
    if window != fingerprint(manifest):
        raise SummaryError("wrong_author_window")
    if not all(isinstance(x, str) and re.fullmatch(r"[\w.-]{1,96}", x) for x in (provider, model)):
        raise SummaryError("invalid_author_identity")
    if len(compact(answer)) > book.MAX_DRAFT_BYTES or SECRET_MARKER.search(compact(answer).decode()):
        raise SummaryError("unsafe_or_oversize_answer")
    receipt = {"window": window, "provider": provider, "model": model, "answer": answer}
    path = directory / "first-answer.json"
    if revision_of is None and (directory / "revised-answer.json").exists() and not path.exists():
        raise SummaryError("recorded_recovery_preserved")
    if revision_of is None and provider in {"codex-session", "human"} and any(directory.glob("*-attempt.json")):
        raise SummaryError("model_attempt_already_owns_first_answer")
    if revision_of is not None:
        if path.exists():
            first = _read(path)
            if first["window"] != window or fingerprint(first) != revision_of:
                raise SummaryError("wrong_revision_parent")
        else:
            if provider not in {"human", "codex-session"} or _failed_parent(directory, manifest) != revision_of:
                raise SummaryError("wrong_revision_parent")
            receipt["parent_kind"] = "terminal_failure"
        receipt["revision_of"] = revision_of
        path = directory / "revised-answer.json"
    stored = receipt
    if link_response:
        if revision_of is not None or provider != "deepseek" or manifest["edition"] not in sparse.EDITIONS:
            raise SummaryError("wrong_response_link")
        stored = dict(schema=sparse.LINK, window=window, model=model, receipt_sha256=fingerprint(receipt))
        if manifest["edition"] != sparse.FIRST_SPARSE:
            stored["edition"] = manifest["edition"]
        sparse.linked_receipt(directory, stored)
    created = _publish(path, stored)
    if not created and _read(path) != receipt:
        raise SummaryError("recorded_answer_preserved")
    return {"revised_answer" if revision_of else "first_answer": fingerprint(receipt), "reused": not created}


def correction_target_findings(draft, catalog):
    """Check validated relations that explicitly cite a displaced statement."""
    events = {e["event_id"]: e for e in draft["events"]}
    errors = []
    for relation in draft["relations"]:
        if relation["kind"] != "corrects":
            continue
        newer, earlier = events[relation["from_event"]], events[relation["to_event"]]
        history = {sid for fact in newer["facts"] if fact["supersedes"] for sid in fact["supersedes"]["evidence_ids"]}
        cited_history = {catalog[sid]["record_id"] for sid in history.intersection(relation["evidence_ids"])}
        target_records = {catalog[sid]["record_id"] for fact in earlier["facts"] for sid in fact["evidence_ids"]}
        if cited_history and cited_history.isdisjoint(target_records):
            errors.append({"code": "correction_target_lacks_cited_history", "event_id": newer["event_id"],
                           "to_event": earlier["event_id"]})
    return errors


def inspect_answer(directory, window, *, revised=False):
    manifest = window[0]
    receipt = _read(directory / ("revised-answer.json" if revised else "first-answer.json"))
    if receipt["window"] != fingerprint(manifest):
        raise SummaryError("wrong_author_window")
    if revised:
        if receipt.get("parent_kind") == "terminal_failure":
            if receipt.get("provider") not in {"human", "codex-session"}:
                raise SummaryError("wrong_revision_parent")
            parent = _failed_parent(directory, manifest)
        else:
            if not (directory / "first-answer.json").is_file():
                raise SummaryError("wrong_revision_parent")
            first = _read(directory / "first-answer.json")
            if first["window"] != receipt["window"]:
                raise SummaryError("wrong_author_window")
            parent = fingerprint(first)
        if receipt.get("revision_of") != parent:
            raise SummaryError("wrong_revision_parent")
        if receipt.get("model") == book.EXTENDED_NOTES:
            if (receipt.get("provider") != "local" or receipt.get("parent_kind")
                    or fingerprint(receipt["answer"]) != fingerprint(first["answer"])):
                raise SummaryError("extended_note_parent_changed")
    return _assess(window, receipt)


def _assess(window, receipt):
    manifest, records, prepared = window
    extended = (receipt.get("model") == book.EXTENDED_NOTES and receipt.get("provider") == "local"
                and bool(receipt.get("revision_of")))
    if extended:
        prepared = dict(prepared, response_schema=book.extended_note_schema(prepared["response_schema"]))
    if (manifest["edition"] in {BODY_DATES_EDITION, CLOCKS_EDITION, DISPLAY_EDITION, NOTES_EDITION}
            and receipt.get("revision_of") and receipt["provider"] in {"codex-session", "human"}):
        # Never mutate the funded request, or retroactively change a first answer's schema.
        all_dates = date_author.date_catalog(records, prepared["catalog"])
        prepared = _with_cutoffs(prepared, _coverage_dates(records, prepared["catalog"], all_dates))
    projected, dates = author.project_prepared(receipt["answer"], records, prepared)
    topic_sources, joined_errors = {}, []
    if manifest["edition"] == JOINED_EDITION:
        for event in projected["events"]:
            sid = event.pop("topic_ref")
            span = prepared["catalog"][sid]
            topic = event["topic"]
            cited = any(sid in item["evidence_ids"] for item in event["facts"])
            if not cited or span["quote"].count(topic) != 1:
                joined_errors.append({"event_id": event["event_id"], "code": "topic_needs_exact_cited_original"})
                continue
            start = span["start"] + span["quote"].index(topic)
            link = manifest["links"][span["record_id"]]
            topic_sources[event["event_id"]] = dict(record_id=link["record_id"], expected_content_sha256=link["sha256"],
                                                    offset=start, length=len(topic))
    identity = {"source_namespace": manifest["selector"]["source"], "room_id": manifest["selector"]["room"],
                "branch_id": manifest["selector"]["branch"]}
    audit = book._audit_draft(projected, records=records, catalog=prepared["catalog"], identity=identity,
                      author={"provider": receipt["provider"], "model": receipt["model"],
                              "recipe": book.EXTENDED_NOTES if extended else author.RECIPE,
                                      "prompt_sha256": hashlib.sha256(prepared["messages"][0]["content"].encode()).hexdigest()})
    if manifest["edition"] == JOINED_EDITION:
        joined_errors.extend(correction_target_findings(projected, prepared["catalog"]))
    if topic_sources:
        audit["topic_sources"] = topic_sources
    booklet = book._pack_events(audit, card_bytes=4096)
    # Display labels are delivered directly in the window's source supplement.
    # Keep the author's original (possibly incomplete) citation inventory in the audit.
    source_labels = {row["record_id"] for row in records
                     if process_record_kind(row) in {"elapsed_time", "activity_label"}}
    diagnostics = {"date": dates["errors"], "structure": audit["review"]["structural_errors"] + joined_errors,
                   "text_dates": evidence_author.inspect_text_dates(projected, prepared["catalog"], join_contiguous=True),
                   "uncited_records": [rid for rid in audit["review"]["uncited_records"] if rid not in source_labels],
                   "blocked_events": booklet["blocked_events"]}
    # A dated message may describe earlier events. V5 already binds each date
    # to its exact occurrence; use that offset to distinguish standalone clocks
    # from a date actually stated in the narrative, even on the same day.
    bodies = {row["record_id"]: row["content"] for row in records}
    facts = {f"{event['event_id']}.f{i}": f for event in projected["events"]
             for i, f in enumerate(event["facts"], 1)}
    for entry in dates["entries"]:
        if entry.get("kind") == "coverage_cutoff":
            fact = facts[entry["item_id"]]
            stamp = bodies[entry["record_id"]][entry["date_start"]:entry["end"]]
            if (fact["event_status"] != "not_applicable" or fact["supersedes"] or entry["historical"]
                    or not re.search(r"覆盖截止时间(?:为|是|[：:])?\s*" + re.escape(stamp), fact["text"])
                    or len(date_author.DATES.findall(fact["text"])) != 1):
                diagnostics["date"].append({"code": "invalid_coverage_cutoff_claim",
                                            "item_id": entry["item_id"], "date_ref": entry["date_ref"]})
        if not entry["date_roles"]:
            continue
        body = bodies[entry["record_id"]]
        if _event_uses_clock(body, entry["date_start"]):
            diagnostics["date"].append({"code": "message_clock_used_as_event_date",
                                        "item_id": entry["item_id"], "date_ref": entry["date_ref"]})
    if manifest["edition"] in sparse.SPEAKER_EDITIONS:
        diagnostics["speaker"] = summary_speaker.warnings(
            receipt["answer"], records, prepared["catalog"], process_record_kind)
    eligible = projected["status"] == "ok" and not any(diagnostics.values())
    return receipt, audit, booklet, diagnostics, eligible


def repair_preview(directory, window, *, include_draft=False):
    """Prepare a local review, never a verdict. Truncated answers are not parsed or spliced."""
    manifest = window[0]
    if (directory / "revised-answer.json").exists():
        raise SummaryError("recorded_answer_preserved")
    result = dict(window=fingerprint(manifest), semantic_approval_granted=False)
    path = directory / "first-answer.json"
    if not path.is_file():
        return dict(result, revision_of=_failed_parent(directory, manifest),
                    action="rewrite_from_originals", mechanically_eligible=False)
    first = _read(path)
    if first["window"] != result["window"]:
        raise SummaryError("wrong_author_window")
    try:
        _, _, _, checks, _ = _assess(window, first)
    except SummaryError as exc:
        if str(exc) not in ("event_booklet_invalid_relation", "event_booklet_invalid_status"):
            raise
    else:
        if not any(e["code"] == "correction_missing_combined_context" for e in checks["structure"]):
            raise SummaryError("use_existing_draft_review")
    proposal = deepcopy(first["answer"])
    ids = {event["event_id"] for event in proposal["events"]}
    removed = [rel for rel in proposal["relations"] if rel["kind"] == "related"
               and rel["from_event"] == rel["to_event"] and rel["from_event"] in ids]
    proposal["relations"] = [r for r in proposal["relations"] if r not in removed]
    partial = proposal["status"] == "ok" and bool(proposal["gaps"])
    if partial:
        proposal["status"] = "partial"
    # Keep only the author's own explicit history. A later quote cannot
    # supply a missing earlier statement. Never guess an uncited predecessor.
    order = {ref: n for n, ref in enumerate(window[2]["catalog"])}
    combined, unresolved = [], []
    for event in proposal["events"]:
        for n, fact in enumerate(event["facts"], 1):
            if fact["statement_role"] != "correction" or not fact["supersedes"]:
                continue
            history = fact["supersedes"]["evidence_ids"]
            current = fact["evidence_ids"]
            missing = set(history).difference(current)
            if not missing:
                continue
            item = f"{event['event_id']}.f{n}"
            refs = list(dict.fromkeys([*history, *current]))
            new = set(current).difference(history)
            if (not new or not set(refs) <= order.keys() or len(refs) > book.REFS["maxItems"]
                    or max(order[r] for r in history) >= min(order[r] for r in new)):
                unresolved.append(item)
                continue
            fact["evidence_ids"] = refs
            combined.append(item)
    if not (removed or partial or combined or unresolved):
        raise SummaryError("manual_structural_review_required")
    _, _, _, diagnostics, eligible = _assess(window, {**first, "answer": proposal})
    result.update(revision_of=fingerprint(first), action="check_local_draft", removed_self_links=len(removed),
                  marked_partial=partial, combined_history=combined, unresolved_history=unresolved,
                  diagnostics=diagnostics, mechanically_eligible=eligible)
    if include_draft:
        result["draft"] = proposal
    return result


def _process_attachment(window, assessment, notes):
    """Attach separately authored reading notes to complete process originals only.

    The event claims and their evidence are immutable. A note is a reading aid
    for the process appendix, never proof of an event, its date or its outcome.
    """
    manifest, records, prepared = window
    receipt, audit, _, diagnostics, _ = assessment
    missing = diagnostics["uncited_records"]
    by_id = {r["record_id"]: r for r in records}
    if (not missing or audit["draft"]["status"] != "ok"
            or any(v for k, v in diagnostics.items() if k != "uncited_records")
            or any(process_record_kind(by_id[rid]) != "process_text" for rid in missing)):
        raise SummaryError("only_process_gaps_can_be_annotated")
    if not isinstance(notes, list) or not 1 <= len(notes) <= len(missing):
        raise SummaryError("invalid_process_notes")
    covered, entries = [], []
    for note in notes:
        if (not isinstance(note, dict) or set(note) != {"text", "records"}
                or not isinstance(note["text"], str) or not 1 <= len(note["text"].strip()) <= 160
                or len(note["text"]) > 160 or SECRET_MARKER.search(note["text"])
                or not isinstance(note["records"], list) or not note["records"]):
            raise SummaryError("invalid_process_notes")
        sources, dates = [], set()
        for rid in note["records"]:
            if not isinstance(rid, str) or rid not in missing:
                raise SummaryError("invalid_process_source")
            row = by_id[rid]
            link = manifest["links"][rid]
            if hashlib.sha256(row["content"].encode()).hexdigest() != link["sha256"]:
                raise SummaryError("original_fingerprint_mismatch")
            dates.update(d["date"] for d in prepared["date_catalog"].values()
                         if d["record_id"] == rid and not _event_uses_clock(row["content"], d["date_start"]))
            covered.append(rid)
            sources.append(dict(id=rid, phase=row["phase"], position=link["position"],
                                record_id=link["record_id"], expected_content_sha256=link["sha256"],
                                offset=0, length=len(row["content"])))
        if not _explicit_dates(note["text"]) <= dates:
            raise SummaryError("unsupported_process_note_date")
        entries.append(dict(text=note["text"], sources=sources))
    if covered != missing:
        raise SummaryError("process_notes_require_all_sources_in_order")
    return dict(schema="echo-process-notes-v1", window=fingerprint(manifest),
                answer=fingerprint(receipt), entries=entries)


def _short_process_quotes(window, assessment):
    """Show each short original in full during review. Persist only its authenticated pointer."""
    by_id = {row["record_id"]: row for row in window[1]}
    notes = [dict(text=by_id[rid]["content"], records=[rid]) for rid in assessment[3]["uncited_records"]]
    # Reuse the same phase, length, date, order and completeness gates as authored notes.
    result = _process_attachment(window, assessment, notes)
    result["schema"] = "echo-process-quotes-v1"
    for entry in result["entries"]:
        entry["delivery"] = "verbatim_process"
    pointers = dict(result, entries=[dict(sources=e["sources"]) for e in result["entries"]])
    return pointers, result


def attach_process_notes(directory, window, *, answer_hash, notes, save=False, verbatim=False):
    """Prepare or publish one immutable appendix. This never writes a review."""
    assessment = inspect_answer(directory, window)
    if fingerprint(assessment[0]) != answer_hash:
        raise SummaryError("wrong_process_note_parent")
    if any((directory / name).exists() for name in ("revised-answer.json", "review.json")):
        raise SummaryError("existing_review_or_revision_preserved")
    if verbatim:
        if notes is not None:
            raise SummaryError("cannot_mix_notes_and_originals")
        attachment, _ = _short_process_quotes(window, assessment)
    else:
        attachment = _process_attachment(window, assessment, notes)
    path = directory / "process-notes.json"
    if save and not _publish(path, attachment) and _read(path) != attachment:
        raise SummaryError("existing_process_notes_preserved")
    return dict(attachment=fingerprint(attachment), records=len(assessment[3]["uncited_records"]),
                notes=len(attachment["entries"]), saved=save, semantic_approval_granted=False)


def with_process_notes(directory, window, assessment):
    """Bind the review to the answer and every exact note. Keep the raw audit intact."""
    path = directory / "process-notes.json"
    if not path.is_file():
        return assessment
    receipt, audit, booklet, diagnostics, _ = assessment
    try:
        saved = _read(path)
        if not isinstance(saved, dict):
            raise SummaryError("process_notes_changed")
        if saved.get("schema") == "echo-process-quotes-v1":
            expected, rendered = _short_process_quotes(window, assessment)
        else:
            notes = [dict(text=e["text"], records=[s["id"] for s in e["sources"]]) for e in saved["entries"]]
            expected = rendered = _process_attachment(window, assessment, notes)
        if fingerprint(saved) != fingerprint(expected):
            raise SummaryError("process_notes_changed")
    except (KeyError, TypeError, ValueError, OSError) as exc:
        raise SummaryError("process_notes_changed") from exc
    # All and only the missing process records are present, and no other
    # diagnostic can be cleared by this path. The original audit is available
    # via inspect --first. Ordinary use still needs a separate source review.
    checked = dict(receipt, process_notes=rendered)
    return checked, audit, booklet, dict(diagnostics, uncited_records=[]), True


def checked_answer(directory, window, *, revised=False):
    assessment = inspect_answer(directory, window, revised=revised)
    # A later revision must be checked on its own, even if the original had notes.
    if not revised:
        return with_process_notes(directory, window, assessment)
    receipt, audit, booklet, diagnostics, _ = assessment
    if "revision_quotes" not in receipt:
        return assessment
    # The appendix and the revision are one immutable file. Bind the pointers
    # to the bare revision and reconstruct their text only from current originals.
    bare = dict(receipt)
    saved = bare.pop("revision_quotes")
    expected, rendered = _short_process_quotes(window, (bare, *assessment[1:]))
    if fingerprint(saved) != fingerprint(expected):
        raise SummaryError("process_notes_changed")
    return dict(receipt, process_notes=rendered), audit, booklet, dict(diagnostics, uncited_records=[]), True


_RECORD_DATE_PREFIX = re.compile(
    r"消息记录时间为\s*(\d{4}(?:-\d{2}-\d{2}|年\d{1,2}月\d{1,2}日))"
    r"\s*(?:凌晨|晚间|晚|深夜|夜间|UTC)?，但(正文[^\n。！？]+。?)")


def _date_revision(window, first):
    """Keep date roles unchanged. Only remove redundant recording labels from caveats."""
    _, records, prepared = window
    catalog, dates = prepared["catalog"], prepared["date_catalog"]
    rows = {r["record_id"]: r for r in records}
    draft = deepcopy(first["answer"])
    # Reject unrelated schema errors before walking the submitted structure.
    from jsonschema import Draft202012Validator
    for error in Draft202012Validator(prepared["response_schema"]).iter_errors(draft):
        if (error.validator != "required" or not isinstance(error.instance, dict)
                or set(error.validator_value) - error.instance.keys() - {"time_evidence", "history_time_evidence"}):
            raise SummaryError("unresolved_date_shape")
    for block in [draft, *draft["events"]]:
        for note in block["uncertainties"]:
            match = _RECORD_DATE_PREFIX.fullmatch(note["text"])
            if not match or _explicit_dates(match[2]) or not re.search(r"未|没有|只以|只出现", match[2]):
                continue
            days = _explicit_dates(match[1])
            if len(days) != 1:
                continue
            for sid in note["evidence_ids"]:
                row = rows[catalog[sid]["record_id"]]
                try:
                    instant = datetime.fromisoformat(row["recorded_at"].replace("Z", "+00:00"))
                except (ValueError, AttributeError):
                    break
                if instant.tzinfo is None or instant.date().isoformat() not in days:
                    break
            else:
                note["text"] = match[2]
        for fact in block.get("facts", []):
            for key in ("time_evidence", "history_time_evidence"):
                fact.setdefault(key, [])
            # Follow only the author's exact date ID within an already cited message.
            # Do not pick another occurrence of the same day or infer any dates.
            refs = fact["evidence_ids"]
            cited = {catalog[s]["record_id"] for s in refs}
            selected = [tid for key, tid in fact["event"].items() if key.endswith("_ref") and tid]
            for tid in [*selected, *fact["time_evidence"]]:
                source = dates[tid]
                rid = source["record_id"]
                if (rid in cited and source.get("kind") != "coverage_cutoff"
                        and not _event_uses_clock(rows[rid]["content"], source["date_start"])):
                    refs.extend(s for s in source["evidence_ids"] if s not in refs)
    if draft == first["answer"]:
        raise SummaryError("no_local_date_fix")
    return dict(window=first["window"], revision_of=fingerprint(first), provider="local",
                model="date-repair-v1", answer=draft)


def source_revision(directory, window, *, answer_hash, answer, save=False):
    """Check a locally edited draft before publishing it. Never sign off on meaning."""
    first = _read(directory / "first-answer.json")
    if first["window"] != fingerprint(window[0]) or fingerprint(first) != answer_hash:
        raise SummaryError("wrong_revision_parent")
    body = compact(answer)
    if len(body) > book.MAX_DRAFT_BYTES or SECRET_MARKER.search(body.decode()):
        raise SummaryError("unsafe_or_oversize_answer")
    receipt = dict(window=first["window"], revision_of=answer_hash, provider="codex-session",
                   model="source-review-v1", answer=answer)
    assessment = _assess(window, receipt)
    if not assessment[-1]:
        # This only accepts short, complete process records after every other check passes.
        receipt["revision_quotes"], _ = _short_process_quotes(window, assessment)
    path = directory / "revised-answer.json"
    if (any((directory / name).exists() for name in ("review.json", "revision-review.json", "process-notes.json"))
            or (path.exists() and _read(path) != receipt)):
        raise SummaryError("recorded_answer_preserved")
    if save:
        if fingerprint(_read(directory / "first-answer.json")) != answer_hash:
            raise SummaryError("wrong_revision_parent")
        if not _publish(path, receipt) and _read(path) != receipt:
            raise SummaryError("recorded_answer_preserved")
        if not checked_answer(directory, window, revised=True)[-1]:
            raise SummaryError("revision_verification_failed")
    return {"revision": fingerprint(receipt), "with_quotes": "revision_quotes" in receipt}


def repair_references(directory, window, *, save=False, dates=False):
    """Apply deterministic fixes to a separate draft. Never grant review."""
    path = directory / "revised-answer.json"
    protected = ("process-notes.json", "review.json", "revision-review.json", path.name)
    if not (directory / "first-answer.json").is_file() or any((directory / name).exists() for name in protected):
        return "preserved"
    extended = False
    try:
        if inspect_answer(directory, window)[-1]:
            return "already_ready"
    except SummaryError as exc:
        extended = not dates and str(exc) == "timeline_invalid_shape"
        allowed = {"timeline_invalid_shape"} if dates or extended else {"event_booklet_invalid_status", "event_booklet_invalid_relation"}
        if str(exc) not in allowed:
            return "unresolved"
    try:
        if extended:
            # Replay unchanged. Only the note reference bound differs from the
            # original schema. Every other check, including coverage, must pass.
            first = _read(directory / "first-answer.json")
            receipt = dict(window=fingerprint(window[0]), revision_of=fingerprint(first),
                           provider="local", model=book.EXTENDED_NOTES, answer=first["answer"])
        elif dates:
            first = _read(directory / "first-answer.json")
            if first["window"] != fingerprint(window[0]):
                raise SummaryError("wrong_author_window")
            receipt = _date_revision(window, first)
        else:
            preview = repair_preview(directory, window, include_draft=True)
            if preview["marked_partial"] or preview["unresolved_history"]:
                return "unresolved"
            receipt = dict(window=preview["window"], revision_of=preview["revision_of"],
                           provider="local", model="citation-repair-v1", answer=preview["draft"])
        body = compact(receipt["answer"])
        if len(body) > book.MAX_DRAFT_BYTES or SECRET_MARKER.search(body.decode()):
            raise SummaryError("unsafe_or_oversize_answer")
        assessment = _assess(window, receipt)
        if not assessment[-1]:
            receipt["revision_quotes"], _ = _short_process_quotes(window, assessment)
    except SummaryError:
        return "unresolved"
    if save:
        if (fingerprint(_read(directory / "first-answer.json")) != receipt["revision_of"]
                or any((directory / name).exists() for name in protected)):
            raise SummaryError("recorded_answer_preserved")
        if not _publish(path, receipt) and _read(path) != receipt:
            raise SummaryError("recorded_answer_preserved")
        if not checked_answer(directory, window, revised=True)[-1]:
            raise SummaryError("revision_verification_failed")
    if "revision_quotes" in receipt:
        return "with_quotes"
    if extended:
        return "extended_note_sources"
    return "date_only" if dates else "references_only"


def record_review(directory, window, *, answer_hash, passed, note, revised=False):
    receipt, _, _, _, eligible = checked_answer(directory, window, revised=revised)
    if (fingerprint(receipt) != answer_hash or not isinstance(passed, bool) or not isinstance(note, str)
            or not 1 <= len(note.strip()) <= 1200 or SECRET_MARKER.search(note)):
        raise SummaryError("invalid_review")
    if passed and not eligible:
        raise SummaryError("mechanical_checks_require_original_fallback")
    review = {"answer": answer_hash, "passed": passed, "note": note}
    path = directory / ("revision-review.json" if revised else "review.json")
    if not _publish(path, review) and _read(path) != review:
        raise SummaryError("first_review_preserved")
    return {"accepted_for_this_window": passed}


def read_trial(directory, window, *, event=None, item=None, reviewing=False, first_only=False):
    manifest, records, _ = window
    count = sum(row["role"] == "assistant" and row["phase"] in PROCESS_PHASES for row in records)
    supplement = {"process_record_count": count} if count and not (event or item) else {}
    revised = not first_only and (directory / "revised-answer.json").is_file()
    if not revised and not (directory / "first-answer.json").is_file():
        return {"status": "use_original_recall", "reason": "no_summary", **supplement}
    try:
        inspect = inspect_answer if first_only else checked_answer
        receipt, audit, booklet, diagnostics, eligible = inspect(directory, window, revised=revised)
    except SummaryError as exc:
        return {"status": "use_original_recall", "reason": str(exc), **supplement}
    review_path = directory / ("revision-review.json" if revised else "review.json")
    review = _read(review_path) if review_path.is_file() else None
    accepted = eligible and review and review["passed"] is True and review["answer"] == fingerprint(receipt)
    if not accepted and not reviewing:
        return {"status": "use_original_recall", "reason": "awaiting_or_failed_review", **supplement}
    if event and item:
        raise SummaryError("select_one_read_action")
    if item:
        packet = book._expand_item(audit, booklet, item_id=item, current_records=records,
                                   identity=audit["source"], max_bytes=8192)
        if "evidence" in packet:
            for span in packet["evidence"].values():
                link = manifest["links"][span["record_id"]]
                metadata = packet["records"][span["record_id"]]
                span.update(record_id=link["record_id"], expected_content_sha256=link["sha256"],
                            recorded_at=metadata["recorded_at"], role=link["role"], phase=link["phase"])
            del packet["records"]
    elif event:
        topic_source = audit.get("topic_sources", {}).get(event)
        budget = 8192 - len(compact({"topic_source": topic_source})) if topic_source else 8192
        packet = book._select_events(audit, booklet, event_ids=[event], identity=audit["source"], max_bytes=budget)
        if topic_source and "events" in packet:
            packet["topic_source"] = topic_source
    else:
        packet = {"events": [{"id": e["event_id"], "topic": e["topic"]} for e in audit["draft"]["events"]],
                  "record_count": len(records), "source_kind": manifest["selector"]["source"], **supplement}
        if audit["draft"]["uncertainties"]:
            packet["global_uncertainties"] = audit["draft"]["uncertainties"]
    if reviewing:
        packet["diagnostics"] = diagnostics
        packet["answer_fingerprint"] = fingerprint(receipt)
    elif packet.get("status") == "unapproved_preview":
        # The local caller already selected this window. Send the evidence and
        # any necessary peers, without repeating the bookkeeping on each hop.
        for key in ("schema", "book_id", "source", "semantic_passed", "production_accepted", "notice",
                    "requested_event_ids", "author_status"):
            packet.pop(key, None)
        for key in ("relations", "global_uncertainties", "declared_gaps", "structural_errors", "history_refs"):
            if not packet.get(key):
                packet.pop(key, None)
    if "process_notes" in receipt and not (event or item):
        packet["process_note_count"] = len(receipt["process_notes"]["entries"])
        if reviewing:
            packet["process_notes"] = receipt["process_notes"]["entries"]
    packet["edition"] = "reviewer_revision" if revised else "first_answer"
    packet.setdefault("status", "trial_directory")
    if accepted and packet["status"] == "unapproved_preview":
        packet["status"] = "reviewed_trial"
    packet["reviewed_for_window"] = bool(accepted)
    return packet
