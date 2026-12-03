"""Bounded chat excerpts from a physically separate, read-only household trial."""
from __future__ import annotations

from contextlib import closing
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from .adaptive_recall import adaptive_recall
from .identity import can_read_record, register_agent
from .recent_handoff import FILLER, FOLLOW_UP, FORGOT, LOOK_BACK, QUESTION
from .records_v1 import COMPACT_RECORD_SCHEMA_VERSION, _connect_readonly, _focused_query_segments, import_record_package
from .reviewed_topics import _cues
from .room_evidence import SELF_CORRECTION
from .event_timeline import classify_mention_types
from .summary_window_trial import MESSAGE_CLOCK, SECRET_MARKER


OWNER = "home-trial-reader"
SOURCE = "home-trial-excerpt-v1"
ROOM = "isolated-room"
BRANCH = "main"
CHENGDU = timezone(timedelta(hours=8))
LIMIT = 3
CHARS = 300
SCOPE = re.compile(r"m[1-9][0-9]*")
CASUAL = re.compile(r"(?:哈哈|嘿嘿|抱抱|亲亲|晚安|早安|早上好|老公|老婆|你好|嗯|木嘛|辛苦了|先抱一会儿|[啊啦呀哦~～，。！!、\s])+")
NO_RECALL = re.compile(r"(?:别|不用|不必|不要|不想|不许)(?:去|再|用|给我|帮我)*(?:查|翻|找|调|搜|提起|回忆|看)?"
                       r"(?:以前|过去|之前|记忆|旧事|记录|原话|旧房|echo)", re.I)
RECALL = re.compile(r"想起|记得|搜一下|查一下|回忆|还记不|有印象|那天|那时候|原话|之前|原先")
SHELL = re.compile(
    r"(?:[上前这那]一?[个间]?|主线)房间?|以前|记得|提到|提起|聊过|说起|说了些|说到|说的|"
    r"就是|好像|想问|来着|那些|知道|想起|在哪|哪儿|哪[一天年次里号个种]|几[点号次天]|怎么|到底|"
    r"是啥|还有|当时|真的|什么|为什么|有没有|能不能|帮忙|一下|吗|了|呀|呢|啊")


def _focus(query):
    clean = query
    for expression in (FORGOT, LOOK_BACK, SHELL, FILLER):
        clean = expression.sub(" ", clean)
    return [s for s in (_focused_query_segments(clean) or clean.split()) if len(s) > 1]


def _body(text):
    first, separator, rest = text.partition("\n")
    if separator and rest.strip() and MESSAGE_CLOCK.fullmatch(first):
        return rest
    return text


def record(position, role, text, created_at):
    """Use an ordinal from the original branch. Nothing identifies the live archive."""
    if role not in ("user", "assistant") or type(position) is not int or position < 0:
        raise ValueError("invalid trial record")
    if SECRET_MARKER.search(text):
        raise ValueError("private review required")
    ref = f"m{position + 1}"
    return dict(record_id=ref, message_id=ref, source_ref=f"trial://{ref}", source_kind=SOURCE,
                conversation_id=ROOM, branch_memberships=[dict(branch_id=BRANCH, position=position)],
                role=role, content=text, created_at=created_at, source_cutoff_at=created_at,
                verified=False, authority="trial")


def build(directory, records):
    """Only a newly created directory is used. Never update an existing archive."""
    directory = Path(directory)
    directory.mkdir()
    db = directory / "records.sqlite3"
    register_agent(OWNER, "Local trial", actor="home-trial", db_path=str(db))
    with TemporaryDirectory(dir=directory) as stage:
        package = Path(stage) / "records.json"
        package.write_text(json.dumps({"schema_version": COMPACT_RECORD_SCHEMA_VERSION,
                                       "records": records}, ensure_ascii=False), encoding="utf-8")
        import_record_package(str(package), db_path=str(db), owner_agent_id=OWNER, actor="home-trial")
    with closing(_connect_readonly(str(db))) as conn:
        if (conn.execute("PRAGMA quick_check").fetchone()[0] != "ok"
                or conn.execute("SELECT count(*) FROM records_v1").fetchone()[0] != len(records)):
            raise ValueError("incomplete trial copy")
    return db


def _excerpt(text, clues):
    if len(text) <= CHARS:
        return text
    # Aim at the densest matching region, including a match near the very end.
    matches = [i for i in range(len(text) - 1) if text[i:i+2].casefold() in clues]
    if not matches:
        return text[:CHARS]
    left = 0
    best = start = 0
    for right, point in enumerate(matches):
        while point - matches[left] > CHARS - 60:
            left += 1
        if right - left + 1 > best:
            best = right - left + 1
            start = min(len(text) - CHARS, max(0, matches[left] - 35))
    return text[start:start+CHARS]


def _evidence(conn, ref, clues):
    if not SCOPE.fullmatch(ref):
        raise ValueError("unknown trial reference")
    row = conn.execute(
        "SELECT r.id,r.role,r.content_sha256,r.created_at FROM records_v1 r "
        "JOIN records_v1_branch_memberships b ON b.record_rowid=r.id "
        "WHERE r.record_id=? AND r.source_kind=? AND r.conversation_id=? AND b.branch_id=? "
        "AND b.position=? AND r.conflict_group_id IS NULL",
        (ref, SOURCE, ROOM, BRANCH, int(ref[1:]) - 1)).fetchone()
    if not row or row["role"] not in ("user", "assistant") or not can_read_record(conn, OWNER, row["id"]):
        raise ValueError("trial evidence unavailable")
    content = conn.execute("SELECT content FROM records_v1 WHERE id=?", (row["id"],)).fetchone()[0]
    if sha256(content.encode()).hexdigest() != row["content_sha256"] or SECRET_MARKER.search(content):
        raise ValueError("trial evidence changed")
    day = datetime.fromisoformat(row["created_at"].replace("Z", "+00:00")).astimezone(CHENGDU).date()
    return dict(ref=ref, role=row["role"], date=day.isoformat(), quote=_excerpt(_body(content), clues))


def _with_corrections(conn, hit, bounds):
    """Keep an adjacent correction together in either search direction, within the requested dates."""
    def correction(text):
        text = _body(text).strip()
        return SELF_CORRECTION.match(text) and "correction_or_denial" in classify_mention_types(text)

    def neighbor(number):
        row = conn.execute(
            "SELECT r.id,r.created_at FROM records_v1 r JOIN records_v1_branch_memberships b "
            "ON b.record_rowid=r.id WHERE r.record_id=? AND r.role=? AND r.conversation_id=? "
            "AND r.source_kind=? AND b.branch_id=? AND b.position=? AND r.conflict_group_id IS NULL",
            (f"m{number}", hit["role"], ROOM, SOURCE, BRANCH, number - 1)).fetchone()
        if not row or not can_read_record(conn, OWNER, row["id"]):
            return None
        if bounds.get("applied"):
            instant = datetime.fromisoformat(row["created_at"].replace("Z", "+00:00"))
            start = datetime.fromisoformat(bounds["created_at_start"].replace("Z", "+00:00"))
            end = datetime.fromisoformat(bounds["created_at_end_exclusive"].replace("Z", "+00:00"))
            if not start <= instant < end:
                return None
        return conn.execute("SELECT content FROM records_v1 WHERE id=?", (row["id"],)).fetchone()[0]

    end = start = int(hit["record_id"][1:])
    text = hit["content"]
    while correction(text) and end - start < LIMIT:
        text = neighbor(start - 1)
        if text is None:
            break
        start -= 1
    while end - start < LIMIT:
        following = neighbor(end + 1)
        if following is None or not correction(following):
            break
        end += 1
    return [f"m{number}" for number in range(start, end + 1)]


def recall(db, request, *, mode):
    if not isinstance(request, dict) or set(request) - {"query", "previous"}:
        raise ValueError("invalid fields")
    query, previous = request.get("query"), request.get("previous", "")
    if (not all(isinstance(v, str) and len(v) <= 500 and not SECRET_MARKER.search(v)
                and "\x00" not in v for v in (query, previous)) or not query.strip()):
        raise ValueError("invalid text")
    result = dict(ok=True, mode=mode, action="miss", evidence=[])
    query = query.strip()
    if CASUAL.fullmatch(query) or NO_RECALL.search(query):
        return dict(result, action="skip")
    if FOLLOW_UP.fullmatch(query):
        if not previous.strip() or CASUAL.fullmatch(previous.strip()) or NO_RECALL.search(previous):
            return dict(result, action="clarify")
        query = previous.strip()
    elif not any(pattern.search(query) for pattern in (RECALL, LOOK_BACK, FORGOT, QUESTION)):
        return dict(result, action="skip")

    def search(phrase):
        return adaptive_recall(phrase, agent_id=OWNER, db_path=str(db), read_only=True,
                               include_projection=False, limit=8)

    packet = search(query)
    if (packet.get("query_clarification") or {}).get("status") == "required":
        return dict(result, action="clarify")
    parts = _focus(query)
    clues = _cues(" ".join(parts))
    bounds = packet.get("record_time_filter") or {}
    dated = bounds.get("applied")
    # Conversation scaffolding (e.g. “放哪儿了”) can dominate the initial
    # search. Ground the excerpt in topic words, not a question or a clock.
    def grounded(result):
        return [hit for hit in result.get("memories", []) if dated
                or clues.intersection(_cues(_body(hit["content"])))]

    hits = grounded(packet)
    if not hits and not dated and parts and " ".join(parts) != query:
        hits = grounded(search(" ".join(parts)))
    selected = {}
    with closing(_connect_readonly(str(db))) as conn:
        conn.execute("BEGIN")
        for hit in hits:
            if hit["record_id"] in selected:
                continue
            group = _with_corrections(conn, hit, bounds)
            if len(selected.keys() | set(group)) > LIMIT:
                break
            for ref in group:
                selected[ref] = _evidence(conn, ref, clues)
            if len(selected) == LIMIT:
                break
    if selected:
        result.update(action="recall", evidence=list(selected.values()))
    return result
