"""Classify visible archive parts without loading any summary or provider code."""
import re

MAX_MEMBERSHIPS = 64
SOURCE_KINDS = {"chatgpt-official-export-v1", "codex-app-server-v1"}
PROCESS_PHASES = {"thoughts", "reasoning_recap", "commentary"}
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
