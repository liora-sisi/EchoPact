"""Build a writer-only view. All citeable spans keep their original offsets."""
from __future__ import annotations

import json
import re

from .caretaker_summary import SummaryError


LOCAL_ONLY = re.compile(r"https?://|www\.|libfile_|file-[a-z0-9]{10,}|[\w.%+-]{1,64}@[\w.-]+\.[a-z]{2,}"
                        r"|(?<!\d)1[3-9]\d{9}(?!\d)", re.I)
_BLOCK = re.compile(r"libfile_|file-[a-z0-9]{10,}|(?<!\d)1[3-9]\d{9}(?!\d)|sandbox:|file://", re.I)
_START = re.compile(r"https?://|www\.|(?:mailto:)?[a-z0-9.!#$%&'*+/=?^_~-]{1,64}@[a-z0-9.-]+\.[a-z]{2,}"
                    r"|(?<![\w.+%-])@[a-z0-9_][a-z0-9._-]*", re.I | re.ASCII)
_UNSAFE = re.compile(r"@|mailto:|[a-z][a-z0-9+.-]*://|www\.", re.I | re.ASCII)


def ranges(text):
    """Scan before chunking, so a link over a 240-character cut cannot leak a suffix."""
    if _BLOCK.search(text):
        raise SummaryError("private_reference")
    hidden = []
    cursor = 0
    while match := _START.search(text, cursor):
        start, end = match.span()
        email = "@" in match[0]
        if not email:
            markdown = text[max(0, start-2):start] == "]("
            depth = 0
            while end < len(text):
                ch = text[end]
                if ch.isspace() or ch in "<>":
                    break
                if markdown and ch == ")":
                    if not depth:
                        break
                    depth -= 1
                if ch == "(":
                    depth += 1
                if ch == "\\":
                    raise SummaryError("private_reference")
                end += 1
            if (end == match.end() or (markdown and (end == len(text) or text[end] != ")"))
                    or (not markdown and re.search(r"[。，！？；]", text[start:end]))):
                raise SummaryError("private_reference")
        else:
            if start and re.match(r"[a-zA-Z0-9_.+%-]", text[start-1]):
                raise SummaryError("private_reference")
            if end < len(text) and text[end] in "_+-0123456789":
                raise SummaryError("private_reference")
            if match[0].lower().startswith("mailto:") and text[end:end+1] == "?":
                raise SummaryError("private_reference")
        kind = "账号" if match[0].startswith("@") else "邮箱" if email else "网址"
        hidden.append((start, end, kind))
        cursor = end
    return hidden


def pieces(text):
    cursor = 0
    for start, end, kind in ranges(text):
        yield cursor, start, None
        yield start, end, kind
        cursor = end
    yield cursor, len(text), None


def check_visible(text):
    if LOCAL_ONLY.search(text) or _UNSAFE.search(text):
        raise SummaryError("private_reference")


def redact(prepared, records):
    """Rebuild the span list, never placing a placeholder in the evidence catalogue."""
    payload = json.loads(prepared["messages"][1]["content"])
    catalog, dated = {}, []
    for row, source in zip(payload["records"], records, strict=True):
        spans, aligned = [], []
        body = source["content"]
        for start, end, kind in pieces(body):
            if kind:
                spans.append({"text": f"〔{kind}已隐藏〕"})
                aligned.append(" " * (end - start))
                continue
            check_visible(body[start:end])
            aligned.append(body[start:end])
            for offset in range(start, end, 240):
                stop = min(offset + 240, end)
                sid = f"s{len(catalog)+1}"
                quote = body[offset:stop]
                catalog[sid] = dict(record_id=row["record_id"], quote=quote, start=offset, end=stop)
                spans.append({"id": sid, "text": quote})
        row["spans"] = spans
        # Date extraction uses source coordinates, never the dates embedded in a URL.
        dated.append(dict(source, content="".join(aligned)))
    if not catalog:
        raise SummaryError("private_reference")
    prepared["catalog"] = catalog
    prepared["messages"][1]["content"] = json.dumps(payload, ensure_ascii=False)
    return dated
