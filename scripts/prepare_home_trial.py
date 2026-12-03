"""Publish one body-only trial copy. The chat process never imports this module."""
from __future__ import annotations

from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from urllib.parse import parse_qs, urlsplit

from backend.memory.home_trial import build, record
from backend.memory.identity import can_read_record
from backend.memory.records_v1 import _connect_readonly
from backend.memory.reviewed_topics import BRANCH_ROWS, branch_fingerprint
from scripts.home_trial_recall import PRIVATE


OFFICIAL = "chatgpt-official-export-v1"
PLAN = PRIVATE.parent / "real-summary-rooms/main36-20261201/room-plan.json"
ARCHIVE = (PRIVATE.parent.parent / "2026-11-28-chatgpt-official-export-generation" /
           "echopact-chatgpt-official-codex.private.sqlite3")


def snapshot(db, plan):
    if (plan["source"] != OFFICIAL or "selection" in plan
            or plan["schema"] != "echo-room-summary-trial-v1"):
        raise ValueError("unrecognised source plan")
    scope = plan["branch"], plan["room"], plan["source"]
    with closing(_connect_readonly(str(db))) as conn:
        conn.execute("BEGIN")
        if branch_fingerprint(conn, scope) != plan["branch_sha256"]:
            raise ValueError("source branch changed")
        rows = conn.execute(
            "SELECT b.position,r.id,r.role,r.source_ref,r.created_at,r.content_sha256,r.conflict_group_id "
            + BRANCH_ROWS + " ORDER BY b.position", scope).fetchall()
        if [r["position"] for r in rows] != list(range(plan["records"])):
            raise ValueError("incomplete room")
        copied = []
        for row in rows:
            phase = parse_qs(urlsplit(row["source_ref"]).query, keep_blank_values=True).get("phase")
            if (row["role"], phase) not in (("user", None), ("assistant", ["final_answer"])):
                continue
            if row["conflict_group_id"] or not can_read_record(conn, plan["principal"], row["id"]):
                raise ValueError("body not available")
            text = conn.execute("SELECT content FROM records_v1 WHERE id=?", (row["id"],)).fetchone()[0]
            if sha256(text.encode()).hexdigest() != row["content_sha256"]:
                raise ValueError("changed original")
            copied.append(record(row["position"], row["role"], text, row["created_at"]))
    if not copied:
        raise ValueError("no body records")
    return copied


def publish(destination, rows):
    destination = Path(destination)
    if destination.exists() or destination.parent.resolve(strict=True) != destination.parent:
        raise ValueError("new protected location required")
    with TemporaryDirectory(dir=destination.parent) as staging:
        prepared = Path(staging) / "copy"
        db = build(prepared, rows)
        with closing(_connect_readonly(str(db))) as conn:
            actual = dict(conn.execute("SELECT record_id,content_sha256 FROM records_v1"))
            if actual != {r["record_id"]: sha256(r["content"].encode()).hexdigest() for r in rows}:
                raise ValueError("copy differs from originals")
        stamp = {"edition": "main36-body-v1", "records": len(rows),
                 "sha256": sha256(db.read_bytes()).hexdigest()}
        (prepared / "ready.json").write_text(json.dumps(stamp), encoding="utf-8")
        prepared.rename(destination)
    return {"body_records": len(rows), "characters": sum(len(r["content"]) for r in rows)}


def main():
    if sys.argv[1:] != ["--main36-body"]:
        raise SystemExit("Choose the approved body-only trial explicitly.")
    try:
        if any(p.resolve(strict=True) != p for p in (PLAN, ARCHIVE)):
            raise ValueError("unexpected location")
        plan = json.loads(PLAN.read_text(encoding="utf-8"))
        if plan["records"] != 3410 or plan["chars"] != 459357:
            raise ValueError("unexpected room")
        print(json.dumps(publish(PRIVATE, snapshot(ARCHIVE, plan))))
    except Exception:
        raise SystemExit("Trial was not prepared. Check the room plan, visibility and destination locally.") from None


if __name__ == "__main__":
    main()
