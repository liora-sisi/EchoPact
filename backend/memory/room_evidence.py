"""Bounded archive reads and immutable, evidence-linked handoffs for local rooms."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from .identity import IdentityError, can_read_record, require_all_claim_evidence_visible
from .projection import _canonical_hash, _claim_id, _sha256_text, build_projection
from .quote_window import body_start
from .recall_projection import _claim_freshness, _conflict_annotations
from .reviewed_topics import BRANCH_ROWS


MAX_TURNS = 32
MAX_CHARS = 400
RECORD_FIELDS = "r.id,r.record_id,r.role,r.source_ref,r.created_at,r.content_sha256,r.conflict_group_id"
SELF_CORRECTION = re.compile(
    r"^(?:(?:不对|等等|(?:我(?:刚才|刚刚|刚|之前)?|(?:刚才|刚刚|之前)我?)?"
    r"(?:说错了|记错了)|(?:我)?更正一下)[，,。！!：:\s]*){1,2}"
)


def starts_correction(text):
    return SELF_CORRECTION.match(text[body_start(text):].lstrip()) is not None


def _store(db_path, agent_id, kind, rule, payload, evidence):
    # Immutable snapshots let a retried or earlier turn keep its own branch.
    body = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    evidence = sorted(set(evidence))
    key = rule + ":" + _canonical_hash([body, evidence])
    build_projection([{"claim_key": key, "claim_kind": kind, "content": body,
                       "evidence_record_ids": evidence}],
                     agent_id=agent_id, rule_id=rule, db_path=db_path)
    return _claim_id(agent_id, key)


@dataclass(frozen=True)
class EvidenceRoom:
    db_path: str
    agent_id: str
    source: str
    room: str
    branch: str
    incoming: str | None = None
    rules = ()

    def _claim(self, conn, handle):
        claim = conn.execute(
            "SELECT id,content,source_hash,claim_version,rule_id FROM projection_claims "
            "WHERE claim_id=? AND agent_id=? AND status='active'",
            (handle, self.agent_id),
        ).fetchone()
        if not claim or claim["rule_id"] not in self.rules:
            raise ValueError("换房便笺不可用")
        try:
            require_all_claim_evidence_visible(conn, self.agent_id, claim["id"])
        except IdentityError:
            raise ValueError("换房便笺不可用") from None
        if _claim_freshness(conn, claim["id"], claim["source_hash"])["freshness"] != "fresh":
            raise ValueError("便笺所引的原话发生了变化")
        for conflict in _conflict_annotations(conn, self.agent_id, claim["id"]):
            decision = conflict.get("latest_decision") or {}
            target = {"claim_id": handle, "claim_version": claim["claim_version"]}
            if decision.get("decision") != "confirm_claim" or decision.get("target_claim") != target:
                raise ValueError("这份便笺有争议，尚不能采用单一结论")
        linked = conn.execute("SELECT r.record_id FROM claim_evidence e JOIN records_v1 r "
                              "ON r.id=e.record_rowid WHERE e.claim_rowid=?", (claim["id"],))
        return claim["rule_id"], json.loads(claim["content"]), {row["record_id"] for row in linked}

    def _read_body(self, conn, row):
        if not can_read_record(conn, self.agent_id, row["id"]):
            raise ValueError("本轮需要的短对话不可用")
        body = conn.execute("SELECT CASE WHEN length(content)<=? THEN content END FROM records_v1 WHERE id=?",
                            (MAX_CHARS, row["id"])).fetchone()[0]
        if body is None or _sha256_text(body) != row["content_sha256"]:
            raise ValueError("这句原话超出试用长度或与归档指纹不一致")
        return body

    def _quotes(self, conn, record_ids, turns=()):
        known = {r["record_id"]: r for r in turns}
        quotes = {}
        for rid in record_ids:
            if rid in known:
                row = known[rid]
                body = row["content"]
            else:
                row = conn.execute("SELECT " + RECORD_FIELDS + " FROM records_v1 r WHERE r.record_id=?",
                                   (rid,)).fetchone()
                if row is None:
                    raise ValueError("便笺的出处不可用")
                body = self._read_body(conn, row)
            quotes[rid] = {"record_id": rid, "source_ref": row["source_ref"], "quote": body,
                           "role": row["role"], "created_at": row["created_at"]}
        return quotes

    def _rows_through(self, conn, record_id):
        rows = conn.execute(
            "SELECT b.position," + RECORD_FIELDS + " " + BRANCH_ROWS + " ORDER BY b.position,r.created_at,r.id LIMIT ?",
            (self.branch, self.room, self.source, MAX_TURNS + 1),
        ).fetchall()
        turns = []
        for i, row in enumerate(rows[:MAX_TURNS]):
            if i + 1 < len(rows):
                following = rows[i + 1]
                if (row["position"] is None) != (following["position"] is None):
                    raise ValueError("这段记录混用了两种发言顺序")
                key = "created_at" if row["position"] is None else "position"
                if row[key] == following[key]:
                    raise ValueError("无法确定这段记录的发言先后")
            turns.append(dict(row))
            if row["record_id"] == record_id:
                return turns
        raise ValueError("本房限定范围内没有这条发言")

    def _turns_through(self, conn, record_id):
        return [{**row, "content": self._read_body(conn, row)}
                for row in self._rows_through(conn, record_id)]
