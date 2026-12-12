"""Offline suggestions for a complete, reviewed exchange. No summary embeddings."""
from __future__ import annotations

from collections import defaultdict
from contextlib import closing, ExitStack
from pathlib import Path
import re

from backend.memory import reviewed_topics as topics
from backend.memory import semantic_incremental as vectors
from backend.memory import semantic_shadow as core
from backend.memory.query_caretaker import assess_question
from backend.memory.quote_window import starts_correction
from backend.memory.dialogue_reference import declines_lookup
from backend.memory.records_v1 import _connect_readonly, _content_phase
from . import topic_notice


# Development gates for the local BGE experiment, not probabilities of truth.
MIN_SCORE = 0.53
MIN_LEAD = 0.03
# A budget for the whole reply shown in chat, independent of encoder chunks.
MAX_EXCHANGE_CHARS = 480
LOOK_BACK = re.compile(r"想起|还记得|我记得|记起来|以前|那[回次阵]|当时|曾经|印象里")
_GENERIC = topic_notice._SOCIAL | topics._cues("那种 那件 那个 那些 那样 事情 怎么 什么 还是 咱们 咱俩 我俩")


def _scope(gateway, encoder):
    source = Path(gateway.db_path).resolve(strict=True)
    return (source, vectors._frozen(source), gateway.agent_id, gateway.reviewed_topic_index,
            core.canonical_hash(vectors._recipe(gateway.agent_id, encoder)))


def _covered(length, ranges):
    end = 0
    for start, size in sorted(ranges):
        if start > end:
            return False
        end = max(end, start + size)
    return end == length


def _groups(conn, agent, window, rows):
    """Group one user with their consecutive spoken replies. Only folds can be skipped."""
    current = []
    for i, row in enumerate(rows):
        if row["role"] == "user":
            if current:
                yield tuple(current)
            current = [i]
        elif row["role"] != "assistant":
            current = []
        elif current:
            ref = conn.execute("SELECT source_ref FROM records_v1 WHERE id=?", (row["id"],)).fetchone()[0]
            phase = _content_phase(window["source"], ref)
            if phase in (None, "final_answer"):
                current.append(i)
            elif phase not in ("thoughts", "reasoning_recap"):
                current = []
    if current:
        # A window may end at a preliminary reply. Check the boundary, never
        # read or embed the next turn's content to complete a partial answer.
        scope = window["branch"], window["room"], window["source"]
        if topics.ends_turn(conn, agent, scope, rows[-1]["position"]):
            yield tuple(current)


def _inventory(conn, agent, index):
    records, matches, withheld = {}, {}, set()
    for wi, window in enumerate(index["windows"]):
        checked = topics._checked_window(conn, agent, window)
        if not checked:
            raise ValueError("reviewed window unavailable")
        rows, bodies = checked
        groups = tuple(_groups(conn, agent, window, rows))
        linked = {e["change"]["target"] for e in window["events"] if "change" in e}
        for ei, event in enumerate(window["events"]):
            ranges = defaultdict(list)
            for span in event["spans"]:
                i, start, size = span
                try:
                    topic_notice._passage(conn, agent, window, span)
                except ValueError:
                    continue
                row = rows[i]
                rid = row["record_id"]
                records[rid] = (row["role"], window["source"], bodies[i])
                ranges[i].append((start, size))
                if ei in linked or "change" in event or "followup" in event:
                    withheld.add(rid)
            for group in groups:
                if (not 2 <= len(group) <= 3
                        or not all(_covered(len(bodies[i]), ranges[i]) for i in group)):
                    continue
                ids = tuple(rows[i]["record_id"] for i in group)
                matches.setdefault(ids, (wi, ei, group))
    # Shared citations across titles are one exchange, never independent votes.
    # A reviewed change or pending reply belongs on the ordinary revision-aware path.
    for before, after in index.get("corrections", {}).get("pairs", ()):
        withheld.update((before[1], after[1]))
    return records, {ids: loc for ids, loc in matches.items() if not withheld.intersection(ids)}


def _matrix(records, encoder, donor):
    import numpy as np
    pieces, positions = {}, {}
    for rid, (_, source, body) in records.items():
        keys = []
        for a, b in core.chunks(body, encoder):
            key = vectors.piece_key(source, body[a:b])
            pieces[key] = body[a:b]
            keys.append(key)
        positions[rid] = keys
    if not pieces or len(pieces) > core.MAX_CHUNKS:
        raise ValueError("invalid reviewed vector set")
    ordered = list(pieces)
    encoded = []
    for start in range(0, len(ordered), vectors.ENCODE_BATCH):
        group = ordered[start:start + vectors.ENCODE_BATCH]
        result, _ = vectors.encode_pieces({k: pieces[k] for k in group}, encoder, previous=donor,
                                          require_cached=donor is not None)
        encoded.extend(result[k] for k in group)
    array = np.frombuffer(b"".join(encoded), dtype="<f4").reshape(len(ordered), encoder.dimensions)
    if not np.isfinite(array).all():
        raise ValueError("invalid reviewed vector")
    offset = {k: i for i, k in enumerate(ordered)}
    return array, {rid: tuple(offset[k] for k in keys) for rid, keys in positions.items()}


class ReviewedExchanges:
    """Host-owned matrix of authorized originals. No chat turns or original bodies kept."""

    def __init__(self, gateway, encoder, *, complete_index=None):
        self._scope = _scope(gateway, encoder)
        self._encoder = encoder
        self._attempted = self._scored = 0
        index = topics.load_index(gateway.reviewed_topic_index, gateway.agent_id, strict_corrections=True)
        if not index:
            raise ValueError("reviewed catalog required")
        self._catalog_sha = core.canonical_hash(index)
        with ExitStack() as stack:
            donor = None
            if complete_index is not None:
                donor = stack.enter_context(closing(vectors._open(Path(complete_index).resolve(strict=True))))
                donor.execute("BEGIN")
                state = vectors._state(donor)
                if not state["complete"]:
                    raise ValueError("incomplete vector generation")
                vectors._compatible(state, dict(vectors._recipe(gateway.agent_id, encoder),
                                                 source_sha256=core.file_digest(gateway.db_path)))
            with closing(_connect_readonly(gateway.db_path)) as conn:
                conn.execute("BEGIN")
                records, self._pairs = _inventory(conn, gateway.agent_id, index)
            self._roles = {rid: role for rid, (role, _, _) in records.items()}
            self._reading_count = sum(sum(len(records[rid][2]) for rid in ids) > MAX_EXCHANGE_CHARS
                                      for ids in self._pairs)
            self._vectors, self._positions = _matrix(records, encoder, donor)
        if _scope(gateway, encoder) != self._scope:
            raise ValueError("source changed while preparing reviewed exchanges")

    def counts(self):
        return dict(records=len(self._roles), pieces=len(self._vectors),
                    exchanges=len(self._pairs) - self._reading_count,
                    **({"reading_only": self._reading_count} if self._reading_count else {}))

    def comparisons(self):
        return self._attempted, self._scored

    def bound(self, gateway, index):
        return (_scope(gateway, self._encoder) == self._scope
                and core.canonical_hash(index) == self._catalog_sha)

    def _select(self, text):
        import numpy as np
        question = core.normalized([self._encoder.query(text)], self._encoder.dimensions)[0]
        values = np.einsum("ij,j->i", self._vectors, question)
        scores = {rid: max(float(values[i]) for i in indexes) for rid, indexes in self._positions.items()}
        winners = {}
        for role in ("user", "assistant"):
            ids = [rid for rid in scores if self._roles[rid] == role]
            if len(ids) < 2:
                return None
            winners[role] = max(ids, key=scores.get)
        selected = [ids for ids in self._pairs if ids[0] == winners["user"] and winners["assistant"] in ids[1:]]
        if len(selected) != 1:
            return None
        pair = selected[0]
        for role, rid in winners.items():
            rivals = [scores[k] for k in scores if k not in pair and self._roles[k] == role]
            if not rivals or scores[rid] < MIN_SCORE or scores[rid] - max(rivals) < MIN_LEAD:
                return None
            # A preliminary "I'll decide" cannot outvote an unrelated final reply.
            if role == "assistant" and (scores[pair[-1]] < MIN_SCORE or scores[pair[-1]] <= max(rivals)):
                return None
        return self._pairs[pair]

    def suggest(self, gateway, index, text):
        # Spoken paragraphs are common. Preserve word boundaries for encoding,
        # and check the joined form too so a line break cannot split an opt-out.
        text = re.sub(r"[\r\n\t]+", " ", text).strip()
        if (not self._pairs or not LOOK_BACK.search(text) or declines_lookup(text)
                or assess_question(text, None)["decision"] != "eligible"
                or not topics._ordinary_plan(text) or not self.bound(gateway, index)):
            return None
        joined = text.replace(" ", "")
        if joined != text and (topic_notice._STOP.search(joined)
                               or starts_correction(joined) or not topics._ordinary_plan(joined)
                               or assess_question(joined, None)["decision"] != "eligible"):
            return None
        cues = topics._cues(LOOK_BACK.sub(" ", text)) - _GENERIC
        if not cues:
            return None
        self._attempted += 1
        chosen = self._select(text)
        self._scored += 1
        if not chosen or not self.bound(gateway, index):
            return None
        wi, ei, group = chosen
        window = index["windows"][wi]
        with closing(_connect_readonly(gateway.db_path)) as conn:
            conn.execute("BEGIN")
            checked = topics._checked_window(conn, gateway.agent_id, window)
            if not checked:
                return None
            rows, bodies = checked
            # A metaphor present only in the reply is not the speaker's subject.
            if not cues.intersection(topics._cues(bodies[group[0]])):
                return None
            for span in window["events"][ei]["spans"]:
                if span[0] in group:
                    topic_notice._passage(conn, gateway.agent_id, window, span)
            reading = sum(len(bodies[i]) for i in group) > MAX_EXCHANGE_CHARS
            points = []
            for i in group:
                point = dict(record_id=rows[i]["record_id"], expected_content_sha256=rows[i]["content_sha256"])
                if not reading:
                    point.update(offset=0, length=len(bodies[i]))
                points.append(dict(role=rows[i]["role"], expand=point))
        if _scope(gateway, self._encoder) != self._scope:
            return None
        if reading:
            # No excerpt, even of the opening question. A reader must open
            # the originals explicitly, with another visibility check.
            return wi, ei, dict(source_kind=window["source"], reason="long_exchange",
                                use="manual_reading_only", originals=points)
        return wi, ei, dict(source_kind=window["source"], reason="semantic_exchange",
                            use="prior_words_only", originals=points)
