"""Offline comparison lane. Rank pointers, never answers or replacement MCP results."""
from array import array
from collections import Counter, defaultdict
from contextlib import closing
import hashlib
import math
from pathlib import Path
import re

from . import semantic_incremental as inc
from . import semantic_shadow as core
from .identity import can_read_record, visible_record_rowids_query
from .query_caretaker import assess_question
from .records_v1 import _connect_readonly, _content_phase

MAX_BODIES = 8
# A comparison may locate candidates for these questions. It cannot settle their
# attribution, polarity or ordering. The ordinary constraint gate remains intact.
_CHECK = {"negation_or_revision", "order_or_count", "speaker_or_relationship"}
_STOP = re.compile(r"(?:别|不要|不用|停止|禁止|不许|无需|不想|不准).{0,5}(?:回忆|想起|找|查|搜|提|翻|召回)|排除|除外|仅|只有")


def _pairs(rows):
    """One or two adjacent turns. A gap, scope change or unknown role is a barrier."""
    previous = current = ()
    expected = None
    seen = set()
    for source, room, branch, pos, role, key in rows:
        scope = source, room, branch
        broken = expected != (*scope, pos) or role not in ("user", "assistant")
        expected = (*scope, pos + 1)
        if broken or role == "user":
            if current:
                pair = previous + current if len(previous) + len(current) <= MAX_BODIES else current
                if len(pair) <= MAX_BODIES and pair not in seen:
                    seen.add(pair)
                    yield pair
            previous = () if broken else current
            current = (key,) if role == "user" and key is not None else ()
        elif current and key is not None and len(current) <= MAX_BODIES:
            current += (key,)
    if current:
        pair = previous + current if len(previous) + len(current) <= MAX_BODIES else current
        if len(pair) <= MAX_BODIES and pair not in seen:
            yield pair


def _layout(db, agent, table, ranking):
    """Keep only group membership, aggregate weights and character postings in RAM."""
    import numpy as np

    sql, args = visible_record_rowids_query(db, agent)
    counts, tokens, lengths = Counter(), {}, {}
    users = set()
    for key, kind, ref, content, role in db.execute(
            f"SELECT id,source_kind,source_ref,content,role FROM records_v1 WHERE id IN ({sql})", args):
        if _content_phase(kind, ref) in (None, "final_answer"):
            if role == "user":
                users.add(key)
            codes = {ord(ch) for ch in set(content) if "\u4e00" <= ch <= "\u9fff"}
            tokens[key] = array("H", codes)
            lengths[key] = len(content)
            counts.update(codes)
    weights = {ch: math.log((len(tokens) + 1) / (freq + 1)) for ch, freq in counts.items()}

    # A visible process message occupies a position without scoring. A hidden
    # row leaves a gap in positions, so the two sides can never form a pair.
    stream = db.execute(f"""SELECT r.source_kind,r.conversation_id,m.branch_id,m.position,r.role,r.id
        FROM records_v1 r JOIN records_v1_branch_memberships m ON r.id=m.record_rowid
        WHERE r.id IN ({sql}) ORDER BY r.source_kind,r.conversation_id,m.branch_id,m.position,r.id""", args)
    groups, sizes, offsets, pieces = [], [], [], []
    postings = defaultdict(lambda: array("I"))
    starts, turns, members, positions = [], [], [], {}
    for ids in _pairs((s, r, b, p, role, i if i in tokens else None) for s, r, b, p, role, i in stream):
        groups.append(ids)
        if ranking == "exchange":
            starts.append(len(members))
            for key in ids:
                if key in users:
                    turns.append(len(members))
                if key not in positions:
                    positions[key] = len(sizes)
                    for code in tokens[key]:
                        postings[code].append(len(sizes))
                    sizes.append(max(80, lengths[key]) ** .20)
                    offsets.append(len(pieces))
                    pieces.extend(vid for _, _, vid in table[key][2])
                members.append(positions[key])
            continue
        for code in set().union(*(tokens[i] for i in ids)):
            postings[code].append(len(sizes))
        sizes.append(max(250, sum(lengths[i] for i in ids)) ** .15)
        offsets.append(len(pieces))
        pieces.extend(vid for i in ids for _, _, vid in table[i][2])
    boundaries = (np.asarray(starts), np.asarray(turns), np.asarray(members)) if starts else None
    return groups, np.asarray(sizes), np.asarray(offsets), np.asarray(pieces), weights, dict(postings), boundaries


def _exchange_scores(semantic, lexical, boundaries):
    """Balance sustained evidence with the best complete turn in each group."""
    import numpy as np

    starts, turns, members = boundaries
    first = np.searchsorted(turns, starts)
    if not np.array_equal(turns[first], starts):
        raise inc.Error("invalid_passage_boundaries")

    def standard(x):
        return (x - x.mean()) / max(x.std(), 1e-8)

    def average(x, at):
        return np.add.reduceat(x, at) / np.diff(np.r_[at, len(x)])

    # Each body casts one vote, however many chunks the original needed.
    sem, lex = semantic[members], lexical[members]
    turn = standard(average(sem, turns)) + standard(average(lex, turns))
    group_sem, group_lex = average(sem, starts), average(lex, starts)
    total = standard(group_sem) + standard(group_lex) + standard(np.maximum.reduceat(turn, first))
    return total, group_lex, (starts, turns, first, turn, standard(sem) + standard(lex))


def _entry(n, evidence):
    """Open the strongest body of the winning turn, using group-relative offsets."""
    import numpy as np

    starts, turns, first, turn, body = evidence
    stop = first[n + 1] if n + 1 < len(first) else len(turns)
    winner = first[n] + np.argmax(turn[first[n]:stop])
    lo = turns[winner]
    hi = turns[winner + 1] if winner + 1 < len(turns) else len(body)
    return int(lo - starts[n] + np.argmax(body[lo:hi]))


def _rank(db, agent, table, layout, scores, chars, limit):
    import numpy as np

    groups, sizes, offsets, pieces, weights, postings, boundaries = layout
    if not groups:
        return []
    lexical = np.zeros(len(sizes))
    for code in sorted(chars):
        if code in postings:
            lexical[np.asarray(postings[code])] += weights[code]
    lexical /= sizes
    semantic = np.maximum.reduceat(scores[pieces], offsets)
    if boundaries is None:
        values = np.column_stack((semantic, lexical))
        scaled = (values - values.mean(axis=0)) / np.maximum(values.std(axis=0), 1e-8)
        total = scaled.sum(axis=1)
    else:
        total, lexical, evidence = _exchange_scores(semantic, lexical, boundaries)
    result, taken = [], set()
    for n in np.argsort(-total, kind="stable"):
        ids = groups[n]
        if taken.intersection(ids) or lexical[n] <= 0:
            continue
        points, best = [], []
        for key in ids:
            rid, sha, spans = table[key]
            start, end, vid = max(spans, key=lambda s: scores[s[2]])
            best.append(scores[vid])
            if not can_read_record(db, agent, key):
                raise inc.Error("vector_visibility_mismatch")
            row = db.execute("SELECT record_id,content,content_sha256 FROM records_v1 WHERE id=?", (key,)).fetchone()
            if (not row or row[0] != rid or row[2] != sha or hashlib.sha256(row[1].encode()).hexdigest() != sha
                    or not 0 <= start < end <= len(row[1])):
                raise inc.Error("invalid_chunk_reference")
            points.append(dict(record_id=rid, expected_content_sha256=sha, offset=start, length=end-start))
        # The first pass can open just one original per group, with exactly
        # the same read budget as the single-record baseline.
        anchor = int(np.argmax(best)) if boundaries is None else _entry(n, evidence)
        result.append(dict(pointers=points, anchor=anchor,
                           similarity=float(best[anchor]), overlap=float(lexical[n])))
        taken.update(ids)
        if len(result) == limit:
            break
    return result


class PassageSearch:
    """Single-owner offline experiment. Reopen on any change of source or generation."""

    def __init__(self, db_path, agent, index_path, encoder, *, ranking="exchange"):
        if ranking not in ("peak", "exchange"):
            raise ValueError("invalid_passage_ranking")
        self._ranking = ranking
        self._source = Path(db_path).absolute()
        self._index = Path(index_path).absolute()
        self._agent = agent
        self._encoder = encoder
        self._saved = None

    def compare(self, query, limit=10):
        if type(limit) is not int or not 1 <= limit <= 10:
            raise ValueError("invalid_passage_limit")
        reasons = assess_question(query, None)["reasons"]
        result = dict(constraints=reasons, passages=[], production_accepted=False)
        chars = {ord(ch) for ch in query if "\u4e00" <= ch <= "\u9fff"}
        if len(chars) < 8 or set(reasons) - _CHECK or _STOP.search(query):
            return result
        signature = inc._signature(self._source)
        with closing(inc._open(self._index)) as index, closing(_connect_readonly(str(self._source))) as db:
            index.execute("BEGIN")
            db.execute("BEGIN")
            state = inc._state(index)
            inc._compatible(state, dict(inc._recipe(self._agent, self._encoder), source_sha256=signature[1]))
            if not state["complete"]:
                raise inc.Error("incomplete_vector_index")
            q = core.normalized([self._encoder.query(query)], self._encoder.dimensions)[0]
            scores = inc._scan_vectors(index, state, hashlib.sha256(), q)
            # Saved positions came from a verified generation, never from an
            # unverified replacement. Recheck source, agent and recipe per call.
            if self._saved is None or self._saved[0] != (signature, state):
                visible = inc._visible(db, self._agent)
                if len(visible) != state["records"]:
                    raise inc.Error("vector_visibility_mismatch")
                table = {key: (rid, sha, spans) for key, rid, sha, spans in
                         inc._occurrences(index, state, visible, hashlib.sha256())}
                layout = _layout(db, self._agent, table, self._ranking)
                self._saved = ((signature, state), table, layout)
            _, table, layout = self._saved
            result["passages"] = _rank(db, self._agent, table, layout, scores, chars, limit)
        if inc._signature(self._source) != signature:
            self._saved = None
            raise inc.Error("source_changed_during_query")
        return result
