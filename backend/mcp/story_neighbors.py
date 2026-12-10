"""Optional query by example over sign bits of original passage embeddings."""
from __future__ import annotations

from functools import lru_cache
import hashlib
import heapq
from pathlib import Path
import re
import struct

from backend.memory.identity import visible_record_rowids_query

MAGIC = b"EPSTORY1"
HEADER = struct.Struct(">8s32s")
ENTRY = struct.Struct(">qII64s")
MAX_BYTES = 64 * 1024**2


def inventory(conn, agent):
    """Bind the sidecar to the visible inventory, even across SQLite backups."""
    scope, args = visible_record_rowids_query(conn, agent)
    digest = hashlib.sha256(agent.encode() + b"\0")
    for key, rid, sha, source, room, branch in conn.execute(
        f"SELECT id,record_id,content_sha256,source_kind,conversation_id,branch_id "
        f"FROM records_v1 WHERE id IN ({scope}) ORDER BY id", args
    ):
        digest.update(struct.pack(">q", key))
        for field in (rid, sha, source, room, branch):
            raw = (field or "").encode()
            digest.update(struct.pack(">I", len(raw)))
            digest.update(raw)
    return digest.digest()


def configured():
    folder = Path(__file__).resolve().parents[2] / "deploy"
    files = list(folder.glob("story-*.bin"))
    if len(files) == 1 and not files[0].is_symlink() and files[0].is_file():
        return files[0]
    return None


def _stamp(path):
    s = path.stat()
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


@lru_cache(maxsize=1)
def _load(path, stamp):
    if not HEADER.size < stamp[2] <= MAX_BYTES or (stamp[2] - HEADER.size) % ENTRY.size:
        raise ValueError("invalid story vector size")
    data = path.read_bytes()
    if path.name != "story-" + hashlib.sha256(data).hexdigest() + ".bin" or _stamp(path) != stamp:
        raise ValueError("invalid story vector digest")
    magic, scope = HEADER.unpack_from(data)
    if magic != MAGIC:
        raise ValueError("unsupported story vectors")
    return scope, data


def _frozen(path):
    if any(Path(str(path) + suffix).exists() for suffix in ("-wal", "-journal")):
        raise ValueError("snapshot required")
    return _stamp(path)


@lru_cache(maxsize=2)
def _inventory(path, stamp, agent):
    from contextlib import closing
    from backend.memory.records_v1 import _connect_readonly
    with closing(_connect_readonly(str(path))) as db:
        value = inventory(db, agent)
    if _frozen(path) != stamp:
        raise ValueError("snapshot changed")
    return value


def nearest(path, db_path, agent, seeds):
    """Return bounded candidates only. A sign match is not a probability."""
    path, db_path = Path(path), Path(db_path)
    stamp = _frozen(db_path)
    scope, data = _load(path, _stamp(path))
    if scope != _inventory(db_path, stamp, agent):
        return []
    rows = memoryview(data)[HEADER.size:]
    vectors = {}
    for key, start, end, bits in ENTRY.iter_unpack(rows):
        if key in seeds and start <= seeds[key][0] and seeds[key][1] <= end:
            vectors.setdefault(key, int.from_bytes(bits, "big"))
    if not vectors:
        return []
    def ranked():
        for key, start, end, bits in ENTRY.iter_unpack(rows):
            if key in seeds:
                continue
            candidate = int.from_bytes(bits, "big")
            distance, anchor = min(((v ^ candidate).bit_count(), k) for k, v in vectors.items())
            if distance <= 128:
                yield distance, key, start, end, anchor
    result = heapq.nsmallest(48, ranked())
    return result if _frozen(db_path) == stamp else []


def shared_detail(left, right, topic):
    """Demand a concrete text overlap beyond the lookup word and conversational filler."""
    def grams(text, width):
        text = text.casefold().replace(topic.casefold(), " ")
        text = re.sub(r"老公|老婆|我们|这个|那个|就是|可以|哈哈|然后|之前|现在|时候|怎么|什么|还是|今天|已经", " ", text)
        return {word[i:i+width] for word in re.findall(r"[\u3400-\u9fff]+", text)
                for i in range(len(word)-width+1) if len(set(word[i:i+width])) >= 2}
    partial = any(topic[i:i+2] in right for i in range(len(topic)-1)
                  if re.fullmatch(r"[\u3400-\u9fff]{2}", topic[i:i+2]))
    width = 3 if partial else 5
    common = grams(left, width) & grams(right, width)
    if not partial and grams(left, 3) & grams(right, 3):
        # A shared Latin name or signature alone is weak evidence.
        tokens = [set(re.findall(r"[a-z]{5,}", s.casefold())) for s in (left, right)]
        return bool(common or tokens[0] & tokens[1])
    return bool(common)
