"""Build a private sign-bit index from a completed, compatible local vector generation."""
from contextlib import closing
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

from backend.mcp.story_neighbors import ENTRY, HEADER, MAGIC, MAX_BYTES, inventory
from backend.memory import semantic_incremental as inc
from backend.memory.records_v1 import _connect_readonly


def build(db_path, agent, index_path, directory):
    import numpy as np

    directory = Path(directory).resolve(strict=True)
    source = Path(db_path).resolve(strict=True)
    stamp, digest = inc._signature(source)
    with closing(inc._open(Path(index_path).resolve(strict=True))) as idx, closing(
        _connect_readonly(str(source))
    ) as db:
        idx.execute("BEGIN")
        db.execute("BEGIN")
        state = inc._state(idx)
        inc._compatible(state, dict(agent_id=agent, source_sha256=digest, dimensions=512))
        if not state["complete"] or HEADER.size + ENTRY.size * state["chunks"] > MAX_BYTES:
            raise ValueError("incomplete or oversized generation")
        inc._scan_vectors(idx, state, hashlib.sha256())
        signs = [None]
        cursor = idx.execute("SELECT value FROM vectors ORDER BY id")
        while batch := cursor.fetchmany(1024):
            matrix = np.frombuffer(b"".join(r[0] for r in batch), dtype="<f4").reshape(-1, 512)
            if not np.isfinite(matrix).all():
                raise ValueError("invalid vectors")
            signs.extend(row.tobytes() for row in np.packbits(matrix >= 0, axis=1))
        visible = inc._visible(db, agent)
        if not visible or len(visible) != state["records"]:
            raise ValueError("source visibility changed")
        with TemporaryDirectory(dir=directory) as tmp:
            staging = Path(tmp) / "vectors"
            with staging.open("xb") as f:
                f.write(HEADER.pack(MAGIC, inventory(db, agent)))
                for key, _, _, spans in inc._occurrences(idx, state, visible, hashlib.sha256()):
                    for start, end, vid in spans:
                        f.write(ENTRY.pack(key, start, end, signs[vid]))
            if inc._frozen(source) != stamp:
                raise ValueError("source changed during export")
            staging.chmod(0o600)
            name = directory / ("story-" + inc.core.file_digest(staging) + ".bin")
            if name.exists():
                if inc.core.file_digest(name) != inc.core.file_digest(staging):
                    raise ValueError("existing story vector file changed")
            else:
                staging.rename(name)
            return name
