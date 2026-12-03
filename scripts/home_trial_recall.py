"""One local request over stdin. No database path, identity or mode in browser input."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.memory.home_trial import build, recall, record


PRIVATE = Path("D:/AI-workspace/.private/EchoPact/caretaker-api/home-trial-main36-v1")
DEMO = (
    ("user", "昨晚阳台上的薄荷开了小白花。"),
    ("user", "陶瓷胸针我放进了抽屉。"),
    ("user", "我刚才说错了，是放进蓝色布袋了。"),
    ("user", "那家桂花米糕我喜欢少糖的。"),
    ("assistant", "合唱排练定在星期三晚上。"),
    ("user", "我给新相册起名叫《落雨也出门》。"),
)


def demo_db(directory):
    rows = [record(i, role, text, f"2026-12-01T08:0{i}:00+08:00")
            for i, (role, text) in enumerate(DEMO)]
    return build(Path(directory) / "demo", rows)


def private_db():
    root = PRIVATE.resolve(strict=True)
    db = root / "records.sqlite3"
    marker = root / "ready.json"
    if (root != PRIVATE or db.resolve(strict=True) != db or marker.resolve(strict=True) != marker
            or any(Path(str(db) + suffix).exists() for suffix in ("-wal", "-shm", "-journal"))):
        raise ValueError("unverified location")
    stamp = json.loads(marker.read_text(encoding="utf-8"))
    if stamp["edition"] != "main36-body-v1" or stamp["sha256"] != sha256(db.read_bytes()).hexdigest():
        raise ValueError("unverified trial")
    return db


def dispatch(mode, request):
    if mode == "--demo":
        with TemporaryDirectory() as root:
            return recall(demo_db(root), request, mode="demo")
    if mode == "--private":
        return recall(private_db(), request, mode="private")
    raise ValueError("explicit local mode required")


def main():
    try:
        if len(sys.argv) != 2:
            raise ValueError("invalid arguments")
        raw = sys.stdin.buffer.readline(16385)
        if len(raw) > 16384:
            raise ValueError("request too large")
        result = dispatch(sys.argv[1], json.loads(raw.decode("utf-8")))
    except Exception:
        result = {"ok": False, "error": "unavailable"}
    sys.stdout.buffer.write((json.dumps(result, ensure_ascii=False) + "\n").encode("utf-8"))


if __name__ == "__main__":
    main()
