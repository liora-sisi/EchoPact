"""Reopen a synthetic conversation without passing yesterday's model context."""
from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from backend.memory.identity import register_agent
from backend.memory.pickup_continuity import PickupContinuity
from scripts.pickup_handoff_demo import BRANCH, OWNER, SOURCE, archive, utterance


EXAMPLE = [
    ("2026-12-10T14:00:00+08:00", "约好了周五去书店取书。"),
    ("2026-12-10T16:30:00+08:00", "因为书店盘点，取书改到周六。"),
    ("2026-12-11T09:00:00+08:00", "今天就去拿行吗？"),
    ("2026-12-12T13:00:00+08:00", "拿回来了。"),
    ("2026-12-13T10:00:00+08:00", "当时为什么改期来着？"),
]


def replay(directory, dialogue=EXAMPLE):
    """A new read-only reader for every line. Only save after the preview."""
    db = str(directory / "next-day.sqlite")
    register_agent(OWNER, "Synthetic", actor="local-demo", db_path=db)
    through = None
    steps = []
    for position, (at, text) in enumerate(dialogue):
        row = utterance("demo", position, text, at)
        if through:
            room = PickupContinuity(db, OWNER, SOURCE, "demo", BRANCH)
            result = room.follow(text, through=through, as_of=at)
            steps.append({"query": text, "at": at, **result})
        archive(directory, db, [row])
        through = row["record_id"]
    return steps


if __name__ == "__main__":
    with TemporaryDirectory() as temp:
        print(json.dumps(replay(Path(temp)), ensure_ascii=False, indent=2))
