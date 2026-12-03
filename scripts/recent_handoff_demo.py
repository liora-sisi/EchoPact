"""A synthetic conversation, followed by ordinary messages in a fresh room."""

from pathlib import Path
from tempfile import TemporaryDirectory

from backend.memory.identity import register_agent
from backend.memory.recent_handoff import RecentRoom
from scripts.pickup_handoff_demo import BRANCH, OWNER, SOURCE, archive, utterance


def run(directory):
    db = str(directory / "recent.sqlite3")
    register_agent(OWNER, "Synthetic", actor="test", db_path=db)
    old = [
        "周五去取书。",
        "周日去取快递。",
        "周四去取画册。",
        "昨晚阳台上的薄荷开了小白花。",
        "陶瓷胸针我放进了抽屉。",
        "我刚才说错了，是放进蓝色布袋了。",
        "那家桂花米糕我喜欢少糖的。",
        "合唱排练定在星期三晚上。",
        "我给新相册起名叫《落雨也出门》。",
    ]
    current = [
        "先抱一会儿。",
        "上次去取画册约的哪天呀？",
        "上次阳台上的薄荷开了什么颜色的花呀？",
        "那枚陶瓷胸针我还挺喜欢的。",
        "后来到底放哪儿了？",
        "我又忘了，那家桂花米糕我喜欢哪种？",
        "上次合唱排练定在什么时候来着？",
        "你还记得新相册叫什么名字吗？",
    ]
    before = [utterance("old", i, text, f"2026-12-01T11:{i:02d}:00+08:00")
              for i, text in enumerate(old)]
    after = [utterance("new", i, text, f"2026-12-03T11:{i:02d}:00+08:00")
             for i, text in enumerate(current)]
    archive(directory, db, before + after)
    key = RecentRoom(db, OWNER, SOURCE, "old", BRANCH).leave(before[-1]["record_id"])
    room = RecentRoom(db, OWNER, SOURCE, "new", BRANCH, key)
    return [(turn["content"], room.receive(turn["record_id"])) for turn in after]


def render(results):
    lines = ["换房后的日常对话（虚构）", ""]
    for text, result in results:
        lines.append(f"新房  {text}")
        lines.append(f"判断  {result['trace']['reason']}")
        for source in result["evidence"]:
            lines.append(f"旧房  {source['quote']}  [{source['record_id']}]")
        lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        print(render(run(Path(directory))))
