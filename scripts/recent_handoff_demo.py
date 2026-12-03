"""A synthetic conversation, followed by ordinary messages in a fresh room."""

import argparse
from datetime import datetime, timedelta
from hashlib import sha256
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

from backend.mcp.readonly_server import ReadonlyGateway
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


def long_room(directory):
    """Use two real read paths on one isolated, synthetic branch."""
    db = directory / "long.sqlite3"
    register_agent(OWNER, "Synthetic", actor="test", db_path=str(db))
    start = datetime.fromisoformat("2026-11-01T07:00:00+08:00")
    lines = ["窗外的云缓缓飘过。路边又开了一点小花。中午有朋友来看展。" * 5 + str(i) for i in range(4000)]
    lines[8] = "闲聊。" * 1500 + "陶瓷胸针我放进了抽屉。"
    lines[9] = "我刚才说错了，是放进蓝色布袋了。"
    lines[-1] = "玻璃风铃挂到阳台上了。"
    rows = [utterance("long", i, text, (start + timedelta(seconds=100*i)).isoformat(),
                      role="user" if i in (9, 3999) or i % 2 == 0 else "assistant")
            for i, text in enumerate(lines)]
    archive(directory, str(db), rows)
    old = RecentRoom(str(db), OWNER, SOURCE, "long", BRANCH)
    key = old.leave(rows[-1]["record_id"], include_earlier=True)
    room = RecentRoom(str(db), OWNER, SOURCE, "fresh", BRANCH, key)
    before = sha256(db.read_bytes()).digest()
    log = [f"虚构旧房共 {len(lines)} 条，{sum(map(len, lines))} 个字符。"]
    for query, expected in (("先抱一会儿。", []), ("上次玻璃风铃挂在哪里？", [3999]),
                            ("上次陶瓷胸针放在哪儿？", [8, 9]), ("上次蓝莓蛋糕是什么口味？", [])):
        times = []
        for _ in range(5):
            t = perf_counter()
            reply = room.preview(query)
            times.append(1000 * (perf_counter() - t))
            assert reply["trace"]["evidence"] == [rows[n]["record_id"] for n in expected]
        count = sum(len(r["quote"]) for r in reply["evidence"])
        log.append(f"{query}  {reply['trace']['reason']}  引文 {count} 字，五次中位 {median(times):.1f} 毫秒。")
    follow = room.preview("后来放哪儿了？", previous="陶瓷胸针真好看。")
    first, change = follow["evidence"]
    gateway = ReadonlyGateway(str(db), OWNER)
    brief = gateway.recall({"query": "陶瓷胸针", "detail": "brief"})
    item = brief["memories"][0]
    assert item["record_id"] == first["record_id"] == rows[8]["record_id"]
    assert item["content_sha256"] == first["content_sha256"]
    assert "陶瓷胸针" in item["content_preview"]
    assert item["content_preview"] == lines[8][item["preview_start"]:item["preview_end"]]
    assert gateway.expand(item["possible_corrections"][0])["content"] == change["quote"] == lines[9]
    assert before == sha256(db.read_bytes()).digest()
    log.append(f"短清单从第 {item['preview_start'] + 1} 字开始。两个入口核对到同一句改口，库文件未变。")
    return "\n".join(log)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--long", action="store_true", help="跨过最近 32 条，核对两个只读入口")
    args = parser.parse_args()
    with TemporaryDirectory() as directory:
        print(long_room(Path(directory)) if args.long else render(run(Path(directory))))
