"""Replay a pickup, a reschedule and a corrected completion across synthetic rooms."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from backend.memory.identity import register_agent
from backend.memory.pickup_handoff import PickupRoom
from backend.memory.projection import claim_provenance
from backend.memory.records_v1 import COMPACT_RECORD_SCHEMA_VERSION, import_record_package


SOURCE = "synthetic_conversation"
OWNER = "pickup-demo"
BRANCH = "main"


def utterance(room, position, text, time, *, role="user", branch=BRANCH):
    record_id = f"{room}-{branch}-{position + 1}"
    return {
        "record_id": record_id, "source_kind": SOURCE, "source_ref": f"synthetic://{room}/{record_id}",
        "conversation_id": room, "branch_memberships": [{"branch_id": branch, "position": position}],
        "message_id": record_id, "role": role, "content": text, "created_at": time,
        "verified": False, "authority": "synthetic", "source_cutoff_at": time,
    }


def archive(directory, db, records, *, owner=OWNER):
    with TemporaryDirectory(dir=directory) as staging:
        package = Path(staging) / "incoming.json"
        package.write_text(json.dumps({"schema_version": COMPACT_RECORD_SCHEMA_VERSION, "records": records},
                                      ensure_ascii=False), encoding="utf-8")
        import_record_package(str(package), db_path=db, owner_agent_id=owner, actor="local-demo")


def two_pickups(directory, db, book):
    parcel = utterance("plans", 0, "周日去取快递。", "2026-12-02T10:00:00+08:00")
    archive(directory, db, [parcel])
    plans = PickupRoom(db, OWNER, SOURCE, "plans", BRANCH, book)
    handle = plans.receive(parcel["record_id"])["handoff"]
    line = "那我明天顺路去拿。"
    examples = []
    for name, day, lead in (
        ("book", 4, "我给那本书留了个位置。"),
        ("parcel", 5, "那个快递我也腾好地方了。"),
        ("unsure", 5, "先抱一会儿。"),
    ):
        room = PickupRoom(db, OWNER, SOURCE, name, BRANCH, handle)
        context = utterance(name, 0, lead, f"2026-12-{day:02d}T09:00:00+08:00")
        question = utterance(name, 1, line, f"2026-12-{day:02d}T09:01:00+08:00")
        archive(directory, db, [context, question])
        answer = room.receive(question["record_id"])
        examples.append((lead, answer))
    choice = utterance("unsure", 2, "快递。", "2026-12-05T09:02:00+08:00")
    archive(directory, db, [choice])
    clarified = PickupRoom(db, OWNER, SOURCE, "unsure", BRANCH, handle).receive(choice["record_id"])
    return {"question": line, "examples": examples, "choice": choice["content"], "clarified": clarified}


def run(directory):
    db = str(directory / "records.sqlite3")
    register_agent(OWNER, "Local synthetic household", actor="local-demo", db_path=db)
    original = utterance("A", 0, "我约好了周五去书店取书。", "2026-11-30T12:00:00+08:00")
    change = utterance("A", 1, "因为书店周五盘点，取书改到周六。", "2026-12-01T12:00:00+08:00")
    archive(directory, db, [original, change])
    old_room = PickupRoom(db, OWNER, SOURCE, "A", BRANCH)
    first = old_room.receive(change["record_id"])["handoff"]

    # A new room starts with an opaque handoff. No old turns, search terms,
    # expected dates or chosen evidence IDs are passed into it.
    new_room = PickupRoom(db, OWNER, SOURCE, "B", BRANCH, first)
    opening = new_room.opening_note()
    mention = utterance("B", 0, "我给那本书留了个位置。", "2026-12-04T09:00:00+08:00")
    natural = utterance("B", 1, "那我明天顺路去拿。", "2026-12-04T09:01:00+08:00")
    archive(directory, db, [mention, natural])
    quiet = new_room.receive(mention["record_id"])
    recall = new_room.receive(natural["record_id"])
    saved = claim_provenance(recall["receipt"], OWNER, db_path=db)

    finished = utterance("B", 2, "书拿回来了。", "2026-12-05T15:00:00+08:00")
    archive(directory, db, [finished])
    completed = new_room.receive(finished["record_id"])
    later = PickupRoom(db, OWNER, SOURCE, "C", BRANCH, completed["handoff"])
    again = later.opening_note()
    question = utterance("C", 0, "那本书当时为什么改期呀？", "2026-12-07T18:00:00+08:00")
    archive(directory, db, [question])
    history = later.receive(question["record_id"])

    # Try a different continuation of the same completed handoff.
    correction = utterance("C-correction", 0, "我刚才说错了，那本书其实还没拿回来。", "2026-12-05T15:05:00+08:00")
    collected = utterance("D", 0, "我已经把那本书取回来了。", "2026-12-05T16:45:00+08:00")
    archive(directory, db, [correction, collected])
    correction_room = PickupRoom(db, OWNER, SOURCE, "C-correction", BRANCH, completed["handoff"])
    revised = correction_room.receive(correction["record_id"])
    following = PickupRoom(db, OWNER, SOURCE, "D", BRANCH, revised["handoff"])
    pending = following.opening_note()
    confirmed = following.receive(collected["record_id"])
    after_collection = PickupRoom(db, OWNER, SOURCE, "E", BRANCH, confirmed["handoff"]).opening_note()
    return {
        "opening": opening, "mention": mention["content"], "ordinary_mention": quiet["trace"],
        "natural_turn": natural["content"], "reminder": recall["reminder"], "evidence": recall["evidence"],
        "saved_recall_reason": json.loads(saved["claim"]["content"]), "receipt_id": recall["receipt"],
        "after_reopen": again, "final_handoff": completed["handoff"], "later_question": question["content"],
        "read_back": history["evidence"], "after_correction": pending, "after_collection": after_collection,
        "two_pickups": two_pickups(directory, db, first),
    }


def render(result):
    opening = result["opening"]
    reason = result["saved_recall_reason"]
    reminder = result["reminder"]
    done = result["after_reopen"]
    pending = result["after_correction"]
    collected = result["after_collection"]
    paired = result["two_pickups"]

    def citation(source):
        return f'- “{source["quote"]}”　`{source["record_id"]}` · `{source["source_ref"]}`'

    lines = [
        "# 取书换房 · 本地验收回执", "", "以下是虚构聊天，结果取自这次运行。", "",
        "## 新房开门", "",
        f'取{opening["item"]}。原约{opening["original_day"]}，现约{opening["current_day"]}，{opening["status"]}。', "",
        *(citation(source) for source in opening["evidence"].values()), "",
        "## 聊到它时", "",
        f'“{result["mention"]}”　{result["ordinary_mention"]["reason"]}', "",
        f'“{result["natural_turn"]}”　{reason["reason"]}', "",
        f'递回的安排为{reminder["current_day"]}，出处为 ' + "、".join(reason["evidence"]) + "。", "",
        f'召回回执 `{result["receipt_id"]}` 已存入本机验收库，可回查前一句、触发句和旧房的原话。', "",
        "## 办完再换房", "",
        f'“{done["evidence"]["done"]["quote"]}”　`{done["evidence"]["done"]["record_id"]}`。'
        f'再次打开便笺，取{done["item"]}的状态为{done["status"]}。便笺编号为 `{result["final_handoff"]}`。', "",
        f'后来问“{result["later_question"]}”，从原始记录读回了这两句。', "",
        *(citation(source) for source in result["read_back"]), "",
        "## 如果刚才说错了", "",
        "从同一句完成报告另开一间房，随后收到改口。两句原话都能展开。", "",
        citation(pending["evidence"]["retracted_done"]), citation(pending["evidence"]["completion_correction"]), "",
        f'下一间房的便笺写的是{pending["status"]}，约定仍在{pending["current_day"]}。', "",
        citation(collected["evidence"]["done"]), "",
        f'再次换房，状态是{collected["status"]}，出处指向后来再次确认拿到的原话。', "",
        "## 两件事都等着办", "",
        f'三间新房各自带着同一份取书、取快递的约定。第二句都是“{paired["question"]}”', "",
    ]
    for lead, answer in paired["examples"]:
        lines.extend([f'先说“{lead}”', ""])
        reminder = answer["reminder"]
        if reminder:
            lines.extend([f'接上的是{reminder["item"]}，约在{reminder["current_day"]}。', "",
                          *(citation(source) for source in answer["evidence"]), ""])
        else:
            lines.extend([f'“{answer["trace"]["reason"]}”　递回原话 {len(answer["evidence"])} 条。', ""])
    clarified = paired["clarified"]
    lines.extend([f'只补一句“{paired["choice"]}”　{clarified["trace"]["reason"]}', "",
                  *(citation(source) for source in clarified["evidence"]), ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save-to", type=Path, help="Keep the synthetic database and receipt in a new directory")
    args = parser.parse_args()
    if args.save_to:
        args.save_to.mkdir(parents=True, exist_ok=False)
        report = render(run(args.save_to))
        (args.save_to / "receipt.md").write_text(report, encoding="utf-8")
    else:
        with TemporaryDirectory() as tmp:
            report = render(run(Path(tmp)))
    print(report)


if __name__ == "__main__":
    main()
