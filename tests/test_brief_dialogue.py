"""Brief dialogue reopens only grounded topics without changing independent recall."""
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest

from backend.mcp import brief_dialogue as dialogue
from backend.memory import summary_window_trial as trial
from backend.memory.identity import set_owner
from scripts import summary_topic_index as topics
from test_summary_window_trial import add_row, draft, pilot


FIRST = "放在展厅的两本相册叫什么名字？"
NEXT = "就那几本相册，后来呢？"


@pytest.fixture
def pair(pilot):
    gateway, pilot_dir, scope = pilot
    db = pilot_dir.parent / "source #.sqlite3"
    add_row(db, 5, "展厅的两本相册都放在书架上了。")
    add_row(db, 6, "先把相册放进纸箱吧。", role="user")
    add_row(db, 7, "已经移进纸箱了。")
    add_row(db, 8, "雨伞挂在门口了。")
    directory = pilot_dir.parent / "pair"
    trial.freeze(gateway, directory, {**scope, "start": 5, "count": 4})
    w = trial.current(gateway, directory)
    answer = draft(None)
    template = answer["events"].pop()
    for n, (label, refs) in enumerate([("展厅的两本相册", ["s1"]), ("已经移进纸箱", ["s2", "s3"]),
                                       ("雨伞挂在门口", ["s4"])], 1):
        fact = dict(template["facts"][0], text=label, evidence_ids=refs,
                    event=dict(status="happened", occurred_at_ref=None))
        answer["events"].append(dict(template, event_id=f"e{n}", topic=label, facts=[fact]))
    answer["relations"] = [dict(from_event="e2", to_event="e1", kind="updates",
                                evidence_ids=["s3", "s1", "s2"])]
    receipt = trial.submit(directory, w[0], window=trial.fingerprint(w[0]), provider="human",
                           model="fixture", answer=answer)
    trial.record_review(directory, w, answer_hash=receipt["first_answer"], passed=True, note="checked")
    path = topics.publish(gateway, [directory], directory / "indexes", with_changes=True)
    other = topics.publish(gateway, [directory], directory / "indexes")
    assert path != other and "书架" not in path.read_text(encoding="utf-8")
    return replace(gateway, reviewed_topic_index=str(path)), replace(gateway, reviewed_topic_index=str(other))


def ask(chat, query=NEXT, *, room="current", branch="a", turn=2):
    return chat.ask(query, room=room, branch=branch, turn=turn)


def ordinary(gateway, query=NEXT):
    return gateway.recall(dict(query=query, detail="brief"))


def test_asides_cost_no_search_and_preserve_an_exact_one_time_resume(pair, monkeypatch):
    gateway, _ = pair
    chat = dialogue.BriefDialogue(gateway)
    first = ask(chat, FIRST, turn=1)
    offered = deepcopy(first["reviewed_topic"]["originals"])
    first["reviewed_topic"]["originals"][0]["expand"]["offset"] += 42
    with monkeypatch.context() as m:
        m.setattr(type(gateway), "recall", lambda *a: pytest.fail("unexpected archive lookup"))
        m.setattr(dialogue.topics, "load_for_brief", lambda *a: pytest.fail("unexpected index read"))
        for turn, text in enumerate(["噗哈哈哈哈😂", "嗯，知道了~", "好啦，你接着说吧。"], 2):
            assert ask(chat, text, turn=turn) is None
    query = "刚 刚，那个呀～"
    result = ask(chat, query, turn=5)
    hint = result.pop("reviewed_topic")
    assert result == ordinary(gateway, query)
    assert hint["originals"] == offered
    assert hint["reason"] == "resume_reviewed_topic" and hint["change_available"]
    assert hint["intervening_asides"] == 3
    follow = ask(chat, "后来呢？", turn=6)["reviewed_topic"]
    assert follow["reason"] == "previous_reviewed_topic"
    assert gateway.expand(follow["originals"][-1]["expand"])["content"] == "已经移进纸箱了。"
    assert ask(chat, "后来呢？", turn=7) == ordinary(gateway, "后来呢？")


@pytest.mark.parametrize("query", ["刚才那件事，后来怎么样了？", "刚刚那个后来呢？",
                                    "哈哈哈哈，老公，刚才那个后来呢？", "嗯，嘿嘿。就那几本相册，后来呢？",
                                    "老公，刚才我们说的那个呀，后来呢？", NEXT, "那后来呢？"])
def test_same_reviewed_pair_after_two_light_turns(pair, query):
    gateway, _ = pair
    chat = dialogue.BriefDialogue(gateway)
    ask(chat, FIRST, turn=1)
    assert ask(chat, "亲亲你，嘿嘿～😘") is None
    assert ask(chat, "我听着呢。", turn=3) is None
    result = ask(chat, query, turn=4)
    hint = result.pop("reviewed_topic")
    assert result == ordinary(gateway, query)
    assert hint["intervening_asides"] == 2 and hint["relation"] == "updates"
    assert [p["expand"]["record_id"] for p in hint["originals"]] == [f"fiction-{n}" for n in (5, 6, 7)]


@pytest.mark.parametrize("query", ["哈哈，雨停了，刚刚那个呀", "刚才那个呀，不过这次是另外几本。",
                                    "先别管相册，我们说说展厅里的灯。", "嗯，刚才那件事是谁先说的？",
                                    "相册，刚才那件事，后来呢？", "嗯？", "嗯" * 49])
def test_no_clipping_of_meaningful_clauses_or_unrecognized_reactions(pair, query):
    gateway, _ = pair
    chat = dialogue.BriefDialogue(gateway)
    ask(chat, FIRST, turn=1)
    assert ask(chat, query) == ordinary(gateway, query)


def test_ending_a_chat_skips_search_and_clears_the_topic(pair, monkeypatch):
    gateway, _ = pair
    chat = dialogue.BriefDialogue(gateway)
    ask(chat, FIRST, turn=1)
    with monkeypatch.context() as m:
        m.setattr(type(gateway), "recall", lambda *a: pytest.fail("unexpected archive lookup"))
        assert ask(chat, "好啦，晚安。") is None
    assert ask(chat, "刚刚那个呀", turn=3) == ordinary(gateway, "刚刚那个呀")


def test_no_change_can_reopen_an_ordinary_topic_but_cannot_invent_an_outcome(pair):
    _, gateway = pair
    chat = dialogue.BriefDialogue(gateway)
    first = ask(chat, FIRST, turn=1)["reviewed_topic"]
    assert ask(chat, "谢谢你！") is None
    hint = ask(chat, "就那个呀", turn=3)["reviewed_topic"]
    assert hint["originals"] == first["originals"] and "change_available" not in hint
    assert ask(chat, "后来呢？", turn=4) == ordinary(gateway, "后来呢？")
    ask(chat, FIRST, turn=5)
    assert ask(chat, "哈哈哈", turn=6) is None
    assert ask(chat, "刚才那个后来呢", turn=7) == ordinary(gateway, "刚才那个后来呢")


@pytest.mark.parametrize("block", ["room", "branch", "gap", "too_many", "reset", "other_object",
                                  "date", "correction", "end", "opt_out", "repeated_resume"])
def test_ambiguous_or_interrupted_dialogue_cannot_revive_an_earlier_hit(pair, block):
    gateway, _ = pair
    chat = dialogue.BriefDialogue(gateway)
    ask(chat, FIRST, turn=1)
    assert ask(chat, "嗯嗯") is None
    when = 4
    if block == "too_many":
        for t in (3, 4, 5):
            assert ask(chat, "嘿嘿", turn=t) is None
        when = 6
    elif block == "reset":
        chat.clear()
        when = 3
    elif block != "gap":
        text = {"other_object": "哈哈哈，窗台那盆草莓冒芽啦。", "correction": "哦不对，是另一批。",
                "end": "好啦，晚安。", "opt_out": "别查那个了", "date": "改到周三吧。",
                "repeated_resume": "刚刚那个呀"}.get(block, "哈哈")
        ask(chat, text, room="new" if block == "room" else "current", branch="b" if block == "branch" else "a", turn=3)
    query = "刚刚那个呀"
    assert ask(chat, query, turn=when) == ordinary(gateway, query)
    assert ask(chat, turn=when+1) == ordinary(gateway)


@pytest.mark.parametrize("block", ["unoffered", "acl", "budget", "branch_changed", "missing_index"])
def test_reopening_rechecks_the_whole_window_after_asides(pair, block, monkeypatch):
    gateway, _ = pair
    chat = dialogue.BriefDialogue(gateway)
    ask(chat, FIRST, turn=1)
    assert ask(chat, "木嘛！") is None
    if block == "acl":
        set_owner("fiction-8", "agt-peer", actor="test", db_path=gateway.db_path)
    elif block == "branch_changed":
        add_row(Path(gateway.db_path), 9, "稍等，之前说错了。")
    elif block == "missing_index":
        Path(gateway.reviewed_topic_index).unlink()
    elif block == "budget":
        monkeypatch.setattr(dialogue, "_fits_brief", lambda packet: False)
    else:
        chat = dialogue.BriefDialogue(gateway)
    query = "说回刚才那件事。"
    assert ask(chat, query, turn=3) == ordinary(gateway, query)


@pytest.mark.parametrize("query", [NEXT, "那后来呢", "就 那 几 本 相 册 然 后 怎 么 样 了 呀？"])
def test_one_hop_keeps_original_ranking_and_all_reviewed_evidence(pair, query):
    gateway, old = pair
    chat = dialogue.BriefDialogue(gateway)
    base = ordinary(old, query)
    assert ask(chat, query) == base == ordinary(gateway, query)
    assert ask(chat, FIRST, turn=1) == ordinary(old, FIRST)
    packet = ask(chat, query)
    hint = packet.pop("reviewed_topic")
    assert packet == base
    assert (hint["relation"], hint["reason"]) == ("updates", "previous_reviewed_topic")
    assert [(p["role"], p["reason"], gateway.expand(p["expand"])["content"]) for p in hint["originals"]] == [
        ("assistant", "before", "展厅的两本相册都放在书架上了。"),
        ("user", "after", "先把相册放进纸箱吧。"),
        ("assistant", "after", "已经移进纸箱了。")]
    assert ask(chat, query, turn=3) == base
    chat = dialogue.BriefDialogue(old)
    ask(chat, FIRST, turn=1)
    assert ask(chat, query) == base


@pytest.mark.parametrize("override", [dict(room="other"), dict(branch="b"), dict(turn=3),
                                      dict(query="就那几本杂志，后来呢？"), dict(query="下周三呢？"),
                                      dict(query="上一间房后来呢？"), dict(query="天气真好呀。"),
                                      dict(query="一共有几本相册？"), dict(query="那几本相册分别叫什么？")])
def test_new_object_scope_or_gap_does_not_inherit(pair, override):
    gateway, _ = pair
    chat = dialogue.BriefDialogue(gateway)
    assert "reviewed_topic" in ask(chat, FIRST, turn=1)
    assert ask(chat, **override) == ordinary(gateway, override.get("query", NEXT))
    assert ask(chat, turn=3) == ordinary(gateway)


@pytest.mark.parametrize("block", ["opt_out", "no_space", "hidden", "drift", "damaged"])
def test_one_bad_or_missing_record_withholds_the_whole_addition(pair, monkeypatch, block):
    gateway, _ = pair
    chat = dialogue.BriefDialogue(gateway)
    ask(chat, FIRST, turn=1)
    if block == "opt_out":
        with monkeypatch.context() as m:
            m.setattr(type(gateway), "recall", lambda *a: pytest.fail("explicit opt-out must not search"))
            assert ask(chat, "别再翻旧话了。") is None
    elif block == "no_space":
        monkeypatch.setattr(dialogue, "_fits_brief", lambda packet: False)
    elif block == "hidden":
        # This fourth record is part of the reviewed window though not part of the pair.
        set_owner("fiction-8", "agt-peer", actor="test", db_path=gateway.db_path)
    elif block == "drift":
        add_row(Path(gateway.db_path), 9, "我刚才弄错了。")
    else:
        Path(gateway.reviewed_topic_index).write_text("{}", encoding="utf-8")
    assert ask(chat) == ordinary(gateway)


@pytest.mark.parametrize("other", ["updates", "corrects", "conflicts", "fork", "related"])
def test_only_a_whole_isolated_change_can_be_indexed(other):
    answer = dict(events=[dict(event_id=f"e{i}") for i in range(3)], relations=[
        dict(from_event="e1", to_event="e0", kind="corrects", evidence_ids=["s1", "s0"]),
        dict(from_event="e2", to_event="e0" if other == "fork" else "e1",
             kind="updates" if other == "fork" else other, evidence_ids=["s1", "s2"])])
    positions = {f"s{i}": (i, 0, 6) for i in range(3)}
    events = [dict(spans=[p]) for p in positions.values()]
    topics._link_changes(answer, events, positions)
    if other == "related":
        assert events[0].pop("change") == dict(kind="corrects", target=1, before=[(0, 0, 6)], after=[(1, 0, 6)])
    assert not any("change" in e for e in events)


@pytest.mark.parametrize("bad", ["reversed", "unrelated", "one_sided", "both_sides", "same_message"])
def test_relation_must_be_grounded_in_both_events_in_order(bad):
    link = dict(kind="updates", from_event="e2", to_event="e1", evidence_ids=["s0", "s1"])
    answer = dict(events=[dict(event_id="e1"), dict(event_id="e2")], relations=[link])
    positions = dict(s0=(0, 0, 5), s1=(1, 0, 5), s2=(2, 0, 5))
    if bad == "reversed":
        positions["s0"], positions["s1"] = positions["s1"], positions["s0"]
    if bad == "same_message":
        positions["s1"] = (0, 5, 3)
    if bad == "unrelated":
        link["evidence_ids"].append("s2")
    if bad == "one_sided":
        link["evidence_ids"].pop()
    events = [dict(spans=[positions["s0"]]), dict(spans=[positions["s1"]])]
    if bad == "both_sides":
        events[1]["spans"].append(positions["s0"])
    topics._link_changes(answer, events, positions)
    assert not any("change" in e for e in events)


@pytest.mark.parametrize("change", ["missing_later", "unoffered", "out_of_order", "not_cited", "negative_index"])
def test_even_a_well_hashed_file_cannot_supply_an_unsupported_update(pair, change):
    gateway, _ = pair
    index = trial._read(Path(gateway.reviewed_topic_index))
    link = index["windows"][0]["events"][0]["change"]
    if change == "missing_later":
        link["after"].pop()  # Only the request, not the quoted reply.
    elif change == "unoffered":
        link["before"] = link["after"][:1]
    elif change == "out_of_order":
        link["after"].reverse()
    elif change == "not_cited":
        link["after"][-1][2] -= 1
    else:
        link["target"] = -2
    changed = Path(gateway.reviewed_topic_index).with_name(f"reviewed-topics-{trial.fingerprint(index)}.json")
    changed.write_bytes(trial.compact(index))
    updated = replace(gateway, reviewed_topic_index=str(changed))
    chat = dialogue.BriefDialogue(updated)
    ask(chat, FIRST, turn=1)
    assert ask(chat) == ordinary(updated)
