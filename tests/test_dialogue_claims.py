"""Real SQLite lookup over fictional records with a fixed vector candidate."""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from backend.mcp.active_dialogue import ActiveDialogue
from backend.mcp.delivery import DeliveryScope
from backend.mcp.everyday_recall import EverydayRecall
from backend.memory.identity import register_agent, set_owner
from backend.memory import semantic_shadow, summary_window_trial as trial
from scripts import summary_topic_index as topics
from test_everyday_recall import Search
from test_speaker_trace import gateway, line
from test_summary_window_trial import add_row, draft, pilot


OBJECT = "海风画册的封面换成浅蓝色"


def dialogue(tmp_path, text, *, role="assistant", reviewer=None, bound=False):
    rows = [line(0, "user", "这次封面用什么颜色？"), line(1, role, text), line(2, "user", "嗯嗯。")]
    g = gateway(tmp_path, rows)
    scope = (DeliveryScope.bind(g, room="A", branch="one", sources=[(rows[0]["source_kind"], "A", "main")])
             if bound else None)
    reader = EverydayRecall(g, search=Search(g, rows[1]["record_id"]), reviewer=reviewer, delivery=scope)
    return ActiveDialogue(reader, rehearsal=not bound)


def say(chat, text, turn=1):
    return chat.prepare(text, room="A", branch="one", turn=turn)


def held(chat, result, *, local=True):
    assert not result["quotes"] and "receipt" not in result
    if local:
        position, = result["reading_candidates"]
        assert "preview" not in position
        assert chat.reader.gateway.expand(position["expand"])["content"]
    else:
        assert "reading_candidates" not in result
    assert not say(chat, "就那个呀", 2)["quotes"]


@pytest.mark.parametrize("act", ["决定", "提议", "建议", "拍板"])
@pytest.mark.parametrize("sender,correct,reverse", [("assistant", "你", "我"), ("user", "我", "你")])
def test_direct_attribution_depends_on_original_sender(tmp_path, act, sender, correct, reverse):
    source = "我" + act + "把" + OBJECT + "。"
    chat = dialogue(tmp_path, source, role=sender)
    held(chat, say(chat, "我记得" + reverse + source[1:-1] + "了。"))
    result = say(chat, "我记得" + correct + source[1:-1] + "了。", 3)
    quote, = result["quotes"]
    assert quote["role"] == sender and quote["text"] == source
    assert chat.finish(result["receipt"], delivered=True)
    assert say(chat, "就那个呀", 4)["quotes"] == [quote]


@pytest.mark.parametrize("lead", ["我记得，", "我记得", "还记得，", "还记得 "])
def test_an_introductory_pause_is_not_a_fact_or_a_change_of_speaker(tmp_path, lead):
    chat = dialogue(tmp_path, "我决定" + OBJECT + "。", role="user")
    held(chat, say(chat, lead + "你决定" + OBJECT + "了。"))
    assert say(chat, lead + "我决定" + OBJECT + "了。", 3)["quotes"]


@pytest.mark.parametrize("source,prompt", [
    ("如果我们决定把" + OBJECT + "，那就得重画。", "我们决定把" + OBJECT),
    ("他在信里写道：“我决定把" + OBJECT + "。”", "你决定把" + OBJECT),
    ("我决定把" + OBJECT + "吗？", "你决定把" + OBJECT),
    ("我希望" + OBJECT + "。", OBJECT),
    ("我提议把" + OBJECT + "。", OBJECT),
    ("我们只讨论过" + OBJECT + "的方案，实际没改。", OBJECT),
    ("计划下周把" + OBJECT + "。", OBJECT),
    ("没有把" + OBJECT + "。", OBJECT),
    ("开玩笑的，我决定把" + OBJECT + "。", "你决定把" + OBJECT),
    ("我决定换扉页。她提议把" + OBJECT + "。", "你决定把" + OBJECT),
    ("我同意。", "你决定把" + OBJECT),
])
def test_uncertain_and_reported_words_do_not_establish_a_fact(tmp_path, source, prompt):
    chat = dialogue(tmp_path, source)
    result = say(chat, "我记得" + prompt + "了。")
    held(chat, result, local=OBJECT in source)


@pytest.mark.parametrize("mode", ["host", "review", "reviewed"])
def test_conditional_never_reaches_a_reviewer_or_a_host(tmp_path, monkeypatch, mode):
    review = (lambda _: pytest.fail("forwarded speculative evidence")) if mode == "review" else None
    chat = dialogue(tmp_path, "如果" + OBJECT + "，就好看多了。", reviewer=review, bound=mode == "host")
    if mode == "reviewed":
        notice = dict(reason="reviewed_mention", originals=[
            dict(role="assistant", expand=chat.reader.search.points[0])])
        monkeypatch.setattr(chat.reader.chat, "listen", lambda *a, **kw: notice)
    result = say(chat, "我记得" + OBJECT + "了。")
    monkeypatch.undo()
    held(chat, result, local=mode == "reviewed")


def test_another_sentence_does_not_disqualify_a_real_statement(tmp_path):
    chat = dialogue(tmp_path, "希望下次能按期印刷。" + OBJECT + "了。")
    assert say(chat, "我记得，" + OBJECT + "了。")["quotes"]


@pytest.mark.parametrize("lead", ["我又想起", "你还记得", "我还记得", "我记得是"])
def test_the_opening_pronoun_is_not_the_actor(tmp_path, lead):
    chat = dialogue(tmp_path, "我决定把" + OBJECT + "。")
    assert say(chat, lead + "你决定把" + OBJECT + "了。")["quotes"]


def test_a_chunk_can_hide_the_condition_just_outside_it(tmp_path):
    prefix = "甲" * (semantic_shadow.MAX_CHARS - semantic_shadow.OVERLAP - len("我希望"))
    source = prefix + "我希望" + OBJECT + "，" + "乙" * semantic_shadow.OVERLAP
    spans = list(semantic_shadow.chunks(source, SimpleNamespace(max_tokens=512, count_tokens=len)))
    start, end = spans[1]
    assert source[start:end].startswith(OBJECT)
    chat = dialogue(tmp_path, source)
    chat.reader.search.points[0].update(offset=start, length=end - start)
    held(chat, say(chat, "我记得" + OBJECT + "了。"))


@pytest.mark.parametrize("actor,sender", [("我", "user"), ("你", "assistant")])
def test_two_speakers_can_use_identical_words_without_swapping_their_roles(tmp_path, actor, sender):
    words = "我建议把" + OBJECT + "。"
    rows = [line(0, "user", words), line(1, "assistant", words)]
    g = gateway(tmp_path, rows)
    reader = EverydayRecall(g, search=Search(g, *(r["record_id"] for r in rows)))
    chat = ActiveDialogue(reader, rehearsal=True)
    result = say(chat, "我记得" + actor + words[1:])
    quote, = result["quotes"]
    assert quote["role"] == sender and quote["text"] == words
    assert result["audit"]["shared_records"] == 2


def test_a_speaker_is_not_enough_to_choose_between_two_rooms(tmp_path):
    words = "我建议把" + OBJECT + "。"
    rows = [line(0, "assistant", words, room=r) for r in ("A", "B")]
    g = gateway(tmp_path, rows)
    reader = EverydayRecall(g, search=Search(g, *(r["record_id"] for r in rows)))
    chat = ActiveDialogue(reader, rehearsal=True)
    result = say(chat, "我记得你" + words[1:])
    assert not result["quotes"] and "receipt" not in result
    assert result["reason"] == "ambiguous"
    assert {p["expand"]["record_id"] for p in result["reading_candidates"]} == {r["record_id"] for r in rows}
    assert not say(chat, "就是那次嘛", 2)["quotes"]


def test_an_unconfirmed_assistant_suggestion_cannot_hide_a_change_of_subject(tmp_path):
    chat = dialogue(tmp_path, "我建议给这本海风画册的封面换成浅蓝色。")
    result = say(chat, "我还记得，我建议给这本海风画册的封面换成浅蓝色。")
    held(chat, result)


def test_a_demonstrative_inside_the_action_must_survive_the_check(tmp_path):
    sentence = "我建议给这本海风画册的封面换成浅蓝色。"
    chat = dialogue(tmp_path, sentence)
    result = say(chat, "我记得你" + sentence[1:])
    quote, = result["quotes"]
    assert quote["text"] == sentence


@pytest.mark.parametrize("lane", ["vector", "words", "retelling"])
@pytest.mark.parametrize("mode", ["local", "host", "reviewer"])
def test_one_sided_speaker_evidence_is_only_an_expandable_position(tmp_path, monkeypatch, lane, mode):
    statement = "我决定把" + OBJECT + "。"
    rows = [line(0, "assistant", statement),
            line(1, "user", "我记得你决定把" + OBJECT + "。"),
            line(2, "user", "我去听一首歌。")]
    g = gateway(tmp_path, rows)
    scope = (DeliveryScope.bind(g, room="A", branch="one", sources=[(rows[0]["source_kind"], "A", "main")])
             if mode == "host" else None)
    reviewer = (lambda _: pytest.fail("lookup with a single source cannot request review")) if mode == "reviewer" else None
    target, retold, off_topic = (r["record_id"] for r in rows)
    search = Search(g, *([target, retold] if lane == "retelling" else [off_topic if lane == "words" else target]))
    reader = EverydayRecall(g, search=search, reviewer=reviewer, delivery=scope)
    chat = ActiveDialogue(reader, rehearsal=not scope)
    original = type(g).recall
    calls = []

    def lookup(gateway, args, **kw):
        calls.append(args["query"])
        packet = original(gateway, args, **kw)
        packet["memories"] = [m for m in packet["memories"]
                              if m["record_id"] == (target if lane == "words" else retold)]
        return packet

    monkeypatch.setattr(type(g), "recall", lookup)
    result = say(chat, rows[1]["content"])
    assert not result["quotes"] and "receipt" not in result and statement not in str(result)
    if mode == "local":
        positions = result["reading_candidates"]
        evidence, = [p for p in positions if p["expand"]["record_id"] == target]
        assert evidence["role"] == "assistant" and evidence["status"] == "unverified_lead"
        assert g.expand(evidence["expand"])["content"] == statement and "preview" not in evidence
        if lane == "retelling":
            assert positions[0]["expand"]["record_id"] == retold
    else:
        assert "reading_candidates" not in result
    assert not say(chat, "就那个呀", 2)["quotes"]
    assert calls[0] == rows[1]["content"]
    # The existing disjoint-lane lexical retry may run once, unless reviewing.
    assert len(calls) == (2 if lane != "retelling" and mode != "reviewer" else 1)


@pytest.mark.parametrize("mode", ["changed", "hidden", "denied", "partial", "wrong_role", "different_object"])
def test_one_sided_positions_must_still_be_verifiable(tmp_path, monkeypatch, mode):
    rows = [line(0, "assistant", "我决定把" + OBJECT + "。"), line(1, "user", "明天去游泳。")]
    g = gateway(tmp_path, rows)
    target = rows[0]["record_id"]
    prompt = "我记得你决定把" + OBJECT + "。"
    if mode == "wrong_role":
        prompt = prompt.replace("你决定", "我决定")
    if mode == "different_object":
        prompt = prompt.replace("浅蓝色", "墨蓝色")
    packet = g.recall(dict(query=prompt, detail="brief"), manual=False)
    item = next(m for m in packet["memories"] if m["record_id"] == target)
    if mode == "changed":
        item["possible_corrections"] = [dict(record_id="later")]
    if mode == "denied":
        item["content_sha256"] = "0" * 64
    if mode == "partial":
        item["content_chars"] -= 1
    if mode == "hidden":
        register_agent("agt-peer", "peer", actor="test", db_path=g.db_path)
        set_owner(target, "agt-peer", actor="test", db_path=g.db_path)
    monkeypatch.setattr(type(g), "recall", lambda *a, **kw: packet)
    reader = EverydayRecall(g, search=Search(g, rows[1]["record_id"]))
    result = say(ActiveDialogue(reader, rehearsal=True), prompt)
    assert not result["quotes"] and not result.get("reading_candidates")


def test_a_retelling_with_more_matching_words_cannot_hide_the_actual_speaker(tmp_path):
    rows = [line(0, "assistant", "我决定把" + OBJECT + "。"),
            line(1, "user", "还记得你决定把" + OBJECT + "吗？")]
    g = gateway(tmp_path, rows)
    reader = EverydayRecall(g, search=Search(g, *(r["record_id"] for r in rows)))
    chat = ActiveDialogue(reader, rehearsal=True)
    result = say(chat, "我记得你决定把" + OBJECT + "了。")
    quote, = result["quotes"]
    assert quote["role"] == "assistant" and quote["text"] == rows[0]["content"]
    assert result["audit"]["shared_records"] == 2


def test_reviewed_title_does_not_hide_the_predicate_from_the_check(pilot):
    g, home, scope = pilot
    add_row(Path(g.db_path), 5, "我希望" + OBJECT + "。其他书明天再印。")
    directory = home.parent / "wish"
    trial.freeze(g, directory, dict(scope, start=5, count=1))
    w = trial.current(g, directory)
    answer = draft(None)
    event = answer["events"][0]
    event["topic"] = OBJECT
    event["facts"][0].update(text="希望" + OBJECT, evidence_ids=["s1"])
    receipt = trial.submit(directory, w[0], window=trial.fingerprint(w[0]), provider="human",
                           model="fixture", answer=answer)
    trial.record_review(directory, w, answer_hash=receipt["first_answer"], passed=True, note="checked")
    index = topics.publish(g, [directory], directory / "indexes")
    chat = ActiveDialogue(EverydayRecall(replace(g, reviewed_topic_index=str(index))), rehearsal=True)
    result = say(chat, "我记得" + OBJECT + "了。")
    held(chat, result)
    assert result["audit"]["reason_for_hold"] == "reviewed_missing_detail"
