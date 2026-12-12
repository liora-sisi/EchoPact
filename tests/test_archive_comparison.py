"""Paired offline rehearsals over three fictional official exports."""
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

import pytest

from backend.mcp.delivery import DeliveryScope
from backend.mcp.everyday_recall import EverydayRecall
from backend.mcp.readonly_server import ReadonlyGateway
from backend.memory.identity import register_agent, set_owner
from scripts import everyday_replay as trial
from test_everyday_recall import ORIGINAL, TEXT, Search
from test_everyday_replay import later, load, row


@pytest.fixture
def archives(tmp_path, later):
    def snapshot(name):
        path = str(tmp_path / name)
        for agent in (later.agent_id, "agt-peer"):
            register_agent(agent, agent, actor="test", db_path=path)
        return ReadonlyGateway(path, later.agent_id)

    return snapshot("baseline.sqlite3"), snapshot("earlier.sqlite3"), later


def _point(entry):
    digest = sha256(entry["content"].encode()).hexdigest()
    return dict(record_id=entry["record_id"], expected_content_sha256=digest)


def _link(entry):
    card = dict(role=entry["role"], source=entry["source_kind"], expand=_point(entry))
    if "change" in entry:
        card["possible_correction"] = _point(entry["change"])
    return card


def _compare(archives, monkeypatch, pairs):
    """Supply only the selected links. The replay must reopen them in their own archives."""
    base, earlier, future = archives
    load(future, *(row(20 + i, f"合成提问{i}") for i in range(len(pairs))))

    def selected(self, text, *, turn, **kwargs):
        entries = pairs[turn - 1][0 if self.gateway == base else 1]
        return dict(reason="open_originals", quotes=[], reading_candidates=list(map(_link, entries)),
                    audit={"private": text})

    monkeypatch.setattr(EverydayRecall, "turn", selected)
    counts = trial.replay(earlier, future, baseline=base)
    assert all(type(value) in (int, bool) for value in counts.values())
    return counts


def test_compare_each_utterance_instead_of_pooling_hits(archives, monkeypatch):
    base, earlier, _ = archives
    a, b, c = row(0, "白瓷"), row(1, "茶壶"), row(2, "杯垫")
    load(base, a, b)
    load(earlier, a, b, c)
    counts = _compare(archives, monkeypatch, [
        ([], [a]), ([a], []), ([a], [c]), ([a, b], [b, c]), ([a], [a, c]), ([], [])])
    assert counts["messages"] == 6 and counts["messages_with_reading_only"] == 4
    assert counts["baseline_hits"] == 4
    assert all(counts[k] == 1 for k in ("gained", "lost", "substituted", "partial", "retained"))
    assert counts["omitted_readable"] == 3 and counts["omitted_unverified"] == 0


def test_same_number_does_not_prove_unchanged_evidence_or_access(archives, monkeypatch):
    base, earlier, _ = archives
    old = [row(i, f"青瓷第{i}件") for i in range(5)]
    current = [dict(old[0], content="换成了银器"), dict(old[1], role="assistant"),
               dict(old[2], conversation_id="another"), dict(old[3], message_id="different"), old[4]]
    load(base, *old)
    load(earlier, *current, row(5, "新一页"))
    set_owner(old[4]["record_id"], "agt-peer", actor="test", db_path=earlier.db_path)
    pairs = [([a], [b]) for a, b in zip(old[:4], current[:4], strict=True)]
    counts = _compare(archives, monkeypatch, [*pairs, ([old[4]], [])])
    assert counts["substituted"] == 4 and counts["lost"] == 1 and not counts["retained"]
    assert counts["omitted_unverified"] == 5 and not counts["omitted_readable"]


def test_retained_original_can_still_lose_its_correction(archives, monkeypatch):
    base, earlier, _ = archives
    old, correction = row(0, "周六准备出发。"), row(1, "我说错了，是周日出发。")
    load(base, old, correction)
    load(earlier, old, correction, row(2, "收拾行李。", role="assistant", phase="?phase=final_answer"))
    linked = dict(old, change=correction)
    counts = _compare(archives, monkeypatch, [([linked], [old]), ([linked], [linked])])
    assert counts["retained"] == 2 and counts["dropped_corrections"] == 1
    assert counts["checked_corrections"] == 1


def test_a_readable_but_unrelated_baseline_correction_must_fail_validation(archives, monkeypatch):
    base, earlier, _ = archives
    old, other = row(0, "周六准备出发。"), row(1, "晚饭吃面。")
    load(base, old, other)
    load(earlier, old, other, row(2))
    with pytest.raises(ValueError, match="unverified replay correction"):
        _compare(archives, monkeypatch, [([dict(old, change=other)], [old])])


def test_same_future_turns_with_independent_confirmed_followups(archives, monkeypatch):
    base, earlier, future = archives
    load(base, row(0, ORIGINAL), row(1, "只在旧库", room="old", pos=0))
    load(earlier, row(0, ORIGINAL), row(2, "蓝莓花店那把折叠雨伞放到门口了。", room="new", pos=0))
    load(future, row(3, "旧库已见", record_id="new-1"), row(4, "新库已见", room="new", message_id="later-m2"),
         row(5, TEXT), row(6, "就那个呀", room="other", pos=0), row(7, "回应", role="assistant", pos=6),
         row(8, "就那个呀", pos=7), row(9, "就那个呀", pos=9))
    before = [Path(g.db_path).read_bytes() for g in archives]
    calls = {g.db_path: [] for g in (base, earlier)}
    original = EverydayRecall.turn

    def capture(self, text, **kwargs):
        result = original(self, text, **kwargs)
        ids = [q["expand"]["record_id"] for q in result["quotes"]]
        calls[self.gateway.db_path].append((text, kwargs["turn"], ids))
        return result

    def factory(g):
        return EverydayRecall(g, search=Search(g, "new-0" if g == base else "new-2"))

    monkeypatch.setattr(EverydayRecall, "turn", capture)
    counts = trial.replay(earlier, future, factory, baseline=base)
    assert counts["excluded_repeats"] == 2 and counts["eligible"] == counts["messages"] == 4
    assert counts["segments"] == 3 and counts["substituted"] == counts["baseline_hits"] == 2
    assert counts["checked_quotes"] == 2 and counts["omitted_readable"] == 2
    for g, rid in ((base, "new-0"), (earlier, "new-2")):
        assert calls[g.db_path] == [(TEXT, 1, [rid]), ("就那个呀", 1, []),
                                    ("就那个呀", 2, [rid]), ("就那个呀", 1, [])]
    assert before == [Path(g.db_path).read_bytes() for g in archives]


def test_baseline_must_be_distinct_older_and_local(archives):
    base, earlier, future = archives
    for i, g in enumerate(archives):
        load(g, row(i))
    for invalid in (earlier, future, replace(base, agent_id="agt-peer")):
        with pytest.raises(ValueError):
            trial.replay(earlier, future, baseline=invalid)
    with pytest.raises(ValueError):
        trial.replay(base, future, baseline=earlier)
    with pytest.raises(ValueError):
        trial.replay(future, earlier, baseline=base)
    destination = DeliveryScope.bind(base, room="A", branch="a",
                                     sources=[(trial.OFFICIAL, "private-room", "a")])
    for option in (dict(reviewer=lambda _: pytest.fail("external review")), dict(delivery=destination)):
        with pytest.raises(ValueError):
            trial.replay(earlier, future, lambda g: EverydayRecall(g, **(option if g == base else {})),
                         baseline=base)


def test_comparison_cli_enforces_both_vector_generations_and_anonymous_output(
        archives, tmp_path, monkeypatch, capsys):
    from backend.memory import semantic_shadow
    from test_semantic_shadow import FakeEncoder

    base, current, future = archives
    # One record alone gives every character zero inverse document frequency.
    shared = (row(0, ORIGINAL), row(1, "另一个主题。", room="other", pos=0))
    load(base, *shared)
    load(current, *shared, row(2, "荷花开了。", room="pond", pos=0))
    load(future, row(3, TEXT), row(4, "就那个呀"))
    argv = ["--baseline", base.db_path, "--earlier", current.db_path, "--later", future.db_path,
            "--agent-id", current.agent_id]
    monkeypatch.setattr(semantic_shadow, "LocalEncoder", lambda _: FakeEncoder())
    indexes = [tmp_path / f"index-{i}" for i in range(2)]
    for g, index in zip((base, current), indexes, strict=True):
        trial.vectors.build(Path(g.db_path), g.agent_id, index, FakeEncoder())
    flags = ["--index", str(indexes[1]), "--model-directory", "fixture"]
    extra = ["--baseline-index", str(indexes[0])]
    assert trial.main(argv + flags + extra) == 0
    stream = capsys.readouterr()
    counts = json.loads(stream.out)
    assert counts["messages"] == 2 and counts["retained"] == counts["baseline_hits"] > 0
    assert not stream.err and not any(s in stream.out for s in (TEXT, ORIGINAL, base.db_path, "new-0"))
    for invalid in (argv + flags, argv + extra, argv + flags + ["--baseline-index", str(indexes[1])],
                    argv[2:] + flags + extra, argv + ["--reviewed-topic-index", base.db_path]):
        assert trial.main(invalid) == 1
        stream = capsys.readouterr()
        assert not stream.out and stream.err == "Replay unavailable. Check the arguments and frozen inputs locally.\n"


@pytest.mark.parametrize("reason", ["no_vector_lane", "unavailable", "stale_shelf"])
def test_unavailable_reference_is_not_a_gain(archives, monkeypatch, reason):
    base, current, future = archives
    for i, g in enumerate(archives):
        load(g, row(i))

    def turn(self, *args, **kwargs):
        audit = {"reason_for_hold": reason} if self.gateway == base else {}
        return dict(reason="quiet", quotes=[], audit=audit)

    monkeypatch.setattr(EverydayRecall, "turn", turn)
    with pytest.raises(ValueError, match="incomplete comparison"):
        trial.replay(current, future, baseline=base)
