"""Only fictional archives and local search doubles are used here."""
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

import pytest

from backend.mcp.everyday_recall import EverydayRecall
from backend.mcp.readonly_server import ReadonlyGateway
from backend.memory import semantic_incremental as vectors
from backend.memory.identity import register_agent, set_owner
from backend.memory.records_v1 import import_record_package
from backend.memory.semantic_passages import PassageSearch
from scripts import everyday_replay as trial
from test_brief_dialogue import pair, pilot
from test_everyday_recall import ORIGINAL, TEXT, stack
from test_semantic_notice import MEMORY, split_shelf
from test_semantic_shadow import FakeEncoder
from test_summary_window_trial import add_row
from test_topic_notice import MENTION


def row(i, text="好呀", *, room="private-room", branches=("a",), pos=None, role="user",
        clock=None, source=trial.OFFICIAL, phase="", **overrides):
    entry = dict(record_id=f"new-{i}", source_kind=source, source_ref=f"fixture://{i}{phase}",
                 conversation_id=room, role=role, message_id=f"later-m{i}", content=text,
                 created_at=clock or f"2040-04-08T05:00:{i:02d}Z", verified=False, authority="synthetic",
                 source_cutoff_at="2040-04-09T00:00:00Z", conflict_group_id=None,
                 branch_memberships=[dict(branch_id=b, position=i if pos is None else pos) for b in branches])
    return {**entry, **overrides}


def load(gateway, *rows):
    package = Path(gateway.db_path).with_suffix(".json")
    package.write_text(json.dumps(dict(schema_version="echo-pact-records-v2", records=rows)), encoding="utf-8")
    import_record_package(str(package), db_path=gateway.db_path, owner_agent_id=gateway.agent_id, actor="test")


@pytest.fixture
def later(tmp_path):
    path = str(tmp_path / "private-later #.sqlite3")
    for name in ("agt-owner", "agt-peer"):
        register_agent(name, name, actor="test", db_path=path)
    return ReadonlyGateway(path, "agt-owner")


def test_real_rehearsal_checks_quotes_cooldown_and_reading_without_delivery(stack, later):
    earlier = stack.gateway
    load(later, row(0, TEXT), row(1, "回应", role="assistant"), row(2, "就那个呀"),
         row(3, TEXT), row(4, "还记得蓝莓花店的墨绿色折叠雨伞吗？"), row(5, "就那个呀"))
    before = [sha256(Path(g.db_path).read_bytes()).digest() for g in (earlier, later)]

    def factory(gateway):
        assert gateway is earlier
        return EverydayRecall(gateway, search=stack.search)

    counts = trial.replay(earlier, later, factory)
    assert counts["messages"] == counts["eligible"] == 5
    assert counts["messages_with_quotes"] == counts["checked_quotes"] == 2
    assert counts["messages_with_reading_only"] == counts["reading_positions"] == 1
    assert counts["already_delivered"] == counts["segments"] == 1
    assert counts["quiet_without_evidence"] == counts["held_without_evidence"] == 1
    assert all(type(v) in (int, bool) for v in counts.values())
    assert before == [sha256(Path(g.db_path).read_bytes()).digest() for g in (earlier, later)]


def test_scoped_passages_count_as_reading_or_held_but_never_as_a_receipt(stack, later, monkeypatch):
    load(later, row(0, TEXT), row(1, "不同的话题。"))
    link = dict(source=trial.OFFICIAL, role="user", expand=stack.search.points[0], via="literal_detail")
    results = iter([dict(reason="open_originals", quotes=[], reading_candidates=positions,
                         audit={"reason_for_hold": "scoped_question", "note": TEXT})
                    for positions in ([link], [])])
    monkeypatch.setattr(EverydayRecall, "turn", lambda *a, **k: next(results))
    counts = trial.replay(stack.gateway, later)
    assert counts["scoped_questions"] == counts["messages"] == 2
    assert counts["scoped_with_reading"] == counts["messages_with_reading_only"] == 1
    assert counts["literal_detail_positions"] == counts["held_without_evidence"] == 1
    assert counts["messages_with_quotes"] == counts["quiet_without_evidence"] == 0
    assert TEXT not in str(counts)


def test_shared_prefix_is_visited_once_and_never_transfers_between_forks_or_rooms(pair, later):
    earlier = pair[0]
    load(later, row(0, MENTION, branches=("b", "a")), row(1, "就那个呀", room="other", pos=0),
         row(2, "就那个呀", branches=("b",), pos=1), row(3, "就那个呀", pos=1))
    counts = trial.replay(earlier, later)
    assert counts["messages"] == 4
    assert counts["rooms"] == 2 and counts["branches"] == counts["segments"] == 3
    assert counts["messages_with_quotes"] == 2 and counts["checked_quotes"] == 6


def test_whole_record_links_in_long_exchanges_are_checked_but_never_acknowledged(split_shelf, later):
    earlier, semantic, _ = split_shelf
    load(later, row(0, MEMORY), row(1, "就那回呀"))
    counts = trial.replay(earlier, later, lambda g: EverydayRecall(g, semantic=semantic))
    assert counts["messages"] == 2 and counts["messages_with_quotes"] == 0
    assert counts["messages_with_reading_only"] == 1 and counts["reading_positions"] == 3


def test_multiple_excerpts_and_attached_correction_are_counted_separately(pilot, later, monkeypatch):
    earlier = pilot[0]
    for i, text in enumerate(("等我看看。", "周六准备出发。", "我说错了，是周日出发。", "我来准备车票。"), 5):
        add_row(Path(earlier.db_path), i, text, role="user" if i in (6, 7) else "assistant")
    load(later, row(0, MENTION))

    def reference(n):
        rid = f"fiction-{n}"
        return dict(record_id=rid, expected_content_sha256=earlier.expand(dict(record_id=rid))["content_sha256"])

    cards = [dict(source=trial.OFFICIAL, role=role, expand=dict(reference(n), offset=1, length=3))
             for n, role in [(5, "assistant"), (6, "user"), (8, "assistant")]]
    cards[1]["possible_correction"] = reference(7)
    result = dict(reason="open_originals", quotes=[], reading_candidates=cards,
                  audit={"reason_for_hold": MENTION})
    monkeypatch.setattr(EverydayRecall, "turn", lambda *a, **k: result)
    counts = trial.replay(earlier, later)
    assert counts["messages_with_reading_only"] == 1 and counts["reading_positions"] == 3
    assert counts["checked_corrections"] == 1 and MENTION not in repr(counts)
    cards[1]["possible_correction"] = reference(8)
    with pytest.raises(ValueError, match="unverified replay correction"):
        trial.replay(earlier, later)


def test_local_vectors_must_belong_to_the_old_identity_and_snapshot(stack, later, tmp_path, monkeypatch, capsys):
    earlier = stack.gateway
    load(later, row(0, TEXT))
    encoder = FakeEncoder()
    monkeypatch.setattr("backend.memory.semantic_shadow.LocalEncoder", lambda _: encoder)
    argv = ["--earlier", earlier.db_path, "--later", later.db_path, "--agent-id", earlier.agent_id,
            "--model-directory", "synthetic", "--index"]
    for index_source, name in ((earlier, "old"), (later, "new")):
        index = tmp_path / name
        vectors.build(index_source.db_path, earlier.agent_id, index, encoder)
        code = trial.main([*argv, str(index)])
        output = capsys.readouterr()
        if index_source is earlier:
            assert code == 0 and json.loads(output.out)["messages_with_quotes"] == 1
        else:
            assert code == 1 and not output.out and output.err.startswith("Replay unavailable")


@pytest.mark.parametrize("gap", ["missing", "hidden", "other_source", "process_user", "duplicate", "tool"])
def test_discontinuities_clear_both_followup_and_cooldown(pair, later, gap):
    middle = {
        "missing": [],
        "hidden": [row(1, role="assistant")],
        "other_source": [row(1, role="assistant", source="codex-app-server-v1")],
        "process_user": [row(1, phase="?phase=commentary")],
        "duplicate": [row(1), row(5, pos=1)],
        "tool": [row(1, role="tool")],
    }[gap]
    load(later, row(0, MENTION), *middle, row(2, "就那个呀"), row(3, MENTION))
    if gap == "hidden":
        set_owner("new-1", "agt-peer", actor="test", db_path=later.db_path)
    counts = trial.replay(pair[0], later)
    assert counts["messages"] == 3 and counts["segments"] == 2
    assert counts["messages_with_quotes"] == 2 and counts["already_delivered"] == 0


def test_latest_visible_official_clock_original_message_ids_and_same_time_order(pilot, later, monkeypatch):
    earlier = pilot[0]
    clock = "2040-04-08T05:00:00Z"
    load(earlier, row(20, role="tool", clock=clock), row(21, source="codex-app-server-v1"), row(22))
    set_owner("new-22", "agt-peer", actor="test", db_path=earlier.db_path)
    load(later, row(0, "同刻"), row(1, "过往发言", record_id="fiction-4"),
         row(2, "旧消息换了标号", room="fiction-room", message_id="m3"),
         row(3, "藏起的发言"), row(4, "另一个来源", source="codex-app-server-v1"),
         row(5, "无关冲突", conflict_group_id="ambiguous"), row(6, "同秒靠前", clock=clock.replace("Z", ".000001Z")),
         row(7, "相同时间我先说", clock="2040-04-08T05:00:08Z"), row(8, "相同时间下一句"),
         row(9, "重复导入", message_id="later-m8"), row(10, "终点"), row(11, "未送入", role="assistant"))
    set_owner("new-3", "agt-peer", actor="test", db_path=later.db_path)
    calls = []
    original = EverydayRecall.turn

    def capture(self, text, **kwargs):
        assert self.gateway is earlier
        calls.append((text, kwargs["turn"]))
        return original(self, text, **kwargs)

    monkeypatch.setattr(EverydayRecall, "turn", capture)
    counts = trial.replay(earlier, later)
    assert counts["excluded_repeats"] == 3
    assert calls == [("同秒靠前", 1), ("相同时间我先说", 2), ("相同时间下一句", 3), ("终点", 1)]


def test_chronological_intervals_are_independent_and_reproducible(pair, later):
    earlier = pair[0]
    load(later, row(0, MENTION), row(1, "就那个呀"), row(2, MENTION))
    first = trial.replay(earlier, later, maximum=1)
    assert first["messages"] == first["messages_with_quotes"] == 1 and first["truncated"]
    rest = trial.replay(earlier, later, offset=1)
    assert rest["messages"] == 2 and rest["messages_with_quotes"] == 1 and not rest["truncated"]
    assert first["eligible"] == rest["eligible"] == first["messages"] + rest["messages"] == 3
    assert rest == trial.replay(earlier, later, offset=1)
    assert trial.replay(earlier, later, offset=3)["messages"] == 0
    for invalid in ({"maximum": 0}, {"maximum": True}, {"offset": -1}, {"offset": False}):
        with pytest.raises(ValueError):
            trial.replay(earlier, later, **invalid)


def test_same_millisecond_uses_the_actual_clock_before_import_order(pair, later):
    load(later, row(1, "就那个呀", clock="2040-04-08T05:00:00.000002Z"),
         row(0, MENTION, clock="2040-04-08T05:00:00.000001Z"))
    counts = trial.replay(pair[0], later)
    assert counts["segments"] == 1 and counts["messages_with_quotes"] == 2


def test_no_false_success_with_empty_slice_or_stale_topics(pair, later, capsys):
    earlier = pair[0]
    load(later, row(0, MENTION))
    args = ["--earlier", earlier.db_path, "--later", later.db_path, "--agent-id", earlier.agent_id]
    assert trial.main([*args, "--offset", "1"]) == 1
    assert not capsys.readouterr().out
    wrong = PassageSearch(later.db_path, later.agent_id, later.db_path, None)
    with pytest.raises(ValueError, match="wrong search snapshot"):
        trial.replay(earlier, later, lambda g: EverydayRecall(g, search=wrong), offset=1)
    set_owner("fiction-6", "agt-peer", actor="test", db_path=earlier.db_path)
    with pytest.raises(ValueError, match="topic references unavailable"):
        trial.replay(earlier, later)


def test_first_800_and_remaining_turns_do_not_overlap_or_read_each_others_bodies(pilot, later, monkeypatch):
    load(later, *(row(i, f"合成第{i}句", clock="2040-04-08T05:00:00Z") for i in range(803)))
    bodies = []

    def digest(body):
        bodies.append(body)
        return sha256(body.encode()).hexdigest()

    monkeypatch.setattr(trial, "content_hash", digest)
    assert trial.replay(pilot[0], later, maximum=800)["messages"] == 800
    assert bodies == [f"合成第{i}句" for i in range(800)]
    bodies.clear()
    assert trial.replay(pilot[0], later, offset=800)["messages"] == 3
    assert bodies == [f"合成第{i}句" for i in range(800, 803)]


def test_no_shared_reader_mixed_identity_later_vectors_or_external_reviewer(stack, later):
    earlier = stack.gateway
    load(later, row(0, TEXT), row(2, TEXT))
    with pytest.raises(ValueError):
        trial.replay(earlier, earlier)
    with pytest.raises(ValueError):
        trial.replay(earlier, replace(later, agent_id="agt-peer"))
    wrong = PassageSearch(later.db_path, later.agent_id, later.db_path, None)
    for factory in (lambda _: stack, lambda _: EverydayRecall(later),
                    lambda g: EverydayRecall(g, search=wrong), lambda g: EverydayRecall(g, story_turns=True),
                    lambda g: EverydayRecall(g, reviewer=lambda _: pytest.fail("no outside review"))):
        with pytest.raises(ValueError):
            trial.replay(earlier, later, factory)


@pytest.mark.parametrize("damage", ["future", "future_correction", "fingerprint", "role", "hidden", "text"])
def test_reopen_every_pointer_with_old_permissions_and_clock(stack, later, monkeypatch, damage):
    earlier = stack.gateway
    load(earlier, row(9, "另一个来源晚到的内容", source="codex-app-server-v1"))
    load(later, row(0, TEXT))
    future = earlier.expand({"record_id": "new-9"})
    other = dict(record_id="new-9", expected_content_sha256=future["content_sha256"])
    point = dict(stack.search.points[0])
    item = dict(role="user", source=trial.OFFICIAL, expand=point)
    if damage == "future":
        item.update(source="codex-app-server-v1", expand=dict(other, offset=0, length=1))
    elif damage == "future_correction":
        item.update(possible_correction=other)
    elif damage == "fingerprint":
        point["expected_content_sha256"] = "0" * 64
    elif damage == "role":
        item["role"] = "assistant"
    elif damage == "hidden":
        set_owner("fiction-5", "agt-peer", actor="test", db_path=earlier.db_path)
    result = dict(reason="open_originals", quotes=[], reading_candidates=[item], audit={})
    if damage == "text":
        result.update(quotes=[dict(item, text=ORIGINAL + "改写")], reading_candidates=[])
    monkeypatch.setattr(EverydayRecall, "turn", lambda *a, **k: result)
    with pytest.raises(ValueError):
        trial.replay(earlier, later)


def test_cli_prints_only_anonymous_counts_even_with_private_errors(pair, later, capsys, monkeypatch):
    earlier = pair[0]
    load(later, row(0, MENTION))
    argv = ["--earlier", earlier.db_path, "--later", later.db_path, "--agent-id", later.agent_id,
            "--reviewed-topic-index", earlier.reviewed_topic_index]
    assert trial.main(argv) == 0
    output = capsys.readouterr()
    assert not output.err and json.loads(output.out)["checked_quotes"] == 3

    def broken(*a, **k):
        print(MENTION)
        raise RuntimeError(earlier.db_path)

    monkeypatch.setattr(EverydayRecall, "turn", broken)
    for args in (argv, argv + ["--offset", later.db_path], argv + ["--index", earlier.db_path]):
        assert trial.main(args) == 1
        output = capsys.readouterr()
        assert not output.out and output.err.startswith("Replay unavailable")
        assert all(private not in output.err for private in (*argv[1::2], MENTION))
