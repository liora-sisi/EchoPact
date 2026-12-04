"""Official exports can rotate leaf IDs. Only a complete, identical prefix is reusable."""
import json

import pytest

from backend.mcp.readonly_server import ReadonlyGateway
from backend.memory import summary_window_trial as trial
from backend.memory.caretaker_summary import SummaryError
from backend.memory.identity import register_agent, set_owner
from backend.memory.records_v1 import import_record_package
from scripts import summary_branch_trial as forks
from scripts import summary_room_trial as room
from scripts import summary_review_assist as assist


ROOM = "chatgpt-official:fiction"
SOURCE = "chatgpt-official-export-v1"


def official(tmp_path, suffix, messages, *, edit=None, paths=None):
    db = tmp_path / f"{suffix}.sqlite3"
    for who in ("agt-owner", "agt-peer"):
        register_agent(who, who, actor="test", db_path=str(db))
    rows = []
    for i, body in enumerate(messages):
        row = dict(record_id=f"record-{i}", source_kind=SOURCE, source_ref=f"fixture://{suffix}/{i}?phase=final_answer",
                   conversation_id=ROOM, message_id=f"message-{i}", role="user", content=body,
                   branch_memberships=[{"branch_id": "chatgpt_official_0current_" + suffix * 24, "position": i}],
                   created_at="2040-04-07T05:00:00Z", verified=True, authority="official", conflict_group_id=None,
                   source_cutoff_at="2040-04-09T00:00:00Z")
        if paths is not None:
            row["branch_memberships"] = [
                {"branch_id": "chatgpt_official_" + ("1branch_" if j else "0current_") + suffix * 23 + str(j),
                 "position": path.index(i)} for j, path in enumerate(paths) if i in path]
        if edit and i == 0:
            row.update(edit)
        rows.append(row)
    package = tmp_path / f"{suffix}.json"
    package.write_text(json.dumps(dict(schema_version="echo-pact-records-v2", records=rows)), encoding="utf-8")
    import_record_package(str(package), db_path=str(db), owner_agent_id="agt-owner", actor="test")
    return ReadonlyGateway(str(db), "agt-owner")


def test_an_official_leaf_can_change_without_rewriting_history(tmp_path):
    before = official(tmp_path, "a", ["图书馆周五见。"])
    after = official(tmp_path, "b", ["图书馆周五见。", "更正一下，改周六。"])
    base, extra = tmp_path / "rooms" / "base", tmp_path / "rooms" / "extra"
    old = room.prepare(before, base, SOURCE, ROOM)
    result = room.prepare_append(after, extra, [base], save=True)
    assert result["changed_official_leaf"] and result["new_records"] == 1
    plan = room.load_plan(extra, result["plan"])
    assert plan["branch"] != old["branch"] and plan["jobs"][0]["start"] == 1
    inventory = room.compare_exports(before, after)
    assert inventory["actions"] == {"append": 1} and inventory["new_in_existing"] == 1
    assert inventory["cases"][0]["room"] == ROOM and "图书馆" not in json.dumps(inventory, ensure_ascii=False)
    assert room.compare_exports(after, before)["actions"] == {"recheck_history": 1}
    assert trial._read(base / "room-plan.json") == old
    assert not list(extra.glob("*budget*"))
    with pytest.raises(SummaryError, match="window_changed|unavailable"):
        trial.current(after, room.window_dir(base, 0))


def test_snapshot_comparison_handles_unwritten_oversized_history_and_links_the_seam(tmp_path):
    messages = ["长" * (trial.MAX_SOURCE_CHARS + 1), "周五取书。"]
    before = official(tmp_path, "a", messages)
    after = official(tmp_path, "b", [*messages, "我看错了，改周六取书。", "我来还书。"])
    dest = tmp_path / "rooms" / "new"
    assert room.prepare_since_export(before, before, dest, ROOM, save=True)["new_records"] == 0
    preview = room.prepare_since_export(before, after, dest, ROOM)
    assert preview["prior_oversized"] == [0] and preview["prior_summary_status"] == "not_assessed"
    assert not dest.exists()
    result = room.prepare_since_export(before, after, dest, ROOM, save=True)
    assert result == room.prepare_since_export(before, after, dest, ROOM, save=True)
    delta = room.load_plan(dest, result["plan"])
    assert delta["selection"] == {"start": 2, "count": 2}
    assert result["inherited_reviews"] == 0 and "取书" not in (dest / "room-plan.json").read_text(encoding="utf-8")
    assert not room.window_dir(dest, 0).exists() and not (dest / "room-budget.json").exists()
    report, points = assist.scan(after, dest, card=2)
    assert [p["position"] for p in points] == [1, 2, 3]
    assert "周五" in after.expand(points[0]["expand"])["content"]
    assert report["totals"]["cards"] == 1 and not report["semantic_approval_granted"]
    set_owner("record-0", "agt-peer", actor="test", db_path=before.db_path)
    with pytest.raises(SummaryError, match="unavailable"):
        room.prepare_since_export(before, after, dest, ROOM)


@pytest.mark.parametrize("edit", [
    {"role": "assistant"}, {"created_at": "2040-04-07T06:00:00Z"}, {"content": "改了原话。"},
    {"source_ref": "fixture://0?phase=commentary"}, {"record_id": "changed"},
    {"branch_memberships": [{"branch_id": "other", "position": 0}]},
])
def test_changes_inside_old_history_block_incremental_preparation(tmp_path, edit):
    before = official(tmp_path, "a", ["原来周五取书。", "先问问。"])
    after = official(tmp_path, "b", ["原来周五取书。", "先问问。", "周六取。"], edit=edit)
    base, dest = tmp_path / "rooms" / "base", tmp_path / "rooms" / "new"
    room.prepare(before, base, SOURCE, ROOM)
    with pytest.raises(SummaryError, match="prefix_changed|complete_room_branch"):
        room.prepare_since_export(before, after, dest, ROOM, save=True)
    with pytest.raises(SummaryError, match="prefix_changed|complete_room_branch"):
        room.prepare_append(after, dest, [base], save=True)
    comparison = room.compare_exports(before, after)
    assert comparison["actions"] == {"recheck_history": 1}
    assert comparison["new_needing_review"] == (2 if "record_id" in edit else 1)
    assert not dest.exists() and not room.window_dir(dest, 2).exists()


def test_export_inventory_distinguishes_edits_and_changes_in_visibility(tmp_path):
    before = official(tmp_path, "a", ["拿着旧书。"])
    after = official(tmp_path, "b", ["拿着新书。"])
    assert room.compare_exports(before, before)["actions"] == {"same_metadata": 1}
    check = room.compare_exports(before, after)
    assert check["actions"] == {"recheck_history": 1}
    assert check["cases"][0]["record_changes"] == dict(newly_visible=0, no_longer_visible=0, edited=1)
    set_owner("record-0", "agt-peer", actor="test", db_path=after.db_path)
    assert room.compare_exports(before, after)["actions"] == {"no_longer_visible": 1}
    new = room.compare_exports(after, before)
    assert new["actions"] == {"newly_visible": 1} and new["in_new_rooms"] == 1
    with pytest.raises(SummaryError, match="official_history_required"):
        room.compare_exports(before, ReadonlyGateway(after.db_path, "agt-peer"))


def test_shared_ancestor_does_not_add_a_second_copy_to_the_export_inventory(tmp_path):
    before = official(tmp_path, "a", ["出发。"])
    branches = [{"branch_id": "chatgpt_official_0current_" + "b" * 24, "position": 0},
                {"branch_id": "chatgpt_official_1branch_" + "c" * 24, "position": 0}]
    after = official(tmp_path, "b", ["出发。", "已到。"], edit={"branch_memberships": branches})
    result = room.compare_exports(before, after)
    assert result["actions"] == {"recheck_history": 1}
    assert result["new_needing_review"] == 1 and result["new_in_existing"] == 0
    assert result["cases"][0]["current"] == 2


def test_new_branches_keep_every_position_and_split_at_each_fork(tmp_path):
    old = ["借书。", "好呀。"]
    before = official(tmp_path, "a", old)
    # Repeated words with different IDs are distinct. The last two leaves
    # share a correction that must not become part of the current story.
    messages = [*old, "周五去。", "书拿到了。", "改到周六。", "书拿到了。", "还没去。"]
    paths = [[0, 1, 2, 3], [0, 1, 2, 4, 5], [0, 1, 2, 4, 6]]
    after = official(tmp_path, "b", messages, paths=paths)
    dest = tmp_path / "rooms" / "split"
    preview = forks.prepare(before, after, dest, ROOM)
    assert not dest.parent.exists()
    assert (preview["new_records"], preview["new_memberships"], preview["side_only"]) == (5, 8, 3)
    assert preview["windows"] == 5 and preview["inherited_reviews"] == 0
    assert preview == forks.prepare(before, after, dest, ROOM, save=True)
    assert preview == forks.prepare(before, after, dest, ROOM, save=True)
    assert trial._read(dest / "branch-plan.json") == preview
    seen, locations = set(), set()
    for segment in preview["segments"]:
        child = dest.parent / segment["trial"]
        plan = room.load_plan(child, segment["plan"])
        assert plan["selection"] == {"start": segment["start"], "count": 1}
        assert plan["continuation"]["branches"] == segment["branches"]
        assert plan["branch"] == segment["branches"][0]
        _, (manifest, records, _) = room._current_job(after, child, plan, plan["jobs"][0])
        rid = int(manifest["links"]["m1"]["record_id"].split("-")[-1])
        assert rid not in seen and records[0]["content"] == messages[rid]
        seen.add(rid)
        assert segment["on_current"] == (rid in paths[0])
        for branch in segment["branches"]:
            locations.add((int(branch[-1]), segment["start"], rid))
        if rid in (5, 6):
            with trial.room_snapshot(after) as view:
                prior = [assist._point(view, plan, pos)["expand"]["record_id"]
                         for pos in plan["continuation"]["prior_dialogue"]]
            assert prior == ["record-1", "record-2", "record-4"]
    assert seen == set(range(2, 7))
    assert locations == {(j, pos, rid) for j, path in enumerate(paths)
                         for pos, rid in enumerate(path) if rid >= 2}
    assert all("周六" not in p.read_text(encoding="utf-8") for p in tmp_path.glob("rooms/**/*.json"))
    assert not list(tmp_path.rglob("*budget*")) and not list(tmp_path.rglob("*answer*"))
    # The single-branch writer must still refuse a whole forked room.
    with pytest.raises(SummaryError, match="single_complete"):
        room.prepare(after, tmp_path / "whole", SOURCE, ROOM)


@pytest.mark.parametrize("edition", [trial.DISPLAY_EDITION, trial.NOTES_EDITION, trial.CUTOFF_EDITION])
def test_unmarked_fork_plans_recover_original_writer_from_immutable_child(tmp_path, monkeypatch, edition):
    old = official(tmp_path, "a", ["看展。"])
    new = official(tmp_path, "b", ["看展。", "看油画。", "看雕塑。"], paths=[[0, 1], [0, 2]])
    directory = tmp_path / "rooms" / "forked"
    with monkeypatch.context() as patch:
        patch.setattr(forks, "_writer_edition", lambda path: edition)
        original = forks.prepare(old, new, directory, ROOM, save=True)
    assert "writer_edition" not in original
    assert forks.prepare(old, new, directory, ROOM, save=True) == original


def test_branch_identity_can_rotate_but_the_earlier_tree_must_survive(tmp_path):
    old = ["借书。", "周五去。", "周六去。"]
    before = official(tmp_path, "a", old, paths=[[0, 1], [0, 2]])
    rotated = official(tmp_path, "b", old, paths=[[0, 2], [0, 1]])
    dest = tmp_path / "rooms" / "preview"
    assert forks.prepare(before, rotated, dest, ROOM, save=True)["new_records"] == 0
    assert not dest.exists()
    after = official(tmp_path, "c", [*old, "完成。"], paths=[[0, 2, 3], [0, 1]])
    plan = forks.prepare(before, after, dest, ROOM, save=True)
    assert plan["new_records"] == 1 and plan["side_only"] == 0
    latest = official(tmp_path, "d", [*old, "完成。", "归还。"], paths=[[0, 2, 3], [0, 1, 4]])
    with pytest.raises(SummaryError, match="branch_plan_changed"):
        forks.prepare(before, latest, dest, ROOM, save=True)
    assert trial._read(dest / "branch-plan.json") == plan
    set_owner("record-1", "agt-peer", actor="test", db_path=before.db_path)
    with pytest.raises(SummaryError, match="unavailable"):
        forks.prepare(before, after, dest, ROOM)
    with pytest.raises(SummaryError, match="official_history_required"):
        forks.prepare(before, ReadonlyGateway(after.db_path, "agt-peer"), dest, ROOM)


@pytest.mark.parametrize(("paths", "error"), [
    ([[0, 1, 3], [0, 2, 3]], "ambiguous_branch_parent"),
    ([[0, 2], [0, 3, 1]], "room_prefix_changed"),
    ([[0, 1, 2], [0, 3]], "room_prefix_changed"),
])
def test_branch_additions_never_reparent_or_rejoin_old_dialogues(tmp_path, paths, error):
    old = ["借书。", "周五。", "周六。"]
    before = official(tmp_path, "a", old, paths=[[0, 1], [0, 2]])
    after = official(tmp_path, "b", [*old, "完成。"], paths=paths)
    dest = tmp_path / "rooms" / "split"
    with pytest.raises(SummaryError, match=error):
        forks.prepare(before, after, dest, ROOM, save=True)
    assert not dest.parent.exists()


def test_a_blocked_last_sibling_never_partially_stages_the_first(tmp_path):
    before = official(tmp_path, "a", ["借书。"])
    after = official(tmp_path, "b", ["借书。", "取到了。", "书" * 8001], paths=[[0, 1], [0, 2]])
    dest = tmp_path / "rooms" / "split"
    with pytest.raises(SummaryError, match="whole_record_exceeds"):
        forks.prepare(before, after, dest, ROOM, save=True)
    assert not dest.parent.exists() and not (tmp_path / "real-summary-windows").exists()


def test_branch_cli_reports_counts_only_and_rejects_changed_old_words(tmp_path, monkeypatch, capsys):
    before = official(tmp_path, "a", ["借书。"])
    after = official(tmp_path, "b", ["借书。", "取到了。", "再等等。"], paths=[[0, 1], [0, 2]])
    monkeypatch.setattr(room.single, "PRIVATE_ROOT", tmp_path)
    monkeypatch.setattr(room.single.transport.exam, "PRIVATE_ROOT", tmp_path)
    monkeypatch.setattr(ReadonlyGateway, "from_environment", staticmethod(lambda: after))
    args = ["--previous-db", before.db_path, "--trial", "fork-test", "--room", ROOM]
    forks.main(args)
    output = capsys.readouterr().out
    assert ROOM not in output and "record-" not in output and not json.loads(output)["saved"]
    forks.main([*args, "--save"])
    result = json.loads(capsys.readouterr().out)
    assert result["saved"] and result["side_only"] == 1 and result["new_records"] == 2
    changed = official(tmp_path, "c", ["还书。", "取到了。", "再等等。"], paths=[[0, 1], [0, 2]])
    with pytest.raises(SummaryError, match="room_prefix_changed"):
        forks.prepare(before, changed, tmp_path / "unused", ROOM)
