"""A new summary can finish one reply without changing a previously frozen job."""
import json
from decimal import Decimal

import pytest

from backend.mcp.readonly_server import ReadonlyGateway
from backend.memory import summary_window_trial as trial
from backend.memory.caretaker_summary import SummaryError
from backend.memory.identity import register_agent, set_owner
from backend.memory.records_v1 import import_record_package
from scripts import summary_backlog as backlog
from scripts import summary_batch as batch
from scripts import summary_branch_trial as branch
from scripts import summary_room_trial as room


ROOM = "chatgpt-official:exhibit"
BRANCH = "chatgpt_official_0current_" + "a" * 24
SOURCE = branch.SOURCE
TURN = "uafra"
PHASES = dict(u="final_answer", a="final_answer", f="thoughts", r="reasoning_recap", c="commentary")


def rows(pattern):
    return [dict(role="user" if kind == "u" else "assistant", chars=12,
                 source_ref=f"fixture://{i}?phase={PHASES[kind]}") for i, kind in enumerate(pattern)]


def archive(tmp_path, pattern, *, overrides=None, paths=None):
    db = str(tmp_path / "exhibit.sqlite3")
    for agent in ("agt-owner", "agt-peer"):
        register_agent(agent, agent, actor="test", db_path=db)
    records = []
    for i, row in enumerate(rows(pattern)):
        memberships = ([dict(branch_id=bid, position=path.index(i)) for bid, path in paths.items() if i in path]
                       if paths else [dict(branch_id=BRANCH, position=i)])
        records.append(dict(record_id=f"r{i}", source_kind=SOURCE, source_ref=row["source_ref"],
                            conversation_id=ROOM, role=row["role"], message_id=f"m{i}",
                            content=(overrides or {}).get(i, f"展厅试用内容第{i}段。"), verified=True, authority="official",
                            created_at="2040-03-25T02:00:00Z", source_cutoff_at="2040-04-01T00:00:00Z",
                            conflict_group_id=None, branch_memberships=memberships))
    package = tmp_path / "fiction.json"
    package.write_text(json.dumps(dict(schema_version="echo-pact-records-v2", records=records)), encoding="utf-8")
    import_record_package(str(package), db_path=db, owner_agent_id="agt-owner", actor="test")
    return ReadonlyGateway(db, "agt-owner")


@pytest.mark.parametrize("pattern, expected", [
    (TURN * 3, [10, 5]), ("ufra" + TURN, [9]), ("uaaaa" * 2, [5, 5]),
    ("uaaaaaa" + "uaa", [7, 3]), ("u" * 10, [8, 2]), ("a" * 10, [8, 2]),
    ("uacca" * 2, [5, 5]), ("u" + "a" * 13 + "ua", [8, 8]),
    (TURN + "uaa" + "ua", [8, 2]),
])
def test_turns_fit_without_allowing_an_extra_question_or_plain_reply(pattern, expected):
    material = rows(pattern)
    sizes = list(room._window_counts(material, SOURCE, trial.EDITION, closed_end=True))
    assert sizes == expected and sum(sizes) == len(pattern)
    for source, edition in [(SOURCE, trial.CUTOFF_EDITION), ("codex-app-server-v1", trial.EDITION)]:
        assert list(room._window_counts(material, source, edition, closed_end=True)) == [
            min(8, len(pattern) - i) for i in range(0, len(pattern), 8)]


def test_the_character_limit_applies_to_every_fold_and_the_answer_tail():
    material = rows(TURN * 2)
    material[-1]["chars"] = trial.MAX_SOURCE_CHARS - 9 * 12
    assert list(room._window_counts(material, SOURCE, trial.EDITION, closed_end=True)) == [10]
    material[-1]["chars"] += 1
    assert list(room._window_counts(material, SOURCE, trial.EDITION, closed_end=True)) == [5, 5]
    material[-1]["chars"] = trial.MAX_SOURCE_CHARS + 1
    with pytest.raises(SummaryError, match="whole_record"):
        list(room._window_counts(material, SOURCE, trial.EDITION, closed_end=True))


def test_frozen_jobs_reopen_in_their_own_edition_and_no_original_is_duplicated(tmp_path):
    gateway = archive(tmp_path, TURN * 3)
    cabinet = tmp_path / "rooms"
    with trial.room_snapshot(gateway) as view:
        tree = branch._tree(view, ROOM)
        args = view, ROOM, tree, tree.paths[BRANCH], tree.revision()
        old = batch.segment(*args, edition=trial.CUTOFF_EDITION)
        prior = batch.segment(*args, edition=trial.TURN_EDITION)
        new = batch.segment(*args)
    assert [job["count"] for job in old[0]["jobs"]] == [8, 7]
    assert [job["count"] for job in new[0]["jobs"]] == [10, 5]
    assert [job["count"] for job in prior[0]["jobs"]] == [10, 5]
    assert prior[1][0]["input_sha256"] != new[1][0]["input_sha256"]
    for name, stage in (("old", old), ("prior", prior), ("new", new)):
        base = tmp_path / name / "rooms"
        stamp = batch.freeze(base, gateway.agent_id, [stage])
        info, plans = batch._preflight(gateway, base, stamp)
        assert info["records"] == 15 and plans == [stage[0]]
        assert [p["position"] for m in stage[1] for p in m["links"].values()] == list(range(15))
    current = backlog.prepare(gateway, cabinet, limit=15, save=True)
    assert current["selection"]["windows"] == 2
    assert backlog.prepare(gateway, cabinet, limit=15)["totals"]["history"] == {"frozen": 15}
    info, plans = batch._preflight(gateway, cabinet, current["batch"])
    assert plans == [new[0]]
    case = room.window_dir(cabinet / info["segments"][0]["trial"], 0)
    manifest, originals, request = trial.current(gateway, case)
    assert manifest["edition"] == trial.EDITION and len(originals) == 10
    assert "不要把它们的日期抄到" in request["messages"][0]["content"]
    assert originals[-1]["record_id"] == "m10" and originals[-1]["content"] == "展厅试用内容第9段。"
    assert room._job(manifest, request) == new[0]["jobs"][0]
    assert "展厅试用内容" not in json.dumps(plans, ensure_ascii=False)


@pytest.mark.parametrize("pattern", ["uaaaa" * 2, TURN + "uaa" + "ua", TURN + "uafrf", TURN * 2 + "a"])
def test_direct_selector_cannot_bypass_reply_boundary(tmp_path, pattern):
    gateway = archive(tmp_path, pattern)
    selector = dict(source=SOURCE, room=ROOM, branch=BRANCH, start=0, count=10)
    with pytest.raises(SummaryError, match="extended_window_must_finish_reply"):
        trial.load_window(gateway, selector)
    with pytest.raises(SummaryError, match="invalid_window_selector"):
        trial.load_window(gateway, selector, edition=trial.CUTOFF_EDITION)


def test_partial_range_and_unreadable_next_turn_do_not_authorize_an_extension(tmp_path):
    gateway = archive(tmp_path, TURN * 3)
    plan = room.prepare(gateway, tmp_path / "rooms" / "partial", SOURCE, ROOM, start=0, count=9)
    assert [j["count"] for j in plan["jobs"]] == [5, 4]
    selector = dict(source=SOURCE, room=ROOM, branch=BRANCH, start=0, count=10)
    assert len(trial.load_window(gateway, selector)[1]) == 10
    set_owner("r10", "agt-peer", actor="test", db_path=gateway.db_path)
    with pytest.raises(SummaryError, match="extended_window_must_finish_reply"):
        trial.load_window(gateway, selector)


@pytest.mark.parametrize("pattern,limit,occupied,expected,held", [
    (TURN * 3, 15, set(), [list(range(10)), list(range(10, 15))], 0),
    (TURN * 2, 9, set(), [list(range(5))], 5),
    (TURN * 2, 10, {"r2"}, [list(range(5, 10))], 4),
    ("ufafafafafa" + TURN, 16, set(), [list(range(11, 16))], 11),
    (TURN + "uaf", 8, set(), [list(range(5))], 3),
])
def test_fresh_batches_do_not_summarize_half_a_folded_reply(tmp_path, pattern, limit, occupied, expected, held):
    gateway = archive(tmp_path, pattern)
    row = dict(room=ROOM, history=dict(pending=len(pattern) - len(occupied)))
    with trial.room_snapshot(gateway) as view:
        staged = backlog._select(view, [(row, None, occupied)], limit, ("history",), edition=trial.sparse.CONCISE)
    assert [[x["position"] for x in m["links"].values()] for _, ms in staged for m in ms] == expected
    assert [e["reason"] for e in row["exceptions"]] == ["linked_turn_original"] * held


@pytest.mark.parametrize("swap", [False, True])
@pytest.mark.parametrize("pattern,left,right,held", [
    # Only one alternative contains a fold. Even the shared question belongs to that exchange.
    ("uauafauaua", [2, 3], [2, 4, 5], {2, 3, 4, 5}),
    # A body closes one path, but the other continues with another fold and body.
    ("uaufafauaua", [2, 3, 4], [2, 3, 4, 5, 6], {2, 3, 4, 5, 6}),
    # Forks after a complete folded exchange, and ordinary alternatives, stay eligible.
    ("uaufauaua", [2, 3, 4], [2, 3, 4], set()),
    ("uauaauaua", [2, 3], [2, 4], set()),
])
def test_incremental_folded_turn_checks_every_path_after_leaf_rotation(tmp_path, swap, pattern, left, right, held):
    old = tmp_path / "old"
    old.mkdir()
    previous = archive(old, "ua")
    n = len(pattern)
    current = "chatgpt_official_0current_" + "b" * 24
    side = "chatgpt_official_1branch_" + "c" * 24
    paths = {(side if swap else current): [0, 1, *left, n - 4, n - 3],
             (current if swap else side): [0, 1, *right, n - 2, n - 1]}
    gateway = archive(tmp_path, pattern, paths=paths)
    cabinet = tmp_path / "rooms"
    report = backlog.prepare(gateway, cabinet, earlier=previous, scope="incoming", limit=n, save=True)
    exceptions = report["rooms"][0]["exceptions"]
    assert {paths[e["branch"]][e["position"]] for e in exceptions} == held
    assert report["totals"]["exceptions"] == len(held)
    assert report["totals"]["reasons"] == ({"linked_turn_original": len(held)} if held else {})
    assert report["totals"]["history"] == {"pending": 2}
    assert report["selection"]["records"] == n - 2 - len(held)
    _, plans = batch._preflight(gateway, cabinet, report["batch"])
    selected = []
    for plan in plans:
        start = plan["selection"]["start"]
        selected.extend(paths[plan["branch"]][start:start + plan["records"]])
    assert sorted(selected) == sorted(set(range(2, n)) - held)
    assert not list(tmp_path.rglob("*budget*"))


def test_new_plain_alternative_to_a_frozen_fold_stays_local_without_rewriting_history(tmp_path):
    old = tmp_path / "old"
    old.mkdir()
    previous = archive(old, "ufa")
    cabinet = tmp_path / "rooms"
    first = backlog.prepare(previous, cabinet, limit=3, save=True)
    current = "chatgpt_official_0current_" + "b" * 24
    side = "chatgpt_official_1branch_" + "c" * 24
    gateway = archive(tmp_path, "ufauaaua", paths={current: [0, 5, 6, 7], side: [0, 1, 2, 3, 4]},
                      overrides={3: "另一个展厅的介绍。" * 20, 6: "新的展品介绍。" * 20})
    preview = backlog.inventory_plan(gateway, cabinet)
    assert preview["held"] == {"linked_turn_original": 1}
    assert preview["totals"]["already_planned"] == 3 and preview["totals"]["records"] == 4
    report = backlog.prepare(gateway, cabinet, earlier=previous, scope="incoming", limit=8, save=True)
    assert report["totals"]["history"] == {"recheck": 3}
    assert report["rooms"][0]["exceptions"] == [dict(branch=current, position=1, reason="linked_turn_original")]
    _, plans = batch._preflight(gateway, cabinet, report["batch"])
    assert {(p["branch"], p["selection"]["start"], p["records"]) for p in plans} == {
        (current, 2, 2), (side, 3, 2)}
    assert batch._preflight(previous, cabinet, first["batch"])[0]["records"] == 3


@pytest.mark.parametrize("version,old_count", [(1, 8), (2, 6)])
def test_old_split_preview_replays_read_only_and_requires_a_new_plan(tmp_path, monkeypatch, version, old_count):
    side = "chatgpt_official_1branch_" + "c" * 24
    gateway = archive(tmp_path, "uafauaua", paths={BRANCH: [0, 1, 4, 5], side: [0, 2, 3, 6, 7]},
                      overrides={i: f"展厅的第{i}段介绍。" * 20 for i in range(8)})
    # One older, unaffected room can still be frozen separately from the same preview.
    other = trial._read(tmp_path / "fiction.json")["records"][0]
    other.update(conversation_id=ROOM + "-other", record_id="other", message_id="other",
                 created_at="2040-03-24T02:00:00Z", branch_memberships=[dict(branch_id=BRANCH, position=0)])
    package = tmp_path / "other.json"
    trial._publish(package, dict(schema_version="echo-pact-records-v2", records=[other]))
    import_record_package(str(package), db_path=gateway.db_path, owner_agent_id="agt-owner", actor="test")
    cabinet = tmp_path / "rooms"
    cabinet.mkdir()

    def pin(preview):
        digest = trial.fingerprint(preview)
        trial._publish(cabinet / f"archive-preview-{digest}.json", preview)
        return digest

    def portion(digest, *, start=0, budget=Decimal("1"), **kw):
        return backlog.preview_slice(gateway, cabinet, digest, start=start, budget=budget, **kw)

    # The old v2 protected only the side path's first three positions. v1 had no protection.
    with monkeypatch.context() as patch:
        old_bounds = {(side, pos): (0, 2) for pos in range(3)} if version == 2 else {}
        patch.setattr(backlog, "_fold_bounds", lambda *args, **kwargs: old_bounds)
        old = backlog.inventory_plan(gateway, cabinet)
    old["schema"] = f"echo-summary-archive-preview-v{version}"
    digest = pin(old)
    result = portion(digest, budget=Decimal(old["rooms"][0]["selection"]["reserved_usd"]))
    assert result["selection"]["records"] == old_count and result["next_start"] == 1
    assert result["batch"] == trial.fingerprint(old["rooms"][0]["selection"])
    assert result["replan_required"] and not result["frozen"]
    mixed = portion(digest)
    assert mixed["replan_required"] and mixed["selection"]["rooms"] == 2
    with pytest.raises(SummaryError, match="archive_replan_required"):
        portion(digest, expected_batch=mixed["batch"])
    assert not list(cabinet.glob("batch-*")) and not (tmp_path / "real-summary-windows").exists()
    assert trial._read(cabinet / f"archive-preview-{digest}.json") == old
    old["rooms"][0]["selection"]["chars"] += 1
    with pytest.raises(SummaryError, match="archive_scope_changed"):
        portion(pin(old))
    unaffected = portion(digest, start=1)
    assert not unaffected.get("replan_required") and unaffected["selection"]["records"] == 1
    assert portion(digest, start=1, expected_batch=unaffected["batch"]) == dict(unaffected, frozen=True)
    with pytest.raises(SummaryError, match="archive_room_changed"):
        portion(digest)
    fresh = pin(backlog.inventory_plan(gateway, cabinet))
    safe = portion(fresh)
    assert safe["selection"]["records"] == 4 and not safe.get("replan_required")
    assert portion(fresh, expected_batch=safe["batch"]) == dict(safe, frozen=True)


def test_private_break_and_legacy_preview_replay(tmp_path, monkeypatch):
    gateway = archive(tmp_path, TURN * 3)
    monkeypatch.setattr(batch, "private_reference", lambda view, r: r["position"] == 7)
    def select(strict):
        row = dict(room=ROOM, history=dict(pending=15))
        with trial.room_snapshot(gateway) as view:
            stages = backlog._select(view, [(row, None, set())], 15, ("history",), whole_turns=strict)
        return [x["position"] for _, ms in stages for m in ms for x in m["links"].values()]
    assert select(True) == [*range(5), *range(10, 15)]
    assert select(False) == [i for i in range(15) if i != 7]


def test_long_reply_has_its_own_window_and_keeps_old_cuts_replayable(tmp_path):
    long = "u" + "fa" * 12
    gateway = archive(tmp_path, TURN + long + TURN)
    with trial.room_snapshot(gateway) as view:
        row = dict(room=ROOM, history=dict(pending=35))
        staged = backlog._select(view, [(row, None, set())], 35, ("history",), edition=trial.sparse.WHOLE_REPLY)
    assert not row["exceptions"]
    assert [m["selector"]["count"] for _, ms in staged for m in ms] == [5, 25, 5]
    cabinet = tmp_path / "rooms"
    stamp = batch.freeze(cabinet, gateway.agent_id, staged)
    assert batch._preflight(gateway, cabinet, stamp)[0]["records"] == 35
    selector = dict(source=SOURCE, room=ROOM, branch=BRANCH, start=5, count=25)
    with pytest.raises(SummaryError, match="invalid_window_selector"):
        trial.load_window(gateway, selector, edition=trial.sparse.CONCISE)
    for start, count in [(0, 30), (5, 23), (6, 24)]:
        with pytest.raises(SummaryError, match="extended_window_must_finish_reply"):
            trial.load_window(gateway, dict(selector, start=start, count=count), edition=trial.sparse.WHOLE_REPLY)


def test_whole_reply_still_respects_character_and_record_limit():
    long = rows("u" + "fa" * 32)
    assert not trial.closes_reply(long, SOURCE, edition=trial.sparse.WHOLE_REPLY)
    long = long[:13]
    long[4]["chars"] = trial.MAX_SOURCE_CHARS
    counts = list(room._window_counts(long, SOURCE, trial.sparse.WHOLE_REPLY, closed_end=True))
    assert sum(counts) == 13 and len(counts) > 1
