"""A new summary can finish one reply without changing a previously frozen job."""
import json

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


def archive(tmp_path, pattern, *, overrides=None):
    db = str(tmp_path / "exhibit.sqlite3")
    for agent in ("agt-owner", "agt-peer"):
        register_agent(agent, agent, actor="test", db_path=db)
    records = []
    for i, row in enumerate(rows(pattern)):
        records.append(dict(record_id=f"r{i}", source_kind=SOURCE, source_ref=row["source_ref"],
                            conversation_id=ROOM, role=row["role"], message_id=f"m{i}",
                            content=(overrides or {}).get(i, f"展厅试用内容第{i}段。"), verified=True, authority="official",
                            created_at="2040-03-25T02:00:00Z", source_cutoff_at="2040-04-01T00:00:00Z",
                            conflict_group_id=None, branch_memberships=[dict(branch_id=BRANCH, position=i)]))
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
