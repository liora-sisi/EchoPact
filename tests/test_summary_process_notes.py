"""The folded archive can be read separately without granting factual authority."""
import io
import json
import sys
from decimal import Decimal

import pytest

from backend.memory import summary_window_trial as trial
from backend.memory.caretaker_summary import SummaryError
from backend.memory.identity import set_owner
from scripts import summary_backlog as backlog
from scripts import summary_batch as batch
from scripts import summary_branch_trial as branch
from scripts import summary_review_sweep as sweep
from scripts import summary_room_trial as room
from scripts import summary_window_trial as cli
from test_summary_export_delta import ROOM, official
from test_summary_window_trial import add_row, draft, pilot


@pytest.mark.parametrize("phase,body,kind", [
    ("reasoning_recap", "思考了一秒", "elapsed_time"),
    ("reasoning_recap", "思考了两秒", "elapsed_time"),
    ("reasoning_recap", "已思考二十一分钟三秒。", "elapsed_time"),
    ("thoughts", "核对了当前成都时间", "activity_label"),
    ("thoughts", "获取了上海当前时间戳", "activity_label"),
    ("thoughts", "\u2068Used\u2069 \u2068GitHub和Personal Context\u2069和searched the web", "activity_label"),
    ("thoughts", "Used Echo Pact和Personal Context", "activity_label"),
    ("thoughts", "核对了当前成都时间 12:34", "process_text"),
    ("thoughts", "核对了当前成都时间并修改预约", "process_text"),
    ("thoughts", "Used GitHub和Personal Context\n失败了", "process_text"),
    ("thoughts", "Used GitHub和另一个工具", "process_text"),
    ("thoughts", "思考了一秒", "process_text"),
    ("reasoning_recap", "思考了两秒。然后决定不去了。", "process_text"),
    ("reasoning_recap", "思考了一秒又一秒", "process_text"),
    ("commentary", "核对了当前成都时间", "process_text"),
])
def test_whole_label_only_in_its_original_role_and_phase(phase, body, kind):
    record = dict(role="assistant", source_kind=branch.SOURCE, phase=phase, content=body)
    assert trial.process_record_kind(record) == kind
    assert trial.process_record_kind(dict(record, role="user")) is None
    assert trial.process_record_kind(dict(record, phase="final_answer")) is None
    assert trial.process_record_kind(dict(record, source_kind="codex-app-server-v1")) == "process_text"
    assert trial.process_record_kind(record, legacy=True) == "process_text"


def test_new_writer_labels_and_old_funded_batch_replay(tmp_path):
    gateway = official(tmp_path, "a", ["思考了两秒", "看画。"],
                       edit=dict(role="assistant", source_ref="fixture://a/0?phase=reasoning_recap"))
    cabinet = tmp_path / "rooms"
    with trial.room_snapshot(gateway) as view:
        tree = branch._tree(view, ROOM)
        args = (view, ROOM, tree, tree.paths[tree.current], tree.revision())
        plan, manifests = batch.segment(*args, edition=trial.DISPLAY_EDITION)
        new, now = batch.segment(*args)
    assert new["jobs"][0]["request"] != plan["jobs"][0]["request"]
    assert Decimal(new["reserved_usd"]) <= Decimal(plan["reserved_usd"])
    assert "writer_edition" not in plan["continuation"]
    assert new["continuation"]["writer_edition"] == trial.EDITION
    for m, kind in [(manifests[0], "process_text"), (now[0], "elapsed_time")]:
        _, _, prepared = trial.load_window(gateway, m["selector"], edition=m["edition"])
        assert json.loads(prepared["messages"][1]["content"])["records"][0]["process_kind"] == kind
    stamp = batch.freeze(cabinet, gateway.agent_id, [(plan, manifests)])
    assert batch._preflight(gateway, cabinet, stamp)[1] == [plan]


def setup(pilot, *, dialogue=False, bad_date=False):
    gateway, placeholder, scope = pilot
    db = placeholder.parent / "source #.sqlite3"
    add_row(db, 5, "思考了两秒", phase="reasoning_recap")
    add_row(db, 6, "核对了成都当前时间", phase="thoughts")
    add_row(db, 7, "我在考虑颜色和笔触。", phase="thoughts")
    add_row(db, 8, "备选方案还没有决定。" * 50, phase="final_answer" if dialogue else "commentary")
    directory = placeholder.parent / "real-summary-rooms" / "art"
    plan = room.prepare(gateway, directory, scope["source"], scope["room"])
    case = room.window_dir(directory, plan["jobs"][0]["start"])
    window = trial.current(gateway, case)
    answer = draft()
    if bad_date:
        answer["uncertainties"].append(dict(text="是否于 2040-04-30 再约？", evidence_ids=["s2"]))
    result = trial.submit(case, window[0], window=trial.fingerprint(window[0]),
                          provider="human", model="fixture", answer=answer)
    if bad_date:
        assert trial.inspect_answer(case, window)[3]["text_dates"]
    return gateway, directory, plan, case, window, result["first_answer"]


NOTES = [{"records": ["m5", "m6"], "text": "考虑颜色和笔触，备选方案尚未决定。"}]


def state(gateway, case):
    with trial.room_snapshot(gateway) as view:
        return backlog._state(view, case)


def test_explicit_attachment_keeps_the_first_answer_and_is_not_an_event_or_approval(pilot):
    gateway, directory, plan, case, window, parent = setup(pilot)
    original = (case / "first-answer.json").read_bytes()
    before = trial.read_trial(case, window, reviewing=True, first_only=True)
    assert before["diagnostics"]["uncited_records"] == ["m5", "m6"]
    assert state(gateway, case) == "repair"
    result = trial.attach_process_notes(case, window, answer_hash=parent, notes=NOTES)
    assert result["records"] == 2 and not (case / "process-notes.json").exists()
    assert not trial.attach_process_notes(case, window, answer_hash=parent, notes=NOTES, save=True)["semantic_approval_granted"]
    trial.attach_process_notes(case, window, answer_hash=parent, notes=NOTES, save=True)
    assert not list(case.glob("*review.json")) and not (case / "revised-answer.json").exists()
    assert trial.read_trial(case, window, reviewing=True, first_only=True) == before
    assert trial.read_trial(case, window)["status"] == "use_original_recall"
    after = trial.read_trial(case, window, reviewing=True)
    assert after["events"] == before["events"] and not any(after["diagnostics"].values())
    assert after["answer_fingerprint"] != parent and after["process_note_count"] == 1
    assert not after["reviewed_for_window"] and state(gateway, case) == "draft"
    for ref in after["process_notes"][0]["sources"]:
        raw = gateway.expand({k: ref[k] for k in ("record_id", "expected_content_sha256")})["content"]
        assert len(raw) == ref["length"] and raw == window[1][int(ref["id"][1:])-1]["content"]
    totals = room.audit_room(gateway, directory, plan)
    assert totals["windows"] == {"only_uncited_process": 1}
    assert totals["process_appendix"] == dict(windows=1, records=2, notes=1)
    assert not totals["still_requires_citation_by_phase"]
    scan = sweep.screen(gateway, directory)
    assert scan["totals"]["reviewed"] == 0 and "check_process_notes" in scan["focus"][0]["reasons"]
    assert "process_gap" not in scan["focus"][0]["reasons"]
    with pytest.raises(SummaryError, match="invalid_review"):
        trial.record_review(case, window, answer_hash=parent, passed=True, note="旧答卷")
    trial.record_review(case, window, answer_hash=after["answer_fingerprint"], passed=True, note="已核对原话和附记")
    ready = trial.read_trial(case, window)
    assert ready["reviewed_for_window"] and "process_notes" not in ready and ready["events"] == before["events"]
    short = room.reviewed_directory(gateway, directory, plan)["windows"][0]
    assert short["process_note_count"] == 1 and "process_notes" not in short
    assert (case / "first-answer.json").read_bytes() == original
    assert sweep.screen(gateway, directory)["totals"]["reviewed"] == 1
    # Neither a changed annotation nor a changed source can inherit this verdict.
    path = case / "process-notes.json"
    changed = trial._read(path)
    changed["entries"][0]["text"] = "改动。"
    path.write_text(json.dumps(changed), encoding="utf-8")
    assert trial.read_trial(case, window)["status"] == "use_original_recall"
    changed["entries"][0]["sources"][0]["position"] += 1
    path.write_text(json.dumps(changed), encoding="utf-8")
    assert trial.read_trial(case, window, reviewing=True)["reason"] == "process_notes_changed"
    set_owner("fiction-8", "agt-peer", actor="test", db_path=gateway.db_path)
    with pytest.raises(SummaryError, match="unavailable"):
        trial.current(gateway, case)


@pytest.mark.parametrize("records", [["m1", "m6"], ["m5"], ["m6", "m5"], ["m5", "m5", "m6"], ["m3", "m6"]])
def test_process_notes_reject_wrong_missing_duplicate_or_reversed_links(pilot, records):
    _, _, _, case, window, parent = setup(pilot)
    with pytest.raises(SummaryError, match="process"):
        trial.attach_process_notes(case, window, answer_hash=parent, notes=[dict(text="记录。", records=records)], save=True)
    assert not (case / "process-notes.json").exists()


@pytest.mark.parametrize("problem", ["dialogue", "bad_date"])
def test_cannot_clear_a_dialogue_gap_or_bad_date_by_attaching_notes(pilot, problem):
    _, _, _, case, window, parent = setup(pilot, **{problem: True})
    with pytest.raises(SummaryError, match="only_process"):
        trial.attach_process_notes(case, window, answer_hash=parent, notes=NOTES, save=True)
    assert not (case / "process-notes.json").exists()


def test_unsupported_note_date_or_wrong_answer_cannot_be_published(pilot):
    _, _, _, case, window, parent = setup(pilot)
    with pytest.raises(SummaryError, match="unsupported_process_note_date"):
        trial.attach_process_notes(case, window, answer_hash=parent,
                                   notes=[dict(NOTES[0], text="2040-04-07 准备画画。")], save=True)
    with pytest.raises(SummaryError, match="wrong_process_note_parent"):
        trial.attach_process_notes(case, window, answer_hash="wrong", notes=NOTES, save=True)
    assert not (case / "process-notes.json").exists()


def test_process_date_requires_narrative_support_and_only_the_matching_note(pilot):
    gateway, directory, scope = pilot
    db = directory.parent / "source #.sqlite3"
    add_row(db, 5, "2040-04-09 10:15（成都）\n考虑 2040-04-12 画画。", phase="thoughts")
    add_row(db, 6, "想到一种新画法。", phase="commentary")
    case = directory.parent / "extra"
    trial.freeze(gateway, case, {**scope, "count": 4})
    w = trial.current(gateway, case)
    result = trial.submit(case, w[0], window=trial.fingerprint(w[0]), provider="human", model="test", answer=draft())
    notes = [dict(records=["m3"], text="考虑 2040-04-12 画画。"), dict(records=["m4"], text="想了新画法。")]
    args = dict(answer_hash=result["first_answer"], notes=notes)
    assert trial.attach_process_notes(case, w, **args)["records"] == 2
    notes[1]["text"] = "2040-04-12 的画法。"
    with pytest.raises(SummaryError, match="unsupported_process_note_date"):
        trial.attach_process_notes(case, w, **args)
    notes[1]["text"] = "新画法。"
    notes[0]["text"] = "2040-04-09 画画。"
    with pytest.raises(SummaryError, match="unsupported_process_note_date"):
        trial.attach_process_notes(case, w, **args)


def test_display_only_windows_retain_their_original_fallback(tmp_path):
    gateway = official(tmp_path, "a", ["思考了四秒"],
                       edit=dict(role="assistant", source_ref="fixture://a/0?phase=reasoning_recap"))
    cabinet = tmp_path / "real-summary-rooms"
    stamp = backlog.prepare(gateway, cabinet, limit=1, save=True)["batch"]
    info, (plan,) = batch._preflight(gateway, cabinet, stamp)
    child = cabinet / info["segments"][0]["trial"]
    case, window = room._current_job(gateway, child, plan, plan["jobs"][0])
    answer = dict(draft(None), status="insufficient", events=[], gaps=[dict(record_ids=["m1"], reason="仅有用时")])
    trial.submit(case, window[0], window=trial.fingerprint(window[0]), provider="human", model="test", answer=answer)
    result = batch.check(gateway, cabinet, stamp)
    assert result["current_drafts"] == {"unresolved": 1, "display_only_unresolved": 1}
    assert result["current_fallback"] == {"display_only": 1}
    assert result["screening"]["reviewed"] == 0
    assert trial.read_trial(case, window)["status"] == "use_original_recall"
    assert not (case / "process-notes.json").exists()


@pytest.mark.parametrize("phase", ["thoughts", "final_answer"])
def test_local_triage_waits_for_results_and_never_treats_dialogue_as_process(tmp_path, phase):
    text = "这句话很重要。"
    gateway = official(tmp_path, "a", [text, "周末去哪里？", "还没定。"],
                       edit=dict(role="assistant", source_ref=f"fixture://a/0?phase={phase}"))
    cabinet = tmp_path / "real-summary-rooms"
    stamp = backlog.prepare(gateway, cabinet, limit=3, save=True)["batch"]
    info, (plan,) = batch._preflight(gateway, cabinet, stamp)
    child = cabinet / info["segments"][0]["trial"]
    case, window = room._current_job(gateway, child, plan, plan["jobs"][0])
    answer = draft(None)
    answer["events"][0]["facts"][0]["evidence_ids"] = ["s2", "s3"]
    trial.submit(case, window[0], window=trial.fingerprint(window[0]), provider="human", model="test", answer=answer)
    first = (case / "first-answer.json").read_bytes()
    assert batch.triage_completed(gateway, cabinet, stamp)["actions"] == {"not_finished": 1}
    trial._publish(case / "room-result.json", dict(window=trial.fingerprint(window[0]), state="requires_repair"))
    preview = batch.triage_completed(gateway, cabinet, stamp)
    assert not (case / "process-notes.json").exists()
    result = batch.triage_completed(gateway, cabinet, stamp, save=True)
    assert preview["actions"] == result["actions"]
    again = batch.triage_completed(gateway, cabinet, stamp, save=True)
    assert not again["semantic_approval_granted"] and not list(tmp_path.rglob("*budget*"))
    assert (case / "first-answer.json").read_bytes() == first
    saved = trial._read(cabinet / result["report"])
    assert text not in json.dumps(saved, ensure_ascii=False)
    if phase == "thoughts":
        assert result["actions"] == {"short_process": 1} and again["actions"] == {"preserved": 1}
        assert not saved["focus"] and trial.checked_answer(case, window)[-1]
    else:
        assert result["actions"] == {"unresolved": 1} and saved["focus"][0]["reason"] == "dialogue_gap"
        assert not trial.checked_answer(case, window)[-1]


@pytest.mark.parametrize("phase", ["thoughts", "final_answer"])
def test_batch_repairs_reopen_only_short_process_and_preserve_first(tmp_path, phase):
    text = "这句也需要原样保留。"
    gateway = official(tmp_path, "a", [text, "周末去哪里？", "还没定。"],
                       edit=dict(role="assistant", source_ref=f"fixture://a/0?phase={phase}"))
    cabinet = tmp_path / "real-summary-rooms"
    stamp = backlog.prepare(gateway, cabinet, limit=3, save=True)["batch"]
    info, (plan,) = batch._preflight(gateway, cabinet, stamp)
    child = cabinet / info["segments"][0]["trial"]
    case, window = room._current_job(gateway, child, plan, plan["jobs"][0])
    answer = draft(None)
    answer["events"][0]["facts"][0]["evidence_ids"] = ["s2", "s3"]
    answer["relations"] = [dict(from_event="e1", to_event="e1", kind="related", evidence_ids=["s2"])]
    trial.submit(case, window[0], window=trial.fingerprint(window[0]), provider="human", model="test", answer=answer)
    first = (case / "first-answer.json").read_bytes()
    path = case / "revised-answer.json"
    preview = batch.repair_references(gateway, cabinet, stamp)
    assert not path.exists() and not preview["semantic_approval_granted"]
    result = batch.repair_references(gateway, cabinet, stamp, save=True)
    assert result["windows"] == preview["windows"] and not list(tmp_path.rglob("*budget*"))
    assert (case / "first-answer.json").read_bytes() == first
    assert trial.read_trial(case, window)["status"] == "use_original_recall"
    if phase == "final_answer":
        assert result["windows"] == {"unresolved": 1} and not path.exists()
        return
    assert result["records"] == {"with_quotes": 3}
    assert batch.repair_references(gateway, cabinet, stamp, save=True)["windows"] == {"preserved": 1}
    saved = trial._read(path)
    assert text not in json.dumps(saved, ensure_ascii=False)
    assert saved["answer"] == dict(answer, relations=[])
    assert trial.read_trial(case, window, reviewing=True)["process_notes"][0]["text"] == text
    assert batch.check(gateway, cabinet, stamp)["current_drafts"] == {"ready_for_source_review": 1, "revisions": 1}
    saved["revision_quotes"]["entries"][0]["sources"][0]["length"] -= 1
    path.write_text(json.dumps(saved), encoding="utf-8")
    with pytest.raises(SummaryError, match="process_notes_changed"):
        trial.checked_answer(case, window, revised=True)


def test_short_process_links_keep_no_text_and_reopen_each_whole_original(tmp_path):
    text = "还在考虑画展，日期待定。" * 12
    gateway = official(tmp_path, "a", [text, "周末去哪里？", "还没定。"],
                       edit=dict(role="assistant", source_ref="fixture://a/0?phase=thoughts"))
    cabinet = tmp_path / "real-summary-rooms"
    report = backlog.prepare(gateway, cabinet, limit=3, save=True)
    stamp = report["batch"]
    info, (plan,) = batch._preflight(gateway, cabinet, stamp)
    child = cabinet / info["segments"][0]["trial"]
    case, window = room._current_job(gateway, child, plan, plan["jobs"][0])
    answer = draft(None)
    answer["events"][0]["facts"][0]["evidence_ids"] = ["s2", "s3"]
    trial.submit(case, window[0], window=trial.fingerprint(window[0]), provider="human", model="test", answer=answer)
    first = (case / "first-answer.json").read_bytes()
    path = case / "process-notes.json"
    assert batch.link_short_process(gateway, cabinet, stamp)["windows"] == {"eligible": 1}
    assert not path.exists()
    result = batch.link_short_process(gateway, cabinet, stamp, save=True)
    assert result["windows"] == {"linked": 1} and result["process_records"] == 1
    assert not result["semantic_approval_granted"] and not list(tmp_path.rglob("*budget*"))
    assert batch.link_short_process(gateway, cabinet, stamp, save=True)["windows"] == {"preserved": 1}
    saved = trial._read(path)
    assert text not in json.dumps(saved, ensure_ascii=False) and "text" not in saved["entries"][0]
    assert (case / "first-answer.json").read_bytes() == first
    assert trial.read_trial(case, window)["status"] == "use_original_recall"
    preview = trial.read_trial(case, window, reviewing=True)
    assert not preview["reviewed_for_window"] and not any(preview["diagnostics"].values())
    entry, = preview["process_notes"]
    assert entry["delivery"] == "verbatim_process" and entry["text"] == text
    assert entry["sources"][0]["length"] == len(text)
    assert trial.read_trial(case, window, reviewing=True, first_only=True)["diagnostics"]["uncited_records"] == ["m1"]
    assert batch.check(gateway, cabinet, stamp)["current_drafts"] == {"ready_for_source_review": 1}
    trial.record_review(case, window, answer_hash=preview["answer_fingerprint"], passed=True, note="compared")
    assert "process_notes" not in trial.read_trial(case, window)
    saved["entries"][0]["sources"][0]["length"] -= 1
    path.write_bytes(trial.compact(saved))
    assert trial.read_trial(case, window)["reason"] == "process_notes_changed"


@pytest.mark.parametrize("problem", ["long", "dialogue", "bad_date"])
def test_short_process_links_never_truncate_or_cover_unrelated_defects(pilot, problem):
    _, _, _, case, window, parent = setup(pilot, dialogue=problem == "dialogue", bad_date=problem == "bad_date")
    with pytest.raises(SummaryError, match="invalid_process_notes|only_process_gaps"):
        trial.attach_process_notes(case, window, answer_hash=parent, notes=None, verbatim=True, save=True)
    assert not (case / "process-notes.json").exists()


def test_source_edit_must_fix_dialogue_before_attaching_process_pointers(tmp_path):
    gateway = official(tmp_path, "a", ["在核对日期。", "周末去哪里？", "还没定。"],
                       edit=dict(role="assistant", source_ref="fixture://a/0?phase=thoughts"))
    cabinet = tmp_path / "real-summary-rooms"
    stamp = backlog.prepare(gateway, cabinet, limit=3, save=True)["batch"]
    info, (plan,) = batch._preflight(gateway, cabinet, stamp)
    child = cabinet / info["segments"][0]["trial"]
    case, window = room._current_job(gateway, child, plan, plan["jobs"][0])
    answer = draft(None)
    fact = answer["events"][0]["facts"][0]
    fact.update(text="问周末去哪里。", evidence_ids=["s2"])
    parent = trial.submit(case, window[0], window=trial.fingerprint(window[0]), provider="human",
                          model="test", answer=answer)["first_answer"]
    original = (case / "first-answer.json").read_bytes()
    with pytest.raises(SummaryError, match="only_process_gaps"):
        trial.source_revision(case, window, answer_hash=parent, answer=answer, save=True)
    fact.update(text="周末去哪里还没定。", evidence_ids=["s2", "s3"])
    with pytest.raises(SummaryError, match="wrong_revision_parent"):
        trial.source_revision(case, window, answer_hash="0" * 64, answer=answer, save=True)
    preview = trial.source_revision(case, window, answer_hash=parent, answer=answer)
    assert preview["with_quotes"] and not (case / "revised-answer.json").exists()
    for _ in range(2):
        assert trial.source_revision(case, window, answer_hash=parent, answer=answer, save=True) == preview
    assert trial.checked_answer(case, window, revised=True)[-1]
    assert (case / "first-answer.json").read_bytes() == original
    assert not list(case.glob("*review.json"))
    fact["text"] = "改写。"
    with pytest.raises(SummaryError, match="recorded_answer_preserved"):
        trial.source_revision(case, window, answer_hash=parent, answer=answer, save=True)


def test_cli_and_revision_do_not_mix_attachments(pilot, monkeypatch, capsys):
    gateway, directory, _, case, window, parent = setup(pilot)
    monkeypatch.setattr(cli, "PRIVATE_ROOT", directory.parent.parent)
    monkeypatch.setenv("ECHO_PACT_MCP_DB_PATH", gateway.db_path)
    monkeypatch.setenv("ECHO_PACT_MCP_AGENT_ID", gateway.agent_id)
    monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO(json.dumps(NOTES).encode())))
    args = ["--trial", case.name]
    assert cli.main([*args, "process-notes", "--answer", parent, "--save"]) == 0
    assert json.loads(capsys.readouterr().out)["records"] == 2
    assert cli.main([*args, "process"]) == 0
    assert "process_notes" not in json.loads(capsys.readouterr().out)
    trial.submit(case, window[0], window=trial.fingerprint(window[0]), provider="human", model="new",
                 answer=draft(), revision_of=parent)
    current = trial.read_trial(case, window, reviewing=True)
    assert "process_notes" not in current and current["diagnostics"]["uncited_records"] == ["m5", "m6"]
