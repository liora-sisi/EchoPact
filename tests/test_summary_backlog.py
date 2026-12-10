"""Small official snapshots and an offline model double. No network or real archive."""
from datetime import date
import hashlib
from decimal import Decimal
import json

import pytest

from backend.memory import summary_window_trial as trial
from backend.memory.caretaker_summary import SummaryError
from backend.memory.identity import set_owner
from backend.memory.records_v1 import import_record_package
from scripts import summary_backlog as backlog
from scripts import summary_batch as batch
from scripts import summary_room_trial as room
from test_summary_export_delta import official, ROOM, SOURCE
from test_summary_window_trial import draft


LIMITS = dict(cumulative_limit=Decimal("1"), batch_limit=Decimal("0.5"))


def test_batch_model_list_scope_expiry_and_no_inference_retry(monkeypatch):
    calls, now = [], [10]

    def request(self, endpoint, payload=None):
        calls.append(endpoint)
        if len(calls) == 1 or endpoint != "/models" or payload is not None:
            raise SummaryError("deepseek_network_failure_no_retry")
        return {"data": [{"id": room.MODEL}]}

    monkeypatch.setattr(room.single.transport.Client, "request", request)
    monkeypatch.setattr(batch.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(batch.time, "sleep", lambda _: None)
    factory = batch._batch_client()
    a = factory("deepseek", "fixture-A")
    a.request("/models")
    factory("deepseek", "fixture-A").request("/models")
    assert calls == ["/models"] * 2
    now[0] += 120
    a.request("/models")
    factory("deepseek", "fixture-B").request("/models")
    batch._batch_client()("deepseek", "fixture-B").request("/models")
    assert calls == ["/models"] * 5
    with pytest.raises(SummaryError, match="network_failure"):
        a.request("/chat/completions", {"messages": []})
    assert calls.count("/chat/completions") == 1


@pytest.mark.parametrize("error, expected", [("deepseek_network_failure_no_retry", 3),
                                             ("deepseek_http_401", 1), ("provider_invalid_json", 1)])
def test_batch_model_list_stops_on_repeated_network_or_other_error(monkeypatch, error, expected):
    calls = []

    def request(self, endpoint, payload=None):
        calls.append(endpoint)
        raise SummaryError(error)

    monkeypatch.setattr(room.single.transport.Client, "request", request)
    monkeypatch.setattr(batch.time, "sleep", lambda _: None)
    with pytest.raises(SummaryError, match=error):
        batch._batch_client()("deepseek", "fixture").request("/models")
    assert calls == ["/models"] * expected


def test_link_inspection_keeps_original_offsets_without_enabling_writer(tmp_path):
    text = "🌙[扉页](https://github.com/example/a)已归档，[手账](https://chatgpt.com/library/libfile_abc)也是。"
    digest = hashlib.sha256(text.encode()).hexdigest()
    preview = batch.local_link_preview(text, digest)
    assert preview["links"] == 2
    pieces = preview["pieces"]
    assert [p["text"] for p in pieces] == ["🌙[扉页](", ")已归档，[手账](", ")也是。"]
    assert all(p["text"] == text[p["start"]:p["end"]] for p in pieces)
    with pytest.raises(SummaryError, match="fingerprint"):
        batch.local_link_preview(text + "变了", digest)
    gateway = official(tmp_path, "a", ["看展。" * 50, text, "https://example.org/a", "画画。" * 50])
    cabinet = tmp_path / "rooms"
    stamp = backlog.prepare(gateway, cabinet, limit=4, save=True)["batch"]
    before = set(tmp_path.rglob("*"))
    result = batch.inspect_held_links(gateway, cabinet, stamp)
    assert result["local_only"] and result["counts"] == dict(previewed=1, links=2, source_chars=len(text),
            retained_chars=sum(len(p["text"]) for p in pieces), still_held=1)
    assert set(tmp_path.rglob("*")) == before
    assert batch._preflight(gateway, cabinet, stamp)[0]["records"] == 2


@pytest.mark.parametrize("other", ["名字@example.net", "https://example.org/x", "libfile_abc", "13800000000",
                                   "[其他](https://github.com.fake.example/link)", "password: fictitious_example",
                                   "sandbox:/files/x", "[不完整](https://app.notion.com/b"])
def test_other_references_keep_whole_record_local(other):
    text = "[日记](https://app.notion.com/test)" + other
    assert batch.local_link_preview(text, hashlib.sha256(text.encode()).hexdigest()) is None


def test_deepseek_parent_raise_preserves_old_reservations_and_child_ceiling(tmp_path):
    gateway = official(tmp_path, "a", ["天气晴朗。", "出门散步。"])
    cabinet = tmp_path / "rooms"
    report = backlog.prepare(gateway, cabinet, limit=2, save=True)
    (folder, plan), = unpack(cabinet, report)
    path = tmp_path / room.LEDGER_NAME
    old = dict(schema="echo-summary-budget-v1", provider="deepseek", limit_usd="20",
               prior_reserved_usd="19", reservations=[dict(run_id="before", reserved_usd="1")])
    trial._publish(path, old)
    digest = trial.fingerprint(plan)
    for cap, amount in (("110.01", "1"), ("110", "20.01")):
        with pytest.raises(SummaryError, match="room_exceeds"):
            room.fund(folder, digest, path, cumulative_limit=Decimal(cap), room_limit=Decimal(amount))
    assert trial._read(path) == old
    for _ in range(2):
        room.fund(folder, digest, path, cumulative_limit=Decimal(110), room_limit=Decimal(1))
    with room.DeepSeekRoomLedger(path) as ledger:
        assert ledger.limit == 110 and ledger.total == 20 + Decimal(plan["reserved_usd"])
        assert ledger.data["reservations"][:-1] == old["reservations"]
    other = tmp_path / "other.json"
    trial._publish(other, {**old, "provider": "openai"})
    with pytest.raises(SummaryError, match="wrong_parent_budget_provider"):
        with room.DeepSeekRoomLedger(other):
            pytest.fail("wrong provider")
    assert not (tmp_path / "other.json.lock").exists()
    with pytest.raises(SummaryError, match="invalid_trial_budget_ceiling"):
        room.BudgetLedger(other, maximum_limit=Decimal(35))


def test_whole_room_freezes_only_matching_scope_including_held_records(tmp_path):
    gateway = official(tmp_path, "a", ["看展。" * 50, "https://private.example", "短段", "file-0123456789",
                                      "画画。" * 50, "password: fictitious_example", "散步。" * 50])
    cabinet = tmp_path / "rooms"
    options = dict(edition=trial.sparse.CONCISE)
    report = backlog.whole_room(gateway, cabinet, ROOM, **options)
    assert report["total"] == 7 and report["selection"]["records"] == 3
    assert report["held"] == dict(private_reference=2, short_original=1, whole_window_requires_private_inspection=1)
    with pytest.raises(SummaryError, match="selection_changed"):
        backlog.whole_room(gateway, cabinet, ROOM, expected_batch="0" * 64, **options)
    assert not cabinet.exists()
    frozen = backlog.whole_room(gateway, cabinet, ROOM, expected_batch=report["batch"], **options)
    assert frozen == dict(report, frozen=True)
    info, plans = batch._preflight(gateway, cabinet, report["batch"], for_run=True)
    assert info["windows"] == 3 and all(p["continuation"]["writer_edition"] == trial.sparse.CONCISE for p in plans)
    with pytest.raises(SummaryError, match="already_started"):
        backlog.whole_room(gateway, cabinet, ROOM, **options)


def second_room(tmp_path, gateway, suffix):
    package = trial._read(tmp_path / f"{suffix}.json")
    for i, row in enumerate(package["records"]):
        row.update(conversation_id=ROOM + "-2", record_id=f"x-{i}", message_id=f"other-{i}",
                   created_at="2040-05-01T00:00:00Z")
        row["branch_memberships"][0]["branch_id"] = "chatgpt_official_0current_" + "9" * 24
    path = tmp_path / "second.json"
    path.write_text(json.dumps(package), encoding="utf-8")
    import_record_package(str(path), db_path=gateway.db_path, owner_agent_id="agt-owner", actor="test")


def unpack(cabinet, report):
    info = trial._read(cabinet / ("batch-" + report["batch"] + ".json"))
    return [(cabinet / part["trial"], room.load_plan(cabinet / part["trial"], part["plan"]))
            for part in info["segments"]]


@pytest.mark.parametrize("defect", ["missing_source", "no_saving", "no_draft", "invalid_draft", "failed_review"])
def test_concise_batch_parks_one_window_and_continues_without_retry(tmp_path, defect):
    texts = ["看展。" * 50, "明天去画画。" * 20]
    gateway = official(tmp_path, "a", texts)
    second_room(tmp_path, gateway, "a")
    cabinet = tmp_path / "rooms"
    preview = backlog.inventory_plan(gateway, cabinet)
    digest = trial.fingerprint(preview)
    cabinet.mkdir()
    trial._publish(cabinet / f"archive-preview-{digest}.json", preview)
    args = dict(start=0, budget=Decimal("0.5"))
    stamp = backlog.preview_slice(gateway, cabinet, digest, **args)["batch"]
    frozen = backlog.preview_slice(gateway, cabinet, digest, expected_batch=stamp, **args)
    assert frozen["selection"]["rooms"] == 2
    trial._publish(tmp_path / room.LEDGER_NAME, dict(schema="echo-summary-budget-v1", provider="deepseek",
                   limit_usd="0.05", prior_reserved_usd="0.04", reservations=[]))
    pending = batch.finish(gateway, cabinet, stamp)
    assert not pending["finished"] and pending["groups"] == {"unfinished": 2}
    with pytest.raises(SummaryError, match="not_an_original_fallback"):
        batch.original_from_report(gateway, cabinet, pending["report"], 0)
    calls = []

    def writer(case, window, token, *args, **kwargs):
        calls.append(token)
        bad = len(calls) == 1
        answer = draft(None)
        fact = answer["events"][0]["facts"][0]
        if bad and defect == "missing_source":
            fact["evidence_ids"] = ["s1"]
        if bad and defect == "no_saving":
            fact["text"] = "原先约了看展，后来约好画画。" * 9
            answer["uncertainties"] = [dict(text="是否还要看展？" * 22, evidence_ids=["s1"])]
        if not bad:
            fact["text"] = "原先约了看展，后来约好画画。" * 9
        if bad and defect == "invalid_draft":
            fact["evidence_ids"] = ["s99"]
        if not bad or defect != "no_draft":
            result = trial.submit(case, window[0], window=token, provider="human", model="fixture", answer=answer)
            if bad and defect == "failed_review":
                trial.record_review(case, window, answer_hash=result["first_answer"], passed=False, note="不符")
        return dict(first_answer_check="requires_repair" if bad else "needs_source_review", usage={})

    result = batch.execute(gateway, cabinet, stamp, writer=writer, **LIMITS)
    finish = result["disposition"]
    assert finish["finished"] and not finish["semantic_approval_granted"]
    assert finish["groups"] == {"candidate": 1, "original": 1}
    assert finish["reasons"] == {defect: 1}
    assert finish["advisories"] == {"over_40": 1}
    assert batch.execute(gateway, cabinet, stamp, writer=writer, **LIMITS) == result
    assert len(calls) == 2 and calls[0] != calls[1]
    assert batch.finish(gateway, cabinet, stamp) == finish
    assert "batch" not in backlog.prepare(gateway, cabinet, limit=4)
    rows = batch.original_from_report(gateway, cabinet, finish["report"], 0)
    assert [r["content"] for r in rows] == texts
    path = cabinet / ("disposition-" + finish["report"] + ".json")
    report = trial._read(path)
    assert "看展" not in json.dumps(report, ensure_ascii=False)
    report["exceptions"][0]["window"] = calls[1]
    path.write_bytes(trial.compact(report))
    with pytest.raises(SummaryError, match="invalid_disposition"):
        batch.original_from_report(gateway, cabinet, finish["report"], 0)


def test_archive_preview_replays_one_room_at_a_time_without_spending(tmp_path):
    gateway = official(tmp_path, "a", ["看展。" * 50, "明天去画画。" * 20])
    second_room(tmp_path, gateway, "a")
    cabinet = tmp_path / "rooms"
    preview = backlog.inventory_plan(gateway, cabinet)
    assert not cabinet.exists() and not preview["authorized"]
    assert preview["totals"]["records"] == 4 and preview["totals"]["selected_rooms"] == 2
    assert "看展" not in json.dumps(preview, ensure_ascii=False)
    digest = trial.fingerprint(preview)
    cabinet.mkdir()
    path = cabinet / f"archive-preview-{digest}.json"
    trial._publish(path, preview)
    cap = Decimal(preview["rooms"][0]["selection"]["reserved_usd"])
    def portion(**kw):
        return backlog.preview_slice(gateway, cabinet, digest, start=0, budget=cap, **kw)
    result = portion()
    assert result["next_start"] == 1 and result["selection"]["records"] == 2
    with pytest.raises(SummaryError, match="slice_changed"):
        portion(expected_batch="0" * 64)
    assert not list(cabinet.glob("batch-*"))
    assert portion(expected_batch=result["batch"]) == dict(result, frozen=True)
    with pytest.raises(SummaryError, match="room_changed"):
        portion()
    later = backlog.preview_slice(gateway, cabinet, digest, start=1, budget=Decimal("1"))
    assert later["next_start"] == 2 and later["batch"] != result["batch"]
    after = backlog.inventory_plan(gateway, cabinet)
    assert after["totals"]["already_planned"] == after["totals"]["records"] == 2
    assert not list(tmp_path.rglob("*budget*"))
    path.write_text("{}")
    with pytest.raises(SummaryError, match="preview_changed"):
        portion()


def test_unchanged_does_not_mean_written_and_new_records_get_first_place(tmp_path):
    before = official(tmp_path, "a", ["第一句。", "第二句。"])
    after = official(tmp_path, "b", ["第一句。", "第二句。", "后来改了。"])
    cabinet = tmp_path / "rooms"
    same = backlog.prepare(before, cabinet, earlier=before)
    assert same["totals"]["history"] == {"pending": 2} and not cabinet.exists()
    preview = backlog.prepare(after, cabinet, earlier=before, limit=2)
    assert preview["selection"]["records"] == 2 and not cabinet.exists()
    result = backlog.prepare(after, cabinet, earlier=before, limit=2, save=True)
    assert result == preview
    newest, old = unpack(cabinet, result)
    assert newest[1]["selection"] == dict(start=2, count=1)
    assert newest[1]["continuation"]["prior_dialogue"] == [0, 1]
    assert old[1]["selection"] == dict(start=0, count=1)
    again = backlog.prepare(after, cabinet, earlier=before, limit=10)
    assert again["totals"]["incoming"] == {"frozen": 1}
    assert again["totals"]["history"] == {"pending": 1, "frozen": 1}
    assert again["selection"]["records"] == 1
    assert not list(tmp_path.rglob("*budget*"))
    for f in list(cabinet.rglob("*.json")) + list((tmp_path / "real-summary-windows").rglob("*.json")):
        assert "第一句" not in f.read_text(encoding="utf-8")


def test_overlapping_trials_count_once_and_credit_is_not_inherited_on_append(tmp_path):
    lines = ["看展。", "改画画。"]
    before = official(tmp_path, "a", lines)
    cabinet = tmp_path / "rooms"
    for name in ("one", "two"):
        room.prepare(before, cabinet / name, SOURCE, ROOM)
    case = room.window_dir(cabinet / "one", 0)
    w = trial.current(before, case)
    receipt = trial.submit(case, w[0], window=trial.fingerprint(w[0]), provider="human", model="test",
                           answer=draft(None))
    assert backlog.prepare(before, cabinet)["totals"]["history"] == {"draft": 2}
    trial.record_review(case, w, answer_hash=receipt["first_answer"], passed=True, note="核过出处。")
    assert backlog.prepare(before, cabinet, limit=8)["totals"]["history"] == {"reviewed": 2}
    after = official(tmp_path, "b", [*lines, "还是看展。"])
    check = backlog.prepare(after, cabinet, earlier=before, limit=10, save=True)
    assert check["totals"]["history"] == {"recheck": 2}
    assert check["totals"]["incoming"] == {"pending": 1}
    assert unpack(cabinet, check)[0][1]["selection"] == {"start": 2, "count": 1}
    edited = official(tmp_path, "c", ["从没约过。", *lines[1:]])
    held = backlog.prepare(edited, cabinet, earlier=before, limit=10)
    assert held["totals"]["held"] == 2 and "batch" not in held


def test_split_holds_only_bad_records_preserving_scope_and_shared_ancestors(tmp_path):
    messages = ["开头。", "好呀。", "https://example.invalid/a", "这一边。", "长" * 8001,
                "另一边。", "password: fictitious_example", "继续。"]
    gateway = official(tmp_path, "a", messages, paths=[[0, 1, 2, 3], [0, 1, 4, 5, 6, 7]])
    cabinet = tmp_path / "rooms"
    report = backlog.prepare(gateway, cabinet, limit=20, save=True)
    assert report["selection"]["records"] == 5
    assert {x["reason"] for x in report["rooms"][0]["exceptions"]} == {
        "private_reference", "whole_record_exceeds_window_limit", "whole_window_requires_private_inspection"}
    children = unpack(cabinet, report)
    assert [p["records"] for _, p in children] == [2, 1, 1, 1]
    assert len(children[0][1]["continuation"]["branches"]) == 2
    assert children[-1][1]["continuation"]["on_current"] is False
    assert children[-1][1]["continuation"]["prior_dialogue"] == []
    assert "batch" not in backlog.prepare(gateway, cabinet, limit=20)
    assert batch._preflight(gateway, cabinet, report["batch"])[0]["records"] == 5
    assert batch.check(gateway, cabinet, report["batch"])["windows"] == {"pending": 4}


@pytest.mark.parametrize("long_case", [False, True])
def test_multi_room_real_writer_path_offline_resume_and_check(tmp_path, monkeypatch, long_case):
    messages = ["约好看展。" * 14, "改成画画。" * 14] if long_case else ["约过。", "改了。"]
    gateway = official(tmp_path, "a", messages)
    second_room(tmp_path, gateway, "a")
    cabinet = tmp_path / "rooms"
    result = backlog.prepare(gateway, cabinet, limit=4, save=True)
    assert result["selection"]["rooms"] == 2
    first, second = unpack(cabinet, result)
    assert first[1]["room"] == ROOM + "-2"
    parent = tmp_path / room.LEDGER_NAME
    trial._publish(parent, dict(schema="echo-summary-budget-v1", provider="deepseek", limit_usd="0.05",
                                prior_reserved_usd="0.04", reservations=[]))
    calls = []

    class Frozen(date):
        @classmethod
        def today(cls):
            return cls(2026, 12, 4)

    class Offline:
        def request(self, endpoint, payload=None):
            if payload is None:
                return {"data": [{"id": room.MODEL}]}
            calls.append(endpoint)
            answer = draft(None)
            if long_case:
                answer["events"][0]["facts"][0]["text"] = "约好看展，改成画画。" * 7
            return {"model": room.MODEL, "choices": [{"finish_reason": "stop", "message": {
                "content": json.dumps(answer)}}]}

    monkeypatch.setattr(room.single, "date", Frozen)

    def writer(*args, **kwargs):
        return room.single.write_model(*args, **kwargs, client_factory=lambda *_: Offline(),
                                       key_reader=lambda *a, **k: "fixture")

    def interrupt(_):
        raise InterruptedError()

    with pytest.raises(InterruptedError):
        batch.execute(gateway, cabinet, result["batch"], writer=writer, progress=interrupt, **LIMITS)
    assert len(calls) == 1
    resumed = batch.execute(gateway, cabinet, result["batch"], writer=writer, **LIMITS)
    assert resumed["windows"] == {"needs_source_review": 2}
    assert resumed["screening"]["reviewed"] == 0 and resumed["screening"]["sample"] == 2
    assert resumed["first_drafts"] == {"ready_for_source_review": 2}
    if long_case:
        assert resumed["body_bands"] == {"over_40": 2}
        assert resumed["rewrite_count"] == 0
        assert "individual_rewrites_pending" not in resumed["expansion"]["blockers"]
        folder, plan = second
        audit = trial._read(next(folder.glob("audit-*.json")))
        assert audit["rewrite_queue"] == []
        assert "画画" not in json.dumps(audit, ensure_ascii=False)
    else:
        assert resumed["first_routes"] == {"prefer_original": 2}
        assert resumed["body_bands"] == {"short_original": 2}
        assert resumed["rewrite_count"] == 0
    assert resumed["measured_drafts"]["response_chars"] > resumed["measured_drafts"]["reading_chars"]
    assert "reading_over_30_percent" in resumed["expansion"]["blockers"]
    with pytest.raises(SummaryError, match="summary_pilot_not_ready"):
        batch.execute(gateway, cabinet, "0" * 64, after_pilot=result["batch"], writer=writer, **LIMITS)
    assert len(calls) == 2
    assert batch.check(gateway, cabinet, result["batch"]) == resumed
    assert batch.execute(gateway, cabinet, result["batch"], writer=writer, **LIMITS) == resumed
    assert len(calls) == len(trial._read(parent)["reservations"]) == 2
    assert backlog.prepare(gateway, cabinet, limit=100)["totals"]["history"] == {"draft": 4}
    assert all(list(child.glob("review-sweep-*.json")) for child, _ in (first, second))


def test_expansion_requires_full_coverage_and_separate_size_budgets():
    report = dict(measured_drafts=dict(source_chars=1000, reading_chars=300, response_chars=980),
                  first_routes={"sample": 2}, first_drafts={}, current_drafts={}, screening={})
    def check():
        return batch.expansion_check(report, records_chars=1000, windows=2)
    assert check() == dict(blockers=[], semantic_approval_granted=False)
    report.update(rewrite_count=1, body_bands={"no_saving": 1})
    assert check()["blockers"] == ["individual_rewrites_pending", "body_not_shorter_than_original"]
    report.update(rewrite_count=0, body_bands={"target": 2})
    report["measured_drafts"].update(source_chars=990, reading_chars=301, response_chars=1001)
    report["first_drafts"]["uncited_dialogue"] = 1
    report["current_drafts"]["unresolved"] = 1
    assert check()["blockers"] == ["unmeasured_or_incomplete", "reading_over_30_percent",
                                   "reply_larger_than_original", "missing_dialogue", "unresolved"]


def test_current_drafts_count_valid_revisions_without_hiding_initial_defect(tmp_path):
    gateway = official(tmp_path, "a", ["准备看展。", "后来约了画画。"])
    cabinet = tmp_path / "rooms"
    report = backlog.prepare(gateway, cabinet, limit=2, save=True)
    (folder, plan), = unpack(cabinet, report)
    case, window = room._current_job(gateway, folder, plan, plan["jobs"][0])
    answer = draft(None)
    fact = answer["events"][0]["facts"][0]
    fact["evidence_ids"] = ["s1"]
    kwargs = dict(window=trial.fingerprint(window[0]), model="fixture", answer=answer)
    first = trial.submit(case, window[0], provider="deepseek", **kwargs)
    before = batch.check(gateway, cabinet, report["batch"])
    assert before["current_drafts"] == {"unresolved": 1}
    assert before["current_fallback"] == {"contains_dialogue": 1}
    fact["evidence_ids"].append("s2")
    trial.submit(case, window[0], provider="human", revision_of=first["first_answer"], **kwargs)
    after = batch.check(gateway, cabinet, report["batch"])
    assert after["current_drafts"] == {"ready_for_source_review": 1, "revisions": 1}
    assert after["current_fallback"] == {}
    assert after["first_drafts"] == before["first_drafts"]
    assert after["screening"]["reviewed"] == 0
    assert trial.read_trial(case, window)["status"] == "use_original_recall"
    revision = case / "revised-answer.json"
    revision.write_bytes(trial.compact(dict(trial._read(revision), revision_of="other")))
    broken = batch.check(gateway, cabinet, report["batch"])
    assert broken["current_drafts"] == {"unresolved": 1, "revisions": 1}
    assert broken["current_fallback"] == {"contains_dialogue": 1}


def test_checks_every_segment_before_funding_and_never_requeues_ambiguous_attempts(tmp_path):
    gateway = official(tmp_path, "a", ["第一句。", "第二句。"])
    second_room(tmp_path, gateway, "a")
    cabinet = tmp_path / "rooms"
    report = backlog.prepare(gateway, cabinet, limit=10, save=True)
    first, last = unpack(cabinet, report)
    with pytest.raises(SummaryError, match="outside_limits"):
        batch.execute(gateway, cabinet, report["batch"], cumulative_limit=Decimal(1), batch_limit=Decimal("0.001"))
    trial._publish(room.window_dir(first[0], 0) / "model-attempt.json", {"test": True})
    assert backlog.prepare(gateway, cabinet)["totals"]["history"] == {"attempt_only": 2, "frozen": 2}
    set_owner("record-1", "agt-peer", actor="test", db_path=gateway.db_path)
    with pytest.raises(SummaryError, match="unavailable"):
        batch.execute(gateway, cabinet, report["batch"], **LIMITS)
    assert not list(tmp_path.rglob("*budget*"))
    check = backlog.prepare(gateway, cabinet, limit=20)
    assert check["totals"]["held"] == 1 and "selection" not in check


def test_old_trial_attempt_after_freeze_blocks_second_send(tmp_path):
    gateway = official(tmp_path, "a", ["测试。", "继续。"])
    cabinet = tmp_path / "rooms"
    report = backlog.prepare(gateway, cabinet, limit=2, save=True)
    separate = cabinet / "separate"
    room.prepare(gateway, separate, SOURCE, ROOM)
    trial._publish(room.window_dir(separate, 0) / "model-attempt.json", {"test": True})
    with pytest.raises(SummaryError, match="previous_summary_attempt"):
        batch.execute(gateway, cabinet, report["batch"], **LIMITS)
    assert not list(tmp_path.rglob("*budget*"))


def test_report_only_never_claims_work_and_budget_shortfall_is_checked_for_all_rooms(tmp_path):
    gateway = official(tmp_path, "a", ["甲。", "乙。"])
    second_room(tmp_path, gateway, "a")
    cabinet = tmp_path / "rooms"
    survey = backlog.prepare(gateway, cabinet, limit=100, report_only=True)
    assert len(list(cabinet.iterdir())) == 1 and not (tmp_path / "real-summary-windows").exists()
    assert trial._read(next(cabinet.glob("backlog-*.json"))) == survey
    frozen = backlog.prepare(gateway, cabinet, limit=100, save=True)
    assert frozen == survey
    parent = tmp_path / room.LEDGER_NAME
    amount = Decimal(frozen["selection"]["reserved_usd"])
    initial = dict(schema="echo-summary-budget-v1", provider="deepseek", limit_usd="1",
                   prior_reserved_usd=str(Decimal("1.001") - amount), reservations=[])
    trial._publish(parent, initial)
    with pytest.raises(SummaryError, match="cannot_fund_batch"):
        batch.execute(gateway, cabinet, frozen["batch"], **LIMITS)
    assert trial._read(parent) == initial and not list(cabinet.glob("*/room-budget.json"))


def test_tampered_manifest_or_moved_branch_stops_before_any_charge(tmp_path):
    gateway = official(tmp_path, "a", ["甲。", "乙。"])
    other = official(tmp_path, "b", ["甲。", "乙。", "丙。"])
    cabinet = tmp_path / "rooms"
    result = backlog.prepare(gateway, cabinet, limit=5, save=True)
    with pytest.raises(SummaryError, match="sources_changed"):
        batch.execute(other, cabinet, result["batch"], **LIMITS)
    child, _ = unpack(cabinet, result)[0]
    path = room.window_dir(child, 0) / "window.json"
    original = trial._read(path)
    path.write_text(json.dumps(dict(original, branch_sha256="modified")), encoding="utf-8")
    with pytest.raises(SummaryError, match="window_changed"):
        batch.execute(gateway, cabinet, result["batch"], **LIMITS)
    assert not list(tmp_path.rglob("*budget*"))


def test_unattempted_partial_publish_recovers_from_exact_plan(tmp_path):
    gateway = official(tmp_path, "a", ["甲。", "乙。"])
    cabinet = tmp_path / "rooms"
    result = backlog.prepare(gateway, cabinet, limit=5, save=True)
    path = room.window_dir(unpack(cabinet, result)[0][0], 0) / "window.json"
    original = path.read_bytes()
    path.rename(path.with_name("interrupted.tmp"))
    with pytest.raises(SummaryError, match="window_changed"):
        batch.check(gateway, cabinet, result["batch"])
    batch._preflight(gateway, cabinet, result["batch"], for_run=True)
    assert path.read_bytes() == original
    assert not list(tmp_path.rglob("*budget*"))


def test_checked_segment_failure_does_not_grant_credit_or_hide_other_room(tmp_path, monkeypatch):
    gateway = official(tmp_path, "a", ["甲。", "乙。"])
    second_room(tmp_path, gateway, "a")
    cabinet = tmp_path / "rooms"
    report = backlog.prepare(gateway, cabinet, limit=4, save=True)
    first, _ = unpack(cabinet, report)
    original = batch.sweep.screen

    def broken(g, child, **kwargs):
        if child == first[0]:
            raise SummaryError("fixture_failure")
        return original(g, child, **kwargs)

    monkeypatch.setattr(batch.sweep, "screen", broken)
    result = batch.check(gateway, cabinet, report["batch"])
    assert result["screening"]["unchecked_windows"] == result["screening"]["failed_segments"] == 1
    assert result["screening"]["reviewed"] == 0 and result["windows"] == {"pending": 1}
    assert not list(tmp_path.rglob("*budget*"))
