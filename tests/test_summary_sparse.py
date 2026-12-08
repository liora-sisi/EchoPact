import json
from datetime import date

import pytest
from jsonschema import Draft202012Validator

from backend.memory import summary_sparse as sparse, summary_window_trial as trial
from backend.memory.caretaker_summary import SummaryError
from scripts import summary_backlog as backlog, summary_window_trial as cli
from test_summary_export_delta import official
from test_summary_window_trial import draft, pilot


def test_sparse_request_is_separate_from_old_contract(pilot):
    gateway, directory, selector = pilot
    m, _, p = trial.current(gateway, directory)
    old, _, previous = trial.load_window(gateway, selector, edition=trial.TABLE_EDITION)
    assert old["edition"].endswith("v8") and "wire_sha256" not in old
    assert m["edition"] == sparse.EDITION and m["wire_sha256"]
    before = cli._request(previous, "deepseek", "test")["messages"]
    after = cli._request(p, "deepseek", "test")["messages"]
    assert before[1] == after[1]
    assert "每项必填" in before[0]["content"] and "每项必填" not in after[0]["content"]
    assert "不填空表" in after[0]["content"] and "history_time_evidence" not in after[0]["content"]
    assert "history_time_evidence" in str(cli._request(p, "openai", "test")["text"])
    short = sparse.encode(draft(None))
    assert "old_dates" not in short and "null" not in short
    Draft202012Validator(p["sparse_schema"]).validate(json.loads(short))
    Draft202012Validator(p["response_schema"]).validate(sparse.decode(short))


def test_no_guessing_roles_dates_or_supersession(pilot):
    gateway, directory, _ = pilot
    _, _, p = trial.current(gateway, directory)
    a = draft(None)
    f = a["events"][0]["facts"][0]
    f.update(statement_role="correction", supersedes=dict(text="先说看展。", evidence_ids=["s1"]))
    f["event"].update(plan_scope="historical", replaced_by=2)
    assert sparse.decode(sparse.encode(a)) == a
    f["event"].pop("replaced_by")
    wire = json.loads(sparse.encode(a))
    assert not Draft202012Validator(p["sparse_schema"]).is_valid(wire)
    assert not Draft202012Validator(p["response_schema"]).is_valid(sparse.decode(json.dumps(wire)))
    with pytest.raises(ValueError, match="duplicate"):
        sparse.decode('{"events":[],"doubts":[],"uncertainties":[]}')
    a.pop("gaps")
    with pytest.raises(ValueError, match="roundtrip"):
        sparse.encode(a)


def test_compact_saved_reply_readback_and_tamper_fallback(pilot, monkeypatch):
    gateway, directory, _ = pilot
    window = trial.current(gateway, directory)
    stamp = trial.fingerprint(window[0])
    ledger = directory / "test-budget.json"
    ledger.write_text(json.dumps(dict(provider="deepseek", schema="echo-summary-budget-v1",
                                    limit_usd="0.05", prior_reserved_usd="0", reservations=[])))
    class Frozen(date):
        @classmethod
        def today(cls):
            return cls(2026, 12, 8)
    monkeypatch.setattr(cli, "date", Frozen)
    model = cli.transport.PROVIDERS["deepseek"]["model"]
    calls = []
    class Offline:
        def request(self, endpoint, payload=None):
            if payload is None:
                return {"data": [{"id": model}]}
            calls.append(endpoint)
            return {"model": model, "choices": [{"finish_reason": "stop", "message": {
                "content": sparse.encode(draft(None))}}]}
    options = dict(client_factory=lambda *_: Offline(), key_reader=lambda *a, **k: "fake", ledger_path=ledger)
    for i in (1, 0):
        result = cli.write_model(directory, window, stamp, "deepseek", **options)
        assert result["model_calls_this_run"] == i
        assert result["first_size"]["source_chars"] == window[0]["source_chars"]
        assert result["body_check"] == sparse.body_check(result["first_size"])
    assert len(calls) == 1
    first = directory / "first-answer.json"
    assert "answer" not in json.loads(first.read_bytes())
    assert trial._read(first)["answer"] == draft(None)
    packet = trial.read_trial(directory, window, item="e1.f1", reviewing=True)
    assert len(packet["evidence"]) == 2
    saved = directory / "deepseek-final.json"
    raw = trial._read(saved)
    raw["final"]["final_content"] = sparse.encode(draft("t1"))
    saved.write_text(json.dumps(raw))
    assert trial.read_trial(directory, window)["reason"] == "saved_summary_response_changed"
    with pytest.raises(SummaryError):
        cli.write_model(directory, window, stamp, "deepseek", **options)
    assert len(calls) == 1


def test_size_routes_never_hide_a_correction():
    a = draft(None)
    assert sparse.measure(a, 100, 160)["route"] == "prefer_original"
    assert sparse.measure(a, 400, 410)["route"] == "shorten"
    assert sparse.measure(a, 400, 240)["route"] == "sample"
    assert sparse.measure(a, 80, 240, dialogue=["不对，是周六。"])["route"] == "compare_originals"
    a["events"][0]["facts"][0]["text"] = "长" * 110
    assert sparse.measure(a, 400, 240)["route"] == "shorten"


@pytest.mark.parametrize("length,band", [
    (149, "below_15"), (150, "target"), (300, "target"), (301, "watch"),
    (400, "watch"), (401, "over_40"), (999, "over_40"), (1000, "no_saving"), (1001, "no_saving"),
])
def test_body_checks_use_unrounded_counts_independent_of_wire(length, band):
    a = draft(None)
    a["events"][0]["facts"][0]["text"] = "画" * length
    sizes = sparse.measure(a, 1000, 2500)
    assert sparse.body_check(sizes) == dict(band=band, body_percent=length / 10, rewrite=band == "over_40")
    assert sparse.body_check(sparse.measure(a, 120, 2500))["band"] == "short_original"


def test_layered_reading_does_not_copy_notes_or_change_correction():
    a = draft(None)
    a["uncertainties"] = [{"text": "需要进一步确认", "evidence_ids": ["s2"]}]
    f = a["events"][0]["facts"][0]
    f.update(statement_role="correction", supersedes=dict(text="原说看展", evidence_ids=["s1"]))
    before = trial.fingerprint(a)
    assert sparse.reading_layers(a) == dict(body=[f["text"]], title=["画画的安排"],
                                            history=["原说看展"], doubt=["需要进一步确认"])
    sizes = sparse.measure(a, 400, 900)
    assert sizes["reading_chars"] == sum(sizes[k + "_chars"] for k in sparse.reading_layers(a))
    assert not sparse.body_check(sizes)["rewrite"]
    assert trial.fingerprint(a) == before
    f["text"] += "为避免遗漏"
    sizes = sparse.measure(a, 400, 900)
    assert sizes["route"] == "compare_originals" and sparse.body_check(sizes)["rewrite"]


def test_layered_prompt_does_not_rebind_existing_plans(pilot):
    gateway, directory, selector = pilot
    original, _, old = trial.current(gateway, directory)
    manifest, _, new = trial.load_window(gateway, selector, edition=sparse.LAYERED)
    assert original["edition"] == sparse.FIRST_SPARSE
    assert new["messages"][1] == old["messages"][1]
    assert manifest["wire_sha256"] != original["wire_sha256"]
    assert "待核问题只进疑点栏" in new["messages"][0]["content"]
    assert trial.current(gateway, directory)[0] == original


def test_concise_trial_only_changes_instructions_and_measures_without_cutting(pilot):
    gateway, directory, selector = pilot
    old, _, before = trial.load_window(gateway, selector, edition=sparse.LAYERED)
    new, _, after = trial.load_window(gateway, selector, edition=sparse.CONCISE)
    assert new["links"] == old["links"] and new["wire_sha256"] != old["wire_sha256"]
    assert before["messages"][1] == after["messages"][1]
    assert before["sparse_schema"] == after["sparse_schema"]
    assert "20至35字" in cli._request(after, "deepseek", "test")["messages"][0]["content"]
    assert trial.current(gateway, directory)[0]["edition"] == sparse.FIRST_SPARSE
    answer = draft(None)
    facts = answer["events"][0]["facts"]
    facts[0]["text"] = "甲" * 80
    facts.append(dict(facts[0], text="乙" * 78 + "未完成"))
    before = trial.fingerprint(answer)
    sizes = sparse.measure(answer, 600, 900)
    assert (sizes["fact_count"], sizes["long_fact_count"], sizes["long_fact_chars"]) == (2, 1, 81)
    assert sizes["body_chars"] == 161 and trial.fingerprint(answer) == before


def test_skip_whole_short_segment_only(tmp_path):
    gateway = official(tmp_path, "a", ["天气晴朗。", "出门散步。"])
    cabinet = tmp_path / "cabinet"
    plan = backlog.prepare(gateway, cabinet, limit=8, skip_short=True)
    assert "batch" not in plan and plan["totals"]["reasons"] == {"short_original": 2}
    longer = official(tmp_path, "b", ["约好看展。" * 30, "不对，是画画。"])
    assert backlog.prepare(longer, cabinet, limit=8, skip_short=True)["selection"]["records"] == 2


def test_table_measure_preserves_history_dates_and_literal_text():
    answer = draft(None)
    fact = answer["events"][0]["facts"][0]
    fact.update(text="他说「refs、dates」只是标签，没取消。", statement_role="correction",
                supersedes=dict(text="原以为取消了。", evidence_ids=["s1"]),
                time_evidence=["t1"], history_time_evidence=["t2"])
    fact["event"].update(plan_scope="historical", replaced_by=2)
    before = trial.fingerprint(answer)
    table = sparse._fact_table(answer)
    assert sparse._expand_table(table) == answer
    assert sparse.table_measure(answer) == dict(table_chars=len(table), table_bytes=len(table.encode()))
    assert trial.fingerprint(answer) == before
    with pytest.raises(ValueError, match="fact_table_changed"):
        sparse._expand_table(table.replace("没取消", "已取消"))
    with pytest.raises(ValueError, match="unknown_fact_table"):
        sparse._expand_table(table.replace("echo-facts-v1", "echo-facts-v2"))
    changed = json.loads(table)
    changed[2]["events"][0]["facts"][0][4]["role"] = "direct"
    with pytest.raises(ValueError, match="duplicate_fact_column"):
        sparse._expand_table(json.dumps(changed))
