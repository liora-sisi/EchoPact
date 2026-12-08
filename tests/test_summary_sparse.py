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


def test_skip_whole_short_segment_only(tmp_path):
    gateway = official(tmp_path, "a", ["天气晴朗。", "出门散步。"])
    cabinet = tmp_path / "cabinet"
    plan = backlog.prepare(gateway, cabinet, limit=8, skip_short=True)
    assert "batch" not in plan and plan["totals"]["reasons"] == {"short_original": 2}
    longer = official(tmp_path, "b", ["约好看展。" * 30, "不对，是画画。"])
    assert backlog.prepare(longer, cabinet, limit=8, skip_short=True)["selection"]["records"] == 2
