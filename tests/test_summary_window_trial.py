"""A fictional room exercises the same read-only entry point as the private trial."""
from datetime import date
import json

import pytest

from backend.mcp.readonly_server import ReadonlyGateway
from backend.memory import summary_window_trial as trial
from backend.memory.caretaker_summary import SummaryError
from backend.memory.identity import register_agent, set_owner
from backend.memory.records_v1 import import_record_package
from scripts import summary_window_trial as cli


def add_row(db, index, body, *, phase="final_answer", role="assistant"):
    row = {"record_id": f"fiction-{index}", "source_kind": "chatgpt-official-export-v1",
           "source_ref": f"fixture://{index}?phase={phase}", "conversation_id": "fiction-room",
           "branch_memberships": [{"branch_id": "fiction-branch", "position": index}],
           "message_id": f"m{index}", "role": role, "content": body,
           "created_at": "2040-04-07T05:00:00Z", "verified": False, "authority": "synthetic",
           "source_cutoff_at": "2040-04-09T00:00:00Z", "conflict_group_id": None}
    package = db.parent / f"fiction-{index}.json"
    package.write_text(json.dumps({"schema_version": "echo-pact-records-v2", "records": [row]}), encoding="utf-8")
    import_record_package(str(package), db_path=str(db), owner_agent_id="agt-owner", actor="test")


@pytest.fixture
def pilot(tmp_path):
    db = tmp_path / "source #.sqlite3"
    for identity in ("agt-owner", "agt-peer"):
        register_agent(identity, identity, actor="test", db_path=str(db))
    add_row(db, 3, "**2040-04-07 13:00（成都）**\n原来约好看展。")
    add_row(db, 4, "刚确认，在2040年4月8日改去画画。")
    scope = {"room": "fiction-room", "source": "chatgpt-official-export-v1",
             "branch": "fiction-branch", "start": 3, "count": 2}
    gateway = ReadonlyGateway(str(db), "agt-owner")
    directory = tmp_path / "trial"
    trial.freeze(gateway, directory, scope)
    return gateway, directory, scope


def draft(date_ref="t2"):
    return {"status": "ok", "relations": [], "uncertainties": [], "gaps": [], "refusal_reason": None,
            "events": [{"event_id": "e1", "topic": "画画的安排", "kind": "life", "uncertainties": [],
                        "facts": [{"text": "两人原先约了看展，后来约好画画。", "statement_role": "direct",
                                   "time_evidence": [], "history_time_evidence": [], "supersedes": None,
                                   "evidence_ids": ["s1", "s2"], "event": {"status": "planned",
                                   "plan_scope": "current", "replaced_by": None, "planned_for_ref": date_ref}}]}]}


def test_first_date_error_kept_revision_expands_and_acl_is_rechecked(pilot):
    gateway, directory, scope = pilot
    # Replay the first writer's frozen contract as well as accepting new windows.
    directory = directory.parent / "old-edition"
    directory.mkdir()
    old, _, _ = trial.load_window(gateway, scope, edition=trial.FIRST_EDITION)
    trial._publish(directory / "window.json", old)
    window = trial.current(gateway, directory)
    stamp = trial.fingerprint(window[0])
    source = json.loads(window[2]["messages"][1]["content"])
    assert "fiction-room" not in json.dumps(source) and source["records"][0]["record_id"] == "m1"
    assert trial.freeze(gateway, directory, scope)["reused"]
    first = trial.submit(directory, window[0], window=stamp, provider="human", model="test", answer=draft("t1"))
    assert trial.read_trial(directory, window)["status"] == "use_original_recall"
    assert trial.read_trial(directory, window, reviewing=True)["diagnostics"]["date"][0]["code"] == "message_clock_used_as_event_date"
    with pytest.raises(SummaryError, match="mechanical_checks"):
        trial.record_review(directory, window, answer_hash=first["first_answer"], passed=True, note="test")
    revision = trial.submit(directory, window[0], window=stamp, provider="human", model="test",
                            answer=draft(), revision_of=first["first_answer"])
    trial.record_review(directory, window, answer_hash=revision["revised_answer"], passed=True, note="reviewed", revised=True)
    expanded = trial.read_trial(directory, window, item="e1.f1")
    assert expanded["status"] == "reviewed_trial"
    assert expanded["evidence"]["s2"]["record_id"] == "fiction-4"
    for span in expanded["evidence"].values():
        page = gateway.expand({"record_id": span["record_id"], "expected_content_sha256": span["expected_content_sha256"],
                               "offset": span["start"], "length": span["end"]-span["start"]})
        assert span["quote"] == page["content"]
    assert trial.read_trial(directory, window, first_only=True)["status"] == "use_original_recall"
    set_owner("fiction-4", "agt-peer", actor="test", db_path=gateway.db_path)
    with pytest.raises(SummaryError, match="unavailable"):
        trial.current(gateway, directory)


def test_later_row_invalidates_even_when_selected_bodies_did_not_change(pilot):
    gateway, directory, scope = pilot
    window = trial.current(gateway, directory)
    assert set(window[2]["date_catalog"]) == {"t2"}
    assert "2040-04-07 13:00" in window[2]["messages"][1]["content"]
    with pytest.raises(SummaryError, match="unavailable"):
        trial.load_window(gateway, {**scope, "count": 3})
    add_row(directory.parent / "source #.sqlite3", 5, "后面又改了安排。")
    with pytest.raises(SummaryError, match="window_changed"):
        trial.current(gateway, directory)


def test_writer_sees_message_clock_apart_from_narrative_and_can_still_cite_same_day(pilot):
    gateway, directory, scope = pilot
    db = directory.parent / "source #.sqlite3"
    # Put the clock across the 240-character source boundary, retaining the original CRLF.
    header = "\n" * 232 + "**2040-04-09 08:30（成都）**\r\n"
    narrative = "我们是2040年4月9日去的。"
    add_row(db, 5, header + narrative)
    ticket = "2040-04-10 09:00\n这是车票上的发车时间。"
    add_row(db, 6, ticket, role="user")
    scope = {**scope, "count": 4}
    _, _, previous = trial.load_window(gateway, scope, edition=trial.BODY_DATES_EDITION)
    _, records, current = trial.load_window(gateway, scope)
    old_rows = json.loads(previous["messages"][1]["content"])["records"]
    rows = json.loads(current["messages"][1]["content"])["records"]
    assert not any("leading_clock" in span for row in old_rows for span in row["spans"])
    assert current["catalog"] == previous["catalog"]
    for record, row in zip(records, rows, strict=True):
        assert "".join(span.get("leading_clock", "") + span["text"] for span in row["spans"]) == record["content"]
        for span in row["spans"]:
            assert span.get("leading_clock", "") + span["text"] == current["catalog"][span["id"]]["quote"]
    assert "".join(span.get("leading_clock", "") for span in rows[2]["spans"]) == header
    assert "".join(span["text"] for span in rows[2]["spans"]) == narrative
    dates = [item for item in current["date_catalog"].values() if item["record_id"] == rows[2]["record_id"]]
    assert [(item["date"], item["date_start"]) for item in dates] == [("2040-04-09", len(header) + len("我们是"))]
    assert rows[3]["spans"] == old_rows[3]["spans"]


def test_related_reviewed_summary_keeps_uncited_original_searchable(pilot):
    gateway, directory, scope = pilot
    original = "画画要带的盒子，我们叫它月牙盒。"
    add_row(directory.parent / "source #.sqlite3", 2, original)
    directory = directory.parent / "painting-plans"
    query = {"query": "上回说画画要带的盒子叫什么来着？", "detail": "brief", "include_projection": False}
    before = gateway.recall(query)["memories"]
    assert before[0]["record_id"] == "fiction-2"

    # This reviewed window covers the painting plans. The box was named earlier.
    trial.freeze(gateway, directory, scope)
    window = trial.current(gateway, directory)
    receipt = trial.submit(directory, window[0], window=trial.fingerprint(window[0]),
                           provider="human", model="test", answer=draft())
    trial.record_review(directory, window, answer_hash=receipt["first_answer"], passed=True, note="fixture")
    card = trial.read_trial(directory, window, event="e1")
    assert card["status"] == "reviewed_trial"
    card_text = json.dumps(card, ensure_ascii=False)
    assert "画画" in card_text and "月牙盒" not in card_text

    hit = gateway.recall(query)["memories"][0]
    assert hit["record_id"] == before[0]["record_id"]
    page = gateway.expand({"record_id": hit["record_id"], "expected_content_sha256": before[0]["content_sha256"]})
    assert page["content"] == original


@pytest.mark.parametrize(("phase", "role", "text", "required"), [
    ("reasoning_recap", "assistant", "已思考 3s", False),
    ("reasoning_recap", "assistant", "Thought for 12 seconds", False),
    ("reasoning_recap", "assistant", "已思考 3s。后来把预约取消了。", True),
    ("final_answer", "assistant", "已思考 3s", True),
    ("reasoning_recap", "user", "已思考 3s", True),
])
def test_only_a_duration_badge_can_remain_uncited(pilot, phase, role, text, required):
    gateway, directory, scope = pilot
    add_row(directory.parent / "source #.sqlite3", 5, text, phase=phase, role=role)
    directory = directory.parent / "extended"
    trial.freeze(gateway, directory, {**scope, "count": 3})
    window = trial.current(gateway, directory)
    trial.submit(directory, window[0], window=trial.fingerprint(window[0]),
                 provider="human", model="test", answer=draft())
    _, audit, _, diagnostics, eligible = trial.inspect_answer(directory, window)
    assert "m3" in audit["review"]["uncited_records"]
    assert ("m3" in diagnostics["uncited_records"]) == required
    assert eligible == (not required)


@pytest.mark.parametrize("provider", ["openai", "deepseek"])
def test_same_material_first_call_only(pilot, monkeypatch, provider):
    gateway, directory, _ = pilot
    window = trial.current(gateway, directory)
    stamp = trial.fingerprint(window[0])
    ledger = directory / "ledger.json"
    ledger.write_text(json.dumps({"provider": provider, "schema": "echo-summary-budget-v1",
        "limit_usd": "20" if provider == "openai" else "0.05", "prior_reserved_usd": "0", "reservations": []}))
    class FrozenDay(date):
        @classmethod
        def today(cls):
            return cls(2026, 12, 1)
    monkeypatch.setattr(cli, "date", FrozenDay)
    calls = []
    model = cli.transport.PROVIDERS[provider]["model"]
    def respond(endpoint, payload=None):
        if payload is None:
            return {"id": model, "data": [{"id": model}]}
        calls.append(payload)
        answer = json.dumps(draft())
        if provider == "openai":
            return {"model": model, "status": "completed", "output": [{"type": "message",
                    "content": [{"type": "output_text", "text": answer}]}]}
        return {"model": model, "choices": [{"finish_reason": "stop", "message": {"content": answer}}]}
    client = type("Client", (), {"request": staticmethod(respond)})()
    options = {"client_factory": lambda *_: client, "key_reader": lambda *a, **kw: "fake", "ledger_path": ledger}
    with pytest.raises(SummaryError, match="exact_window"):
        cli.write_model(directory, window, "another-window", provider, **options)
    assert cli.write_model(directory, window, stamp, provider, **options)["model_calls_this_run"] == 1
    assert cli.write_model(directory, window, stamp, provider, **options)["model_calls_this_run"] == 0
    assert len(calls) == len(json.loads(ledger.read_bytes())["reservations"]) == 1
    assert "fiction-branch" not in json.dumps(calls)
    assert calls[0].get("input", calls[0].get("messages"))[1] == window[2]["messages"][1]
