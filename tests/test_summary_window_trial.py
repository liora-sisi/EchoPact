"""A fictional room exercises the same read-only entry point as the private trial."""
from datetime import date
from pathlib import Path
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


@pytest.mark.parametrize("scope_key,item", [("global", "u1"), ("event", "e1.u1")])
def test_replay_long_uncertainty_keeps_every_source_without_relaxing_facts(pilot, scope_key, item):
    gateway, directory, scope = pilot
    for index in range(5, 9):
        add_row(Path(gateway.db_path), index, "展览的开放时间还不确定。")
    directory = directory.parent / "six-references"
    trial.freeze(gateway, directory, dict(scope, count=6))
    window = trial.current(gateway, directory)
    answer = draft(None)
    refs = [f"s{i}" for i in range(1, 7)]
    block = answer if scope_key == "global" else answer["events"][0]
    block["uncertainties"] = [dict(text="还不确定开馆时间。", evidence_ids=refs)]
    trial.submit(directory, window[0], window=trial.fingerprint(window[0]),
                 provider="deepseek", model="fixture", answer=answer)
    original = (directory / "first-answer.json").read_bytes()
    assert trial.repair_references(directory, window, save=True) == "extended_note_sources"
    assert (directory / "first-answer.json").read_bytes() == original
    assert trial.read_trial(directory, window, first_only=True)["reason"] == "timeline_invalid_shape"
    assert trial.read_trial(directory, window)["status"] == "use_original_recall"
    expanded = trial.read_trial(directory, window, reviewing=True, item=item)
    assert set(expanded["evidence"]) == set(refs)
    assert not expanded["reviewed_for_window"]
    assert trial.repair_references(directory, window, save=True) == "preserved"
    path = directory / "revised-answer.json"
    modified = trial._read(path)
    modified["answer"]["events"][0]["topic"] = "偷换标题"
    path.write_bytes(trial.compact(modified))
    assert trial.read_trial(directory, window, reviewing=True)["reason"] == "extended_note_parent_changed"
    schema = trial.book.extended_note_schema(trial.book.TIMELINE_SCHEMA)
    props = schema["properties"]["events"]["items"]["properties"]
    assert props["facts"]["items"]["properties"]["evidence_ids"]["maxItems"] == 5
    assert props["uncertainties"]["items"]["properties"]["evidence_ids"]["maxItems"] == 8
    assert trial.book.REFS["maxItems"] == 5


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


@pytest.mark.parametrize("incomplete", [True, False])
def test_local_rewrite_binds_terminal_attempt_without_inventing_first_answer(pilot, incomplete):
    from scripts import summary_room_trial as room
    from scripts import summary_topic_index as topics

    gateway, pilot_dir, scope = pilot
    root = pilot_dir.parent / "rooms" / "failed"
    plan = room.prepare(gateway, root, scope["source"], scope["room"])
    case = room.window_dir(root, scope["start"])
    window = trial.current(gateway, case)
    stamp = trial.fingerprint(window[0])
    run = f"{window[0]['edition']}:fixture:{stamp}"
    trial._publish(case / "model-attempt.json", dict(provider="deepseek", run_id=run))
    with pytest.raises(SummaryError, match="terminal_failure_receipt_required"):
        trial.repair_preview(case, window)
    if incomplete:
        terminal = case / "deepseek-final.json"
        trial._publish(terminal, dict(run_id=run, final=dict(finish="incomplete", final_content='{"cut":')))
        result = dict(state="requires_repair", reason="first_response_incomplete_use_original_recall")
    else:
        terminal = case / "deepseek-error.json"
        trial._publish(terminal, dict(run_id=run, code="provider_invalid_json"))
        result = dict(state="attempt_without_answer", reason="provider_invalid_json")
    trial._publish(case / "room-result.json", dict(result, window=stamp))
    before = {p: p.read_bytes() for p in case.iterdir()}
    preview = trial.repair_preview(case, window, include_draft=True)
    assert preview["action"] == "rewrite_from_originals" and "draft" not in preview
    assert not preview["semantic_approval_granted"]
    with pytest.raises(SummaryError, match="wrong_revision_parent"):
        trial.submit(case, window[0], window=stamp, provider="deepseek", model="fixture",
                     answer=draft(), revision_of=preview["revision_of"])
    receipt = trial.submit(case, window[0], window=stamp, provider="codex-session", model="fixture",
                           answer=draft(), revision_of=preview["revision_of"])
    assert trial.read_trial(case, window)["status"] == "use_original_recall"
    with pytest.raises(SummaryError, match="window_needs_source_review"):
        topics.publish(gateway, [case], root / "indexes")
    trial.record_review(case, window, answer_hash=receipt["revised_answer"], passed=True,
                        note="checked against both originals", revised=True)
    assert trial.read_trial(case, window)["reviewed_for_window"]
    assert trial.read_trial(case, window, first_only=True)["reason"] == "no_summary"
    assert topics.publish(gateway, [case], root / "indexes").exists()
    audit = room.audit_room(gateway, root, plan)
    assert audit["windows"] == {"no_parseable_first_draft": 1}
    assert audit["source_reviews"] == {"reviewed_local_revision": 1}
    assert room.triage_room(gateway, root, plan)["totals"]["remaining_windows"] == 0
    assert all(p.read_bytes() == data for p, data in before.items())
    assert not (case / "first-answer.json").exists()
    with pytest.raises(SummaryError, match="recorded_recovery_preserved"):
        trial.submit(case, window[0], window=stamp, provider="deepseek", model="fixture", answer=draft())
    terminal.write_bytes(b'{"run_id":"different"}')
    assert trial.read_trial(case, window)["status"] == "use_original_recall"
    assert room.triage_room(gateway, root, plan)["totals"]["remaining_windows"] == 1


def test_repair_preview_does_not_close_gaps_or_remove_meaningful_relations(pilot):
    gateway, directory, _ = pilot
    window = trial.current(gateway, directory)
    answer = draft()
    answer["relations"] = [dict(from_event="e1", to_event="e1", kind="related", evidence_ids=["s1"])]
    answer["gaps"] = [dict(record_ids=["m1"], reason="Needs more context.")]
    trial.submit(directory, window[0], window=trial.fingerprint(window[0]),
                 provider="deepseek", model="fixture", answer=answer)
    before = {p: p.read_bytes() for p in directory.iterdir()}
    preview = trial.repair_preview(directory, window, include_draft=True)
    assert preview["removed_self_links"] == 1 and preview["marked_partial"]
    assert preview["draft"] == {**answer, "status": "partial", "relations": []}
    assert not preview["mechanically_eligible"] and not preview["semantic_approval_granted"]
    assert {p: p.read_bytes() for p in directory.iterdir()} == before
    answer["relations"][0]["kind"] = "corrects"
    answer["gaps"] = []
    other = directory.with_name("invalid-link")
    other.mkdir()
    trial.submit(other, window[0], window=trial.fingerprint(window[0]),
                 provider="deepseek", model="fixture", answer=answer)
    with pytest.raises(SummaryError, match="manual_structural_review_required"):
        trial.repair_preview(other, window)


@pytest.mark.parametrize("reversed_order", [True, False])
def test_repair_combines_only_explicit_earlier_citations(pilot, reversed_order):
    gateway, directory, _ = pilot
    window = trial.current(gateway, directory)
    answer = draft(None)
    past, present = ("s2", "s1") if reversed_order else ("s1", "s2")
    fact = answer["events"][0]["facts"][0]
    fact.update(text="后来改去画画。", statement_role="correction", evidence_ids=[present],
                supersedes={"text": "先说去看展。", "evidence_ids": [past]})
    trial.submit(directory, window[0], window=trial.fingerprint(window[0]),
                 provider="deepseek", model="fixture", answer=answer)
    preview = trial.repair_preview(directory, window, include_draft=True)
    new = preview["draft"]["events"][0]["facts"][0]
    assert new == {**fact, "evidence_ids": [present] if reversed_order else [past, present]}
    assert preview["combined_history"] == ([] if reversed_order else ["e1.f1"])
    assert preview["unresolved_history"] == (["e1.f1"] if reversed_order else [])
    assert not preview["semantic_approval_granted"]
    assert "draft" not in trial.repair_preview(directory, window)
    assert trial.read_trial(directory, window)["status"] == "use_original_recall"
    assert trial.repair_references(directory, window, save=True) == (
        "unresolved" if reversed_order else "references_only")
    assert (directory / "revised-answer.json").exists() == (not reversed_order)
    assert trial.read_trial(directory, window)["status"] == "use_original_recall"


@pytest.mark.parametrize("prefix,allowed", [
    ("消息记录时间为2040-04-07", True),
    ("消息记录时间为 2040年4月7日晚间", True),
    ("消息记录时间为2040-04-06", False),
    ("消息记录时间为2040-04-07，约定已经取消", False),
    ("实际发生时间为2040-04-07", False),
])
def test_local_date_repair_keeps_caveat_and_does_not_change_facts(pilot, prefix, allowed):
    gateway, case, _ = pilot
    window = trial.current(gateway, case)
    answer = draft(None)
    caveat = "正文未说明看展的具体日期。"
    answer["uncertainties"] = [dict(text=prefix + "，但" + caveat, evidence_ids=["s2"])]
    trial.submit(case, window[0], window=trial.fingerprint(window[0]), provider="deepseek", model="fixture", answer=answer)
    initial = (case / "first-answer.json").read_bytes()
    result = trial.repair_references(case, window, dates=True)
    assert not (case / "revised-answer.json").exists()
    assert result == trial.repair_references(case, window, dates=True, save=True)
    assert initial == (case / "first-answer.json").read_bytes()
    assert trial.read_trial(case, window)["status"] == "use_original_recall"
    if not allowed:
        assert result == "unresolved" and not (case / "revised-answer.json").exists()
        return
    fixed = trial.checked_answer(case, window, revised=True)[0]["answer"]
    assert fixed == dict(answer, uncertainties=[dict(text=caveat, evidence_ids=["s2"])])
    assert trial.repair_references(case, window, dates=True, save=True) == "preserved"


@pytest.mark.parametrize("cross_record", [True, False])
def test_missing_time_lists_do_not_license_another_messages_date(pilot, cross_record):
    gateway, case, _ = pilot
    window = trial.current(gateway, case)
    answer = draft()
    fact = answer["events"][0]["facts"][0]
    if cross_record:
        fact["evidence_ids"] = ["s1"]
    del fact["time_evidence"], fact["history_time_evidence"]
    trial.submit(case, window[0], window=trial.fingerprint(window[0]), provider="deepseek", model="fixture", answer=answer)
    state = trial.repair_references(case, window, dates=True, save=True)
    if cross_record:
        assert state == "unresolved" and not (case / "revised-answer.json").exists()
    else:
        assert trial.checked_answer(case, window, revised=True)[0]["answer"] == draft()


def test_date_repair_follows_named_span_of_same_message_only(pilot):
    gateway, case, scope = pilot
    add_row(Path(gateway.db_path), 5, "这次约好一起去画画。" + "先准备材料。" * 40 + "定在2040年4月9日。")
    case = case.parent / "long"
    trial.freeze(gateway, case, dict(scope, start=5, count=1))
    window = trial.current(gateway, case)
    tid, = window[2]["date_catalog"]
    refs = window[2]["date_catalog"][tid]["evidence_ids"]
    assert "s1" not in refs
    answer = draft(tid)
    answer["events"][0]["facts"][0]["evidence_ids"] = ["s1"]
    trial.submit(case, window[0], window=trial.fingerprint(window[0]), provider="deepseek", model="fixture", answer=answer)
    assert trial.repair_references(case, window, dates=True, save=True) == "date_only"
    fixed = trial.checked_answer(case, window, revised=True)[0]["answer"]
    assert fixed["events"][0]["facts"][0]["evidence_ids"] == ["s1", *refs]
    assert trial.read_trial(case, window)["status"] == "use_original_recall"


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


@pytest.mark.parametrize("invalidation", ["hidden", "appended", "damaged"])
def test_global_brief_reviews_topic_without_displacing_originals(pilot, invalidation):
    from dataclasses import replace
    from scripts.summary_topic_index import publish

    gateway, directory, _ = pilot
    window = trial.current(gateway, directory)
    answer = draft()
    answer["events"][0]["topic"] = "先前的看展与后来的画画"
    receipt = trial.submit(directory, window[0], window=trial.fingerprint(window[0]),
                           provider="human", model="test", answer=answer)
    target = directory.parent / "topics"
    with pytest.raises(SummaryError, match="needs_source_review"):
        publish(gateway, [directory], target)
    trial.record_review(directory, window, answer_hash=receipt["first_answer"], passed=True, note="checked")
    path = publish(gateway, [directory], target)
    assert publish(gateway, [directory], target) == path
    with pytest.raises(SummaryError, match="overlapping"):
        publish(gateway, [directory, directory], target)
    assert "刚确认" not in path.read_text(encoding="utf-8")

    aided = replace(gateway, reviewed_topic_index=str(path))
    query = {"query": "我们上回是去画画还是看展来着？", "detail": "brief", "include_projection": False}
    original = gateway.recall(query)
    result = aided.recall(query)
    hint = result.pop("reviewed_topic")
    assert result == original
    from backend.memory import reviewed_topics
    rival = [{"record_id": "another-room", "content": "我们改成先看展，下周再画画。"}]
    assert reviewed_topics.lookup(path, gateway.db_path, gateway.agent_id, query["query"], original, rival) is None
    assert hint["topic"] == answer["events"][0]["topic"]
    for pointer in hint["originals"]:
        assert gateway.expand(pointer["expand"])["content"] in {r["content"] for r in window[1]}
    assert "reviewed_topic" not in aided.recall({**query, "as_of": "2040-04-06T12:00:00+08:00"})
    assert "reviewed_topic" not in aided.recall({**query, "detail": "full"})
    assert "reviewed_topic" not in replace(aided, agent_id="agt-peer").recall(query)

    if invalidation == "hidden":
        set_owner("fiction-3", "agt-peer", actor="test", db_path=gateway.db_path)
    elif invalidation == "appended":
        add_row(directory.parent / "source #.sqlite3", 5, "后来我们又改了主意。")
    else:
        path.write_bytes(path.read_bytes() + b" ")
    assert aided.recall(query) == gateway.recall(query)


def test_reviewed_topics_abstain_for_tied_or_single_clues():
    from backend.memory.reviewed_topics import _find_topic

    event = {"topic": "看展和画画"}
    index = {"windows": [{"events": [event, {"topic": "画画与看展"}]}]}
    assert _find_topic(index, "上回是去看展还是画画呀") is None
    index["windows"][0]["events"].pop()
    assert _find_topic(index, "上回去看展呀") is None
    assert _find_topic(index, "上回是去看展还是画画呀")[1] == event
    assert _find_topic(index, "上一间房说的看展和画画是什么") is None


def test_topic_pointer_keeps_recommendation_and_adjacent_qualifier(pilot):
    from contextlib import closing
    from backend.memory import reviewed_topics

    gateway, directory, scope = pilot
    opening = "先取雨伞，再逛展厅。"
    first = opening.ljust(240, "。")
    second = "如果先逛展厅，出门以后还得回来。"
    add_row(directory.parent / "source #.sqlite3", 5, first + second)
    manifest, _, _ = trial.load_window(gateway, {**scope, "start": 5, "count": 1})
    link = manifest["links"]["m1"]
    window = {**manifest["selector"], "branch_sha256": manifest["branch_sha256"],
              "members": [[link["record_id"], link["sha256"]]]}
    event = {"topic": "雨伞与展厅", "spans": [[0, 0, 240], [0, 240, len(second)]]}
    with closing(reviewed_topics._connect_readonly(gateway.db_path)) as conn:
        result = reviewed_topics._source_pointers(conn, gateway.agent_id, (window, event, {"雨伞", "展厅", "出门"}))
    assert gateway.expand(result["originals"][0]["expand"])["content"] == first + second


@pytest.mark.parametrize("kind", ["plan_update", "unresolved_reply"])
def test_opt_in_followup_spends_only_spare_budget_on_a_cited_reply(pilot, monkeypatch, kind):
    from dataclasses import replace
    from backend.mcp import readonly_server as server
    from scripts.summary_topic_index import publish

    gateway, pilot_dir, scope = pilot
    db = pilot_dir.parent / "source #.sqlite3"
    add_row(db, 5, "海湾木屋能住几个人？", role="user")
    add_row(db, 6, "海湾木屋先约周五。")
    last = "店家来电，改约周六。" if kind == "plan_update" else "还没问到人数上限。"
    add_row(db, 7, last)
    directory = pilot_dir.parent / "follow"
    trial.freeze(gateway, directory, {**scope, "start": 5, "count": 3})
    window = trial.current(gateway, directory)
    answer = draft(None)
    event = answer["events"][0]
    event["topic"] = "海湾木屋的预约"
    initial = event["facts"][0]
    initial["text"] = "先约周五。"
    later = {**initial, "text": last, "evidence_ids": ["s3"]}
    if kind == "plan_update":
        initial["event"] = {**initial["event"], "plan_scope": "historical", "replaced_by": 2}
    else:
        later.update(event={"status": "unknown"}, evidence_ids=["s1", "s3"])
    event["facts"].append(later)
    receipt = trial.submit(directory, window[0], window=trial.fingerprint(window[0]),
                           provider="human", model="fixture", answer=answer)
    trial.record_review(directory, window, answer_hash=receipt["first_answer"], passed=True, note="checked")
    target = pilot_dir.parent / "topics"
    old = publish(gateway, [directory], target)
    path = publish(gateway, [directory], target, with_followups=True)
    assert path != old and last not in path.read_text(encoding="utf-8")
    query = {"query": "海湾木屋怎么说的？", "detail": "brief", "include_projection": False}
    previous = replace(gateway, reviewed_topic_index=str(old)).recall(query)
    aided = replace(gateway, reviewed_topic_index=str(path))
    result = aided.recall(query)
    extra = result["reviewed_topic"]["originals"].pop()
    assert extra["reason"] == kind and gateway.expand(extra["expand"])["content"] == last
    assert result == previous
    fits = server._fits_brief
    monkeypatch.setattr(server, "_fits_brief", lambda p: fits(p) and len(p["reviewed_topic"]["originals"]) <= 2)
    assert aided.recall(query) == previous
    set_owner("fiction-7", "agt-peer", actor="test", db_path=gateway.db_path)
    assert "reviewed_topic" not in aided.recall(query)


def test_followup_never_leaves_its_citations_or_repeats_visible_text():
    from backend.memory.reviewed_topics import _followup_pointer

    rows = [dict(record_id=str(i), role=role, content_sha256="a" * 64)
            for i, role in enumerate(("user", "assistant", "assistant"))]
    spans = [[0, 0, 10], [1, 0, 10], [2, 10, 10]]
    event = {"spans": spans, "followup": {"kind": "unresolved_reply", "after": spans[0], "span": spans[2]}}
    def pointer(i, size=10):
        return {"expand": {"record_id": str(i), "offset": 0, "length": size}}

    assert _followup_pointer(event, rows, [pointer(1)]) is None
    assert _followup_pointer(event, rows, [pointer(0), pointer(2, 20)]) is None
    event["followup"]["span"] = [2, 11, 10]
    assert _followup_pointer(event, rows, [pointer(0)]) is None
    event["followup"]["span"] = [True, 0, 10]
    assert _followup_pointer(event, rows, [pointer(0)]) is None


def test_room_preparation_funding_and_resume_bill_each_frozen_request_once(pilot, monkeypatch):
    from decimal import Decimal
    from shutil import copyfile
    from scripts import summary_room_trial as room

    gateway, pilot_dir, scope = pilot
    directory = pilot_dir.parent / 'rooms' / 'fiction'
    for i in range(5, 13):
        add_row(pilot_dir.parent / 'source #.sqlite3', i, f'画画计划第{i}条。')
    plan = room.prepare(gateway, directory, scope['source'], scope['room'])
    assert [job['count'] for job in plan['jobs']] == [8, 2]
    assert plan['records'] == 10
    approved = trial.fingerprint(plan)
    parent = pilot_dir.parent / 'parent-budget.json'
    previous = dict(schema='echo-summary-budget-v1', provider='deepseek', limit_usd='0.05',
                    prior_reserved_usd='0.04', reservations=[])
    parent.write_text(json.dumps(previous), encoding='utf-8')
    limits = dict(cumulative_limit=Decimal('1'), room_limit=Decimal('0.1'))
    with pytest.raises(SummaryError, match='wrong_frozen'):
        room.fund(directory, 'wrong-room', parent, **limits)
    with pytest.raises(SummaryError, match='not_funded'):
        room.run(gateway, directory, approved)
    room.fund(directory, approved, parent, **limits)
    room.fund(directory, approved, parent, **limits)
    duplicate = directory.with_name('same-room-elsewhere')
    assert room.prepare(gateway, duplicate, scope['source'], scope['room']) == plan
    child = directory / 'room-budget.json'
    copyfile(child, duplicate / child.name)
    with pytest.raises(SummaryError, match='belongs_to_another_cabinet'):
        room.fund(duplicate, approved, parent, **limits)
    with pytest.raises(SummaryError, match='belongs_to_another_cabinet'):
        room.run(gateway, duplicate, approved)
    assert len(trial._read(parent)['reservations']) == 1
    assert trial._read(next(directory.glob('prior-budget-*.json'))) == previous

    calls = []
    class FrozenDay(date):
        @classmethod
        def today(cls):
            return cls(2026, 12, 1)
    monkeypatch.setattr(cli, 'date', FrozenDay)
    def respond(endpoint, payload=None):
        if payload is None:
            return {'data': [{'id': room.MODEL}]}
        calls.append(payload)
        return {'model': room.MODEL, 'choices': [{'finish_reason': 'stop', 'message': {
            'content': json.dumps(draft(None))}}]}
    def writer(*args, **kwargs):
        client = type('Client', (), {'request': staticmethod(respond)})()
        return cli.write_model(*args, **kwargs, client_factory=lambda *_: client, key_reader=lambda *a, **k: 'fake')
    original_ledger = child.read_bytes()
    wrong_request = trial._read(child)
    wrong_request['requests'][plan['jobs'][0]['window']] = 'some-other-payload'
    child.write_text(json.dumps(wrong_request), encoding='utf-8')
    with pytest.raises(SummaryError, match='request_outside_funded_room'):
        room.run(gateway, directory, approved, limit=1, writer=writer)
    assert calls == [] and trial._read(child)['reservations'] == []
    child.write_bytes(original_ledger)
    assert room.run(gateway, directory, approved, limit=1, writer=writer)['windows']['pending'] == 1
    last = room.run(gateway, directory, approved, writer=writer)
    assert 'pending' not in last['windows'] and sum(last['records'].values()) == 10
    assert room.run(gateway, directory, approved, writer=writer) == last
    assert len(calls) == len(trial._read(directory / 'room-budget.json')['reservations']) == 2
    assert all('review.json' not in {p.name for p in room.window_dir(directory, j['start']).iterdir()} for j in plan['jobs'])
    audit = room.audit_room(gateway, directory, plan)
    assert sum(audit['windows'].values()) == 2 and audit['exact_cited_spans'] > 0
    assert audit['uncited_records_by_phase']['final_answer'] == 6
    assert room.audit_room(gateway, directory, plan) == audit


def test_room_directory_serves_only_reviewed_windows_with_current_source_access(pilot):
    from scripts import summary_room_trial as room

    gateway, pilot_dir, scope = pilot
    directory = pilot_dir.parent / 'rooms' / 'fiction'
    plan = room.prepare(gateway, directory, scope['source'], scope['room'])
    unanswered = room.audit_room(gateway, directory, plan)
    assert unanswered['windows'] == {'no_parseable_first_draft': 1} and unanswered['source_records'] == 2
    pointers = trial._read(directory / unanswered['file'])['first_drafts'][0]['fallback_originals']
    assert [p['record_id'] for p in pointers] == ['fiction-3', 'fiction-4']
    assert all(gateway.expand({k: p[k] for k in ('record_id', 'expected_content_sha256')})['content'] for p in pointers)
    start = plan['jobs'][0]['start']
    case = room.window_dir(directory, start)
    window = trial.current(gateway, case)
    receipt = trial.submit(case, window[0], window=trial.fingerprint(window[0]),
                           provider='human', model='fixture', answer=draft())
    assert room.reviewed_directory(gateway, directory, plan)['windows'] == []
    trial.record_review(case, window, answer_hash=receipt['first_answer'], passed=True, note='fixture')
    result = room.reviewed_directory(gateway, directory, plan)
    assert result['windows'] == [{'start': start, 'trial': case.name, 'edition': 'first_answer',
                                  'events': [{'id': 'e1', 'topic': '画画的安排'}]}]
    assert result['next_after'] is None and result['original_recall_available']
    assert room.reviewed_directory(gateway, directory, plan, after=start)['windows'] == []
    other = ReadonlyGateway(gateway.db_path, 'agt-peer')
    with pytest.raises(SummaryError, match='invalid_room_directory'):
        room.reviewed_directory(other, directory, plan)
    set_owner('fiction-4', 'agt-peer', actor='test', db_path=gateway.db_path)
    assert room.reviewed_directory(gateway, directory, plan)['windows'] == []


def test_triage_does_not_grant_review_and_keeps_original_recovery(pilot):
    from scripts import summary_room_trial as room

    gateway, pilot_dir, scope = pilot
    directory = pilot_dir.parent / "rooms" / "sample"
    plan = room.prepare(gateway, directory, scope["source"], scope["room"])
    case = room.window_dir(directory, 3)
    before = set(directory.iterdir()), set(case.iterdir())
    queue = room.triage_room(gateway, directory, plan)
    assert (set(directory.iterdir()), set(case.iterdir())) == before
    assert queue["semantic_approval_granted"] is False
    assert queue["totals"]["windows_by_priority"] == {"recover_originals": 1}
    refs = queue["groups"][0]["windows"][0]["original_fallbacks"]
    assert [p["record_id"] for p in refs] == ["fiction-3", "fiction-4"]
    assert [gateway.expand(p)["content"] for p in refs] == [
        "**2040-04-07 13:00（成都）**\n原来约好看展。", "刚确认，在2040年4月8日改去画画。"]
    window = trial.current(gateway, case)
    receipt = trial.submit(case, window[0], window=trial.fingerprint(window[0]),
                           provider="human", model="fixture", answer=draft())
    queue = room.triage_room(gateway, directory, plan)
    assert queue["totals"]["windows_by_priority"] == {"ordinary_review": 1}
    assert not queue["reviewed"] and not (case / "review.json").exists()
    trial.record_review(case, window, answer_hash=receipt["first_answer"], passed=True, note="fixture")
    assert not room.triage_room(gateway, directory, plan)["groups"]
    # A later, unreviewed revision cannot inherit the original's signed-off state.
    trial.submit(case, window[0], window=trial.fingerprint(window[0]), provider="human",
                 model="second", answer=draft(), revision_of=receipt["first_answer"])
    assert room.triage_room(gateway, directory, plan)["totals"]["reviewed_windows"] == 0
    set_owner("fiction-4", "agt-peer", actor="test", db_path=gateway.db_path)
    with pytest.raises(SummaryError, match="unavailable"):
        room.triage_room(gateway, directory, plan)
    with pytest.raises(ValueError, match="unavailable"):
        gateway.expand(refs[1])


def test_triage_catches_unmarked_correction_and_mixed_gaps_without_copying_text(pilot):
    from scripts import summary_room_trial as room

    gateway, pilot_dir, scope = pilot
    db = pilot_dir.parent / "source #.sqlite3"
    for i in range(5, 11):
        add_row(db, i, "画室还有座位吗？")
    add_row(db, 11, "获取上海当前日期时间", phase="thoughts")
    add_row(db, 12, "不对，画室通知延期了。", role="user")
    add_row(db, 13, "要和画室再核实。", phase="commentary")
    add_row(db, 14, "等画室回信。")
    directory = pilot_dir.parent / "rooms" / "boundary"
    plan = room.prepare(gateway, directory, scope["source"], scope["room"])
    case = room.window_dir(directory, 11)
    window = trial.current(gateway, case)
    answer = draft(None)
    answer["events"][0]["facts"][0].update(text="等待画室回信。", evidence_ids=["s4"])
    trial.submit(case, window[0], window=trial.fingerprint(window[0]),
                 provider="human", model="fixture", answer=answer)
    queue = room.triage_room(gateway, directory, plan)
    assert queue["totals"]["extra_pairs_from_originals"] == 1
    assert len(queue["groups"]) == 1
    first, second = queue["groups"][0]["windows"]
    assert [first["start"], second["start"]] == [3, 11]
    assert second["original_cues"] == [12]
    assert second["reasons"] == ["dialogue_gap", "correction", "process_gap"]
    assert [p["record_id"] for p in second["original_fallbacks"]] == ["fiction-12", "fiction-13"]
    assert "画室" not in json.dumps(queue, ensure_ascii=False)
    assert room.triage_room(gateway, directory, plan) == queue
    with pytest.raises(SummaryError, match="unavailable"):
        room.triage_room(ReadonlyGateway(gateway.db_path, "agt-peer"), directory, plan)


@pytest.fixture
def correction_trial(pilot):
    from scripts import summary_room_trial as room
    from scripts.summary_topic_index import publish

    gateway, pilot_dir, scope = pilot
    db = pilot_dir.parent / "source #.sqlite3"
    opening = "台灯放在蓝色纸盒里。"
    add_row(db, 5, opening + "。" * 260 + "周末去森林公园赏花。")
    add_row(db, 6, "不对，台灯装在绿色布袋里。", role="user")
    root = pilot_dir.parent / "cabinet"
    directory = root / "real-summary-rooms" / "pair"
    plan = room.prepare(gateway, directory, scope["source"], scope["room"], start=5, count=2)
    case = room.window_dir(directory, 5)
    window = trial.current(gateway, case)
    answer = draft(None)
    answer["events"][0]["facts"][0]["evidence_ids"] = ["s1", "s3"]
    trial.submit(case, window[0], window=trial.fingerprint(window[0]),
                 provider="human", model="fixture", answer=answer)
    queue = room.triage_room(gateway, directory, plan)
    assert queue["groups"][0]["priority"] == "correction"
    old_case = pilot_dir.parent / "previous"
    trial.freeze(gateway, old_case, scope)
    old = trial.current(gateway, old_case)
    saved = trial.submit(old_case, old[0], window=trial.fingerprint(old[0]),
                         provider="human", model="fixture", answer=draft(None))
    trial.record_review(old_case, old, answer_hash=saved["first_answer"], passed=True, note="checked")
    path = publish(gateway, [old_case], root / "real-summary-search" / "indexes")
    return gateway, directory, queue, path, [5, "correction", [5, 4, 4], [6, 7, 4]]


def test_source_checks_do_not_use_the_review_key_or_grant_credit(correction_trial, monkeypatch, capsys):
    from scripts import summary_correction_review as cr, summary_review_assist as assist

    gateway, directory, queue, path, pair = correction_trial
    root = directory.parent.parent
    monkeypatch.setattr(cli, "PRIVATE_ROOT", root)
    monkeypatch.setattr(cli.transport.exam, "PRIVATE_ROOT", root)
    monkeypatch.setenv("ECHO_PACT_MCP_DB_PATH", gateway.db_path)
    monkeypatch.setenv("ECHO_PACT_MCP_AGENT_ID", gateway.agent_id)
    args = ["--trial", directory.name, "--show", "1"]
    assist.main(args)
    initial = json.loads(capsys.readouterr().out)
    assert initial["positions"] == [6] and initial["source_only"] == 1
    assert not list(directory.glob("source-checks-*"))
    cr._save(directory, "review-queue", queue)
    review = cr.build(gateway, directory, queue, [pair, [5, "self_report", [6, 0, 2]]])
    cr._save(directory, "correction-review", review)
    assist.main(args + ["--against", trial.fingerprint(review), "--save", "--card", "6"])
    graded = json.loads(capsys.readouterr().out)
    assert graded["report"] == initial["report"]
    assert graded["comparison"]["direct"] == 0 and graded["comparison"]["in_shortlist"] == 1
    assert graded["comparison"]["unpaired"] == 1 and not graded["semantic_approval_granted"]
    assert [p["position"] for p in graded["originals"]] == [5, 6]
    assert "绿色布袋" in gateway.expand(graded["originals"][1]["expand"])["content"]
    for file in directory.glob("source-*.json"):
        assert "台灯" not in file.read_text(encoding="utf-8")
    assert not list(directory.glob("**/revision-review.json"))
    report, _ = assist.scan(gateway, directory)
    with pytest.raises(SummaryError, match="comparison_mismatch"):
        assist.grade(gateway, directory, {**report, "audit": "0" * 64}, trial.fingerprint(review))
    set_owner("fiction-6", "agt-peer", actor="test", db_path=gateway.db_path)
    with pytest.raises(SummaryError, match="unavailable"):
        assist.scan(gateway, directory)


def test_sweep_reports_partial_sources_and_a_shared_followup_across_batches(pilot):
    from scripts import summary_review_sweep as sweep, summary_room_trial as room

    gateway, pilot_dir, scope = pilot
    db = pilot_dir.parent / "source #.sqlite3"
    add_row(db, 5, "蓝" * 240 + "后来换成了紫色。", role="user")
    add_row(db, 6, "我还以为是铅笔，结果是画笔。", role="user")
    for pos in range(7, 11):
        add_row(db, pos, "这里挂一幅画。")
    add_row(db, 11, "整理展览照片", phase="thoughts")
    add_row(db, 12, "上传资料", phase="thoughts")
    add_row(db, 13, "照片其实没传上去。")
    root = pilot_dir.parent / "rooms" / "more"
    # The new planner keeps this reply intact. Replay an already frozen eight-row
    # cut to keep exercising cross-window follow-ups in the existing cabinet.
    with trial.room_snapshot(gateway) as view:
        rows = room._ordered_room(view, scope["source"], scope["room"])[2:]
        old, manifests = room._stage(view, scope["source"], scope["room"], rows,
                                     {"start": 5, "count": 9}, edition=trial.CUTOFF_EDITION)
    assert [job["count"] for job in old["jobs"]] == [8, 1]
    room._publish_plan(root, old, manifests)
    assert room.prepare(gateway, root, scope["source"], scope["room"], start=5, count=9) == old
    case = room.window_dir(root, 5)
    w = trial.current(gateway, case)
    answer = draft(None)
    facts = answer["events"][0]["facts"]
    facts[0].update(text="提到颜色和画笔。", evidence_ids=["s1", "s3", "s4", "s5", "s6"])
    for ref in ("s7", "s8", "s9"):
        facts.append({**facts[0], "text": "布展完成。", "evidence_ids": [ref],
                      "event": {"status": "happened", "occurred_at_ref": None}})
    trial.submit(case, w[0], window=trial.fingerprint(w[0]), provider="human", model="fixture", answer=answer)
    assert trial.inspect_answer(case, w)[4]
    result = sweep.screen(gateway, root, at=5)
    assert result["totals"]["focus"] == 2  # the last window lacks a draft
    selection = result.pop("selected")
    assert set(selection["group"]["reasons"]) == {"check_correction", "partial_dialogue", "process_only_outcome"}
    assert selection["cards"][0]["position"] == 6
    points = selection["points"]
    assert [p["position"] for p in points if p["kind"] == "process_only_outcome"] == [11, 12]
    exact, = [p for p in points if p["kind"] == "partial_dialogue"]
    assert gateway.expand(exact["expand"])["content"] == "后来换成了紫色。"
    follow, = [p for p in points if p["kind"] == "next_dialogue"]
    assert follow["position"] == 13 and len(follow["items"]) == 2
    assert gateway.expand(follow["expand"])["content"] == "照片其实没传上去。"
    assert "画笔" not in json.dumps([selection, result], ensure_ascii=False)
    assert trial.read_trial(case, w)["status"] == "use_original_recall"
    assert result == sweep.screen(gateway, root)
    set_owner("fiction-13", "agt-peer", actor="test", db_path=gateway.db_path)
    with pytest.raises(SummaryError, match="unavailable"):
        sweep.screen(gateway, root, at=5)


def test_sweep_cli_keeps_rooms_separate_preserves_results_and_records_failed_room(correction_trial, monkeypatch, capsys):
    from scripts import summary_review_sweep as sweep, summary_room_trial as room

    gateway, directory, queue, _, _ = correction_trial
    root = directory.parent.parent
    monkeypatch.setattr(cli, "PRIVATE_ROOT", root)
    monkeypatch.setattr(cli.transport.exam, "PRIVATE_ROOT", root)
    monkeypatch.setenv("ECHO_PACT_MCP_DB_PATH", gateway.db_path)
    monkeypatch.setenv("ECHO_PACT_MCP_AGENT_ID", gateway.agent_id)
    monkeypatch.setattr(cli, "write_model", lambda *a, **kw: pytest.fail("offline review called a model"))
    args = ["--trial", directory.name, "--show", "2"]
    assert sweep.main(["--trial", "absent", *args]) == 1
    bad, good = map(json.loads, capsys.readouterr().out.splitlines())
    assert bad["error"] and "windows" not in bad
    assert good["focus"] == 1 and not good["semantic_approval_granted"]
    assert not list(directory.glob("review-sweep-*.json"))
    assert sweep.main([*args, "--at", "5", "--save"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["fingerprint"] == good["fingerprint"]
    assert data["selected"]["cards"][0]["position"] == 6
    path, = directory.glob("review-sweep-*.json")
    saved = trial._read(path)
    assert saved["queue"] == trial.fingerprint(queue) and "selected" not in saved
    assert "台灯" not in path.read_text(encoding="utf-8")
    assert trial.fingerprint(saved) == data["fingerprint"]
    assert not (room.window_dir(directory, 5) / "review.json").exists()
    assert sweep.main([*args, "--save"]) == 0
    capsys.readouterr()
    path.write_bytes(b"preserve fixture")
    assert sweep.main([*args, "--save"]) == 1
    assert path.read_bytes() == b"preserve fixture"
    for extra in (["--trial", directory.name], ["--joined", "no-parent", "other"], ["--rotation", "-1"]):
        with pytest.raises(SystemExit):
            sweep.main([*args, *extra])


def test_source_checks_distinguish_an_actual_pair_from_neighbours_and_self_reports():
    from backend.memory import summary_review_assist as checks

    report = dict(cards=[dict(position=7, earlier=[5, 2], following=[8, 9])], direct=[[5, 7]])
    cases = [(5, 7), (7, 9), (2, 5), (9, 9), (1, 7), (7, 11), (8,)]
    tally = checks.compare(report, {"cases": [{"passages": [[p] for p in pair]} for pair in cases]})
    assert (tally["paired"], tally["unpaired"], tally["direct"], tally["in_shortlist"]) == (6, 1, 1, 1)
    assert [c["case"] for c in tally["context_only"]] == [1, 2]
    assert [m["reason"] for m in tally["missed"]] == ["same_message", "outside_shortlist", "no_cue"]
    assert not tally["semantic_approval_granted"]


def test_source_card_can_expand_a_late_cue_and_an_optional_earlier_excerpt(pilot):
    from scripts import summary_review_assist as assist, summary_room_trial as room

    gateway, trial_dir, scope = pilot
    db = trial_dir.parent / "source #.sqlite3"
    earlier = "开头要留下。" + "风吹过。" * 105 + "彩色风筝挂在北墙的铜钩上。"
    later = "还有一件事。" * 60 + "正式更正：北墙的铜钩已经拆掉了。"
    add_row(db, 5, earlier)
    add_row(db, 6, later, role="user")
    directory = trial_dir.parent / "cabinet" / "real-summary-rooms" / "late"
    plan = room.prepare(gateway, directory, scope["source"], scope["room"], start=5, count=2)
    report, points = assist.scan(gateway, directory, card=6)
    assert report["totals"]["alternatives"] == 1
    old, new = points
    assert gateway.expand(old["expand"])["content"] == earlier[:240]
    assert "北墙的铜钩" in gateway.expand(old["also_expand"])["content"]
    assert "正式更正" in gateway.expand(new["expand"])["content"]
    assert old["expand"]["record_id"] == old["also_expand"]["record_id"]
    assert old["expand"]["expected_content_sha256"] == old["also_expand"]["expected_content_sha256"]
    assert "北墙" not in json.dumps([report, points], ensure_ascii=False)
    with trial.room_snapshot(gateway) as view:
        with pytest.raises(SummaryError, match="scope_changed"):
            assist._point(view, plan, 5, alternate=len(earlier))
    set_owner("fiction-5", "agt-peer", actor="test", db_path=gateway.db_path)
    with pytest.raises(SummaryError, match="unavailable"):
        assist.scan(gateway, directory, card=6)


def test_source_checks_never_promote_clock_only_warnings_to_event_dates():
    from backend.memory import summary_review_assist as checks

    row = dict(content="2040-04-08 01:10（成都）\n刚提到画画。", recorded_at="2040-04-07T17:10:00Z")
    labels = {"2040-04-07", "2040-04-08"}
    assert checks._clock_kind(labels, {"2040-04-07"}, [row], set()) == "possible_timezone_rollover"
    assert checks._clock_kind(labels, labels, [row], {"2040-04-08"}) == "check_date_source"
    assert checks._clock_kind(labels, labels, [{**row, "recorded_at": "2040-04-07T17:10:00"}],
                              set()) == "check_date_source"
    assert checks._clock_kind(labels, labels, [{**row, "content": "画画。"}], set()) == "check_date_source"
    assert checks._clock_kind({"2040-04-07"}, {"2040-04-07"}, [row], set()) == "message_dates_only"


def test_signature_can_be_quoted_but_cannot_date_the_story(pilot):
    gateway, directory, scope = pilot
    stamp = "2040-04-08 20:10｜成都"
    add_row(directory.parent / "source #.sqlite3", 5, "我们以前约了看展。\n**" + stamp + "**")
    w = trial.load_window(gateway, dict(scope, start=5, count=1))
    answer = draft("t1")
    fact = answer["events"][0]["facts"][0]
    fact.update(text="以前约了看展。", evidence_ids=["s1"])
    receipt = dict(answer=answer, provider="human", model="fixture")
    result = trial._assess(w, receipt)
    assert not result[-1] and result[3]["date"][0]["code"] == "message_clock_used_as_event_date"
    fact.update(text="文末落款为" + stamp, event=dict(status="not_applicable"), time_evidence=["t1"])
    assert trial._assess(w, receipt)[-1]


def test_verified_rollover_requires_the_same_cited_leading_minute_and_explicit_zone():
    from backend.memory import summary_review_assist as checks

    header = "2040-04-08 01:10（成都）"
    row = dict(record_id="m1", role="assistant", content=header + "\n有人问画展的日期。",
               recorded_at="2040-04-07T17:10:59Z")
    dates = {"2040-04-07", "2040-04-08"}
    span = dict(record_id="m1", start=0, quote=header)
    assert checks.verified_clock_pair(row, span, dates)
    for recorded in ("2040-04-07T17:11:00Z", "2040-04-07T17:10:00", "unknown"):
        assert not checks.verified_clock_pair(dict(row, recorded_at=recorded), span, dates)
    for wrong in (dict(span, start=1), dict(span, record_id="m2"), dict(span, quote=header[:10])):
        assert not checks.verified_clock_pair(row, wrong, dates)
    assert not checks.verified_clock_pair(row, span, dates | {"2040-04-09"})
    body = "资料覆盖截止时间\n" + header
    assert not checks.verified_clock_pair(dict(row, content=body), dict(span, quote=body), dates)
    assert checks._clock_kind(dates, dates, [dict(row, content=body)], set()) == "check_date_source"


def test_coverage_cutoff_binds_split_title_and_minute_and_cannot_date_an_event(pilot):
    gateway, directory, scope = pilot
    stamp = "2040-04-03 02:11（成都）"
    body = "图" * 222 + "\r\n  <caption>已核验的记录覆盖截止时间</caption>\r\n  **" + stamp + "**\r\n"
    add_row(directory.parent / "source #.sqlite3", 5, body)
    window = trial.load_window(gateway, dict(scope, start=5, count=1))
    entry = window[2]["date_catalog"]["t1"]
    assert entry["kind"] == "coverage_cutoff" and entry["evidence_ids"] == ["s1", "s2"]
    assert body[entry["start"]:entry["end"]] == entry["quote"]
    payload = json.loads(window[2]["messages"][1]["content"])
    assert payload["date_catalog"]["t1"] == {k: v for k, v in entry.items() if k != "quote"}
    answer = draft()
    fact = answer["events"][0]["facts"][0]
    fact.update(text="显示的记录覆盖截止时间为 " + stamp, time_evidence=["t1"], event=dict(status="not_applicable"))
    receipt = dict(answer=answer, provider="human", model="fixture")
    assert trial._assess(window, receipt)[-1]
    for wrong in (dict(text="画展始于 " + stamp), dict(text=fact["text"].replace("02:11", "02:12")),
                  dict(evidence_ids=["s2"]), dict(event=dict(status="happened", occurred_at_ref=None))):
        original = fact.copy()
        fact.update(wrong)
        assert not trial._assess(window, receipt)[-1]
        fact.update(original)
    for when in (dict(status="happened", occurred_at_ref="t1"),
                 dict(status="planned", planned_for_ref="t1", plan_scope="current", replaced_by=None),
                 dict(status="cancelled", planned_for_ref=None, cancelled_at_ref="t1")):
        fact["event"] = when
        with pytest.raises(SummaryError, match="timeline_invalid_shape"):
            trial._assess(window, receipt)
    fact.update(event=dict(status="not_applicable"), history_time_evidence=["t1"])
    with pytest.raises(SummaryError, match="timeline_invalid_shape"):
        trial._assess(window, receipt)


@pytest.mark.parametrize("edition", [trial.DISPLAY_EDITION, trial.NOTES_EDITION])
def test_cutoff_in_local_revision_does_not_change_funded_input_or_approve_anything(pilot, edition):
    gateway, directory, scope = pilot
    stamp = "2040-04-03 02:11（成都）"
    add_row(directory.parent / "source #.sqlite3", 5, "记忆覆盖截止时间\n" + stamp)
    window = trial.load_window(gateway, dict(scope, start=5, count=1), edition=edition)
    manifest = window[0]
    case = directory.parent / edition
    case.mkdir()
    trial._publish(case / "window.json", manifest)
    assert not window[2]["date_catalog"]
    answer = draft()
    fact = answer["events"][0]["facts"][0]
    fact.update(text="记忆覆盖截止时间为 " + stamp, event=dict(status="not_applicable"), evidence_ids=["s1"])
    kwargs = dict(window=trial.fingerprint(manifest), model="fixture", answer=answer)
    parent = trial.submit(case, manifest, provider="deepseek", **kwargs)["first_answer"]
    assert not trial.inspect_answer(case, window)[-1]
    fact["time_evidence"] = ["t1"]
    with pytest.raises(SummaryError, match="timeline_invalid_shape"):
        trial._assess(window, dict(**kwargs, provider="deepseek", revision_of=parent))
    trial.submit(case, manifest, provider="codex-session", revision_of=parent, **kwargs)
    assert trial.inspect_answer(case, window, revised=True)[-1]
    assert not trial.inspect_answer(case, window)[-1]
    assert trial.read_trial(case, window)["status"] == "use_original_recall"
    assert trial.current(gateway, case) == window


@pytest.mark.parametrize("prefix", ["", "画展截止时间\n", "记忆覆盖截止时间\n\n", "并非记忆覆盖截止时间\n"])
def test_unpaired_clocks_never_become_coverage_evidence(pilot, prefix):
    gateway, directory, scope = pilot
    add_row(directory.parent / "source #.sqlite3", 5, "记忆覆盖截止时间")
    add_row(directory.parent / "source #.sqlite3", 6, prefix + "2040-04-03 02:11（成都）\n稍后再聊。")
    assert not trial.load_window(gateway, dict(scope, start=5, count=2))[2]["date_catalog"]


def test_pairing_changes_only_the_cited_preview_and_preserves_existing_results(correction_trial, monkeypatch):
    from dataclasses import replace
    from backend.mcp import readonly_server as server
    from scripts import summary_correction_review as cr

    gateway, directory, queue, path, pair = correction_trial
    review = cr.build(gateway, directory, queue, [pair, [5, "confirmation", [6, 0, 2]]])
    assert review["groups"] == 1 and not review["semantic_approval_granted"]
    augmented = cr.publish(directory, review, path)
    assert cr.publish(directory, review, path) == augmented
    assert len(trial._read(augmented)["corrections"]["pairs"]) == 1
    assert "纸盒" not in augmented.read_text(encoding="utf-8")
    assert "绿色" not in json.dumps(review, ensure_ascii=False)
    assert not list(directory.glob("**/revision-review.json"))
    aided = replace(gateway, reviewed_topic_index=str(augmented))
    query = dict(query="台灯放在蓝色纸盒里", detail="brief", include_projection=False)
    baseline = gateway.recall(query)
    actual = aided.recall(query)
    found = next(r for r in actual["memories"] if r["record_id"] == "fiction-5")
    link, = found.pop("possible_corrections")
    assert "绿色布袋" in aided.expand(link)["content"]
    assert actual == baseline
    other = {**query, "query": "周末去森林公园赏花"}
    assert next(r for r in aided.recall(other)["memories"] if r["record_id"] == "fiction-5")["preview_start"] > 10
    assert aided.recall(other) == gateway.recall(other)
    for extra in ({"detail": "full"}, {"as_of": "2040-04-08T00:00:00Z"}):
        assert aided.recall({**query, **extra}) == gateway.recall({**query, **extra})
    with monkeypatch.context() as m:
        m.setattr(server, "_fits_brief", lambda p: not any("possible_corrections" in r for r in p["memories"]))
        assert aided.recall(query) == baseline
    set_owner("fiction-6", "agt-peer", actor="test", db_path=gateway.db_path)
    assert aided.recall(query) == gateway.recall(query)


def test_pairing_recovers_only_an_unambiguous_full_quote_when_ranking_misses(correction_trial, monkeypatch):
    from dataclasses import replace
    from backend.mcp import readonly_server as server
    from backend.memory import reviewed_topics as rt
    from scripts import summary_correction_review as cr

    gateway, directory, queue, path, pair = correction_trial
    pair[2] = [5, 0, 8]
    review = cr.build(gateway, directory, queue, [pair])
    augmented = cr.publish(directory, review, path)
    assert "纸盒" not in augmented.read_text(encoding="utf-8")
    aided = replace(gateway, reviewed_topic_index=str(augmented))
    raw = {"memories": [], "recall_mode": "sqlite_fts5_trigram_focused_relaxed"}
    monkeypatch.setattr(server, "adaptive_recall", lambda *a, **kw: raw)
    query = dict(query="我记得台灯放在蓝色纸盒，后来呢？", detail="brief")
    base = gateway.recall(query)
    result = aided.recall(query)
    old, new = result.pop("reviewed_topic")["originals"]
    assert result == base
    assert [old["role"], new["role"]] == ["assistant", "user"]
    assert "蓝色纸盒" in aided.expand(old["expand"])["content"]
    assert "绿色布袋" in aided.expand(new["expand"])["content"]
    for value in ("台灯放在蓝色纸，后来呢？", "三号房台灯放在蓝色纸盒", "台灯放在蓝色纸盒" * 34):
        assert aided.recall({**query, "query": value}) == base
    for mode in ("sqlite_like_intent_focused", "other_backend"):
        with monkeypatch.context() as m:
            m.setitem(raw, "recall_mode", mode)
            assert aided.recall(query) == gateway.recall(query)
    with monkeypatch.context() as m:
        m.setitem(raw, "record_time_filter", {"applied": True})
        assert aided.recall(query) == gateway.recall(query)
    with monkeypatch.context() as m:
        m.setattr(server, "_fits_brief", lambda packet: "reviewed_topic" not in packet)
        assert aided.recall(query) == base
    ix = trial._read(augmented)
    args = (gateway.db_path, gateway.agent_id, query["query"])
    rival = [{"record_id": "another", "content": "之前也说过台灯放在蓝色纸盒。"}]
    assert rt.quoted_pair_hint(ix, *args, rival) is None
    assert rt.quoted_pair_hint(ix, gateway.db_path, "agt-peer", query["query"], []) is None
    for bad in (["malformed"], {**ix["corrections"], "room": "other"}):
        changed = cr._save(path.parent, "reviewed-topics", {**ix, "corrections": bad})
        assert rt.load_for_brief(changed, gateway.agent_id, base) == trial._read(path)
        assert replace(aided, reviewed_topic_index=str(changed)).recall(query) == base
    ix["corrections"]["pairs"] *= 2
    ix["corrections"]["literal_keys"] *= 2
    assert rt.quoted_pair_hint(ix, *args, []) is None
    ix["corrections"]["literal_keys"].pop()
    assert rt.quoted_pair_hint(ix, *args, []) is None
    ix["corrections"]["pairs"].pop()
    ix["corrections"]["pairs"][0][0][3] += 1
    assert rt.quoted_pair_hint(ix, *args, []) is None
    set_owner("fiction-6", "agt-peer", actor="test", db_path=gateway.db_path)
    assert aided.recall(query) == base


def test_pairing_focused_lookup_only_qualifies_visible_words_in_source_order(correction_trial, monkeypatch):
    from dataclasses import replace
    from backend.mcp import readonly_server as server
    from scripts import summary_correction_review as cr

    gateway, directory, queue, path, pair = correction_trial
    review = cr.build(gateway, directory, queue, [pair, [5, "clarification", pair[2], [5, 271, 6]]])
    augmented = cr.publish(directory, review, path)
    aided = replace(gateway, reviewed_topic_index=str(augmented))
    raw = dict(recall_mode="sqlite_like_intent_focused", query="台灯放在蓝色纸盒",
               memories=[dict(record_id="fiction-5", source_kind=review["source"],
                              content="台灯放在蓝色纸盒里。" + "。" * 260 + "周末去森林公园赏花。")])
    monkeypatch.setattr(server, "adaptive_recall", lambda *a, **kw: raw)
    query = dict(query=raw["query"], detail="brief")
    packet = aided.recall(query)
    links = packet["memories"][0].pop("possible_corrections")
    assert [p["record_id"] for p in links] == ["fiction-5", "fiction-6"]
    assert packet == gateway.recall(query)
    monkeypatch.setattr(server, "_fits_brief",
                        lambda p: len(p["memories"][0].get("possible_corrections", [])) < 2)
    assert aided.recall(query) == packet


def test_pairing_rejects_mismatched_or_reversed_evidence(correction_trial):
    from scripts import summary_correction_review as cr

    gateway, directory, queue, path, pair = correction_trial
    for rows in ([pair, pair], [[5, "confirmation", pair[2], pair[3]]],
                 [[5, "change", pair[3], pair[2]]], [[5, "change", [5, 2, 4], [5, 4, 10]]],
                 [[5, "change", pair[2], [6, 900, 5]]], [[5, "change", pair[2], [7, 0, 2]]],
                 [[5, "change", [5, 0, True], pair[3]]], [[7, *pair[1:]]]):
        with pytest.raises(SummaryError):
            cr.build(gateway, directory, queue, rows)
    with pytest.raises(SummaryError, match="scope_mismatch"):
        cr.build(gateway, directory, {**queue, "plan": "0" * 64}, [pair])
    from dataclasses import replace
    with pytest.raises(SummaryError, match="scope_mismatch"):
        cr.build(replace(gateway, agent_id="agt-peer"), directory, queue, [pair])
    with pytest.raises(SummaryError, match="no_paired"):
        cr.publish(directory, cr.build(gateway, directory, queue, [[5, "unclear", pair[2]]]), path)
    review = cr.build(gateway, directory, queue, [pair])
    add_row(directory.parent.parent.parent / "source #.sqlite3", 7, "又有新消息了。")
    with pytest.raises(SummaryError, match="window_no_longer_matches"):
        cr.build(gateway, directory, queue, [pair])
    aided = replace(gateway, reviewed_topic_index=str(cr.publish(directory, review, path)))
    q = dict(query="台灯放在蓝色纸盒里", detail="brief", include_projection=False)
    assert aided.recall(q) == gateway.recall(q)


def test_triage_credits_reviewed_join_only_for_exact_current_windows(pilot):
    from scripts import summary_room_trial as room

    gateway, pilot_dir, scope = pilot
    db = pilot_dir.parent / "source #.sqlite3"
    for i in range(5, 19):
        add_row(db, i, "去画室看画。")
    add_row(db, 19, "更正一下，周末去画室。")
    root = pilot_dir.parent / "rooms" / "whole"
    plan = room.prepare(gateway, root, scope["source"], scope["room"])
    joined = root.with_name("joined")
    room.prepare_joined(gateway, joined, root, [3, 11])
    case = room.window_dir(joined, 3)
    window = trial.current(gateway, case)
    answer = draft()
    answer["events"][0].update(topic="原来约好看展", topic_ref="s1")
    facts = answer["events"][0]["facts"]
    refs = list(window[2]["catalog"])[2:]
    for i in range(0, len(refs), 5):
        facts.append({**facts[0], "text": "画室又发了去看画的提醒。", "evidence_ids": refs[i:i+5],
                      "event": {"status": "happened", "occurred_at_ref": None}})
    receipt = trial.submit(case, window[0], window=trial.fingerprint(window[0]),
                           provider="human", model="fixture", answer=answer)
    with pytest.raises(SummaryError, match="verified_joined_review_required"):
        room.triage_room(gateway, root, plan, joined=[joined])
    trial.record_review(case, window, answer_hash=receipt["first_answer"], passed=True, note="fixture")
    queue = room.triage_room(gateway, root, plan, joined=[joined])
    assert queue["totals"]["reviewed_records"] == 16
    assert [w["start"] for w in queue["reviewed"]] == [3, 11]
    assert queue["groups"][0]["reviewed_context"] == [11]
    assert [w["start"] for w in queue["groups"][0]["windows"]] == [19]
    from scripts import summary_review_sweep as sweep
    order = sweep.screen(gateway, root, joined=[joined])
    assert order["totals"]["reviewed"] == 2 and order["totals"]["pending"] == 1
    assert order["focus"][0]["reviewed_context"] == [11]
    with pytest.raises(SummaryError, match="joined_review_scope_mismatch"):
        room.triage_room(gateway, root, plan, joined=[joined, joined])
    sub = root.with_name("sub")
    sub_plan = room.prepare(gateway, sub, scope["source"], scope["room"], start=4, count=16)
    with pytest.raises(SummaryError, match="joined_review_scope_mismatch"):
        room.triage_room(gateway, sub, sub_plan, joined=[joined])
    add_row(db, 20, "又有新安排。")
    with pytest.raises(SummaryError, match="window_changed"):
        room.triage_room(gateway, root, plan, joined=[joined])


def test_triage_cli_saves_only_on_request_and_does_not_replace_a_queue(pilot, monkeypatch, capsys):
    import sys
    from scripts import summary_room_trial as room

    gateway, pilot_dir, scope = pilot
    root = pilot_dir.parent / "cabinet"
    directory = root / "real-summary-rooms" / "fixture"
    room.prepare(gateway, directory, scope["source"], scope["room"])
    monkeypatch.setattr(room.single, "PRIVATE_ROOT", root)
    monkeypatch.setattr(room.single.transport.exam, "PRIVATE_ROOT", root)
    monkeypatch.setenv("ECHO_PACT_MCP_DB_PATH", gateway.db_path)
    monkeypatch.setenv("ECHO_PACT_MCP_AGENT_ID", gateway.agent_id)
    args = ["summary_room_trial", "--trial", "fixture", "triage", "--show", "2"]
    monkeypatch.setattr(sys, "argv", args)
    room.main()
    shown = json.loads(capsys.readouterr().out)
    assert shown["next_groups"] == [{"priority": "recover_originals", "starts": [3], "reviewed_context": []}]
    assert "file" not in shown and not list(directory.glob("review-queue-*"))
    monkeypatch.setattr(sys, "argv", args + ["--save"])
    room.main()
    saved = json.loads(capsys.readouterr().out)
    path = directory / saved["file"]
    assert not trial._read(path)["semantic_approval_granted"]
    assert "画画" not in path.read_text(encoding="utf-8")
    room.main()
    assert json.loads(capsys.readouterr().out) == saved
    path.write_bytes(b"altered fixture")
    with pytest.raises(SummaryError, match="existing_room_review_queue_differs"):
        room.main()
    assert path.read_bytes() == b"altered fixture"


@pytest.mark.parametrize(("phase", "role", "text", "required"), [
    ("reasoning_recap", "assistant", "已思考 3s", False),
    ("reasoning_recap", "assistant", "Thought for 12 seconds", False),
    ("reasoning_recap", "assistant", "思考了 1m 03s", False),
    ("reasoning_recap", "assistant", "思考了 1m 03s。明天记得画画。", True),
    ("reasoning_recap", "assistant", "已思考 3s。后来把预约取消了。", True),
    ("final_answer", "assistant", "已思考 3s", True),
    ("reasoning_recap", "user", "已思考 3s", True),
])
def test_elapsed_time_exemption_requires_a_duration_only_assistant_recap(pilot, phase, role, text, required):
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


def test_activity_labels_link_to_exact_originals_but_never_approve_a_draft(pilot, monkeypatch, capsys):
    from scripts import summary_room_trial as room

    gateway, pilot_dir, scope = pilot
    private_root = pilot_dir.parent
    original = "\u2068Ran\u2069 \u2068\u20682\u2069 commands\u2069"
    add_row(private_root / "source #.sqlite3", 5, original, phase="thoughts")
    add_row(private_root / "source #.sqlite3", 6, "获取上海当前时间", phase="thoughts")
    directory = private_root / "real-summary-rooms" / "activity"
    plan = room.prepare(gateway, directory, scope["source"], scope["room"])
    case = room.window_dir(directory, scope["start"])
    window = trial.current(gateway, case)
    source = json.loads(window[2]["messages"][1]["content"])
    assert [row.get("process_kind") for row in source["records"]] == [None, None, "activity_label", "activity_label"]
    receipt = trial.submit(case, window[0], window=trial.fingerprint(window[0]), provider="human", model="test", answer=draft())
    _, audit, _, diagnostics, ready = trial.inspect_answer(case, window)
    assert ready and not diagnostics["uncited_records"] and audit["review"]["uncited_records"] == ["m3", "m4"]
    assert not room.reviewed_directory(gateway, directory, plan)["windows"]
    assert trial.read_trial(case, window) == {"status": "use_original_recall",
                                             "reason": "awaiting_or_failed_review", "process_record_count": 2}
    replay = room.audit_room(gateway, directory, plan)
    assert replay["uncited_activity_in_originals"] == 2 and replay["uncited_records_by_phase"] == {"thoughts": 2}
    assert replay["still_requires_citation_by_phase"] == {} and replay["source_reviews"] == {}
    row = trial._read(directory / replay["file"])["first_drafts"][0]
    assert [p["id"] for p in row["uncited_originals"] if p["delivery"] == "original_activity"] == ["m3", "m4"]

    monkeypatch.setattr(cli, "PRIVATE_ROOT", private_root)
    monkeypatch.setenv("ECHO_PACT_MCP_DB_PATH", str(gateway.db_path))
    monkeypatch.setenv("ECHO_PACT_MCP_AGENT_ID", gateway.agent_id)
    args = ["--trial", case.name, "process"]
    assert cli.main(args) == 0
    links = json.loads(capsys.readouterr().out)["records"]
    assert [(link["id"], link["preview"]) for link in links] == [("m3", original), ("m4", "获取上海当前时间")]
    assert cli.main([*args, "--record", "m3"]) == 0
    page = json.loads(capsys.readouterr().out)
    assert page["content"] == original and page["next_offset"] is None
    assert gateway.expand({k: page[k] for k in ("record_id", "expected_content_sha256")})["content"] == original
    trial.record_review(case, window, answer_hash=receipt["first_answer"], passed=False, note="semantic error")
    assert not room.reviewed_directory(gateway, directory, plan)["windows"]
    set_owner("fiction-5", "agt-peer", actor="test", db_path=gateway.db_path)
    assert cli.main([*args, "--record", "m3"]) == 2
    assert "content" not in json.loads(capsys.readouterr().out)


def test_substantive_process_even_with_clock_words_keeps_its_review_gate_and_full_text(pilot):
    gateway, pilot_dir, scope = pilot
    body = "获取当前时间。她后来取消了订单。\r\n" + "还在等答复。" * 80
    add_row(pilot_dir.parent / "source #.sqlite3", 5, body, phase="thoughts")
    directory = pilot_dir.parent / "meaningful"
    trial.freeze(gateway, directory, {**scope, "count": 3})
    window = trial.current(gateway, directory)
    trial.submit(directory, window[0], window=trial.fingerprint(window[0]), provider="human", model="test", answer=draft())
    _, _, _, diagnostics, ready = trial.inspect_answer(directory, window)
    assert not ready and diagnostics["uncited_records"] == ["m3"]
    first = trial.process_originals(window, record="m3")
    second = trial.process_originals(window, record="m3", offset=first["next_offset"])
    assert first["kind"] == "process_text" and first["content"] + second["content"] == body
    assert second["next_offset"] is None
    with pytest.raises(SummaryError, match="process_record_unavailable"):
        trial.process_originals(window, record="m1")
    with pytest.raises(SummaryError, match="invalid_process_offset"):
        trial.process_originals(window, record="m3", offset=len(body))
    row = window[1][2]
    assert trial.process_record_kind({**row, "content": "确认餐食打包时间"}) == "process_text"
    for phase, role, expected in (("final_answer", "assistant", None), ("thoughts", "user", None),
                                  ("commentary", "assistant", "process_text")):
        assert trial.process_record_kind({**row, "phase": phase, "role": role, "content": "获取当前时间"}) == expected
    assert trial.process_record_kind({**row, "source_kind": "codex-app-server-v1", "content": "Ran commands"}) == "process_text"


def test_old_room_preparation_reuses_frozen_writer_input_after_upgrade(pilot):
    from scripts import summary_room_trial as room

    gateway, pilot_dir, scope = pilot
    directory = pilot_dir.parent / "rooms" / "legacy"
    case = room.window_dir(directory, scope["start"])
    case.mkdir(parents=True)
    add_row(pilot_dir.parent / "source #.sqlite3", 5, "获取当前时间", phase="thoughts")
    old, _, prepared = trial.load_window(gateway, {**scope, "count": 3}, edition=trial.CLOCKS_EDITION)
    trial._publish(case / "window.json", old)
    plan = room.prepare(gateway, directory, scope["source"], scope["room"])
    original_payload = cli._request(prepared, room.PROVIDER, room.MODEL)
    assert plan["jobs"][0]["request"] == trial.fingerprint(original_payload)
    assert plan["jobs"][0]["window"] == trial.fingerprint(old)
    rows = json.loads(trial.current(gateway, case)[2]["messages"][1]["content"])["records"]
    assert all("process_kind" not in row for row in rows)
    assert "leading_clock" in rows[0]["spans"][0]


def test_consecutive_sample_freezes_only_the_requested_positions(pilot):
    from scripts import summary_room_trial as room

    gateway, pilot_dir, scope = pilot
    for i in range(5, 15):
        add_row(pilot_dir.parent / "source #.sqlite3", i, f"第{i}段画画安排。")
    directory = pilot_dir.parent / "rooms" / "excerpt"
    args = gateway, directory, scope["source"], scope["room"]
    for start, count in ((4, None), (None, 9), (2, 2), (4, 0), (4, 12)):
        with pytest.raises(SummaryError, match="invalid_contiguous_trial_range"):
            room.prepare(*args, start=start, count=count)
    assert not directory.exists()
    plan = room.prepare(*args, start=4, count=9)
    assert plan["selection"] == {"start": 4, "count": 9}
    assert plan["records"] == 9 and [(j["start"], j["count"]) for j in plan["jobs"]] == [(4, 8), (12, 1)]
    positions = []
    for job in plan["jobs"]:
        manifest = trial.current(gateway, room.window_dir(directory, job["start"]))[0]
        positions += sorted(link["position"] for link in manifest["links"].values())
    assert positions == list(range(4, 13))
    assert room.prepare(*args, start=4, count=9) == plan
    with pytest.raises(SummaryError, match="use_another_trial"):
        room.prepare(*args)
    assert not room.window_dir(directory, 3).exists()
    complete = directory.with_name("complete")
    full_args = gateway, complete, scope["source"], scope["room"]
    assert room.prepare(*full_args) == room.prepare(*full_args, start=3, count=12)


def test_room_snapshot_hashes_once_and_never_survives_a_new_check(pilot, monkeypatch):
    from scripts import summary_room_trial as room

    gateway, pilot_dir, scope = pilot
    db = pilot_dir.parent / "source #.sqlite3"
    for i in range(5, 23):
        add_row(db, i, "还在等回信。")
    directory = pilot_dir.parent / "rooms" / "once"
    scans = []
    original = trial.branch_fingerprint

    def count(conn, scope):
        scans.append(scope)
        return original(conn, scope)

    monkeypatch.setattr(trial, "branch_fingerprint", count)
    plan = room.prepare(gateway, directory, scope["source"], scope["room"])
    assert len(plan["jobs"]) == 3 and len(scans) == 1
    assert room.triage_room(gateway, directory, plan)["totals"]["records"] == 20
    assert len(scans) == 2
    with trial.room_snapshot(gateway) as view:
        with pytest.raises(SummaryError, match="unavailable"):
            trial.load_window(ReadonlyGateway(gateway.db_path, "agt-peer"), scope, snapshot=view)
    set_owner("fiction-19", "agt-peer", actor="test", db_path=gateway.db_path)
    with pytest.raises(SummaryError, match="unavailable"):
        room.triage_room(gateway, directory, plan)


def test_two_exports_reserve_only_new_text_and_link_dialogue_across_the_boundary(pilot):
    from scripts import summary_room_trial as room, summary_review_assist as assist

    gateway, pilot_dir, scope = pilot
    db = pilot_dir.parent / "source #.sqlite3"
    first, second, third = [pilot_dir.parent / "rooms" / name for name in ("base", "later", "last")]
    add_row(db, 5, "书周五去取。")
    add_row(db, 6, "已思考5秒", phase="reasoning_recap")
    base = room.prepare(gateway, first, scope["source"], scope["room"])
    assert room.prepare_append(gateway, second, [first], save=True)["new_records"] == 0
    assert not second.exists()
    add_row(db, 7, "不对，书店改到周六了。", role="user")
    add_row(db, 8, "收到，周六取。")
    preview = room.prepare_append(gateway, second, [first])
    assert preview["new_records"] == 2 and preview["prior_windows_without_answer"] == [3]
    assert not second.exists() and not room.window_dir(second, 7).exists()
    update = room.prepare_append(gateway, second, [first], save=True)
    assert update == room.prepare_append(gateway, second, [first], save=True)
    delta = room.load_plan(second, update["plan"])
    assert [(j["start"], j["count"]) for j in delta["jobs"]] == [(7, 2)]
    assert delta["continuation"]["plans"] == [trial.fingerprint(base)]
    assert update["inherited_reviews"] == 0 and not (second / "room-budget.json").exists()
    assert not room.window_dir(second, 3).exists()
    assert not room.reviewed_directory(gateway, second, delta)["windows"]
    report, points = assist.scan(gateway, second, card=7)
    assert [p["position"] for p in points] == [3, 4, 5, 7, 8]
    assert "周五" in gateway.expand(points[2]["expand"])["content"]
    assert "周六" in gateway.expand(points[3]["expand"])["content"]
    assert "周五" not in json.dumps(report, ensure_ascii=False)
    assert report["totals"]["source_only"] == 1
    with pytest.raises(SummaryError, match="window_changed"):
        room.triage_room(gateway, first, base)
    add_row(db, 9, "书取回来了。", role="user")
    with pytest.raises(SummaryError, match="complete_original"):
        room.prepare_append(gateway, third, [second], save=True)
    update2 = room.prepare_append(gateway, third, [first, second], save=True)
    assert update2["new_records"] == 1 and update2["prior_records"] == 6
    assert update2["prior_dialogue"] == [5, 7, 8]
    assert room.load_plan(third, update2["plan"])["selection"] == {"start": 9, "count": 1}
    assert room.prepare_append(gateway, third.with_name("next"), [first, second, third])["new_records"] == 0
    assert trial._read(first / "room-plan.json") == base
    set_owner("fiction-5", "agt-peer", actor="test", db_path=gateway.db_path)
    with pytest.raises(SummaryError, match="unavailable"):
        room.prepare_append(gateway, third.with_name("next"), [first, second, third])
    with pytest.raises(SummaryError, match="unavailable"):
        assist.scan(gateway, third)


def test_audit_pairs_a_correction_within_the_selected_range_only(pilot):
    from scripts import summary_room_trial as room

    gateway, pilot_dir, scope = pilot
    db = pilot_dir.parent / "source #.sqlite3"
    for position in range(5, 11):
        add_row(db, position, "在等画室回复。")
    add_row(db, 11, "之前我说桌子是小柏订的。")
    add_row(db, 12, "我说反了，桌子是阿榛订的。")
    for name, selection in (("whole", {}), ("last-two", {"start": 11, "count": 2})):
        directory = pilot_dir.parent / "rooms" / name
        plan = room.prepare(gateway, directory, scope["source"], scope["room"], **selection)
        case = room.window_dir(directory, 11)
        window = trial.current(gateway, case)
        answer = draft(None)
        answer["events"][0]["topic"] = "订桌的人"
        fact = answer["events"][0]["facts"][0]
        fact.update(text="据更正，桌子是阿榛订的。", statement_role="correction",
                    event={"status": "happened", "occurred_at_ref": None},
                    supersedes={"text": "先前说小柏订了桌子。", "evidence_ids": ["s1"]})
        trial.submit(case, window[0], window=trial.fingerprint(window[0]), provider="human", model="test", answer=answer)
        report = room.audit_room(gateway, directory, plan)
        saved = trial._read(directory / report["file"])
        expected = [] if selection else [{"previous_start": 3, "start": 11, "correction_items": ["e1.f1"]}]
        assert saved["adjacent_correction_reviews"] == expected
        assert report["adjacent_correction_pairs"] == len(expected)
        assert saved["semantic_approval_granted"] is False and not room.reviewed_directory(gateway, directory, plan)["windows"]
    with pytest.raises(SummaryError, match="room_window_no_longer_matches"):
        room.audit_room(gateway, directory, {**plan, "branch": "other-branch"})
    set_owner("fiction-12", "agt-peer", actor="test", db_path=gateway.db_path)
    with pytest.raises(SummaryError, match="unavailable"):
        room.audit_room(gateway, directory, plan)


def test_joined_writer_sees_neighbouring_originals_and_expands_both_sides(pilot):
    from scripts import summary_room_trial as room

    gateway, pilot_dir, scope = pilot
    db = pilot_dir.parent / "source #.sqlite3"
    bodies = {10: "我记得画架是小柏订的。", 19: "刚才说反了，画架是阿榛订的。"}
    for position in range(5, 21):
        add_row(db, position, bodies.get(position, f"画室来信第{position}条。"))
    source = pilot_dir.parent / "rooms" / "initial"
    baseline = room.prepare(gateway, source, scope["source"], scope["room"])
    destination = source.with_name("adjacent")
    for starts in ([3], [11, 3], [3, 3], [3, 19], [3, 11, 99], [3, 11, 19, 27]):
        with pytest.raises(SummaryError, match="adjacent_windows_required"):
            room.prepare_joined(gateway, destination, source, starts)
    assert not destination.exists() and not room.window_dir(destination, 3).exists()
    plan = room.prepare_joined(gateway, destination, source, [3, 11, 19])
    assert plan["records"] == 18 and len(plan["jobs"]) == 1
    assert room.prepare_joined(gateway, destination, source, [3, 11, 19]) == plan
    assert trial._read(source / "room-plan.json") == baseline
    case = room.window_dir(destination, 3)
    window = trial.current(gateway, case)
    manifest, records, prepared = window
    assert manifest["edition"] == trial.JOINED_EDITION and len(manifest["links"]) == len(records)
    with pytest.raises(SummaryError, match="invalid_window_selector"):
        trial.load_window(gateway, manifest["selector"], edition=trial.EDITION)
    with pytest.raises(SummaryError, match="use_another_trial"):
        room.prepare(gateway, destination, scope["source"], scope["room"], start=3, count=18)
    request = cli._request(prepared, room.PROVIDER, room.MODEL)
    assert trial.fingerprint(request) == plan["jobs"][0]["request"]
    assert request["max_tokens"] == manifest["max_output_tokens"] == 4200
    rows = json.loads(request["messages"][1]["content"])["records"]
    assert [r["record_id"] for r in rows] == [f"m{n}" for n in range(1, 19)]
    old, corrected = [rows[pos-3]["spans"][0] for pos in (10, 19)]
    assert [old["text"], corrected["text"]] == list(bodies.values())
    refs = [old["id"], corrected["id"]]
    answer = draft(None)
    answer["events"][0].update(topic="画架是阿榛订的", topic_ref=corrected["id"])
    answer["events"][0]["facts"][0].update(
        text="据更正，画架是阿榛订的。", event={"status": "happened", "occurred_at_ref": None},
        statement_role="correction", evidence_ids=refs, supersedes={"text": "先前说是小柏订的。", "evidence_ids": refs[:1]})
    trial.submit(case, manifest, window=trial.fingerprint(manifest), provider="human", model="fixture", answer=answer)
    preview = trial.read_trial(case, window, reviewing=True, first_only=True, item="e1.f1")
    assert preview["history_refs"] == refs[:1] and preview["current_refs"] == refs
    event = trial.read_trial(case, window, reviewing=True, first_only=True, event="e1")
    assert gateway.expand(event["topic_source"])["content"] == "画架是阿榛订的"
    first = trial._read(case / "first-answer.json")
    answer["events"][0]["topic"] = "阿榛带小柏去画室"
    unrelated = draft(None)["events"][0]
    unrelated.update(event_id="e2", topic=rows[2]["spans"][0]["text"], topic_ref=rows[2]["spans"][0]["id"])
    unrelated["facts"][0].update(text="画室来信。", evidence_ids=[unrelated["topic_ref"]])
    answer["events"].append(unrelated)
    answer["relations"] = [{"kind": "corrects", "from_event": "e1", "to_event": "e2", "evidence_ids": refs}]
    trial.submit(case, manifest, window=trial.fingerprint(manifest), provider="human", model="fixture", answer=answer,
                 revision_of=trial.fingerprint(first))
    bad = trial.read_trial(case, window, reviewing=True, event="e1")
    assert "topic_source" not in bad
    assert {"event_id": "e1", "code": "topic_needs_exact_cited_original"} in bad["diagnostics"]["structure"]
    assert {"event_id": "e1", "to_event": "e2", "code": "correction_target_lacks_cited_history"} in bad["diagnostics"]["structure"]
    for sid, position in zip(refs, bodies, strict=True):
        evidence = preview["evidence"][sid]
        link = {k: evidence[k] for k in ("record_id", "expected_content_sha256")}
        assert gateway.expand(link)["content"] == bodies[position]
    assert trial.read_trial(case, window)["status"] == "use_original_recall"
    set_owner("fiction-10", "agt-peer", actor="test", db_path=gateway.db_path)
    with pytest.raises(SummaryError, match="unavailable"):
        trial.current(gateway, case)
    with pytest.raises(SummaryError, match="unavailable"):
        room.prepare_joined(gateway, source.with_name("denied"), source, [3, 11])


def test_joined_window_keeps_whole_source_character_limit(pilot):
    from scripts import summary_room_trial as room

    gateway, pilot_dir, scope = pilot
    for position in (5, 6):
        add_row(pilot_dir.parent / "source #.sqlite3", position, "x" * 4200)
    source = pilot_dir.parent / "rooms" / "long"
    baseline = room.prepare(gateway, source, scope["source"], scope["room"])
    starts = [job["start"] for job in baseline["jobs"]]
    assert len(starts) == 2
    joined = source.with_name("too-long")
    with pytest.raises(SummaryError, match="whole_window_exceeds_trial_budget"):
        room.prepare_joined(gateway, joined, source, starts)
    assert not joined.exists() and not room.window_dir(joined, starts[0]).exists()


def test_room_audit_can_recheck_the_target_of_an_older_correction(pilot):
    from scripts import summary_room_trial as room

    gateway, pilot_dir, scope = pilot
    db = pilot_dir.parent / "source #.sqlite3"
    add_row(db, 5, "我以为画架是小柏订的。")
    add_row(db, 6, "刚才说反了，是阿榛订的。")
    directory = pilot_dir.parent / "rooms" / "old-links"
    plan = room.prepare(gateway, directory, scope["source"], scope["room"])
    case = room.window_dir(directory, 3)
    window = trial.current(gateway, case)
    answer = draft(None)
    correction = draft(None)["events"][0]
    correction.update(event_id="e2", topic="更正订画架的人")
    correction["facts"][0].update(
        text="据更正，画架是阿榛订的。", statement_role="correction", evidence_ids=["s3", "s4"],
        event={"status": "happened", "occurred_at_ref": None},
        supersedes={"text": "先前以为小柏订了画架。", "evidence_ids": ["s3"]})
    answer["events"].append(correction)
    answer["relations"] = [{"kind": "corrects", "from_event": "e2", "to_event": "e1", "evidence_ids": ["s3", "s4"]}]
    trial.submit(case, window[0], window=trial.fingerprint(window[0]), provider="human", model="fixture", answer=answer)
    report = room.audit_room(gateway, directory, plan)
    row = trial._read(directory / report["file"])["first_drafts"][0]
    assert row["state"] == "ready_for_source_review" and report["correction_targets_to_review"] == 1
    assert row["correction_targets_to_review"][0]["to_event"] == "e1"
    assert not (case / "review.json").exists()
    earlier_facts = answer["events"][0]["facts"]
    earlier_facts.append({**earlier_facts[0], "text": "先前以为小柏订了画架。", "evidence_ids": ["s3"],
                          "event": {"status": "not_applicable"}})
    assert not trial.correction_target_findings(answer, window[2]["catalog"])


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
