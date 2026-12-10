"""Fictional Chengdu day, including the two fractional midnight edges."""
import json

import pytest

from backend.mcp.recall_packets import _fits_brief
from backend.mcp.readonly_server import ReadonlyGateway
from backend.memory.event_timeline import query_uses_relative_time, resolve_query_calendar_scope
from backend.memory.identity import register_agent, set_owner
from backend.memory.records_v1 import import_record_package
from test_adaptive_recall import OWNER, _record


NOW = "2026-12-10T20:21:00+08:00"


@pytest.fixture
def gateway(tmp_path):
    rows = [
        _record("first", "昨天下雨了。", "2026-12-02T16:00:00.111Z"),
        _record("noon", "明天去取画册。", "2026-12-03T04:00:00Z"),
        _record("night", "说错了，改到下周。", "2026-12-03T15:59:59.999999Z"),
        _record("next", "隔天的东西不该混进来。", "2026-12-03T16:00:00.111Z"),
        _record("prev", "上一天的东西不该混进来。", "2026-12-02T15:59:59.999999Z"),
    ]
    for i in range(12):
        rows.append(dict(_record(f"am{i}", f"清晨第{i}段" + "长话" * 180,
                                 f"2026-12-03T00:{i:02}:00Z"), conversation_id=f"room-{i}"))
    db = str(tmp_path / "test.db")
    package = tmp_path / "day.json"
    package.write_text(json.dumps({"schema_version":"echo-pact-records-v1","records":rows}), "utf8")
    register_agent(OWNER, "demo", actor="test", db_path=db)
    import_record_package(str(package), db_path=db, owner_agent_id=OWNER, actor="test")
    return ReadonlyGateway(db, OWNER)


@pytest.mark.parametrize("query", ["三号那天我们在干嘛？", "诶，3号那天，我们在干嘛呀？",
                                   "本月三号我们都做了些什么", "2026年12月3日我们在干嘛？"])
@pytest.mark.parametrize("detail", ["full", "brief"])
def test_day_spreads_before_limiting(gateway, query, detail):
    p = gateway.recall(dict(query=query, as_of=NOW, limit=5, detail=detail))
    assert p["recall_mode"] == "sqlite_calendar_scope_overview"
    day = p["day_overview"]
    assert day["date"] == "2026-12-03" and not day["exhaustive"]
    assert day["month_inferred"] == ("月" not in query)
    assert list(day["periods"]) == ["凌晨", "上午", "下午", "晚上"]
    assert len(p["memories"]) == 5
    for period, rid, hint in [("凌晨","first","回顾"), ("下午","noon","计划"), ("晚上","night","更正")]:
        node, = day["periods"][period]
        assert p["memories"][node["memory"]-1]["record_id"] == rid
        assert hint in "".join(node["check"])
    assert not {"prev", "next"} & {m["record_id"] for m in p["memories"]}
    if detail == "brief":
        assert _fits_brief(p)


@pytest.mark.parametrize("q", ["三号房后来怎么样了", "三号线那天我们在干嘛", "三号那天的票",
                               "三号那天我们在干嘛还记得房号吗", "1，2号那天我们在干嘛"])
def test_do_not_treat_names_and_numbers_as_days(q):
    assert not query_uses_relative_time(q)


@pytest.mark.parametrize("q", ["三十二号那天我们在干嘛", "十一号那天我们在干嘛", "上个月31号我们聊了什么"])
def test_uncertain_day_does_not_guess_or_do_lexical_search(gateway, q):
    p = gateway.recall(dict(query=q, as_of=NOW, detail="brief"))
    assert not p["memories"] and "day_overview" not in p
    assert p["query_clarification"]["status"] == "required"


def test_previous_month_and_clock_boundary():
    q = "上个月三十一号我们做了什么"
    assert query_uses_relative_time(q)
    assert resolve_query_calendar_scope(q, "2026-12-31T16:00:00Z", "test")["resolved_on"] == "2026-12-31"
    assert resolve_query_calendar_scope("三号我们聊了什么", None, None)["status"].startswith("unresolved")


def test_small_budget_and_archive_cutoff(gateway):
    p = gateway.recall(dict(query="三号那天我们在干嘛", as_of=NOW, detail="brief", limit=2))
    assert len(p["day_overview"]["periods"]) == 2
    p = gateway.recall(dict(query="五号那天我们在干嘛", as_of=NOW, detail="brief"))
    assert not p["memories"] and "day_overview" not in p
    assert p["temporal_coverage"]["date_source"] == "reference_month"


def test_partial_last_day_and_no_room_or_range_confusion(gateway):
    p = gateway.recall(dict(query="我们四号那天做了什么来着？", as_of=NOW, detail="brief"))
    assert p["day_overview"]["latest_visible_message_local"].startswith("2026-12-04T00:00:00")
    assert list(p["day_overview"]["periods"]) == ["凌晨"]
    assert [m["record_id"] for m in p["memories"]] == ["next"]
    for q in ("上个月我们在干嘛", "三号房那天我们在干嘛", "12月3号的画册放在哪里"):
        assert "day_overview" not in gateway.recall(dict(query=q, as_of=NOW, detail="brief"))


def test_hidden_period_cannot_claim_a_slot_or_appear_in_the_outline(gateway):
    register_agent("other-agent", "other", actor="test", db_path=gateway.db_path)
    set_owner("noon", "other-agent", actor="test", db_path=gateway.db_path)
    p = gateway.recall(dict(query="三号那天我们在干嘛", as_of=NOW, detail="brief", limit=4))
    assert set(p["day_overview"]["periods"]) == {"凌晨", "上午", "晚上"}
    assert len(p["memories"]) == 4
    assert "明天去取画册" not in json.dumps(p, ensure_ascii=False)
