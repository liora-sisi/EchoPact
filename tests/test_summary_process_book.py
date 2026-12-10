import json
import sqlite3
from contextlib import closing

import pytest

from backend.memory import summary_window_trial as trial
from backend.memory import summary_finder as lookup
from backend.memory.caretaker_summary import SummaryError
from backend.memory.identity import set_owner
from scripts import summary_process_book as book, summary_batch as batch, summary_backlog as backlog
from scripts import summary_finder as finder, summary_room_trial as room
from test_summary_export_delta import ROOM, official
from test_summary_window_trial import draft


@pytest.fixture
def private(tmp_path, monkeypatch):
    monkeypatch.setattr(book.single, "PRIVATE_ROOT", tmp_path)
    monkeypatch.setattr(book.single.transport.exam, "PRIVATE_ROOT", tmp_path)
    return tmp_path


def test_book_keeps_whole_original_once_across_branches_and_checks_authority(private):
    text = "还没决定。" * 120 + "蓝莓花店有新想法。"
    g = official(private, "a", [text, "正文一", "正文二"], paths=[[0, 1], [0, 2]],
                 edit=dict(role="assistant", source_ref="fixture://a/0?phase=thoughts"))
    expected = dict(records=1, chars=len(text), thoughts=1)
    assert book.build(g) == book.build(g) == expected
    _, _, target = book._location(g)
    with closing(book._open(target)) as db:
        assert db.execute("SELECT body FROM entries").fetchall() == [(text,)]
        assert db.execute("SELECT count(*) FROM positions").fetchone()[0] == 2
    hit, = book.search(g, "蓝莓花店", room=ROOM, branch="chatgpt_official_0current_" + "a" * 23 + "0")
    assert hit["pointer"]["offset"] > 400 and hit["evidence"] == "process_only"
    assert g.expand(hit["pointer"])["content"] == "蓝莓花店"
    assert "蓝莓花店" in book.read_page(g, hit)["text"]
    first = book.read_page(g, hit, offset=0)
    last = book.read_page(g, hit, offset=first["next_offset"])
    assert first["text"] + last["text"] == text and last["next_offset"] is None
    pointed, blocked = book.locate(g, ["蓝莓花店有新想法", "昨天的蓝莓花店"], as_of="2040-04-10T00:00:00Z")
    assert g.expand(pointed)["content"] == "蓝莓花店有新想法" and blocked is None
    assert not book.search(g, "正文一") and not book.search(g, "蓝莓花店", room="elsewhere")
    set_owner("record-0", "agt-peer", actor="test", db_path=g.db_path)
    assert not book.build(g).get("records") and not book.search(g, "蓝莓花店")


def test_literal_tail_beats_repeated_prefix_but_does_not_choose_between_duplicates():
    q = "蓝莓花店有新想法"
    cues = [{"蓝莓", "花店", "想法"}]
    targets = lookup._process_targets([q], cues)
    hits = [{}]
    for rid, text in [("a", "蓝莓花店却在装修"), ("b", "别处" + q)]:
        lookup._index_original(text, dict(record_id=rid, sha256="a"*64), targets, cues, hits)
    assert lookup._process_pointer(q, hits[0])["record_id"] == "b"
    lookup._index_original(q, dict(record_id="c", sha256="c"*64), targets, cues, hits)
    assert lookup._process_pointer(q, hits[0]) is None


def test_lookup_does_not_promote_or_quote_a_whole_process_only_window(private):
    text = "我还记着蓝莓花店。" * 19
    g = official(private, "a", [text], edit=dict(role="assistant", source_ref="fixture://a/0?phase=thoughts"))
    cabinet = private / "real-summary-rooms"
    stamp = backlog.prepare(g, cabinet, limit=1, save=True)["batch"]
    result = finder.inspect(g, cabinet, stamp, ["蓝莓花店"])
    assert result["suggestions"] == [None] and result["checked"] == 0
    assert text not in str(result)
    assert g.expand(result["process_pointers"][0])["content"] == "蓝莓花店"


def test_book_preserves_existing_file_on_mismatch(private):
    g = official(private, "a", ["不能篡改"], edit=dict(role="assistant", source_ref="fixture://a/0?phase=thoughts"))
    book.build(g)
    path = book._location(g)[2]
    with closing(sqlite3.connect(path)) as db:
        db.execute("UPDATE entries SET body='替换内容'")
        db.commit()
    with pytest.raises(SummaryError):
        book.build(g)
    with pytest.raises(SummaryError):
        book.search(g, "替换内容")


@pytest.mark.parametrize("text,reason", [("思考了两秒", "display_only"), ("sk-" + "a" * 18, "private_hold")])
def test_book_does_not_copy_secrets_or_badges(private, text, reason):
    g = official(private, "a", [text], edit=dict(role="assistant", source_ref="fixture://a/0?phase=reasoning_recap"))
    assert book.build(g) == {reason: 1}
    assert text.encode() not in book._location(g)[2].read_bytes()


def split_case(tmp_path, *, phase="thoughts", short=False):
    text = "这次还没定。" * 35 + "蓝莓花店重新装修。"
    g = official(tmp_path, "a", [text, "上次的星河画展还去吗？" * (1 if short else 10), "改成去画画。"*5],
                 edit=dict(role="assistant", source_ref="fixture://a/0?phase=" + phase))
    cabinet = tmp_path / "real-summary-rooms"
    stamp = backlog.prepare(g, cabinet, limit=3, save=True)["batch"]
    info, (plan,) = batch._preflight(g, cabinet, stamp)
    case, window = room._current_job(g, cabinet / info["segments"][0]["trial"], plan, plan["jobs"][0])
    answer = draft(None)
    answer["events"][0]["facts"][0]["evidence_ids"] = [
        sid for sid, span in window[2]["catalog"].items() if span["record_id"] != "m1"]
    trial.submit(case, window[0], window=trial.fingerprint(window[0]), provider="human", model="test", answer=answer)
    trial._publish(case / "room-result.json", dict(window=trial.fingerprint(window[0]), state="requires_repair"))
    return g, cabinet, stamp, case, window, text


def test_split_report_has_full_reopenable_aside_and_body_but_no_approval(tmp_path):
    g, cabinet, stamp, case, window, text = split_case(tmp_path)
    before = (case / "first-answer.json").read_bytes()
    report = batch.finish(g, cabinet, stamp, replay=True)
    assert report["split_groups"] == 1 and report["records"] == {"candidate": 2, "process_original": 1}
    assert batch.finish(g, cabinet, stamp) == report
    assert (case / "first-answer.json").read_bytes() == before
    assert not trial.checked_answer(case, window)[-1] and not report["semantic_approval_granted"]
    row, = batch.original_from_report(g, cabinet, report["report"], 0, process=True)
    assert row["content"] == text
    path = cabinet / ("disposition-" + report["report"] + ".json")
    assert text not in path.read_text(encoding="utf-8")
    result = finder.inspect(g, cabinet, stamp, ["蓝莓花店", "星河画展"])
    assert result["split_groups"] == 1 and result["checked"] == 1
    assert result["suggestions"][0] is None and result["process_pointers"][1] is None
    assert g.expand(result["process_pointers"][0])["content"] == "蓝莓花店"
    altered = trial._read(path)
    altered["supplements"][0]["aliases"] = ["m2"]
    path.write_text(json.dumps(altered), encoding="utf-8")
    with pytest.raises(SummaryError):
        batch.original_from_report(g, cabinet, report["report"], 0, process=True)


@pytest.mark.parametrize("args", [{"short": True}, {"phase": "final_answer"}])
def test_body_gaps_or_short_body_still_fall_back(tmp_path, args):
    g, cabinet, stamp, *_ = split_case(tmp_path, **args)
    report = batch.finish(g, cabinet, stamp)
    assert report["records"] == {"original": 3} and not report.get("split_groups")
