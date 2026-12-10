"""Writer projection, exact local evidence and complete folded turns."""
import json

import pytest

from backend.memory import linked_reply, summary_window_trial as trial
from backend.memory.caretaker_summary import SummaryError
from scripts import summary_backlog as backlog, summary_batch as batch, summary_room_trial as room
from test_summary_export_delta import ROOM, official
from test_summary_turn_packing import archive, BRANCH, ROOM as EXHIBIT, SOURCE


MASKED = trial.sparse.MASKED


def test_mask_before_chunking_and_replay_after_freeze(tmp_path):
    link = "https://example.org/read_(1)?when=2040-04-03&token=" + "z" * 275
    text = "翻书。" * 76 + f"[目录]({link})后来改成2040年4月8日去。邮箱 a.b+7@example.net 账号 @alpha_9。"
    gateway = official(tmp_path, "a", [text])
    base = tmp_path / "rooms"
    with trial.room_snapshot(gateway) as view:
        tree = backlog.branch._tree(view, ROOM)
        assert batch.hold_reference(view, tree.paths[tree.current][0], trial.sparse.SPEAKER)
    report = backlog.whole_room(gateway, base, ROOM, edition=MASKED)
    assert report["selection"]["records"] == 1 and not report["held"]
    stamp = report["batch"]
    backlog.whole_room(gateway, base, ROOM, edition=MASKED, expected_batch=stamp)
    info, plans = batch._preflight(gateway, base, stamp, for_run=True)
    case = room.window_dir(base / info["segments"][0]["trial"], 0)
    manifest, source, prepared = trial.current(gateway, case)
    assert source[0]["content"] == text and manifest["edition"] == MASKED
    assert room._job(manifest, prepared) == plans[0]["jobs"][0]
    payload = room.single._request(prepared, room.PROVIDER, room.MODEL)
    wire = json.dumps(payload, ensure_ascii=False)
    for secret in ("2040-04-03", "example.", "zzzz", "alpha_9", "a.b+7", "https://"):
        assert secret not in wire
    data = json.loads(payload["messages"][1]["content"])
    spans = data["records"][0]["spans"]
    assert [s["text"] for s in spans if "id" not in s] == ["〔网址已隐藏〕", "〔邮箱已隐藏〕", "〔账号已隐藏〕"]
    assert "后来改成2040年4月8日去" in wire and data["date_catalog"]
    for entry in prepared["catalog"].values():
        assert text[entry["start"]:entry["end"]] == entry["quote"]
        assert "已隐藏" not in entry["quote"]
    assert any(e["start"] == text.index(")后来") for e in prepared["catalog"].values())


@pytest.mark.parametrize("reference", [
    "file://secret", "libfile_123", "13800138000", "ftp://example.net/a", "a@",
    "[失效](https://example.org", "mailto:a@example.net?body=sensitive", "https://example.net，后来改了。",
])
def test_unresolved_references_stay_local(tmp_path, reference):
    gateway = official(tmp_path, "a", ["把这一段留好。" + reference])
    with trial.room_snapshot(gateway) as view:
        tree = backlog.branch._tree(view, ROOM)
        assert batch.hold_reference(view, tree.paths[tree.current][0], MASKED)
        selector = dict(room=ROOM, branch=tree.current, source=SOURCE, start=0, count=1)
        with pytest.raises(SummaryError, match="private_reference"):
            trial.load_window(gateway, selector, edition=MASKED, snapshot=view)


@pytest.mark.parametrize("tail,complete", [("r", True), ("rr", True), ("fr", False), ("r", False)])
def test_only_pure_timers_can_follow_the_last_answer(tmp_path, tail, complete):
    pattern = "u" + "fa" * 5 + tail
    overrides = {i: "思考了2秒" for i, kind in enumerate(pattern) if kind == "r"}
    if not complete and tail == "r":
        overrides[len(pattern)-1] += "，不过我还有一句。"
    gateway = archive(tmp_path, pattern, overrides=overrides)
    sel = dict(room=EXHIBIT, branch=BRANCH, source=SOURCE, start=0, count=len(pattern))
    with pytest.raises(SummaryError, match="extended_window_must_finish_reply"):
        trial.load_window(gateway, sel, edition=trial.sparse.SPEAKER)
    with trial.room_snapshot(gateway) as view:
        entry = dict(room=EXHIBIT, history=dict(pending=len(pattern)))
        staged = backlog._select(view, [(entry, None, set())], len(pattern), ("history",), edition=MASKED)
        anchor = backlog.branch._tree(view, EXHIBIT).paths[BRANCH][1]
        digest = view.conn.execute("SELECT content_sha256 FROM records_v1 WHERE id=?", (anchor["id"],)).fetchone()[0]
        point = dict(record_id=anchor["record_id"], expected_content_sha256=digest)
    turns = linked_reply.read_turn(gateway, point, branch=BRANCH)
    assert len(turns) == len(pattern) and ("ending" not in turns[-1]) == complete
    if complete:
        assert [j["count"] for p, _ in staged for j in p["jobs"]] == [len(pattern)]
        assert trial.load_window(gateway, sel, edition=MASKED)[1][-1]["content"] == "思考了2秒"
    else:
        assert not staged and len(entry["exceptions"]) == len(pattern)
