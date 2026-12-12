"""Coverage, ranked hits and neighbouring text must use the same visible rows."""
from contextlib import closing
from dataclasses import replace

import pytest

from backend.mcp.everyday_recall import _specific_matches
from backend.memory.identity import grant_access, revoke_access, visible_coverage
from backend.memory.records_v1 import _connect_readonly, recall_records
from test_everyday_replay import later, load, row


PEER = "agt-peer"


def _stamp(second):
    return f"2040-04-08T05:00:{second:02d}Z" if second is not None else None


def _grant(db, *positions):
    for pos in positions:
        grant_access(f"new-{pos}", PEER, actor="test", db_path=db)


def _revoke(db, pos):
    rid = f"new-{pos}"
    with closing(_connect_readonly(db)) as conn:
        seq, = conn.execute(
            "SELECT v.event_seq FROM record_visibility_events v JOIN records_v1 r ON r.id=v.record_rowid "
            "WHERE r.record_id=? AND v.target_agent=? AND v.event_kind='grant'", (rid, PEER)
        ).fetchone()
    revoke_access(rid, PEER, seq, actor="test", db_path=db)


@pytest.fixture
def timeline(later):
    load(later, row(0, verified=True, source_cutoff_at=_stamp(4)),
         row(1, verified=True, source_cutoff_at=_stamp(9)),
         row(2, source="recent_patch", verified=True, source_cutoff_at=_stamp(15)),
         *(row(i, source="recent_patch") for i in (3, 4, 5, 10)),
         row(6, "普通未核记录"))
    return later.db_path


@pytest.mark.parametrize("visible,cutoff,latest,post,status", [
    ((), None, None, False, "no_visible_records"),
    ((6,), None, 6, False, "verified_cutoff_unknown"),
    ((2,), None, 2, False, "verified_cutoff_unknown"),
    ((3,), None, 3, True, "verified_cutoff_unknown"),
    ((0, 3), 4, 3, False, "outside_verified_cutoff"),
    ((0, 4, 6), 4, 6, False, "outside_verified_cutoff"),
    ((0, 4, 5, 6), 4, 6, True, "outside_verified_cutoff"),
    ((0, 1, 2, 5), 9, 5, False, "within_verified_cutoff"),
])
def test_patch_is_strictly_after_the_visible_verified_cutoff(timeline, visible, cutoff, latest, post, status):
    _grant(timeline, *visible)
    expected = dict(verified_knowledge_cutoff_at=_stamp(cutoff), latest_imported_record_at=_stamp(latest),
                    contains_post_cutoff_unverified_recent_patch=post)
    with closing(_connect_readonly(timeline)) as conn:
        assert visible_coverage(conn, PEER) == dict(expected, _visible_record_count=len(visible))
    # Even a query with no matching text reports the entire authorized time range.
    result = recall_records("虚构空查询", db_path=timeline, agent_id=PEER, as_of=_stamp(5), read_only=True)
    assert not result["memories"]
    assert result["coverage"] == dict(expected, requested_as_of=_stamp(5), coverage_status=status,
                                      coverage_gap=status != "within_verified_cutoff")


def test_revoking_cutoff_then_patch_changes_the_next_read(timeline):
    _grant(timeline, 0, 1, 5)
    with closing(_connect_readonly(timeline)) as conn:
        def state():
            result = visible_coverage(conn, PEER)
            return (result["verified_knowledge_cutoff_at"], result["latest_imported_record_at"],
                    result["contains_post_cutoff_unverified_recent_patch"])

        assert state() == (_stamp(9), _stamp(5), False)
        _revoke(timeline, 1)
        assert state() == (_stamp(4), _stamp(5), True)
        _revoke(timeline, 5)
        assert state() == (_stamp(4), _stamp(0), False)


@pytest.mark.parametrize("patch_after", [True, False])
def test_whole_and_fractional_seconds_use_chronological_order(later, patch_after):
    start = _stamp(4)
    after = start[:-1] + ".000001Z"
    patch, cutoff = (after, start) if patch_after else (start, after)
    load(later, row(0, clock=start, verified=True, source_cutoff_at=start),
         row(1, clock=after if not patch_after else start, verified=True, source_cutoff_at=cutoff),
         row(2, clock=patch, source="recent_patch"))
    result = recall_records("时间边界", db_path=later.db_path, agent_id=later.agent_id,
                            as_of=patch, read_only=True)
    coverage = result["coverage"]
    assert coverage["verified_knowledge_cutoff_at"] == cutoff
    assert coverage["latest_imported_record_at"] == after
    assert coverage["contains_post_cutoff_unverified_recent_patch"] is patch_after
    assert coverage["coverage_gap"] is patch_after


@pytest.mark.parametrize("query", ["青瓷封面", "青瓷"])
def test_half_open_intervals_and_tied_hits_use_exact_utc_instants(later, query):
    at = _stamp(4)
    after = at[:-1] + ".000001Z"
    load(later, row(0, "青瓷封面", clock=at), row(1, "青瓷封面", clock=after))

    def hits(start=None, end=None, *, overview=False, limit=2):
        packet = recall_records(query, db_path=later.db_path, agent_id=later.agent_id, limit=limit,
                                read_only=True, created_at_start=start, created_at_end_exclusive=end,
                                calendar_overview=overview)
        return [r["record_id"] for r in packet["memories"]]

    assert hits(at, after) == hits(end=after) == ["new-0"]
    assert hits("2040-04-08T13:00:04.000001+08:00", _stamp(5)) == ["new-1"]
    assert hits(after) == ["new-1"]
    assert hits(_stamp(3), _stamp(5), overview=True) == ["new-0", "new-1"]
    assert hits(limit=1) == ["new-1"]
    with pytest.raises(ValueError, match="earlier"):
        hits(after, at)


@pytest.mark.parametrize("query,mode", [("青瓷封面", "sqlite_fts5"), ("青瓷", "sqlite_like")])
def test_hidden_hits_cannot_displace_a_visible_hit_or_enter_its_context(later, query, mode):
    db = later.db_path
    load(later, row(0, "可见的前文。"), row(1, "青瓷封面" + "补充细节" * 20), row(2, "暂不公开的后文。"),
         *(row(i, "青瓷封面" * 10 + "仅限主人") for i in range(3, 11)))
    _grant(db, 0, 1)

    def search(agent):
        result = recall_records(query, limit=1, db_path=db, agent_id=agent, read_only=True)
        if result["memories"]:  # A miss can exhaust both paths and end on LIKE.
            assert result["recall_mode"].startswith(mode)
        return result["memories"]

    owner, = search(later.agent_id)
    assert "仅限主人" in owner["content"]
    hit, = search(PEER)
    assert hit["record_id"] == "new-1"
    assert [r["record_id"] for r in hit["conversation_context"]] == ["new-0"]
    _grant(db, 2)
    assert [r["record_id"] for r in search(PEER)[0]["conversation_context"]] == ["new-0", "new-2"]
    _revoke(db, 2)
    assert [r["record_id"] for r in search(PEER)[0]["conversation_context"]] == ["new-0"]
    _revoke(db, 1)
    assert not search(PEER)
    assert search(later.agent_id) == [owner]


def test_phrase_frequency_and_archive_size_follow_the_same_reader(later):
    db = later.db_path
    load(later, *(row(i, "青瓷封面" if i < 3 or i >= 9 else "普通装帧") for i in range(20)))
    _grant(db, *range(9))
    peer = replace(later, agent_id=PEER)
    matches = [(("青瓷封面",), "fixture")]

    def found(cap=None):
        return list(_specific_matches(peer, matches, max_records=cap))

    expected = [("fixture", "wording_match")]
    assert found() == found(3) == expected  # 3 visible hits in 9 visible records
    assert not found(2)
    _grant(db, 9)
    assert not found()  # 4 in 10
    _revoke(db, 9)
    assert found() == expected
    _revoke(db, 8)
    assert not found(3)  # 3 in 8, including all the same hits
