"""Exercise the index using synthetic records; fake scores test wiring, not quality."""
from contextlib import closing
import json
import sqlite3

import pytest

from backend.memory import semantic_incremental as inc
from backend.memory import semantic_shadow as core
from backend.memory.identity import set_agent_enabled
from scripts import semantic_incremental as cli
from test_semantic_shadow import FakeEncoder, corpus
from test_summary_export_delta import official


class Counting(FakeEncoder):
    def __init__(self):
        self.calls = []

    def documents(self, texts):
        self.calls.append(list(texts))
        return super().documents(texts)


def test_checkpoint_resumes_without_reencoding_or_exposing_a_partial_index(tmp_path):
    db, target, enc = corpus(tmp_path), tmp_path / "vectors", Counting()
    original = core.file_digest(db)
    first = inc.build(db, "owner", target, enc, batch_size=1, max_batches=1)
    assert inc.status(target) == inc.counts(first) == dict(
        records=1, chunks=1, encoded=1, reused=0, complete=False, total=2)
    args = {"query": "撸串吃的啥", "limit": 1}
    runner = core.HybridGateway(db, "owner", target, enc)
    result = runner.recall(args)
    assert result.pop("semantic_shadow")["status"] == "index_unavailable_original_only"
    assert result == runner.gateway.recall(args)
    done = inc.build(db, "owner", target, enc)
    assert done["complete"] and done["records"] == done["total"] == 2
    assert inc.build(db, "owner", target, enc) == done
    assert enc.calls == [["烧烤店吃了羊肉串。"], ["阳台种了薄荷。"]]
    assert core.file_digest(db) == original
    assert "烧烤".encode() not in target.read_bytes()
    hit = runner.recall(args)
    assert hit["semantic_shadow"]["status"] == "hybrid_candidates_only"
    assert hit["memories"][0]["record_id"] == "r0"


def test_replacement_export_uses_fresh_occurrences_and_only_encodes_changed_text(tmp_path):
    old = official(tmp_path, "a", ["周五取书。", "旧版。", "这句后来移走。"])
    new = official(tmp_path, "b", ["周五取书。", "改成周六。", "周五取书。", "已经取了。"])
    a, b, enc = tmp_path / "one", tmp_path / "two", Counting()
    inc.build(old.db_path, old.agent_id, a, enc)
    before = core.file_digest(a)
    enc.calls.clear()
    state = inc.build(new.db_path, new.agent_id, b, enc, previous=a, batch_size=2)
    assert core.file_digest(a) == before and enc.calls == [["改成周六。"], ["已经取了。"]]
    assert (state["records"], state["chunks"], state["reused"], state["encoded"]) == (4, 4, 1, 2)
    hits = core.semantic_candidates(new.db_path, new.agent_id, b, enc, "借书", 10)
    assert [r["record"]["content"] for r in hits] == ["周五取书。", "改成周六。", "周五取书。", "已经取了。"]
    assert [r["record"]["memberships"][0]["position"] for r in hits] == list(range(4))
    assert all(r["record"]["memberships"][0]["branch_id"].endswith("b" * 24) for r in hits)
    with pytest.raises(inc.Error, match="mismatch"):
        inc.build(new.db_path, new.agent_id, a, enc)
    assert core.file_digest(a) == before


def test_cross_room_reuse_keeps_both_sources(tmp_path):
    gateway = official(tmp_path, "a", ["碰巧一样。"] * 2, edit={"conversation_id": "chatgpt-official:another"})
    enc, path = Counting(), tmp_path / "index"
    result = inc.build(gateway.db_path, gateway.agent_id, path, enc)
    assert result["encoded"] == 1 and result["records"] == 2
    hits = core.semantic_candidates(gateway.db_path, gateway.agent_id, path, enc, "一样", 2)
    assert len({r["record"]["conversation_id"] for r in hits}) == 2


def test_checkpoint_can_donate_verified_values_but_not_source_or_visibility(tmp_path):
    old = official(tmp_path, "a", ["周五。", "周六。", "周日。"])
    new = official(tmp_path, "b", ["周五。", "周六。", "周日。"], edit={"source_kind": "synthetic"})
    a, b, enc = tmp_path / "one", tmp_path / "two", Counting()
    assert not inc.build(old.db_path, old.agent_id, a, enc, batch_size=2, max_batches=1)["complete"]
    enc.calls.clear()
    result = inc.build(new.db_path, new.agent_id, b, enc, previous=a)
    assert result["reused"] == 1 and enc.calls == [["周五。", "周日。"]]
    assert inc.status(a)["records"] == 2 and not inc.status(a)["complete"]
    with closing(sqlite3.connect(a)) as conn:
        conn.execute("UPDATE vectors SET checksum=zeroblob(32)")
        conn.commit()
    with pytest.raises(inc.Error, match="invalid_previous_vector"):
        inc.build(new.db_path, new.agent_id, tmp_path / "bad", enc, previous=a)
    assert inc.status(tmp_path / "bad")["records"] == 0


def test_change_while_encoding_rolls_back_even_last_batch(tmp_path):
    db, target, enc = corpus(tmp_path), tmp_path / "vectors", Counting()

    def changed(texts):
        set_agent_enabled("outsider", False, actor="test", db_path=str(db))
        return FakeEncoder().documents(texts)

    enc.documents = changed
    with pytest.raises(inc.Error, match="source_changed_during_build"):
        inc.build(db, "owner", target, enc)
    assert inc.status(target)["records"] == 0 and not inc.status(target)["complete"]
    with pytest.raises(inc.Error, match="mismatch"):
        inc.build(db, "owner", target, FakeEncoder())


def test_empty_visibility_is_not_filled_from_other_identity(tmp_path):
    db, target, enc = corpus(tmp_path), tmp_path / "vectors", Counting()
    state = inc.build(db, "outsider", target, enc)
    assert state["complete"] and not state["records"] and not enc.calls
    assert core.semantic_candidates(db, "outsider", target, enc, "撸串", 2) == []


def test_a_second_builder_cannot_overwrite_a_later_checkpoint(tmp_path):
    db, target, enc = corpus(tmp_path), tmp_path / "vectors", Counting()

    def another_builder(_):
        inc.build(db, "owner", target, enc)

    with pytest.raises(inc.Error, match="checkpoint_advanced"):
        inc.build(db, "owner", target, enc, batch_size=1, progress=another_builder)
    assert inc.status(target)["complete"] and inc.status(target)["records"] == 2
    assert len(enc.calls) == 2


def test_more_than_legacy_limit_no_sampling_and_tail_is_queryable(tmp_path):
    messages = [f"片段 {i}" for i in range(5000)] + ["天气晴。" * 1400 + "烧烤。"]
    gateway = official(tmp_path, "a", messages)
    enc, path = Counting(), tmp_path / "index"
    result = inc.build(gateway.db_path, gateway.agent_id, path, enc, batch_size=512)
    assert result["complete"] and result["records"] == 5001 and result["chunks"] > 5001
    assert max(map(len, enc.calls)) <= inc.ENCODE_BATCH
    hits = core.semantic_candidates(gateway.db_path, gateway.agent_id, path, enc, "撸串", 1)
    assert hits[0]["record"]["record_id"] == "record-5000"
    assert hits[0]["spans"][0]["end"] == len(messages[-1])


def test_failure_in_middle_of_batch_rolls_back_every_table(tmp_path):
    gateway = official(tmp_path, "a", [f"第 {i} 行" for i in range(68)])
    enc, path = Counting(), tmp_path / "index"
    inc.build(gateway.db_path, gateway.agent_id, path, enc, batch_size=2, max_batches=1)
    before = inc.status(path)

    class Broken(Counting):
        def documents(self, texts):
            if self.calls:
                raise RuntimeError("power cut")
            return super().documents(texts)

    with pytest.raises(RuntimeError, match="power cut"):
        inc.build(gateway.db_path, gateway.agent_id, path, Broken())
    assert inc.status(path) == before
    done = inc.build(gateway.db_path, gateway.agent_id, path, enc)
    assert done["complete"] and done["encoded"] == 68
    assert len([t for group in enc.calls for t in group]) == 68


def test_cannot_cross_identity_recipe_or_mutate_an_unrelated_destination(tmp_path):
    db, target, enc = corpus(tmp_path), tmp_path / "vectors", Counting()
    inc.build(db, "owner", target, enc)
    for conflict in (db, target):
        with pytest.raises(inc.Error, match="destination"):
            inc.build(db, "owner", conflict, enc, previous=target)
    with pytest.raises(inc.Error, match="mismatch"):
        inc.build(db, "outsider", tmp_path / "new", enc, previous=target)
    assert not (tmp_path / "new").exists()
    with pytest.raises(inc.Error, match="mismatch"):
        core.semantic_candidates(db, "outsider", target, enc, "烧烤", 1)
    enc.max_tokens -= 1
    with pytest.raises(inc.Error, match="mismatch"):
        inc.build(db, "owner", target, enc)
    with pytest.raises(inc.Error, match="mismatch"):
        inc.build(db, "owner", tmp_path / "new", enc, previous=target)
    other = tmp_path / "other"
    with closing(sqlite3.connect(other)) as conn:
        conn.execute("CREATE TABLE keep(value)")
    before = core.file_digest(other)
    with pytest.raises(inc.Error, match="not_an_incremental"):
        inc.build(db, "owner", other, enc)
    assert core.file_digest(other) == before


@pytest.mark.parametrize("sql", [
    "UPDATE vectors SET value=zeroblob(8) WHERE id=1",
    "UPDATE occurrences SET spans='{}' WHERE row_id=1",
    "UPDATE occurrences SET spans=x'5b5b302c312c325d5d' WHERE row_id=1",
    "DELETE FROM occurrences WHERE row_id=2",
    "UPDATE build SET state='{}'",
])
def test_damaged_sidecar_falls_back_to_current_originals(tmp_path, sql):
    db, target, enc = corpus(tmp_path), tmp_path / "vectors", Counting()
    inc.build(db, "owner", target, enc)
    with closing(sqlite3.connect(target)) as conn:
        conn.execute(sql)
        conn.commit()
    runner = core.HybridGateway(db, "owner", target, enc)
    args = {"query": "撸串吃的啥", "limit": 2}
    result = runner.recall(args)
    assert result.pop("semantic_shadow")["status"] == "index_unavailable_original_only"
    assert result == runner.gateway.recall(args)


def test_mid_query_revocation_discards_even_cached_baseline(tmp_path):
    db, target, enc = corpus(tmp_path), tmp_path / "vectors", Counting()
    inc.build(db, "owner", target, enc)
    runner = core.HybridGateway(db, "owner", target, enc)

    def revoke(query):
        set_agent_enabled("owner", False, actor="test", db_path=str(db))
        return FakeEncoder().query(query)

    enc.query = revoke
    with pytest.raises(ValueError):
        runner.recall({"query": "撸串吃的啥", "limit": 2})


def test_command_resumes_and_status_needs_no_source_or_encoder(tmp_path, monkeypatch, capsys):
    db, target = corpus(tmp_path), tmp_path / "index"
    monkeypatch.setenv("ECHO_PACT_MCP_AGENT_ID", "owner")
    monkeypatch.setenv("ECHO_PACT_MCP_DB_PATH", str(db))
    monkeypatch.setattr(cli, "LocalEncoder", lambda _: Counting())
    args = ["--index", str(target), "--model-directory", "fake", "--batch-size", "1", "--max-batches", "1"]
    assert cli.main(args) == 0 and not inc.status(target)["complete"]
    assert cli.main(args) == 0 and inc.status(target)["complete"]
    monkeypatch.delenv("ECHO_PACT_MCP_DB_PATH")
    assert "烧烤" not in capsys.readouterr().out
    assert cli.main(["--index", str(target), "--status"]) == 0
    assert json.loads(capsys.readouterr().out) == inc.status(target)
    assert cli.main(["--index", "in-repo", "--status"]) == 1
