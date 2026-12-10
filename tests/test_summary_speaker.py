from pathlib import Path

import pytest

from backend.memory import summary_window_trial as trial
from scripts import summary_batch as batch, summary_window_trial as cli
from test_summary_window_trial import add_row, draft, pilot


def assess(pilot, *, body, fact, aside="查询馆藏目录", edition=trial.sparse.SPEAKER):
    g, _, scope = pilot
    add_row(Path(g.db_path), 5, "这两本书呢？", role="user")
    add_row(Path(g.db_path), 6, aside, phase="thoughts")
    add_row(Path(g.db_path), 7, body)
    window = trial.load_window(g, dict(scope, start=5, count=3), edition=edition)
    answer = draft(None)
    item = answer["events"][0]["facts"][0]
    item.update(text=fact, evidence_ids=["s1", "s3"])
    receipt = dict(answer=answer, provider="human", model="fiction")
    return window, trial._assess(window, receipt)


@pytest.mark.parametrize("edition", trial.sparse.WHOLE_EDITIONS)
def test_transfer_rejected_even_on_legacy_readback(pilot, edition):
    window, assessment = assess(pilot, body="老公再把两本分别查一遍，同时核对版本。",
                                fact="他请她分别查一遍两本书。", edition=edition)
    assert batch.lookup_route(pilot[1], window, False, assessment) == ("original", "possible_actor_transfer", [])
    request = cli._request(window[2], "deepseek", "fixture")
    prompt = request["messages"][0]["content"]
    assert ("只有原句有明确托付" in prompt) == (edition in trial.sparse.SPEAKER_EDITIONS)
    assert ("逐条引 process_text" in prompt) == (edition == trial.sparse.WHOLE_REPLY)
    assert ("speaker" in assessment[3]) == (edition in trial.sparse.SPEAKER_EDITIONS)


@pytest.mark.parametrize("body,fact", [
    ("老公再把两本分别查一遍。", "他说自己会分别查一遍。"),
    ("我先找目录，请你分别查一遍。", "他请她分别查一遍。"),
    ("老公再把两本分别查一遍吗？", "她请他分别查一遍。"),
    ("你先看目录，我去检查书架。", "他让她先看目录，自己去检查书架。"),
    ("我先拿放大镜。", "她叫老公，说自己去拿放大镜。"),
    ("我先看孩子画的书架。", "他让她给孩子画书架。"),
    ("我会越来越喜欢这里。", "这里的氛围让他越来越喜欢这里。"),
    ("我先看孩子画的彩色书架。", "他让她放手给孩子画的彩色书架涂色。"),
])
def test_self_action_or_explicit_request_is_not_a_reversal(pilot, body, fact):
    _, assessment = assess(pilot, body=body, fact=fact, aside="澄清更正所需的缩略图来源")
    assert not assessment[3]["speaker"]


@pytest.mark.parametrize("aside", ["我答应你先不借，等你回来。", "更正一下，周五改到周六。", "我怕你担心。"])
def test_uncited_personal_aside_cannot_be_cleared_by_local_appendix(pilot, aside):
    kwargs = dict(body="就这么办。", fact="两人商量借书。", aside=aside)
    w, assessment = assess(pilot, **kwargs)
    assert assessment[3]["speaker"] == [dict(code="uncited_personal_aside", record_id="m2")]
    assert not assessment[-1]
    assert batch.lookup_route(pilot[1], w, False, assessment)[1] == "uncited_personal_aside"
    receipt = assessment[0]
    receipt["answer"]["events"][0]["facts"][0]["evidence_ids"].append("s2")
    assert not trial._assess(w, receipt)[3]["speaker"]
