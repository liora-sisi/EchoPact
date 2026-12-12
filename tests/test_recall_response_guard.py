"""A later response can invalidate an otherwise exact conversational hit."""
import pytest

from backend.mcp.active_dialogue import ActiveDialogue
from backend.mcp.delivery import DeliveryScope
from backend.mcp.everyday_recall import EverydayRecall, _read, _result
from backend.memory.identity import register_agent, set_owner
from scripts.pickup_handoff_demo import archive
from test_active_dialogue import prepare
from test_everyday_recall import Search, verdict
from test_speaker_trace import gateway, line


TOPIC = "海风画册的封面换成浅蓝色"
PROMPT = f"我又想起{TOPIC}了。"
CHANGE = "哈哈，不是浅蓝色，是深绿色。"


def _row(pos, text, phase=""):
    row = line(pos, "assistant" if phase else "user", text)
    row.update(source_kind="chatgpt-official-export-v1", source_ref=f"synthetic://phase={phase}")
    return row


def _host(tmp_path, rows, hit):
    g = gateway(tmp_path, rows)
    return ActiveDialogue(EverydayRecall(g, search=Search(g, rows[hit]["record_id"])), rehearsal=True)


def _held(host, prompt):
    result = prepare(host, 1, prompt)
    assert not result["quotes"] and "receipt" not in result
    follow = prepare(host, 2, "就那个呀")
    assert not follow["quotes"] and "receipt" not in follow
    return result


def test_user_withdraws_own_decision_after_an_acknowledgement(tmp_path):
    rows = [_row(0, f"我决定{TOPIC}。"), _row(1, "好的。", "final_answer"),
            _row(2, f"我收回刚才那句“{TOPIC}”。")]
    _held(_host(tmp_path, rows, 0), f"我又想起我决定{TOPIC}了。")


def test_user_corrects_own_words_after_an_acknowledgement(tmp_path):
    rows = [_row(0, f"之前{TOPIC}了。"), _row(1, "好的。", "final_answer"), _row(2, CHANGE)]
    host = _host(tmp_path, rows, 0)
    result = _held(host, PROMPT)
    assert [host.reader.gateway.expand(p["expand"])["content"] for p in result["reading_candidates"]] == [
        rows[0]["content"], CHANGE]


@pytest.mark.parametrize("withdrawal", ["我收回刚才那句话，封面还没换。", "我刚才说错了。"])
def test_plain_statement_can_be_retracted_without_repeating_it(tmp_path, withdrawal):
    rows = [_row(0, f"之前{TOPIC}了。"), _row(1, "好的。", "final_answer"), _row(2, withdrawal)]
    host = _host(tmp_path, rows, 0)
    for prompt in (PROMPT, QUESTION):
        host.reset()
        result = _held(host, prompt)
        assert withdrawal not in str(result)
        links = result["reading_candidates"]
        assert links[0]["expand"]["record_id"] == rows[0]["record_id"]
        point = links[0].get("possible_correction") or links[-1]["expand"]
        assert host.reader.gateway.expand(point)["content"] == withdrawal


@pytest.mark.parametrize("unrelated", ["我收回刚才那句“另一本画册的封面换成白色”。",
                                        "我撤回对「白色画纸」的同意。", "我撤回对‘白色画纸’的同意。"])
def test_quoted_target_outweighs_adjacency(tmp_path, unrelated):
    rows = [_row(0, f"我决定{TOPIC}。"), _row(1, "好的。", "final_answer"), _row(2, unrelated)]
    host = _host(tmp_path, rows, 0)
    result = prepare(host, 1, f"我又想起我决定{TOPIC}了。")
    assert [q["text"] for q in result["quotes"]] == [rows[0]["content"]]
    assert unrelated not in str(result)
    host.reset()
    link, = _held(host, QUESTION)["reading_candidates"]
    assert "possible_correction" not in link


def test_a_specific_replacement_does_not_drag_an_unrelated_topic_along(tmp_path):
    rows = [_row(0, f"之前{TOPIC}了。"), _row(1, "好的。", "final_answer"),
            _row(2, "我先去一趟超市。"), _row(3, CHANGE)]
    host = _host(tmp_path, rows, 0)
    result = _held(host, PROMPT)
    assert [p["expand"]["record_id"] for p in result["reading_candidates"]] == [
        rows[i]["record_id"] for i in (0, 3)]
    host.reset()
    link, = _held(host, QUESTION)["reading_candidates"]
    assert link["possible_correction"]["record_id"] == rows[3]["record_id"]


@pytest.mark.parametrize("first", ["user", "assistant"])
def test_a_direct_response_can_object_to_the_other_speaker(tmp_path, first):
    second = "assistant" if first == "user" else "user"
    rows = [_row(0, f"之前{TOPIC}了。", "final_answer" if first == "assistant" else ""),
            _row(1, CHANGE, "final_answer" if second == "assistant" else "")]
    host = _host(tmp_path, rows, 0)
    result = _held(host, QUESTION)
    link, = result["reading_candidates"]
    assert link["possible_correction"]["record_id"] == rows[1]["record_id"]
    host.reset()
    _held(host, PROMPT)


def test_a_bare_objection_does_not_confirm_the_previous_answer(tmp_path):
    rows = [_row(0, f"之前{TOPIC}了。", "final_answer"), _row(1, "不对，你记反了。")]
    _held(_host(tmp_path, rows, 0), PROMPT)


def test_a_quote_in_the_next_sentence_does_not_change_the_withdrawal_target(tmp_path):
    rows = [_row(0, f"之前{TOPIC}了。"), _row(1, "好的。", "final_answer"),
            _row(2, "我收回刚才那句话。应该说“还没换”。")]
    _held(_host(tmp_path, rows, 0), PROMPT)


def test_correction_added_after_preview_invalidates_the_receipt(tmp_path):
    rows = [_row(0, f"之前{TOPIC}了。"), _row(1, "好的。", "final_answer")]
    g = gateway(tmp_path, rows)
    delivery = DeliveryScope.bind(g, room="A", branch="one", sources=[(rows[0]["source_kind"], "A", "main")])
    host = ActiveDialogue(EverydayRecall(g, search=Search(g, rows[0]["record_id"]), delivery=delivery))
    receipt = prepare(host, 1, PROMPT)["receipt"]
    target = dict(room="A", branch="one", turn=1)
    assert host.confirm_target(receipt, **target)
    archive(tmp_path, g.db_path, [_row(2, CHANGE)])
    assert not host.confirm_target(receipt, **target)
    assert not host.finish(receipt, delivered=True)
    assert not prepare(host, 2, "就那个呀")["quotes"]


def test_a_review_cannot_approve_a_newly_obsolete_chosen_quote(tmp_path):
    rows = [_row(0, f"之前{TOPIC}了。"), _row(1, "好的。", "final_answer")]
    g = gateway(tmp_path, rows)
    reviews = []

    def review(request):
        reviews.append(request)
        archive(tmp_path, g.db_path, [_row(2, CHANGE)])
        return verdict(TOPIC, "answers")

    reader = EverydayRecall(g, search=Search(g, rows[0]["record_id"]), reviewer=review)
    result = _held(ActiveDialogue(reader, rehearsal=True), PROMPT)
    assert len(reviews) == 1 and CHANGE not in str(reviews)
    assert "reading_candidates" not in result


@pytest.mark.parametrize("change", ["intact", "reversed", "clipped", "different_digest", "wrong_speaker"])
def test_recognize_a_complete_correction_only_in_verified_order(tmp_path, change):
    rows = [_row(0, f"之前{TOPIC}了。"), _row(1, "好的。", "final_answer"), _row(2, CHANGE)]
    g = gateway(tmp_path, rows)
    reader = EverydayRecall(g, search=Search(g, rows[0]["record_id"], rows[2]["record_id"]))
    quotes = [_read(g, p) for p in reader.search.points]
    if change == "reversed":
        quotes.reverse()
    if change == "clipped":
        quotes[1]["excerpt"] = True
    if change == "different_digest":
        quotes[1]["expand"]["expected_content_sha256"] = "0" * 64
    if change == "wrong_speaker":
        quotes[1]["role"] = "assistant"
    result = reader._check_replies(_result("reviewed_mention", quotes))
    assert bool(result["quotes"]) == (change == "intact")


def _split(parts):
    rows = [_row(0, "你自己决定吧。"), _row(1, f"之前{TOPIC}了。", "final_answer")]
    rows.extend(_row(i + 2, f"正在核实第{i + 1}页。", "commentary") for i in range(parts))
    rows.append(_row(len(rows), "好的。", "final_answer"))
    return rows


def test_long_answer_cannot_hide_a_matching_correction(tmp_path):
    rows = _split(10)
    rows.append(_row(len(rows), CHANGE))
    _held(_host(tmp_path, rows, 1), PROMPT)


def test_only_one_branch_continues_with_a_correction(tmp_path):
    rows = _split(1)
    for i, row in enumerate(rows):
        row["branch_memberships"].append(dict(branch_id="alternate", position=i))
    rows.append(_row(len(rows), CHANGE))
    result = _held(_host(tmp_path, rows, 1), PROMPT)
    assert CHANGE not in str(result) and rows[-1]["record_id"] not in str(result)


QUESTION = "我记得海风画册的封面，是不是换成浅蓝色了？"


@pytest.mark.parametrize("hit", [0, 1])
def test_constrained_reading_reopens_a_correction_beyond_the_answer(tmp_path, hit):
    rows = (_split(13) if hit else
            [_row(0, f"之前{TOPIC}了。"), _row(1, "我记下了。", "final_answer")])
    rows.append(_row(len(rows), CHANGE))
    host = _host(tmp_path, rows, hit)
    link, = _held(host, QUESTION)["reading_candidates"]
    assert link["expand"]["record_id"] == rows[hit]["record_id"]
    assert "preview" not in link and CHANGE not in str(link)
    assert host.reader.gateway.expand(link["possible_correction"])["content"] == CHANGE


def test_scoped_question_can_locate_the_proposal_assent_and_withdrawal_together(tmp_path, monkeypatch):
    from test_speaker_trace import exchange
    rows = exchange()
    host = _host(tmp_path, rows, 3)
    result = _held(host, QUESTION)
    links = result["reading_candidates"]
    assert [p["expand"]["record_id"] for p in links] == [rows[i]["record_id"] for i in (3, 7, 8)]
    assert all(p["group_rank"] == 1 and p["via"] == "check_reply" and "preview" not in p for p in links)
    assert not any(row["content"] in str(result) for row in rows)
    monkeypatch.setattr("backend.mcp.everyday_recall._fits_brief", lambda p: len(p["reading_candidates"]) < 3)
    host.reset()
    assert not _held(host, QUESTION).get("reading_candidates")


@pytest.mark.parametrize("kind", ["unrelated", "retelling", "hidden", "gap", "branch"])
def test_only_an_accessible_same_path_objection_can_be_attached(tmp_path, kind):
    rows = [_row(0, f"之前{TOPIC}了。"), _row(1, "知道了。", "final_answer")]
    if kind == "branch":
        for pos, row in enumerate(rows):
            row["branch_memberships"].append(dict(branch_id="other", position=pos))
    correction = {"unrelated": "不是米白色，是橙色。", "retelling": "她说过“不是浅蓝色，是深绿色”。"}.get(kind, CHANGE)
    rows.append(_row(3 if kind == "gap" else 2, correction))
    host = _host(tmp_path, rows, 0)
    if kind == "hidden":
        db = host.reader.gateway.db_path
        register_agent("agt-peer", "peer", actor="test", db_path=db)
        set_owner(rows[2]["record_id"], "agt-peer", actor="test", db_path=db)
    result = prepare(host, 1, PROMPT)
    assert bool(result["quotes"]) == (kind in ("unrelated", "retelling"))
    assert ("receipt" in result) == bool(result["quotes"])
    if kind in ("hidden", "gap", "branch"):
        assert rows[2]["record_id"] not in str(result)
        host.reset()
        read = _held(host, QUESTION)
        assert rows[2]["record_id"] not in str(read)
        assert all(c["response_unverified"] and "preview" not in c for c in read.get("reading_candidates", ()))
    assert correction not in str(result)


@pytest.mark.parametrize("client", ["reviewer", "host"])
def test_retracted_statement_never_enters_an_external_lane(tmp_path, client):
    rows = [_row(0, f"我决定{TOPIC}。"), _row(1, "好的。", "final_answer"),
            _row(2, f"我收回刚才那句“{TOPIC}”。")]
    g = gateway(tmp_path, rows)
    delivery = (DeliveryScope.bind(g, room="A", branch="one",
                                   sources=[(rows[0]["source_kind"], "A", "main")]) if client == "host" else None)
    reviewer = (lambda _: pytest.fail("a withdrawn line reached review")) if client == "reviewer" else None
    reader = EverydayRecall(g, search=Search(g, rows[0]["record_id"]), reviewer=reviewer, delivery=delivery)
    result = _held(ActiveDialogue(reader, rehearsal=delivery is None), f"我又想起我决定{TOPIC}了。")
    assert not result.get("reading_candidates") and not any(r["content"] in str(result) for r in rows)


@pytest.mark.parametrize("hit", [0, 1], ids=["user", "long_answer"])
def test_unchanged_words_remain_available_after_delivery(tmp_path, hit):
    rows = _split(10) if hit else [_row(0, f"之前{TOPIC}了。"), _row(1, "好的。", "final_answer")]
    rows.append(_row(len(rows), "晚安啦。"))
    host = _host(tmp_path, rows, hit)
    offer = prepare(host, 1, PROMPT)
    assert [q["text"] for q in offer["quotes"]] == [rows[hit]["content"]]
    assert host.finish(offer["receipt"], delivered=True)
    assert prepare(host, 2, "就那个呀")["quotes"] == offer["quotes"]
