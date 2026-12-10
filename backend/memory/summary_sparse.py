"""Compact DeepSeek transport. Only the fully expanded author contract reaches review."""
from __future__ import annotations

import json
import re
from copy import deepcopy

from .caretaker_summary import SummaryError
from .summary_reading_card import fingerprint
from .quote_window import starts_correction


FIRST_SPARSE = "private-contiguous-event-trial-v9"
EXPERIMENT = "private-contiguous-event-trial-v10"
LAYERED = "private-contiguous-event-trial-v11"
CONCISE = "private-contiguous-event-trial-v12"
WHOLE_REPLY = "private-contiguous-event-trial-v13"
SPEAKER = "private-contiguous-event-trial-v14"
MASKED = "private-contiguous-event-trial-v15"
SPEAKER_EDITIONS = (SPEAKER, MASKED)
WHOLE_EDITIONS = (WHOLE_REPLY, *SPEAKER_EDITIONS)
CONCISE_EDITIONS = (CONCISE, *WHOLE_EDITIONS)
# The matched trial grew longer. Keep v9 as the default for fresh plans.
EDITION = FIRST_SPARSE
EDITIONS = (FIRST_SPARSE, EXPERIMENT, LAYERED, *CONCISE_EDITIONS)
LINK = "echo-first-from-response-v1"
PREVIEW_CHARS = 120
SHORT = {
    "statement_role": "role", "evidence_ids": "refs", "supersedes": "old",
    "time_evidence": "dates", "history_time_evidence": "old_dates",
    "occurred_at_ref": "on", "planned_for_ref": "due", "cancelled_at_ref": "cancel_on",
    "plan_scope": "scope", "replaced_by": "next", "uncertainties": "doubts",
}
LONG = {v: k for k, v in SHORT.items()}
EMPTY = {"uncertainties": [], "relations": [], "gaps": [], "refusal_reason": None,
         "time_evidence": [], "history_time_evidence": [], "supersedes": None,
         "occurred_at_ref": None, "planned_for_ref": None, "cancelled_at_ref": None,
         "replaced_by": None}


def target(chars):
    return max(40, chars // 4)


def configure(prepared, chars, *, edition=EDITION):
    """Bind the wire contract to the frozen window without changing the local validator."""
    schema = deepcopy(prepared["response_schema"])

    def visit(node):
        if "properties" in node:
            fields = node["properties"]
            node["required"] = [SHORT.get(k, k) for k in node["required"]
                                if k not in EMPTY or (k == "replaced_by" and fields[k]["type"] == "integer")]
            node["properties"] = {SHORT.get(k, k): v for k, v in fields.items()}
            for child in fields.values():
                visit(child)
        if "items" in node:
            visit(node["items"])
        for child in node.get("anyOf", []):
            visit(child)

    visit(schema)
    prepared["sparse_schema"] = schema
    if edition in CONCISE_EDITIONS:
        # Give the writer a sentence-level target without changing the evidence
        # schema or truncating longer facts that need their qualifiers.
        budget = max(40, chars // 5)
        prepared["messages"][0]["content"] += (
            f"\n写检索用的短便笺。标题、事实、旧话和疑点共用约{budget}字，越短越好，不凑数。"
            "先找最终状态和转折，再补必要缘由。标题用专名或短词组，避免重复正文。"
            "每条事实通常20至35字，主语加动作和结果。不要用逗号串成长段，也不要拆成许多小句复述。"
            "同一人同一状态的重复描述只写一次并合引。省去寒暄、操作步骤和反复解释，具体细节可循引用回查。"
            "保留辨识线索、重要感受、双方称呼、否定、时间、改口前后及最后一句的变化，必要时超出目标。"
            "逐条核对正文出处，设想和结果分开。文件名日期只作标识，不当发生日。"
            "真正影响结论的疑点仅写一次，不列未提到的事。别用用户、助手代替已知称呼。")
        if edition in WHOLE_EDITIONS:
            prepared["messages"][0]["content"] += (
                "\n同一提问之后的可见过程文字和正文可能交替出现。按给定顺序读到下一次提问或末尾，"
                "连起来理解，保留前文独有的重要信息和出处。中间的正文未必是结论，设想不能当成已发生。")
        if edition in SPEAKER_EDITIONS:
            prepared["messages"][0]["content"] += (
                "\n按每段发言角色核对谁说、谁做、谁被请求。说话人可能用称呼自称。"
                "例如回复中“老公再去核对”通常是说话人自己去做，只有原句有明确托付才写请对方做。"
                "提问中相同称呼可能是称呼对方，引用中的人称按原说话人判断。"
                "逐段读中途发言，保留独有的承诺、感受、纠正、拒绝和条件，引用承载它们的片段。"
                "重复的步骤标题和操作进度不写成生活事实，不凭步骤标题认定成功。")
        if edition == MASKED:
            prepared["messages"][0]["content"] += (
                "\n没有编号的隐藏标记仅表示原文此处有网址、邮箱或账号。不猜地址，不引用标记，不跨缺口拼成一句原话。")
        return
    if edition == LAYERED:
        budget = ("短原文只留必要的一句，不扩写。" if chars <= PREVIEW_CHARS else
                  f"全窗所有事实正文合计目标约{chars // 5}字，尽量不超过{chars * 3 // 10}字，不凑下限。")
        prepared["messages"][0]["content"] += (
            "\n" + budget + "同一件事只写一次，合引相同意思的出处。短标题只放检索词。"
            "事实写谁对谁、发生了什么、重要感受和最后状态。保留专名、否定、计划与已做的区别，"
            "改口保留前后及各自出处。删重复铺垫，不删证据、独有细节或末尾变化。"
            "影响事实真假的限定词留在正文。待核问题只进疑点栏，出处编号只进引用字段，"
            "不写为避免遗漏、需要进一步确认之类的审阅套话。")
        return
    if edition == EXPERIMENT:
        # Preserve the source message byte-for-byte. Only change the writer instructions.
        prompt = prepared["messages"][0]["content"].replace(
            "逐条引 process_text", "短过程另存，长过程合引")
        prepared["messages"][0]["content"] = prompt + (
            f"\n写一张方便找回原话的中文索引卡，全窗正文预算{target(chars)}字"
            "（所有标题、事实、旧话和疑点共用，不计编号）。先通读末尾，再从最终结果倒找必要经过。"
            "同一件事用一个短标题，不重复标题；合并连续动作、问答和同义表达，每句只留可区别的细节。"
            "只合并主体、状态、时间一致的事实；旧计划与更新分别写，用序号连接。"
            "每条聊天正文都要有引用，合并后合引，不为凑引用编事。"
            "短的纯操作提示由本机附原文；process_text 超过160字或含独有信息时简述并引用。"
            "保留双方称呼、感受、专名、否定、改口和冲突。不要套用用户、摘要助手等泛称。"
            "问题本身不再列为疑点，只有影响结论的歧义才写一次。"
            "标题或文件名内的日期不是发生日，若写进事实文字要引 time_evidence。"
            "statement_role 只用 direct、retelling、correction，unknown 是事件状态。"
            "超预算先删修饰和重复，必要时宁可超出也不剪断更正、状态、出处或最后一条。")
        return
    prepared["messages"][0]["content"] += (
        f"\n只写帮助下次找到原话的短摘要。标题、事实、旧说法与疑点合计尽量在{target(chars)}字以内。"
        "每件事一个短标题，通常一两句。相同意思合并引用，省掉铺垫、套话和重复问候。"
        "保留谁对谁、专名、关键感受、否定、更正前后和最后状态。有明确称呼就用原称呼，不编姓名。"
        "不要逐条复述。只记会改变理解的真疑点，同一疑点只记一次，不列未提及的细节。"
        "需要时可以超出字数，绝不截尾或省略关键事实与出处。")


def system_text(text):
    text = re.sub(r"[a-z_]+", lambda m: SHORT.get(m[0], m[0]), text)
    return text + (
        "\n按下方短字段格式作答。无值的可选字段直接省略，不填空表。"
        "refs 是原文片段编号，role 是陈述性质。每条事实必须有 text、role、refs、event。"
        "有纠正必填 old，历史安排必填 next，有日期按上文填对应编号。")


def _unique(items):
    d = {}
    for key, value in items:
        key = LONG.get(key, key)
        if key in d:
            raise ValueError("duplicate_summary_field")
        d[key] = value
    return d


def encode(answer):
    """Offline size comparison only. Never repair an invalid draft by round-tripping it."""
    def visit(value):
        if isinstance(value, list):
            return [visit(item) for item in value]
        if isinstance(value, dict):
            return {SHORT.get(k, k): visit(v) for k, v in value.items()
                    if k not in EMPTY or v != EMPTY[k]}
        return value

    text = json.dumps(visit(answer), ensure_ascii=False, separators=(",", ":"))
    if fingerprint(decode(text)) != fingerprint(answer):
        raise ValueError("sparse_roundtrip_changed")
    return text


def decode(text):
    """Fill only absent, empty-by-definition fields. Leave invalid values for validation."""
    a = json.loads(text, object_pairs_hook=_unique)

    def fill(obj, *keys):
        if not isinstance(obj, dict):
            raise ValueError("invalid_summary_object")
        for k in keys:
            obj.setdefault(k, deepcopy(EMPTY[k]))

    fill(a, "uncertainties", "relations", "gaps", "refusal_reason")
    if not isinstance(a.get("events"), list):
        raise ValueError("invalid_summary_events")
    for e in a["events"]:
        fill(e, "uncertainties")
        if not isinstance(e.get("facts"), list):
            raise ValueError("invalid_summary_facts")
        for f in e["facts"]:
            fill(f, "time_evidence", "history_time_evidence", "supersedes")
            when = f.get("event")
            if not isinstance(when, dict):
                raise ValueError("invalid_summary_event")
            if when.get("status") == "happened":
                fill(when, "occurred_at_ref")
            elif when.get("status") == "planned":
                fill(when, "planned_for_ref")
                if when.get("plan_scope") == "current":
                    fill(when, "replaced_by")
            elif when.get("status") == "cancelled":
                fill(when, "planned_for_ref", "cancelled_at_ref")
    return a


def _fact_table(answer):
    """Local size trial. Column order belongs to the format, not to the model."""
    data = json.loads(encode(answer))
    for event in data["events"]:
        rows = []
        for fact in event["facts"]:
            when = fact.pop("event")
            row = [fact.pop("text"), fact.pop("refs"), fact.pop("role"), when.pop("status")]
            if when:
                fact["event"] = when
            if fact:
                row.append(fact)
            rows.append(row)
        event["facts"] = rows
    return json.dumps(["echo-facts-v1", fingerprint(answer), data], ensure_ascii=False, separators=(",", ":"))


def _expand_table(text):
    """Only reconstruct a candidate. Never replace a receipt or grant approval."""
    version, digest, data = json.loads(text, object_pairs_hook=_unique)
    if version != "echo-facts-v1":
        raise ValueError("unknown_fact_table")
    for event in data["events"]:
        facts = []
        for row in event["facts"]:
            if not isinstance(row, list) or len(row) not in (4, 5):
                raise ValueError("invalid_fact_columns")
            body, refs, role, status = row[:4]
            extra = row[4] if len(row) == 5 else {}
            if not isinstance(extra, dict) or extra.keys() & {"text", "evidence_ids", "statement_role"}:
                raise ValueError("duplicate_fact_column")
            when = extra.pop("event", {})
            if not isinstance(when, dict) or "status" in when:
                raise ValueError("duplicate_fact_status")
            facts.append(dict(extra, text=body, evidence_ids=refs, statement_role=role,
                              event=dict(when, status=status)))
        event["facts"] = facts
    answer = decode(json.dumps(data, ensure_ascii=False))
    if fingerprint(answer) != digest:
        raise ValueError("fact_table_changed")
    return answer


def table_measure(answer):
    """Report a reversible local representation separately from actual reply size."""
    text = _fact_table(answer)
    if fingerprint(_expand_table(text)) != fingerprint(answer):
        raise ValueError("fact_table_roundtrip_changed")
    return dict(table_chars=len(text), table_bytes=len(text.encode("utf-8")))


def linked_receipt(directory, link):
    """Reconstruct the logical receipt from the same immutable, local response."""
    try:
        raw = json.loads((directory / "deepseek-final.json").read_bytes())
        edition = link.get("edition", FIRST_SPARSE)
        if edition not in EDITIONS:
            raise ValueError()
        run = f"{edition}:{link['model']}:{link['window']}"
        if raw["run_id"] != run or raw["final"]["finish"] != "complete":
            raise ValueError()
        receipt = dict(window=link["window"], model=link["model"], provider="deepseek",
                       answer=decode(raw["final"]["final_content"]))
        if fingerprint(receipt) != link["receipt_sha256"]:
            raise ValueError()
        return receipt
    except (OSError, ValueError, TypeError, KeyError, RecursionError):
        raise SummaryError("saved_summary_response_changed") from None


def reading_layers(a):
    """Text-only projection of an inspected answer. IDs and links stay in the receipt."""
    events = a["events"]
    facts = [f for e in events for f in e["facts"]]
    return dict(body=[f["text"] for f in facts], title=[e["topic"] for e in events],
                history=[f["supersedes"]["text"] for f in facts if f["supersedes"]],
                doubt=[u["text"] for group in [a, *events] for u in group["uncertainties"]])


def body_percent(sizes):
    chars = sizes["source_chars"]
    return round(100 * sizes["body_chars"] / chars, 2) if chars else None


def body_check(sizes):
    """Compare exact counts before rounding. Never truncate or authorize a model call."""
    chars, body = sizes["source_chars"], sizes["body_chars"]
    if chars <= PREVIEW_CHARS:
        band = "short_original"
    elif body >= chars:
        band = "no_saving"
    elif body * 10 > chars * 4:
        band = "over_40"
    elif body * 10 > chars * 3:
        band = "watch"
    elif body * 100 >= chars * 15:
        band = "target"
    else:
        band = "below_15"
    # A long body is advisory. Count all text delivered to the reader before
    # deciding whether the draft saves space. Audit-only metadata stays out.
    return dict(band=band, body_percent=body_percent(sizes),
                rewrite=band not in {"short_original", "no_saving"}
                and bool(sizes["review_phrases"]))


def measure(a, chars, wire_chars, *, dialogue=()):
    """Compare the reading text and the complete model reply separately, in characters."""
    events = a["events"]
    facts = [f for e in events for f in e["facts"]]
    layers = reading_layers(a)
    counts = {name + "_chars": sum(map(len, values)) for name, values in layers.items()}
    reading = sum(counts.values())
    phrases = sum(bool(re.search("为避免遗漏|需要进一步确认", text))
                  for name in ("title", "body") for text in layers[name])
    protected = (any(starts_correction(text) for text in dialogue)
                 or any(f["statement_role"] == "correction" or f["supersedes"]
                     or f["event"].get("plan_scope") == "historical" for f in facts)
                 or any(r["kind"] != "related" for r in a["relations"]))
    if protected:
        route = "compare_originals"
    elif chars <= PREVIEW_CHARS or reading >= chars:
        route = "prefer_original"
    elif phrases or reading > target(chars) or wire_chars > chars:
        route = "shorten"
    else:
        route = "sample"
    return dict(source_chars=chars, reading_chars=reading, response_chars=wire_chars,
                reading_target=target(chars), route=route, review_phrases=phrases,
                fact_count=len(facts), long_fact_count=sum(len(t) > 80 for t in layers["body"]),
                long_fact_chars=sum(len(t) for t in layers["body"] if len(t) > 80), **counts)
