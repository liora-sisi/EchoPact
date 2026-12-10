"""Conservative source checks. A warning routes to originals, never rewrites a fact."""
from __future__ import annotations

import re


_REQUEST = re.compile(r"(?:请|拜托|委托|嘱咐|要求|让)(?:了)?(?:对方|你|她|他|老公|老婆|[A-Za-z]{2,})")
_SELF = re.compile(r"(?:^|[。！？；，\n])\s*(我|老公|老婆)(?:自己|再|来|先|会|负责|这就|打算|去|马上)"
                   r"([^，。！？；\n]{2,72})(?=[，。！；\n]|$)")
_PERSONAL = re.compile(r"(?:我|你|咱们|老公|老婆).{0,12}(?:答应|想你|爱你|舍不得|担心|害怕|难过|不愿|不想|不要|不许|决定|改成|说错|记错|取消|负责|来做)"
                       r"|(?:改口|更正一下|更正[：:,，]|说反了|不对[，,。]|其实是|还没定|先别|只有.{1,20}才)")


def _possible_transfer(text, sources):
    if not _REQUEST.search(text) or any(_REQUEST.search(span["quote"]) for span in sources):
        return False
    # A second clause can assign a different task back to the speaker.
    actions = []
    for m in _REQUEST.finditer(text):
        action = re.split(r"[,，。；;！!？?\n]", text[m.end():], maxsplit=1)[0]
        # 让 can describe an effect, and a shared object later in a clause
        # does not identify the action. Require a direct instruction here.
        if m[0].startswith("让") and not re.match(r"(?:先|再|去|来|负责|帮忙|亲自|代为)", action):
            continue
        actions.append((m[0], action))
    for span in sources:
        for who, phrase in _SELF.findall(span["quote"]):
            # A term of address in a question can be a request to the listener.
            if who != "我" and (span["speaker"], who) not in {("assistant", "老公"), ("user", "老婆")}:
                continue
            if re.search(r"请|让|叫|托|转告|问你", phrase):
                continue
            for request, action in actions:
                width = 4 if request.startswith("让") else 3
                if who not in request and any(phrase[i:i+width] in action for i in range(len(phrase) - width + 1)):
                    return True
    return False


def warnings(answer, records, catalog, process_kind):
    """Check the cited spans themselves, before any local process-note supplements."""
    roles = {r["record_id"]: r["role"] for r in records}
    cited = set()
    issues = []
    for event in answer["events"]:
        for number, fact in enumerate(event["facts"], 1):
            spans = [catalog[sid] for sid in fact["evidence_ids"]]
            cited.update(span["record_id"] for span in spans)
            if _possible_transfer(fact["text"], [dict(s, speaker=roles[s["record_id"]]) for s in spans]):
                issues.append(dict(code="possible_actor_transfer", item_id=f"{event['event_id']}.f{number}"))
    for row in records:
        if (row["record_id"] not in cited and process_kind(row) == "process_text"
                and _PERSONAL.search(row["content"])):
            issues.append(dict(code="uncited_personal_aside", record_id=row["record_id"]))
    return issues
