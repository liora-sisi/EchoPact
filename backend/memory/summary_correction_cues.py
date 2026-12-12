"""Find places to reread in a single verified dialogue, without asserting a correction."""
from __future__ import annotations

from collections import Counter, deque
import re

from .quote_window import body_start, quote_start, starts_correction
from .reviewed_topics import _cues


WIDTH = 240
HISTORY = 192
MAX_EXTRA = 2
MAX_ANCHORS = 12
CLARIFY = re.compile(
    r"(?:我|你|刚才|刚刚|这里|前面)(?:刚才|刚刚|好像|可能|又|自己|给)?"
    r"(?:记错|说错|写错|打错|看错|听错|弄错|搞错|认错|理解错|说反|弄反|搞反|口误|收回)"
    r"|(?:更正|纠正|改口)(?:一下|刚才|前面)|(?:原来|刚才|前面)说的.{0,12}不对"
    r"|(?:正式|在此|现在|重新)(?:更正|纠正|改口|撤回)|(?:更正|纠正|改口)[：:]"
    r"|(?:刚才|刚刚|前面|之前)(?:我|就是|是|那句|那段|还|的){0,3}话(?:还)?没说完")
# Restrict conversational replacements to user speech. Ordinary contrasts in
# a long assistant answer would otherwise swamp the review queue.
REPLACE = re.compile(
    r"(?<!是)(?:不是|并非|不叫)(?P<old>[^，,。！？!?；;\n]{1,20}?)"
    r"(?:[，,。；;\s]+(?:其实|应该|实际|它|那|这|那个|这个|而|才|原来){0,2}|而|那个|这个|我说的)"
    r"(?:是|叫)(?!不|吗|么)")
INLINE = re.compile(
    r"(?:[啊哦噢呃诶哎嗯][，,。\s]*(?:其实是|应该是|说错了|不对[，,。]|我说错了|准确地说)"
    r"|[。！？!，,；;]\s*(?:不对[，,。]|说错了[，,。]|我说错了|更正一下|准确地说[，,：:]))")
# A spoken restart needs material on both sides. For a change of impression,
# center the preview on the reveal, not the start of the mistaken impression.
SPOKEN_TURN = re.compile(
    r"(?<=[，,；;\s])(?P<restart>[哦噢啊][，, ]?呸)[，,；;\s]+"
    r"|我(?:还|本来|原本|一直)?以为[\u3400-\u9fffA-Za-z0-9][^。！？!?\n]{0,35}?"
    r"(?P<reveal>结果(?:却|竟然)?是|原来是|其实是)")
QUOTED = re.compile(r'[“「‘"]([^“”「」‘’"\n]{2,24})[”」’"]')
LITERAL = re.compile(r"`([^`\n]{1,20})`")
COUNT = re.compile(r"([1-9一二三四五六七八九])([个件本张只把次枚条台辆份]?)([\u3400-\u9fff]{1,6})")


def reply_replaces_preview(preview, reply):
    """A possible objection to the displayed words, never a decision about truth."""
    start = body_start(reply)
    opening = reply[start:start + 120]
    match = REPLACE.search(opening)
    if not match or any(c in opening[:match.start()] for c in '“「‘"《'):
        return False
    old = match["old"].strip()
    new = opening[match.end():].lstrip()
    return (len(old) >= 2 and old in preview and bool(new) and new[0].isalnum()
            and not new.startswith(("因为", "为了", "由于", "不是", "什么")))


def excerpt_start(length, focus):
    return max(0, min(focus - WIDTH // 2, length - WIDTH))


def locate(text, role):
    """Return a cue offset, an optional within-message boundary and a replaced phrase."""
    start = body_start(text)
    repair = INLINE.search(text, start)
    split = repair.start() if repair and text[start:repair.start()].strip() else None
    contrast = REPLACE.search(text, start) if role == "user" else None
    explicit = CLARIFY.search(text, start)
    cue = explicit or contrast or repair
    focus = cue.start() if cue else (start if starts_correction(text) else None)
    if role == "user" and cue is None and focus is None:
        for turn in SPOKEN_TURN.finditer(text, start):
            boundary = turn.start("reveal" if turn["reveal"] else "restart")
            if (text[start:boundary].strip(" \r\n\t，,；;")
                    and text[turn.end():].lstrip()[:1].isalnum()):
                return boundary, boundary, ""
    return focus, split, contrast["old"].strip() if contrast else ""


def _anchors(text, focus, replaced):
    """Only quoted or explicitly displaced wording can trigger a longer lookup."""
    plain = {m[1] for m in QUOTED.finditer(text) if abs(m.start() - focus) <= 48}
    if replaced:
        plain.add(replaced)
    for value in sorted(plain):
        if count := COUNT.fullmatch(value):
            # "三本书" and "3本书" can lead to the same source. Keep the
            # original offsets, and never match the end of a larger number.
            digit, unit, noun = count.groups()
            n = int(digit) if digit.isascii() else "零一二三四五六七八九".index(digit)
            yield re.compile(r"(?<![0-9零一二三四五六七八九十百千万])"
                             + f"[{n}{'零一二三四五六七八九'[n]}]" + (unit + "?" if unit else "") + noun)
        elif len(value) >= 2:
            yield re.compile(re.escape(value))
    # Formatting corrections can quote a sequence of symbols as one literal
    # where the earlier message demonstrated each symbol separately.
    for value in sorted({m[1] for m in LITERAL.finditer(text) if abs(m.start() - focus) <= WIDTH // 2}):
        if len(value) >= 2:
            yield re.compile(re.escape(value))
        if len(value) >= 2 and not any(c.isalnum() and c.isascii() for c in value):
            for glyph in sorted(set(value)):
                if not glyph.isspace() and not "\u3400" <= glyph <= "\u9fff":
                    yield re.compile(re.escape("`" + glyph + "`"))


class DialogueHistory:
    """Keep at most HISTORY verified messages in memory. Never serialize their text."""

    def __init__(self):
        self.rows = deque()
        self.frequency = Counter()

    def add(self, pos, text):
        if len(self.rows) == HISTORY:
            _, _, words = self.rows.popleft()
            self.frequency.subtract(words)
            for word in words:
                if not self.frequency[word]:
                    del self.frequency[word]
        words = _cues(text[body_start(text):])
        self.rows.append((pos, text, words))
        self.frequency.update(words)

    def find(self, text, focus, replaced, excluded):
        needles = {pattern.pattern: pattern for pattern in _anchors(text, focus, replaced)}
        if not needles or len(needles) > MAX_ANCHORS:
            return []
        words = _cues(text[body_start(text):])
        candidates = []
        for pos, prior, other in self.rows:
            if pos in excluded:
                continue
            start = body_start(prior)
            hits = [m.start() for pattern in needles.values() if (m := pattern.search(prior, start))]
            if not hits:
                continue
            shared = words & other
            # A single common word is not enough to revive older dialogue.
            distinct = sum(1 / self.frequency[w] for w in sorted(shared) if self.frequency[w] <= 8)
            if len(hits) < 2 and (len(shared) < 2 or distinct < 0.5):
                continue
            candidates.append((len(hits), distinct, pos, excerpt_start(len(prior), min(hits))))
        return [dict(position=p, offset=offset) for _, _, p, offset in sorted(candidates, reverse=True)[:MAX_EXTRA]]

    def alternatives(self, text, earlier, offsets):
        """Offer a second pointer on demand, without moving the primary excerpt."""
        words = _cues(text[body_start(text):])
        alternatives = {}
        for pos, prior, other in reversed(self.rows):
            if pos not in earlier or len(prior) <= WIDTH:
                continue
            overlap = words & other
            if len(overlap) < 2:
                continue
            extra = quote_start(prior, overlap, WIDTH)
            if abs(extra - offsets.get(str(pos), 0)) >= WIDTH // 5:
                alternatives[str(pos)] = extra
        return alternatives
