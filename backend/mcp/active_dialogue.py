"""One serial host conversation. Only host-confirmed evidence enters cooldown."""
from __future__ import annotations

from secrets import token_hex


COOLDOWN_TURNS = 6
_FOLLOWUPS = {"resume_original", "resume_reviewed_topic", "previous_reviewed_topic"}


def _evidence(quotes):
    # Same record may contain distinct events. Keep the span, and never suppress
    # an updated group just because one of its earlier statements was delivered.
    return frozenset((p["record_id"], p["expected_content_sha256"], p["offset"], p["length"])
                     for p in (q["expand"] for q in quotes))


class ActiveDialogue:
    """Own an EverydayRecall exclusively. No database writes or cross-session state."""

    def __init__(self, reader):
        self.reader = reader
        self.reset()

    def reset(self):
        self.reader.clear()
        self._scope = self._pending = self._last_turn = None
        self._recent = {}

    def finish(self, receipt, *, delivered):
        """Accept a single matching receipt. A late response cannot acknowledge a new turn."""
        if (not self._pending or type(receipt) is not str or type(delivered) is not bool
                or receipt != self._pending[0]):
            return False
        _, evidence = self._pending
        self._pending = None
        if delivered:
            self._recent[evidence] = self._last_turn
        else:
            self.reader.clear()
        return True

    def prepare(self, text, *, room, branch, turn, ask=False, limit=5):
        """Advance once per utterance. New input abandons any unconfirmed offer."""
        if (not all(isinstance(x, str) and x.strip() for x in (room, branch, text))
                or type(turn) is not int or turn < 0 or type(ask) is not bool):
            raise ValueError("invalid dialogue turn")
        g = self.reader.gateway
        scope = (room, branch, g.agent_id, g.db_path, g.reviewed_topic_index)
        if self._scope != scope:
            self.reset()
            self._scope = scope
        if self._last_turn is not None and turn < self._last_turn:
            raise ValueError("out-of-order turn")
        if self._pending:
            self.finish(self._pending[0], delivered=False)
        if self._last_turn is not None and turn != self._last_turn + 1:
            self.reader.clear()
        self._last_turn = turn
        self._recent = {key: when for key, when in self._recent.items() if turn - when <= COOLDOWN_TURNS}
        if ask:
            return self.reader.ask(text, room=room, branch=branch, turn=turn, limit=limit)
        result = self.reader.turn(text, room=room, branch=branch, turn=turn, suppress_repeat=False)
        if not result["quotes"]:
            return result
        evidence = _evidence(result["quotes"])
        if evidence in self._recent and result["reason"] not in _FOLLOWUPS:
            result["audit"].update(reason_for_hold="already_delivered", via=result["reason"],
                                   turns_since_delivery=turn - self._recent[evidence])
            result.update(reason="quiet", quotes=[])
            return result
        receipt = token_hex(16)
        self._pending = receipt, evidence
        result["receipt"] = receipt
        return result
