"""One serial host conversation. Only host-confirmed evidence enters cooldown."""
from __future__ import annotations

from copy import deepcopy
from secrets import token_hex
import sqlite3

from .speaker_trace import unresolved_reply


COOLDOWN_TURNS = 6
_FOLLOWUPS = {"resume_original", "resume_reviewed_topic", "previous_reviewed_topic"}


def _evidence(quotes):
    # Same record may contain distinct events. Keep the span, and never suppress
    # an updated group just because one of its earlier statements was delivered.
    return frozenset((p["record_id"], p["expected_content_sha256"], p["offset"], p["length"])
                     for p in (q["expand"] for q in quotes))


class ActiveDialogue:
    """Own an EverydayRecall exclusively. No database writes or cross-session state."""

    def __init__(self, reader, *, rehearsal=False):
        self.reader = reader
        self._binding = reader.delivery
        self._rehearsal = rehearsal is True and self._binding is None and not reader.story_turns
        self.reset()

    def reset(self):
        self.reader.clear()
        self._scope = self._pending = self._last_turn = None
        self._recent = {}

    def _bound(self, room, branch):
        return (self.reader.delivery == self._binding and (self._binding is not None or self._rehearsal)
                and self.reader.accepts(room, branch))

    def confirm_target(self, receipt, *, room, branch, turn):
        """Trusted host checks its actual destination again just before assembling a request."""
        if not self._pending or type(receipt) is not str or receipt != self._pending[0]:
            return False
        _, _, scope, quotes = self._pending
        try:
            if (self._binding and type(turn) is int and turn == self._last_turn
                    and (room, branch) == scope[:2] and self._bound(room, branch)
                    and self._binding.permits(self.reader.gateway, quotes)
                    and unresolved_reply(self.reader.gateway, quotes) is None):
                return True
        except (ValueError, TypeError, OSError, sqlite3.Error, KeyError, RuntimeError):
            pass
        self.reset()
        return False

    def finish(self, receipt, *, delivered):
        """Accept a single matching receipt. A late response cannot acknowledge a new turn."""
        if (not self._pending or type(receipt) is not str or type(delivered) is not bool
                or receipt != self._pending[0]):
            return False
        _, evidence, scope, _ = self._pending
        self._pending = None
        if self._scope != scope or not self._bound(*scope[:2]):
            self.reset()
            return False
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
        if not self._bound(room, branch):
            self.reset()
            return dict(reason="quiet", quotes=[], audit={"reason_for_hold": "destination_not_bound"},
                        use="prior_words_only")
        scope = (room, branch, g.agent_id, g.db_path, g.reviewed_topic_index, self.reader.delivery)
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
        self._pending = receipt, evidence, scope, deepcopy(result["quotes"])
        result["receipt"] = receipt
        return result
