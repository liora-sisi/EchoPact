"""Local dialogue rehearsal. One UTF-8 utterance per line. Blank lines reset the chat."""
import argparse
import json
import sys
from pathlib import Path

from backend.mcp.active_dialogue import ActiveDialogue
from backend.mcp.delivery import DeliveryScope
from backend.mcp.everyday_recall import EverydayRecall
from backend.mcp.readonly_server import ReadonlyGateway
from backend.memory.semantic_shadow import LocalEncoder


def read_lines(chat, lines, *, originals=False, ask=False):
    host = ActiveDialogue(chat, rehearsal=True)
    room = turn = 0
    for line in lines:
        if not line.strip():
            room += 1
            turn = 0
            continue
        turn += 1
        result = host.prepare(line.strip(), room=str(room), branch="local", turn=turn, ask=ask)
        receipt = result.pop("receipt", None)
        if not originals:
            if "original" in result:
                result["original_count"] = len(result.pop("original")["memories"])
            quotes = result.pop("quotes")
            if "reading_candidates" in result:
                result["reading_candidate_count"] = len(result.pop("reading_candidates"))
            result.update(count=len(quotes), chars=sum(len(q["text"]) for q in quotes))
        yield result
        if receipt:
            # Rehearsal sink: only advance after the consumer took the output.
            host.finish(receipt, delivered=True)


def host_lines(chat, lines):
    """Private local JSONL pipe. The caller confirms actual delivery, never stdout alone."""
    if chat.delivery is None:
        raise ValueError("a trusted delivery scope is required")
    host = ActiveDialogue(chat)
    pending = released = None
    checked = False
    for line in lines:
        try:
            message = json.loads(line)
            if not isinstance(message, dict):
                raise ValueError
            if set(message) == {"receipt", "delivered"}:
                if message["delivered"] is True and (not released or message["receipt"] != released):
                    yield {"accepted": False}
                    continue
                accepted = host.finish(**message)
                if accepted:
                    pending = released = None
                yield {"accepted": accepted}
            elif set(message) == {"receipt", "room", "branch", "turn", "recheck"}:
                # A preview was shown. Reopen the evidence just before dispatch,
                # without disclosing a second copy or authorizing another send.
                if (message.pop("recheck") is not True or not released
                        or message["receipt"] != released or checked):
                    yield {"permitted": False}
                    continue
                checked = True
                allowed = host.confirm_target(**message)
                if not allowed:
                    released = None
                yield {"permitted": allowed}
            elif set(message) == {"receipt", "room", "branch", "turn"}:
                if not pending or pending["receipt"] != message["receipt"]:
                    yield {"permitted": False}
                    continue
                offer, pending = pending, None
                if host.confirm_target(**message):
                    released = offer["receipt"]
                    checked = False
                    yield {"permitted": True, "offer": offer}
                else:
                    yield {"permitted": False}
            elif set(message) == {"room", "branch", "turn", "text"}:
                pending = released = None
                response = host.prepare(**message)
                if "receipt" in response:
                    pending = response
                    yield {"receipt": pending["receipt"], "needs_target": True}
                else:
                    yield response
            elif message == {"reset": True} and message["reset"] is True:
                pending = released = None
                host.reset()
                yield {"reset": True}
            else:
                raise ValueError
        except (ValueError, TypeError, RecursionError):
            pending = released = None
            host.reset()
            yield {"error": "invalid_turn"}


def load_delivery(path, gateway):
    policy = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if type(policy) is not dict or set(policy) != {"agent", "database", "room", "branch", "sources"}:
        raise ValueError("invalid delivery policy")
    scope = DeliveryScope.bind(gateway, room=policy["room"], branch=policy["branch"], sources=policy["sources"])
    if policy["agent"] != scope.agent or policy["database"] != scope.database:
        raise ValueError("delivery policy does not match reader")
    return scope


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", required=True)
    parser.add_argument("--model-directory", required=True)
    parser.add_argument("--ask", action="store_true", help="Deliberate lookup, preserving the original shortlist.")
    parser.add_argument("--show-originals", action="store_true", help="Print private excerpts and pointers locally.")
    parser.add_argument("--host", action="store_true", help="Local JSONL delivery with explicit receipts.")
    parser.add_argument("--delivery-policy", help="Private startup file binding the reader, destination and source rooms.")
    parser.add_argument("--story-turns", action="store_true", help="Try small cross-room groups during local dialogue.")
    args = parser.parse_args(argv)
    if args.host and (args.ask or not args.show_originals):
        parser.error("--host requires --show-originals and cannot be combined with --ask")
    if args.host != bool(args.delivery_policy) or (args.story_turns and not args.host):
        parser.error("--host requires --delivery-policy and --story-turns requires --host")
    gateway = ReadonlyGateway.from_environment()
    try:
        delivery = load_delivery(args.delivery_policy, gateway) if args.host else None
    except (OSError, ValueError, TypeError, RecursionError):
        parser.error("invalid or mismatched private delivery policy")
    chat = EverydayRecall.local(gateway, args.index, LocalEncoder(args.model_directory),
                                story_turns=args.story_turns, delivery=delivery)
    stream = host_lines(chat, sys.stdin) if args.host else read_lines(
        chat, sys.stdin, originals=args.show_originals, ask=args.ask)
    for result in stream:
        print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
