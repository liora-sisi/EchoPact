"""Local dialogue rehearsal. One UTF-8 utterance per line. Blank lines reset the chat."""
import argparse
import json
import sys

from backend.mcp.active_dialogue import ActiveDialogue
from backend.mcp.everyday_recall import EverydayRecall
from backend.mcp.readonly_server import ReadonlyGateway
from backend.memory.semantic_shadow import LocalEncoder


def read_lines(chat, lines, *, originals=False, ask=False):
    host = ActiveDialogue(chat)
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
            result.update(count=len(quotes), chars=sum(len(q["text"]) for q in quotes))
        yield result
        if receipt:
            # Rehearsal sink: only advance after the consumer took the output.
            host.finish(receipt, delivered=True)


def host_lines(chat, lines):
    """Private local JSONL pipe. The caller confirms actual delivery, never stdout alone."""
    host = ActiveDialogue(chat)
    for line in lines:
        try:
            message = json.loads(line)
            if not isinstance(message, dict):
                raise ValueError
            if set(message) == {"receipt", "delivered"}:
                yield {"accepted": host.finish(**message)}
            elif set(message) == {"room", "branch", "turn", "text"}:
                yield host.prepare(**message)
            elif message == {"reset": True} and message["reset"] is True:
                host.reset()
                yield {"reset": True}
            else:
                raise ValueError
        except (ValueError, TypeError, RecursionError):
            host.reset()
            yield {"error": "invalid_turn"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", required=True)
    parser.add_argument("--model-directory", required=True)
    parser.add_argument("--ask", action="store_true", help="Deliberate lookup, preserving the original shortlist.")
    parser.add_argument("--show-originals", action="store_true", help="Print private excerpts and pointers locally.")
    parser.add_argument("--host", action="store_true", help="Local JSONL delivery with explicit receipts.")
    parser.add_argument("--story-turns", action="store_true", help="Try small cross-room groups during local dialogue.")
    args = parser.parse_args(argv)
    if args.host and (args.ask or not args.show_originals):
        parser.error("--host requires --show-originals and cannot be combined with --ask")
    gateway = ReadonlyGateway.from_environment()
    chat = EverydayRecall.local(gateway, args.index, LocalEncoder(args.model_directory), story_turns=args.story_turns)
    stream = host_lines(chat, sys.stdin) if args.host else read_lines(
        chat, sys.stdin, originals=args.show_originals, ask=args.ask)
    for result in stream:
        print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
