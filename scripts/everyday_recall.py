"""Local dialogue rehearsal. One UTF-8 utterance per line. Blank lines reset the chat."""
import argparse
import json
import sys

from backend.mcp.everyday_recall import EverydayRecall
from backend.mcp.readonly_server import ReadonlyGateway
from backend.memory.semantic_shadow import LocalEncoder


def read_lines(chat, lines, *, originals=False, ask=False):
    room = turn = 0
    for line in lines:
        if not line.strip():
            room += 1
            turn = 0
            continue
        turn += 1
        call = chat.ask if ask else chat.turn
        result = call(line.strip(), room=str(room), branch="local", turn=turn)
        if not originals:
            if "original" in result:
                result["original_count"] = len(result.pop("original")["memories"])
            quotes = result.pop("quotes")
            result.update(count=len(quotes), chars=sum(len(q["text"]) for q in quotes))
        yield result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", required=True)
    parser.add_argument("--model-directory", required=True)
    parser.add_argument("--ask", action="store_true", help="Deliberate lookup, preserving the original shortlist.")
    parser.add_argument("--show-originals", action="store_true", help="Print private excerpts and pointers locally.")
    args = parser.parse_args(argv)
    gateway = ReadonlyGateway.from_environment()
    chat = EverydayRecall.local(gateway, args.index, LocalEncoder(args.model_directory))
    for result in read_lines(chat, sys.stdin, originals=args.show_originals, ask=args.ask):
        print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
