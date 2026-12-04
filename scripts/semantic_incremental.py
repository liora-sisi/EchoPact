"""Build a local, resumable semantic sidecar, or inspect its counters offline."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import socket
import sys
from unittest.mock import patch

from backend.mcp.readonly_server import ReadonlyGateway
from backend.memory import semantic_incremental as incremental
from backend.memory.semantic_shadow import LocalEncoder
from scripts.assistant_recall_baseline import _private


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--status", action="store_true", help="show saved counts only, without loading a model")
    parser.add_argument("--model-directory", type=Path)
    parser.add_argument("--previous", type=Path, help="a separate, read-only vector generation")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--max-batches", type=int, help="stop after this many new commits")
    args = parser.parse_args(argv)
    if not args.status and not args.model_directory:
        parser.error("--model-directory is required for a build")
    try:
        target = _private(args.index)
        if args.status:
            print(json.dumps(incremental.status(target)))
            return 0
        prior = _private(args.previous) if args.previous else None
        gateway = ReadonlyGateway.from_environment()
        with patch.object(socket.socket, "connect", side_effect=RuntimeError("offline only")):
            encoder = LocalEncoder(args.model_directory)
            result = incremental.build(
                gateway.db_path, gateway.agent_id, target, encoder, previous=prior,
                batch_size=args.batch_size, max_batches=args.max_batches,
                progress=lambda state: print(json.dumps(incremental.counts(state)), flush=True),
            )
        print(json.dumps({"result": incremental.counts(result)}), flush=True)
        return 0
    except KeyboardInterrupt:
        print("Paused. Resume using the same source and index.", file=sys.stderr)
        return 130
    except Exception as exc:
        # Third-party exceptions can contain input text or private paths.
        reason = str(exc) if isinstance(exc, incremental.Error) else type(exc).__name__
        print(f"Index unavailable ({reason}). Check source, model and destination.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
