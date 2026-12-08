"""Local, opt-in entry point for one private summary window; run with python -m."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from datetime import date
from decimal import Decimal
import json
import re
import sys
import time

from backend.mcp.readonly_server import ReadonlyGateway
from backend.memory import summary_window_trial as trial
from backend.memory import summary_sparse as sparse
from backend.memory.caretaker_summary import SummaryError
from backend.memory.summary_reading_card import fingerprint
from backend.memory.summary_trial_budget import BudgetLedger
from scripts.prepare_summary_comprehensive_comparison import PRIVATE_ROOT
from scripts import run_summary_comprehensive_comparison as transport
from scripts.summary_event_author_trial import provider_schema


def _request(prepared, provider, model):
    schema = provider_schema(prepared["response_schema"])
    output_limit = prepared.get("max_output_tokens", 2800)
    if provider == "openai":
        return {"model": model, "input": prepared["messages"], "store": False, "stream": False,
                "service_tier": "default", "reasoning": {"effort": "low"}, "max_output_tokens": output_limit,
                "text": {"format": {"type": "json_schema", "name": "echo_event_booklet",
                                     "strict": True, "schema": schema}}}
    system, source = prepared["messages"]
    prompt = system["content"]
    if "sparse_schema" in prepared:
        schema = provider_schema(prepared["sparse_schema"])
        prompt = sparse.system_text(prompt)
    return {"model": model, "messages": [{"role": "system", "content": prompt +
            "\nJSON Schema:\n" + json.dumps(schema, ensure_ascii=False, separators=(",", ":"))}, source],
            "stream": False, "temperature": 0, "n": 1, "max_tokens": output_limit,
            "thinking": {"type": "disabled"}, "response_format": {"type": "json_object"}}


def reservation_usd(payload, provider):
    rates = {"openai": (Decimal(8), Decimal(40)), "deepseek": (Decimal("0.30"), Decimal("1.20"))}
    input_rate, output_rate = rates[provider]
    input_bound = len(json.dumps(payload).encode()) + 2048
    output_limit = payload["max_output_tokens"] if provider == "openai" else payload["max_tokens"]
    return (input_bound * input_rate + output_limit * output_rate) / 1_000_000


def write_model(directory, window, authorized_window, provider, *, client_factory=transport.Client,
                key_reader=transport.read_dpapi_key, ledger_path=None, room_plan=None, reservation_lock=None):
    manifest, _, prepared = window
    stamp = fingerprint(manifest)
    if stamp != authorized_window:
        raise SummaryError("this_exact_window_needs_authorization")
    if provider not in {"openai", "deepseek"}:
        raise SummaryError("unsupported_trial_provider")
    if room_plan is not None and (provider != "deepseek" or ledger_path is None):
        raise SummaryError("wrong_room_trial_provider_or_ledger")
    model = transport.PROVIDERS[provider]["model"]
    run_id = manifest["edition"] + ":" + model + ":" + stamp
    final_path = directory / f"{provider}-final.json"
    attempt_path = directory / "model-attempt.json"
    if final_path.is_file():
        saved = trial._read(final_path)
        if saved["run_id"] != run_id:
            raise SummaryError("wrong_saved_response")
        final = saved["final"]
        reused = True
        elapsed = saved["elapsed_seconds"]
    else:
        if (attempt_path.exists() or any(directory.glob("*-attempt.json"))
                or (directory / "first-answer.json").exists()):
            raise SummaryError("previous_attempt_preserved_no_automatic_retry")
        # Small default-tier request, no tools or cache retention. On 2026-12-01
        # the official price sheet still displayed the Nov 30 promotion. Reserve
        # above both the promotional and original standard rates ($5/$30).
        # Source: https://developers.openai.com/api/docs/models/gpt-5.6-sol
        if not date(2026, 12, 1) <= date.today() <= date(2026, 12, 31):
            raise SummaryError("private_trial_price_ceiling_requires_recheck")
        payload = _request(prepared, provider, model)
        # The transport serializes unescaped UTF-8. Using the larger escaped form
        # also bounds the string escaping and a small amount of request framing.
        if provider == "openai":
            max_call, ledger_limit = Decimal("0.30"), Decimal("20")
            key_name, ledger_name = "openai-caretaker-key.dpapi", "openai-budget-20261110.json"
        else:
            # Peak, cache miss. https://api-docs.deepseek.com/quick_start/pricing
            max_call = Decimal("0.02")
            ledger_limit = Decimal("20")
            key_name, ledger_name = "deepseek-summary-key.dpapi", "deepseek-summary-budget-20261125.json"
        upper = reservation_usd(payload, provider)
        if upper > max_call:
            raise SummaryError("whole_window_exceeds_per_call_reservation")
        ledger_path = ledger_path or PRIVATE_ROOT / ledger_name
        with reservation_lock or nullcontext(), BudgetLedger(ledger_path, maximum_limit=ledger_limit) as ledger:
            if ledger.data.get("provider") != provider or ledger.total + upper > ledger.limit:
                raise SummaryError("wrong_or_exhausted_ledger")
            if ledger.data.get("room_plan") != room_plan or (room_plan is not None and
                    ledger.data.get("requests", {}).get(stamp) != fingerprint(payload)):
                raise SummaryError("request_outside_funded_room")
            if provider == "deepseek" and room_plan is None:
                # A room-specific allocation cannot enlarge the original standalone trial allowance.
                standalone = Decimal(ledger.data["prior_reserved_usd"]) + sum(Decimal(r["reserved_usd"])
                    for r in ledger.data["reservations"] if not r["run_id"].startswith("room-allocation:"))
                if standalone + upper > Decimal("0.05"):
                    raise SummaryError("wrong_or_exhausted_ledger")
            if any(x.get("run_id") == run_id for x in ledger.data["reservations"]):
                raise SummaryError("previous_attempt_preserved_no_automatic_retry")
            client = client_factory(provider, key_reader(PRIVATE_ROOT / key_name, provider=provider))
            if provider == "openai":
                available = client.request("/models/"+model).get("id") == model
            else:
                available = any(x.get("id") == model for x in client.request("/models").get("data", []))
            if not available:
                raise SummaryError("selected_model_not_available")
            if not trial._publish(attempt_path, {"run_id": run_id, "provider": provider, "payload_sha256": fingerprint(payload),
                                                 "maximum_calls": 1, "reserved_usd": str(upper)}):
                raise SummaryError("previous_attempt_preserved_no_automatic_retry")
            ledger.reserve(amount=upper, run_id=run_id, model=model, case_id="one-frozen-window")
        started = time.monotonic()
        try:
            raw = client.request(transport.PROVIDERS[provider]["endpoint"], payload)
            final = transport.final_only(raw, provider)
            final.pop("estimated_usd_at_verified_ceiling", None)  # Old promotional price.
            if trial.SECRET_MARKER.search(final["final_content"]):
                raise SummaryError("sensitive_response_withheld")
        except SummaryError as exc:
            trial._publish(directory / f"{provider}-error.json", {"run_id": run_id, "code": str(exc)})
            raise
        elapsed = round(time.monotonic()-started, 3)
        trial._publish(final_path, {"run_id": run_id, "elapsed_seconds": elapsed, "final": final})
        reused = False
    if final["finish"] != "complete":
        raise SummaryError("first_response_incomplete_use_original_recall")
    use_sparse = provider == "deepseek" and manifest["edition"] in sparse.EDITIONS
    try:
        answer = (sparse.decode if use_sparse else json.loads)(final["final_content"])
    except (ValueError, RecursionError):
        raise SummaryError("first_response_invalid_use_original_recall") from None
    receipt = trial.submit(directory, manifest, window=stamp, provider=provider, model=model, answer=answer,
                           link_response=use_sparse)
    view = trial.read_trial(directory, window, reviewing=True, first_only=True)
    if use_sparse and not view.get("reason"):
        sizes = sparse.measure(answer, manifest["source_chars"], len(final["final_content"]),
                               dialogue=(r["content"] for r in window[1] if trial.process_record_kind(r) is None))
        receipt["first_size"] = sizes
        receipt["body_check"] = sparse.body_check(sizes)
    return {**receipt, "model_calls_this_run": int(not reused), "usage": final["usage"],
            "first_call_seconds": elapsed, "first_answer_check": view.get("reason") or
            ("needs_source_review" if not any(view["diagnostics"].values()) else "requires_repair")}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial", required=True, help="A short name below the protected trial directory.")
    commands = parser.add_subparsers(dest="command", required=True)
    freeze = commands.add_parser("freeze")
    freeze.add_argument("--source", choices=sorted(trial.SOURCE_KINDS), required=True)
    freeze.add_argument("--room", required=True)
    freeze.add_argument("--branch", required=True)
    freeze.add_argument("--start", required=True, type=int)
    freeze.add_argument("--count", required=True, type=int)
    commands.add_parser("writer-input")
    repair = commands.add_parser("repair-preview", help="Diagnose a broken first draft locally without sending it again.")
    repair.add_argument("--include-draft", action="store_true", help="Also display the private proposal for source review.")
    live = commands.add_parser("write-model", help="One model call for a specifically approved frozen window.")
    live.add_argument("--provider", choices=("openai", "deepseek"), required=True)
    live.add_argument("--authorized-window", required=True)
    submit = commands.add_parser("submit", help="Read the first author's JSON answer on stdin.")
    submit.add_argument("--window", required=True)
    submit.add_argument("--provider", choices=["codex-session", "human"], required=True)
    submit.add_argument("--model", required=True)
    submit.add_argument("--revision-of", help="Link to a preserved first answer or a verified terminal failure.")
    for name in ("read", "inspect"):
        command = commands.add_parser(name)
        choice = command.add_mutually_exclusive_group()
        choice.add_argument("--event")
        choice.add_argument("--item")
        command.add_argument("--first", action="store_true", help="Read the preserved first response.")
    annotate = commands.add_parser("process-notes", help="Read concise notes and their process IDs from stdin.")
    annotate.add_argument("--answer", required=True, help="Fingerprint from inspect --first.")
    annotate.add_argument("--save", action="store_true", help="Publish notes separately. Never approve.")
    process = commands.add_parser("process", help="List archived process rows, or read one original page.")
    process.add_argument("--record", help="A row ID returned by this window's process directory.")
    process.add_argument("--offset", type=int, default=0)
    review = commands.add_parser("review")
    review.add_argument("--answer", required=True, help="Fingerprint shown by submit or inspect.")
    review.add_argument("--revision", action="store_true")
    review.add_argument("--verdict", required=True, choices=["pass", "fail"])
    review.add_argument("--note", required=True)
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,79}", args.trial):
        parser.error("invalid trial name")
    root = (PRIVATE_ROOT.resolve() / "real-summary-windows")
    directory = (root / args.trial).resolve()
    if root.resolve() != root or directory.parent != root:
        raise SummaryError("protected_trial_directory_required")
    gateway = ReadonlyGateway.from_environment()
    try:
        if args.command == "freeze":
            selector = {k: getattr(args, k) for k in ("source", "room", "branch", "start", "count")}
            result = trial.freeze(gateway, directory, selector)
        else:
            window = trial.current(gateway, directory)
            manifest, _, prepared = window
            if args.command == "writer-input":
                result = {"window": fingerprint(manifest), "recipe": manifest["recipe"],
                          "messages": prepared["messages"], "response_schema": prepared["response_schema"]}
            elif args.command == "repair-preview":
                result = trial.repair_preview(directory, window, include_draft=args.include_draft)
            elif args.command == "write-model":
                result = write_model(directory, window, args.authorized_window, args.provider)
            elif args.command == "submit":
                raw = sys.stdin.buffer.read(trial.book.MAX_DRAFT_BYTES+1)
                if len(raw) > trial.book.MAX_DRAFT_BYTES:
                    raise SummaryError("oversize_first_answer")
                result = trial.submit(directory, manifest, window=args.window, provider=args.provider,
                                      model=args.model, answer=json.loads(raw.decode("utf-8-sig")),
                                      revision_of=args.revision_of)
            elif args.command == "review":
                result = trial.record_review(directory, window, answer_hash=args.answer,
                                             passed=args.verdict == "pass", note=args.note, revised=args.revision)
            elif args.command == "process-notes":
                raw = sys.stdin.buffer.read(trial.book.MAX_DRAFT_BYTES+1)
                if len(raw) > trial.book.MAX_DRAFT_BYTES:
                    raise SummaryError("oversize_process_notes")
                result = trial.attach_process_notes(directory, window, answer_hash=args.answer,
                                                    notes=json.loads(raw.decode("utf-8-sig")), save=args.save)
            elif args.command == "process":
                result = trial.process_originals(window, record=args.record, offset=args.offset)
                if args.record is None and (directory / "process-notes.json").is_file():
                    view = trial.read_trial(directory, window, reviewing=True)
                    if view.get("reviewed_for_window") and "process_notes" in view:
                        result["process_notes"] = view["process_notes"]
            else:
                result = trial.read_trial(directory, window, event=args.event, item=args.item,
                                          reviewing=args.command == "inspect", first_only=args.first)
    except (SummaryError, FileNotFoundError) as exc:
        reason = str(exc) if isinstance(exc, SummaryError) else "trial_or_original_unavailable"
        print(json.dumps({"status": "use_original_recall", "reason": reason}))
        return 2
    except (ValueError, UnicodeError):
        print(json.dumps({"status": "use_original_recall", "reason": "invalid_local_json"}))
        return 2
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
