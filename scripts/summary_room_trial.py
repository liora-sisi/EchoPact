"""Freeze and run a bounded, single-branch DeepSeek summary pilot in the private trial cabinet."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import closing
from decimal import Decimal
from itertools import islice
import json
from pathlib import Path
import re
import threading

from backend.mcp.readonly_server import ReadonlyGateway
from backend.memory import summary_window_trial as trial
from backend.memory import summary_review_queue as review_queue
from backend.memory.caretaker_summary import SummaryError
from backend.memory.records_v1 import _connect_readonly
from backend.memory.summary_trial_budget import BudgetLedger
from scripts import summary_window_trial as single


PROVIDER = 'deepseek'
MODEL = single.transport.PROVIDERS[PROVIDER]['model']
LEDGER_NAME = 'deepseek-summary-budget-20261125.json'


def window_dir(directory, start):
    # Each window remains directly readable/reviewable via the existing single-window CLI.
    return directory.parent.parent / 'real-summary-windows' / f'{directory.name}-p{start}'


def _check_selection(directory, source, room, selection):
    path = directory / 'room-plan.json'
    if path.is_file():
        saved = trial._read(path)
        if (saved['source'], saved['room'], saved.get('selection')) != (source, room, selection):
            raise SummaryError('room_plan_changed_use_another_trial')


def _freeze_job(directory, manifest, prepared):
    selector = manifest['selector']
    payload = single._request(prepared, PROVIDER, MODEL)
    upper = single.reservation_usd(payload, PROVIDER)
    if upper > Decimal('0.02'):
        raise SummaryError('whole_window_exceeds_per_call_reservation')
    case_dir = window_dir(directory, selector['start'])
    case_dir.mkdir(parents=True, exist_ok=True)
    path = case_dir / 'window.json'
    if not trial._publish(path, manifest) and trial._read(path) != manifest:
        raise SummaryError('saved_window_differs_from_room')
    return dict(start=selector['start'], count=selector['count'], chars=manifest['source_chars'],
                window=trial.fingerprint(manifest), request=trial.fingerprint(payload), reserved_usd=str(upper))


def _save_plan(directory, manifest, jobs, selection):
    scope = manifest['selector']
    plan = dict(schema='echo-room-summary-trial-v1', provider=PROVIDER, model=MODEL, room=scope['room'],
                source=scope['source'], branch=scope['branch'], branch_sha256=manifest['branch_sha256'],
                principal=manifest['principal'], records=sum(j['count'] for j in jobs),
                chars=sum(j['chars'] for j in jobs), jobs=jobs,
                reserved_usd=str(sum(Decimal(j['reserved_usd']) for j in jobs)))
    if selection is not None:
        plan['selection'] = selection
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / 'room-plan.json'
    if not trial._publish(path, plan) and trial._read(path) != plan:
        raise SummaryError('room_plan_changed_use_another_trial')
    return plan


def prepare(gateway, directory, source, room, *, start=None, count=None):
    with closing(_connect_readonly(gateway.db_path)) as conn:
        rows = conn.execute('''SELECT b.branch_id,b.position,length(r.content) AS chars
            FROM records_v1 r LEFT JOIN records_v1_branch_memberships b ON b.record_rowid=r.id
            WHERE r.conversation_id=? AND r.source_kind=? ORDER BY b.position,r.id''', (room, source)).fetchall()
    if not rows or rows[0]['position'] is None or len({r['branch_id'] for r in rows}) != 1:
        raise SummaryError('single_complete_room_branch_required')
    branch, first = rows[0]['branch_id'], rows[0]['position']
    if any(r['position'] != first + i for i, r in enumerate(rows)):
        raise SummaryError('room_positions_not_contiguous')
    selection = None
    if start is not None or count is not None:
        if (type(start) is not int or type(count) is not int or count < 1
                or start < first or start - first + count > len(rows)):
            raise SummaryError('invalid_contiguous_trial_range')
        if count < len(rows):
            selection = {'start': start, 'count': count}
            rows = rows[start - first:start - first + count]
            first = start
    _check_selection(directory, source, room, selection)
    first_manifest = window_dir(directory, first) / 'window.json'
    edition = trial._read(first_manifest)['edition'] if first_manifest.is_file() else trial.EDITION
    if edition in trial.JOINED_EDITIONS:
        raise SummaryError('room_plan_changed_use_another_trial')
    jobs, branch_hash, offset = [], None, 0
    while offset < len(rows):
        window_count = chars = 0
        for row in rows[offset:offset+trial.MAX_WINDOW_RECORDS]:
            if chars + row['chars'] > trial.MAX_SOURCE_CHARS:
                break
            window_count += 1
            chars += row['chars']
        if not window_count:
            raise SummaryError('whole_record_exceeds_window_limit')
        window_start = first + offset
        selector = dict(source=source, room=room, branch=branch, start=window_start, count=window_count)
        manifest, _, prepared = trial.load_window(gateway, selector, edition=edition)
        if branch_hash is not None and manifest['branch_sha256'] != branch_hash:
            raise SummaryError('room_changed_during_preparation')
        branch_hash = manifest['branch_sha256']
        jobs.append(_freeze_job(directory, manifest, prepared))
        offset += window_count
    return _save_plan(directory, manifest, jobs, selection)


def prepare_joined(gateway, directory, prior_directory, starts):
    """Freeze one author request from adjacent original windows in a previous plan."""
    if (directory.resolve() == prior_directory.resolve() or not 2 <= len(starts) <= trial.MAX_JOINED_WINDOWS
            or any(type(start) is not int for start in starts)):
        raise SummaryError('distinct_trial_and_adjacent_windows_required')
    prior_path = prior_directory / 'room-plan.json'
    if not prior_path.is_file():
        raise SummaryError('source_room_trial_not_found')
    prior = trial._read(prior_path)
    if prior['principal'] != gateway.agent_id:
        raise SummaryError('original_window_unavailable')
    jobs = {j['start']: j for j in prior['jobs']}
    scope = {k: prior[k] for k in ('source', 'room', 'branch')}
    links = []
    for start in starts:
        job = jobs.get(start)
        if job is None or start != starts[0] + len(links):
            raise SummaryError('distinct_trial_and_adjacent_windows_required')
        original, _, _ = trial.current(gateway, window_dir(prior_directory, start))
        if (original['edition'] in trial.JOINED_EDITIONS or trial.fingerprint(original) != job['window']
                or original['selector'] != dict(scope, start=start, count=job['count'])
                or original['branch_sha256'] != prior['branch_sha256']):
            raise SummaryError('room_window_no_longer_matches')
        links.extend(original['links'].values())
    selection = dict(start=starts[0], count=len(links))
    _check_selection(directory, scope['source'], scope['room'], selection)
    saved = window_dir(directory, starts[0]) / 'window.json'
    edition = trial._read(saved)['edition'] if saved.is_file() else trial.JOINED_EDITION
    if edition not in trial.JOINED_EDITIONS:
        raise SummaryError('room_plan_changed_use_another_trial')
    manifest, _, prepared = trial.load_window(gateway, {**scope, **selection}, edition=edition)
    if manifest['branch_sha256'] != prior['branch_sha256'] or list(manifest['links'].values()) != links:
        raise SummaryError('room_changed_during_preparation')
    job = _freeze_job(directory, manifest, prepared)
    return _save_plan(directory, manifest, [job], selection)


def load_plan(directory, approved):
    plan = trial._read(directory / 'room-plan.json')
    if plan.get('model') != MODEL or plan.get('provider') != PROVIDER or trial.fingerprint(plan) != approved:
        raise SummaryError('wrong_frozen_room_plan')
    return plan


def allocation_binding(directory, approved):
    # Kept outside the room so a copied trial folder cannot spend the same allocation twice.
    path = directory.parent / f'allocation-{approved}.json'
    return path, {'plan': approved, 'cabinet': 'room-cabinet:' + trial.fingerprint(str(directory.resolve()))}


def fund(directory, approved, parent_path, *, cumulative_limit, room_limit):
    plan = load_plan(directory, approved)
    amount = Decimal(plan['reserved_usd'])
    if not (Decimal(0) < amount <= room_limit <= cumulative_limit <= Decimal(20)):
        raise SummaryError('room_exceeds_authorized_limit')
    child = directory / 'room-budget.json'
    allocation = 'room-allocation:' + approved
    binding_path, binding = allocation_binding(directory, approved)
    cabinet_id = binding['cabinet']
    requests = {j['window']: j['request'] for j in plan['jobs']}
    with BudgetLedger(parent_path, maximum_limit=Decimal(20)) as parent:
        if parent.data.get('provider') != PROVIDER:
            raise SummaryError('wrong_parent_budget_provider')
        if binding_path.exists() and trial._read(binding_path) != binding:
            raise SummaryError('room_allocation_belongs_to_another_cabinet')
        prior = [r for r in parent.data['reservations'] if r['run_id'] == allocation]
        if prior:
            if len(prior) != 1 or Decimal(prior[0]['reserved_usd']) != amount:
                raise SummaryError('room_allocation_mismatch')
            # The first local pilot already has its funded child account in place.
            legacy = prior[0]['case_id'] == 'whole-room-allocation' and child.is_file()
            if prior[0]['case_id'] != cabinet_id and not legacy:
                raise SummaryError('room_allocation_belongs_to_another_cabinet')
        else:
            if child.exists() or parent.limit > cumulative_limit or parent.total + amount > cumulative_limit:
                raise SummaryError('parent_budget_cannot_fund_room')
            backup = directory / ('prior-budget-' + trial.fingerprint(parent.data) + '.json')
            trial._publish(backup, parent.data)
            # Raising the ceiling and reserving the whole room are one atomic parent-ledger write.
            parent.data['limit_usd'] = str(cumulative_limit)
            parent.reserve(amount=amount, run_id=allocation, model=MODEL, case_id=cabinet_id)
        if not child.exists():
            if any((window_dir(directory, j['start']) / 'model-attempt.json').exists() for j in plan['jobs']):
                raise SummaryError('missing_used_room_ledger')
            trial._publish(child, dict(schema='echo-summary-budget-v1', provider=PROVIDER, room_plan=approved,
                requests=requests, limit_usd=str(amount), prior_reserved_usd='0', reservations=[]))
        with BudgetLedger(child, maximum_limit=Decimal(20)) as ledger:
            if (ledger.data.get('room_plan') != approved or ledger.data.get('requests') != requests
                    or ledger.limit != amount or ledger.data.get('provider') != PROVIDER):
                raise SummaryError('room_budget_binding_mismatch')
        if not trial._publish(binding_path, binding) and trial._read(binding_path) != binding:
            raise SummaryError('room_allocation_belongs_to_another_cabinet')
        ceiling = parent.limit
    return {'room_reserved_usd': str(amount), 'cumulative_ceiling_usd': str(ceiling)}


def report(directory, plan):
    counts = Counter()
    records = Counter()
    usage = Counter()
    for job in plan['jobs']:
        case_dir = window_dir(directory, job['start'])
        result = case_dir / 'room-result.json'
        if result.is_file():
            saved = trial._read(result)
            if saved['window'] != job['window']:
                raise SummaryError('room_result_mismatch')
            state = saved['state']
            usage.update(saved.get('usage', {}))
        else:
            state = 'attempt_recorded' if (case_dir / 'model-attempt.json').exists() else 'pending'
        counts[state] += 1
        records[state] += job['count']
    return {'windows': dict(counts), 'records': dict(records), 'usage': dict(usage)}


def _current_job(gateway, directory, plan, job):
    case_dir = window_dir(directory, job['start'])
    window = trial.current(gateway, case_dir)
    expected = dict(source=plan['source'], room=plan['room'], branch=plan['branch'],
                    start=job['start'], count=job['count'])
    if (trial.fingerprint(window[0]) != job['window'] or window[0]['selector'] != expected
            or window[0]['branch_sha256'] != plan['branch_sha256']):
        raise SummaryError('room_window_no_longer_matches')
    return case_dir, window


def _inspect_room(gateway, directory, plan, *, observe=None):
    """Replay current originals once. The audit always describes the preserved first drafts."""
    if gateway.agent_id != plan['principal']:
        raise SummaryError('original_window_unavailable')
    groups, missing_phases, issues = Counter(), Counter(), Counter()
    required_phases = Counter()
    activity_originals = 0
    correction_target_count = 0
    source_reviews = Counter()
    details, cited_spans, source_records, source_chars = [], 0, 0, 0
    adjacent_corrections = []
    for index, job in enumerate(plan['jobs']):
        case_dir, window = _current_job(gateway, directory, plan, job)
        row = dict(start=job['start'], window=job['window'])
        corrections = []
        source_records += len(window[1])
        source_chars += window[0]['source_chars']
        pointers = {rid: {'record_id': link['record_id'], 'expected_content_sha256': link['sha256'],
                          'role': link['role'], 'phase': link['phase']} for rid, link in window[0]['links'].items()}
        if not (case_dir / 'first-answer.json').is_file():
            row['state'] = 'no_parseable_first_draft'
            result_path = case_dir / 'room-result.json'
            if result_path.is_file():
                result = trial._read(result_path)
                row['reason'] = result.get('reason', result['state'])
        else:
            try:
                receipt, audit, _, diagnostics, eligible = trial.inspect_answer(case_dir, window)
            except SummaryError as exc:
                row.update(state='invalid_draft', reason=str(exc))
                issues[str(exc)] += 1
            else:
                sources = {r['record_id']: r for r in window[1]}
                unused = set(audit['review']['uncited_spans'])
                for sid, span in window[2]['catalog'].items():
                    if sid not in unused:
                        text = sources[span['record_id']]['content']
                        if text[span['start']:span['end']] != span['quote']:
                            raise SummaryError('cited_span_no_longer_exact')
                        cited_spans += 1
                missing = diagnostics['uncited_records']
                phases = [sources[rid]['phase'] or sources[rid]['role'] for rid in missing]
                required_phases.update(phases)
                original_only = []
                for rid in audit['review']['uncited_records']:
                    kind = trial.process_record_kind(sources[rid])
                    if kind == 'elapsed_time':
                        continue
                    pointer = pointers[rid]
                    if kind == 'activity_label':
                        pointer = {**pointer, 'delivery': 'original_activity', 'id': rid}
                        activity_originals += 1
                    missing_phases[pointer['phase'] or pointer['role']] += 1
                    original_only.append(pointer)
                codes = [item.get('code', name) if isinstance(item, dict) else name
                         for name, values in diagnostics.items() if name != 'uncited_records' for item in values]
                issues.update(codes)
                if eligible:
                    state = 'ready_for_source_review'
                elif codes or audit['draft']['status'] != 'ok':
                    state = 'requires_fact_or_structure_review'
                elif set(phases) <= {'thoughts', 'commentary', 'reasoning_recap'}:
                    state = 'only_uncited_process'
                else:
                    state = 'uncited_dialogue'
                row.update(state=state, first_answer=trial.fingerprint(receipt), issues=codes,
                           uncited_originals=original_only)
                targets = trial.correction_target_findings(audit['draft'], window[2]['catalog'])
                if targets:
                    row['correction_targets_to_review'] = targets
                    correction_target_count += len(targets)
                # A draft sees one window. Its own correction marker is a reason
                # to review the preceding window too, even if both drafts parse.
                corrections = [f"{event['event_id']}.f{n}" for event in audit['draft']['events']
                               for n, fact in enumerate(event['facts'], 1) if fact['statement_role'] == 'correction']
                if corrections and index:
                    previous = plan['jobs'][index - 1]
                    if previous['start'] + previous['count'] == job['start']:
                        adjacent_corrections.append(dict(previous_start=previous['start'], start=job['start'],
                                                         correction_items=corrections))
                review = case_dir / 'review.json'
                if review.is_file():
                    verdict = trial._read(review)
                    if verdict['answer'] == row['first_answer']:
                        source_reviews['first_pass' if verdict['passed'] else 'first_fail'] += 1
                if (case_dir / 'revision-review.json').is_file():
                    if trial.read_trial(case_dir, window).get('reviewed_for_window'):
                        source_reviews['reviewed_local_revision'] += 1
        if row['state'] in ('no_parseable_first_draft', 'invalid_draft'):
            row['fallback_originals'] = [pointers[record['record_id']] for record in window[1]]
        groups[row['state']] += 1
        details.append(row)
        if observe is not None:
            observe(case_dir, window, row, corrections)
    if (source_records, source_chars) != (plan['records'], plan['chars']):
        raise SummaryError('room_window_totals_changed')
    totals = dict(windows=dict(groups), source_records=source_records, source_chars=source_chars,
                  uncited_records_by_phase=dict(missing_phases), uncited_activity_in_originals=activity_originals,
                  still_requires_citation_by_phase=dict(required_phases),
                  diagnostic_counts=dict(issues), exact_cited_spans=cited_spans, source_reviews=dict(source_reviews),
                  adjacent_correction_pairs=len(adjacent_corrections), correction_targets_to_review=correction_target_count)
    return dict(schema='echo-room-summary-source-audit-v4', plan=trial.fingerprint(plan), totals=totals,
                first_drafts=details, adjacent_correction_reviews=adjacent_corrections, semantic_approval_granted=False)


def audit_room(gateway, directory, plan):
    saved = _inspect_room(gateway, directory, plan)
    path = directory / ('audit-' + trial.fingerprint(saved) + '.json')
    trial._publish(path, saved)
    return {**saved['totals'], 'file': path.name}


def triage_room(gateway, directory, plan, *, joined=()):
    """Count each source position once, even when a reviewed edition spans multiple drafts."""
    batches = []

    def observe(case_dir, window, row, corrections):
        batches.append(review_queue.observe(case_dir, window, row, corrections))

    audit = _inspect_room(gateway, directory, plan, observe=observe)
    supplements = []
    for other in joined:
        alternate = trial._read(other / 'room-plan.json')
        if (len(alternate['jobs']) != 1 or any(alternate[k] != plan[k] for k in
                ('principal', 'source', 'room', 'branch', 'branch_sha256'))):
            raise SummaryError('joined_review_scope_mismatch')
        case_dir, window = _current_job(gateway, other, alternate, alternate['jobs'][0])
        supplements.append(review_queue.joined_credit(case_dir, window))
    return review_queue.build(audit, batches, supplements)


def reviewed_directory(gateway, directory, plan, *, after=-1, limit=8):
    if gateway.agent_id != plan['principal'] or not 1 <= limit <= 20:
        raise SummaryError('invalid_room_directory_request')
    pages = []
    for job in plan['jobs']:
        case_dir = window_dir(directory, job['start'])
        if job['start'] <= after or not any((case_dir / f).is_file() for f in ('review.json', 'revision-review.json')):
            continue
        try:
            window = trial.current(gateway, case_dir)
        except SummaryError as exc:
            if str(exc) in ('original_window_unavailable', 'window_changed_use_original_recall'):
                continue
            raise
        if trial.fingerprint(window[0]) != job['window']:
            raise SummaryError('room_window_no_longer_matches')
        card = trial.read_trial(case_dir, window)
        if card.get('reviewed_for_window'):
            if len(pages) == limit:
                return {'windows': pages, 'next_after': pages[-1]['start'], 'original_recall_available': True}
            entry = {'start': job['start'], 'trial': case_dir.name, 'edition': card['edition'], 'events': card['events']}
            if 'process_record_count' in card:
                entry['process_record_count'] = card['process_record_count']
            pages.append(entry)
    return {'windows': pages, 'next_after': None, 'original_recall_available': True}


def run(gateway, directory, approved, *, limit=None, workers=3, writer=single.write_model, progress=None):
    plan = load_plan(directory, approved)
    if plan['principal'] != gateway.agent_id or workers not in range(1, 5) or (limit is not None and limit < 1):
        raise SummaryError('invalid_room_run')
    ledger_path = directory / 'room-budget.json'
    if not ledger_path.is_file():
        raise SummaryError('room_budget_not_funded')
    binding_path, binding = allocation_binding(directory, approved)
    if not binding_path.is_file() or trial._read(binding_path) != binding:
        raise SummaryError('room_allocation_belongs_to_another_cabinet')
    lock = threading.Lock()

    def write(job):
        case_dir = window_dir(directory, job['start'])
        window = trial.current(gateway, case_dir)
        if trial.fingerprint(window[0]) != job['window']:
            raise SummaryError('room_window_no_longer_matches')
        try:
            receipt = writer(case_dir, window, job['window'], PROVIDER, ledger_path=ledger_path,
                             room_plan=approved, reservation_lock=lock)
            check = receipt['first_answer_check']
            state = 'needs_source_review' if check == 'needs_source_review' else 'requires_repair'
            result = dict(window=job['window'], state=state, check=check, usage=receipt['usage'])
        except SummaryError as exc:
            # A terminal model reply may be truncated or invalid; keep its first version and usage.
            final = case_dir / 'deepseek-final.json'
            if final.is_file() and str(exc) in ('first_response_incomplete_use_original_recall',
                    'first_response_invalid_use_original_recall', 'unsafe_or_oversize_answer'):
                result = dict(window=job['window'], state='requires_repair', reason=str(exc),
                              usage=trial._read(final)['final']['usage'])
            elif (case_dir / 'deepseek-error.json').is_file() and not final.exists():
                # Delivery may have happened; keep the receipt and never resend this window.
                trial._publish(case_dir / 'room-result.json', dict(window=job['window'],
                               state='attempt_without_answer', reason=str(exc)))
                if str(exc) in ('deepseek_network_failure_no_retry', 'provider_invalid_json'):
                    return
                raise
            elif str(exc) == 'previous_attempt_preserved_no_automatic_retry' and not final.exists():
                # An interrupted call (or another runner still waiting) must not block other windows.
                return
            else:
                raise
        trial._publish(case_dir / 'room-result.json', result)

    jobs = [j for j in plan['jobs'] if not (window_dir(directory, j['start']) / 'room-result.json').is_file()]
    if limit is not None:
        jobs = jobs[:limit]
    queued = iter(jobs)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        active = {pool.submit(write, job) for job in islice(queued, workers)}
        completed = 0
        while active:
            done, active = wait(active, return_when=FIRST_COMPLETED)
            for task in done:
                task.result()
            if progress and (completed == 0 or (completed + len(done)) // 24 > completed // 24):
                progress(report(directory, plan))
            completed += len(done)
            active.update(pool.submit(write, job) for job in islice(queued, len(done)))
    return report(directory, plan)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trial', required=True)
    actions = parser.add_subparsers(dest='action', required=True)
    prepare_cmd = actions.add_parser('prepare')
    prepare_cmd.add_argument('--source', choices=sorted(trial.SOURCE_KINDS), required=True)
    prepare_cmd.add_argument('--room', required=True)
    prepare_cmd.add_argument('--start', type=int, help='First archive position for a consecutive sample.')
    prepare_cmd.add_argument('--count', type=int, help='Number of records to freeze from --start.')
    joined = actions.add_parser('prepare-joined', help='Read two or three adjacent frozen windows together.')
    joined.add_argument('--from-trial', required=True, help='Existing room trial that contains the source windows.')
    joined.add_argument('--starts', type=int, nargs='+', required=True, help='Consecutive window starts in archive order.')
    approve = actions.add_parser('fund')
    approve.add_argument('--plan', required=True)
    approve.add_argument('--cumulative-limit', type=Decimal, required=True)
    approve.add_argument('--room-limit', type=Decimal, required=True)
    execute = actions.add_parser('run')
    execute.add_argument('--plan', required=True)
    execute.add_argument('--limit', type=int)
    execute.add_argument('--workers', type=int, default=3)
    actions.add_parser('status')
    actions.add_parser('audit')
    triage = actions.add_parser('triage', help='Check existing drafts and group outstanding source reviews offline.')
    triage.add_argument('--joined', action='append', default=[], help='Also count this reviewed, joined room trial.')
    triage.add_argument('--save', action='store_true', help='Keep a private, immutable queue without message text.')
    triage.add_argument('--show', type=int, choices=range(1, 21), help='Show the next N groups by position only.')
    read = actions.add_parser('read')
    read.add_argument('--after', type=int, default=-1)
    args = parser.parse_args()
    names = [args.trial, args.from_trial] if args.action == 'prepare-joined' else [args.trial]
    if args.action == 'triage':
        names.extend(args.joined)
    if not all(re.fullmatch(r'[a-z0-9][a-z0-9-]{0,45}', name) for name in names):
        parser.error('invalid trial name')
    directory = single.transport.protected(single.PRIVATE_ROOT / 'real-summary-rooms' / args.trial)
    if args.action in ('prepare', 'prepare-joined'):
        gateway = ReadonlyGateway.from_environment()
        if args.action == 'prepare-joined':
            previous = single.transport.protected(directory.parent / args.from_trial)
            plan = prepare_joined(gateway, directory, previous, args.starts)
        else:
            plan = prepare(gateway, directory, args.source, args.room, start=args.start, count=args.count)
        result = {k: plan[k] for k in ('records', 'chars', 'reserved_usd')}
        result.update(plan=trial.fingerprint(plan), windows=len(plan['jobs']))
        if 'selection' in plan:
            result['selection'] = plan['selection']
    elif args.action == 'fund':
        result = fund(directory, args.plan, single.PRIVATE_ROOT / LEDGER_NAME,
                      cumulative_limit=args.cumulative_limit, room_limit=args.room_limit)
    elif args.action == 'run':
        result = run(ReadonlyGateway.from_environment(), directory, args.plan, limit=args.limit,
                     workers=args.workers, progress=lambda row: print(json.dumps(row), flush=True))
    elif args.action == 'audit':
        result = audit_room(ReadonlyGateway.from_environment(), directory, trial._read(directory / 'room-plan.json'))
    elif args.action == 'triage':
        queue = triage_room(ReadonlyGateway.from_environment(), directory, trial._read(directory / 'room-plan.json'),
                            joined=[single.transport.protected(directory.parent / name) for name in args.joined])
        result = dict(queue['totals'], semantic_approval_granted=False)
        if args.show:
            result['next_groups'] = [dict(priority=g['priority'], starts=[w['start'] for w in g['windows']],
                                          reviewed_context=g['reviewed_context'])
                                     for g in queue['groups'][:args.show]]
        if args.save:
            path = directory / ('review-queue-' + trial.fingerprint(queue) + '.json')
            if not trial._publish(path, queue) and path.read_bytes() != trial.compact(queue):
                raise SummaryError('existing_room_review_queue_differs')
            result['file'] = path.name
    elif args.action == 'read':
        result = reviewed_directory(ReadonlyGateway.from_environment(), directory,
                                    trial._read(directory / 'room-plan.json'), after=args.after)
    else:
        result = report(directory, trial._read(directory / 'room-plan.json'))
    print(json.dumps(result))


if __name__ == '__main__':
    try:
        main()
    except SummaryError as error:
        raise SystemExit(str(error)) from None
