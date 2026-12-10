"""Freeze and run a bounded, single-branch DeepSeek summary pilot in the private trial cabinet."""
from __future__ import annotations

import argparse
from collections import Counter, deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from decimal import Decimal
from itertools import islice
import hashlib
import json
from pathlib import Path
import re
import threading

from backend.mcp.readonly_server import ReadonlyGateway
from backend.memory import summary_window_trial as trial
from backend.memory import summary_sparse as sparse
from backend.memory import summary_review_queue as review_queue
from backend.memory.reviewed_topics import branch_fingerprint, ends_turn
from backend.memory.summary_review_assist import LOOKBACK
from backend.memory.caretaker_summary import SummaryError
from backend.memory.identity import can_read_record, visible_record_rowids_query
from backend.memory.records_v1 import _content_phase
from backend.memory.summary_trial_budget import BudgetLedger, DeepSeekRoomLedger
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


def _job(manifest, prepared):
    selector = manifest['selector']
    payload = single._request(prepared, PROVIDER, MODEL)
    upper = single.reservation_usd(payload, PROVIDER)
    if upper > Decimal('0.02'):
        raise SummaryError('whole_window_exceeds_per_call_reservation')
    return dict(start=selector['start'], count=selector['count'], chars=manifest['source_chars'],
                window=trial.fingerprint(manifest), request=trial.fingerprint(payload), reserved_usd=str(upper))


def _room_plan(manifest, jobs, selection, *, continuation=None):
    scope = manifest['selector']
    plan = dict(schema='echo-room-summary-trial-v1', provider=PROVIDER, model=MODEL, room=scope['room'],
                source=scope['source'], branch=scope['branch'], branch_sha256=manifest['branch_sha256'],
                principal=manifest['principal'], records=sum(j['count'] for j in jobs),
                chars=sum(j['chars'] for j in jobs), jobs=jobs,
                reserved_usd=str(sum(Decimal(j['reserved_usd']) for j in jobs)))
    if selection is not None:
        plan['selection'] = selection
    if continuation is not None:
        plan['continuation'] = continuation
    return plan


def _publish_plan(directory, plan, manifests):
    for manifest in manifests:
        case_dir = window_dir(directory, manifest['selector']['start'])
        case_dir.mkdir(parents=True, exist_ok=True)
        path = case_dir / 'window.json'
        if not trial._publish(path, manifest) and trial._read(path) != manifest:
            raise SummaryError('saved_window_differs_from_room')
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / 'room-plan.json'
    if not trial._publish(path, plan) and trial._read(path) != plan:
        raise SummaryError('room_plan_changed_use_another_trial')
    return plan


def _ordered_room(snapshot, source, room):
    rows = snapshot.conn.execute('''SELECT b.branch_id,b.position,r.id,length(r.content) AS chars,
            r.verified,r.authority,r.conflict_group_id,r.role,r.source_ref
        FROM records_v1 r LEFT JOIN records_v1_branch_memberships b ON b.record_rowid=r.id
        WHERE r.conversation_id=? AND r.source_kind=? ORDER BY b.position,r.id''', (room, source)).fetchall()
    if not rows or rows[0]['position'] is None or len({r['branch_id'] for r in rows}) != 1:
        raise SummaryError('single_complete_room_branch_required')
    first = rows[0]['position']
    if any(r['position'] != first + i for i, r in enumerate(rows)):
        raise SummaryError('room_positions_not_contiguous')
    return rows


def prepare(gateway, directory, source, room, *, start=None, count=None):
    with trial.room_snapshot(gateway) as snapshot:
        rows = _ordered_room(snapshot, source, room)
        return _prepare(snapshot, directory, source, room, rows, start, count)


def _prepare(snapshot, directory, source, room, rows, start, count, *, continuation=None):
    first = rows[0]['position']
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
    plan, manifests = _stage(snapshot, source, room, rows, selection, edition=edition, continuation=continuation)
    return _publish_plan(directory, plan, manifests)


def _window_counts(rows, source, edition, *, closed_end, view=None):
    """Plan within this disjoint range. Already frozen editions retain their exact cuts."""
    turns = edition in trial.TURN_EDITIONS and source == 'chatgpt-official-export-v1'
    regular = trial.MAX_WINDOW_RECORDS
    maximum = trial.MAX_TURN_RECORDS if turns else regular
    if turns and edition in sparse.WHOLE_EDITIONS:
        maximum = trial.MAX_SINGLE_REPLY_RECORDS
    n = len(rows)
    protected = set()
    if turns:
        # Even a range ending at a withheld record can keep its visible prefix
        # together. Only a confirmed end of turn can earn the extra slots.
        for start, row in enumerate(rows):
            if row['role'] != 'user':
                continue
            end = start + 1
            while end < n and rows[end]['role'] == 'assistant':
                end += 1
            if end - start > maximum or sum(r['chars'] for r in rows[start:end]) > trial.MAX_SOURCE_CHARS:
                continue
            closed = closed_end if end == n else rows[end]['role'] == 'user'
            if end - start <= regular or (closed and trial.closes_reply(rows[start:end], source, edition=edition, view=view)):
                protected.update(range(start + 1, end))

    offset = 0
    while offset < n:
        chars = count = 0
        for end in range(offset + 1, min(n, offset + maximum) + 1):
            chars += rows[end - 1]['chars']
            if chars > trial.MAX_SOURCE_CHARS:
                break
            if end in protected:
                continue
            if end - offset > regular:
                if not (closed_end if end == n else rows[end]['role'] == 'user'):
                    continue
                if not trial.closes_reply(rows[offset:end], source, edition=edition, view=view):
                    continue
            count = end - offset
        if not count:
            raise SummaryError('whole_record_exceeds_window_limit')
        yield count
        offset += count


def _stage(snapshot, source, room, rows, selection, *, edition=trial.EDITION, continuation=None):
    """Check a consecutive range before publishing. Keep hashes and links, never bodies."""
    branch, first = rows[0]['branch_id'], rows[0]['position']
    jobs, manifests, offset = [], [], 0
    closed_end = (len(rows) > trial.MAX_WINDOW_RECORDS and edition in trial.TURN_EDITIONS
                  and source == 'chatgpt-official-export-v1'
                  and ends_turn(snapshot.conn, snapshot.gateway.agent_id, (branch, room, source), rows[-1]['position']))
    for window_count in _window_counts(rows, source, edition, closed_end=closed_end, view=snapshot):
        window_start = first + offset
        selector = dict(source=source, room=room, branch=branch, start=window_start, count=window_count)
        manifest, _, prepared = trial.load_window(snapshot.gateway, selector, edition=edition, snapshot=snapshot)
        if manifests and manifest['branch_sha256'] != manifests[0]['branch_sha256']:
            raise SummaryError('room_changed_during_preparation')
        manifests.append(manifest)
        jobs.append(_job(manifest, prepared))
        offset += window_count
    return _room_plan(manifest, jobs, selection, continuation=continuation), manifests


def _official_leaf(branch):
    return bool(re.fullmatch(r'chatgpt_official_0current_[a-f0-9]{24}', branch))


def _inventory(snapshot):
    """One digest per visible official room, counting a shared branch ancestor only once."""
    conn = snapshot.conn
    visible, params = visible_record_rowids_query(conn, snapshot.gateway.agent_id)
    source = 'chatgpt-official-export-v1'
    rows = conn.execute(f'''SELECT r.conversation_id,r.record_id,r.message_id,r.content_sha256,r.role,
        r.created_at,r.verified,r.authority,r.conflict_group_id,r.source_ref,
        (SELECT group_concat(membership) FROM (
          SELECT json_array(b.branch_id,b.position) AS membership
          FROM records_v1_branch_memberships b WHERE b.record_rowid=r.id ORDER BY b.branch_id,b.position
        )) AS memberships
        FROM records_v1 r WHERE r.source_kind=? AND r.id IN ({visible})
        ORDER BY r.conversation_id,r.record_id''', [source, *params])
    counts, digests = Counter(), {}
    for row in rows:
        key = row['conversation_id']
        if key not in digests:
            digests[key] = hashlib.sha256()
        counts[key] += 1
        # Export package and shard names change even when the conversation did not.
        phase = _content_phase(source, row['source_ref'])
        digests[key].update(trial.compact([*row[1:9], phase, row['memberships']]) + b'\n')
    return {k: (counts[k], digest.hexdigest()) for k, digest in digests.items()}


def _room_records(snapshot, room):
    # Ignore branch membership only for counting. This cannot authorize a merge or a continuation.
    source = 'chatgpt-official-export-v1'
    rows = snapshot.conn.execute('''SELECT id,record_id,message_id,content_sha256,role,created_at,
        verified,authority,conflict_group_id,source_ref FROM records_v1 WHERE source_kind=? AND conversation_id=?''',
        (source, room))
    return {r['record_id']: (*r[2:9], _content_phase(source, r['source_ref'])) for r in rows
            if can_read_record(snapshot.conn, snapshot.gateway.agent_id, r['id'])}


def compare_exports(earlier, gateway):
    """Find likely work in two installed snapshots. This report cannot fund or run a writer."""
    if earlier.agent_id != gateway.agent_id:
        raise SummaryError('official_history_required')
    cases, actions = [], Counter()
    with trial.room_snapshot(earlier) as past, trial.room_snapshot(gateway) as current:
        old, now = _inventory(past), _inventory(current)
        for key in sorted(old.keys() | now.keys()):
            prior = old.get(key, (0,))[0]
            count = now.get(key, (0,))[0]
            item = dict(room=key, previous=prior, current=count)
            if not prior:
                action = 'newly_visible'
            elif not count:
                action = 'no_longer_visible'
            elif now[key] == old[key]:
                action = 'same_metadata'
            elif count <= prior:
                action = 'recheck_history'
            else:
                try:
                    info = _export_prefix(past, current, None, key, save=False)
                except SummaryError as exc:
                    action = 'recheck_history'
                    item['reason'] = str(exc)
                else:
                    action = 'append'
                    item['new_records'] = info['new_records']
                    item['prior_oversized'] = info['prior_oversized']
            if action == 'recheck_history':
                left, right = _room_records(past, key), _room_records(current, key)
                item['record_changes'] = dict(newly_visible=len(right.keys() - left.keys()),
                    no_longer_visible=len(left.keys() - right.keys()),
                    edited=sum(left[k] != right[k] for k in left.keys() & right.keys()))
            actions[action] += 1
            if action != 'same_metadata':
                cases.append(dict(item, action=action))
    return dict(schema='echo-summary-export-changes-v1', previous=trial.fingerprint(old), current=trial.fingerprint(now),
                actions=dict(actions), cases=cases, inherited_reviews=0,
                new_in_existing=sum(c.get('new_records', 0) for c in cases),
                new_needing_review=sum(c['record_changes']['newly_visible'] for c in cases if 'record_changes' in c),
                in_new_rooms=sum(c['current'] for c in cases if c['action'] == 'newly_visible'))


def _official_record(snapshot, row):
    # No writer limits apply to a local identity comparison. Read at most one
    # original at a time and never persist its content in the incremental plan.
    if (not row['verified'] or row['authority'] != 'official' or row['conflict_group_id']
            or not can_read_record(snapshot.conn, snapshot.gateway.agent_id, row['id'])):
        raise SummaryError('original_window_unavailable')
    item = snapshot.conn.execute('''SELECT record_id,message_id,role,source_kind,source_ref,created_at,
        content_sha256,content FROM records_v1 WHERE id=?''', (row['id'],)).fetchone()
    digest = hashlib.sha256(item['content'].encode()).hexdigest()
    if digest != item['content_sha256']:
        raise SummaryError('original_fingerprint_mismatch')
    phase = _content_phase(item['source_kind'], item['source_ref'])
    return (item['record_id'], item['message_id'], digest, item['role'], phase, item['created_at'])


def prepare_since_export(earlier, gateway, directory, room, *, save=False):
    """Plan newly arrived text even if earlier records have no summary yet."""
    with trial.room_snapshot(earlier) as past, trial.room_snapshot(gateway) as current:
        return _export_prefix(past, current, directory, room, save=save)


def _export_prefix(past, current, directory, room, *, save):
    source = 'chatgpt-official-export-v1'
    if past.gateway.agent_id != current.gateway.agent_id or not room.startswith('chatgpt-official:'):
        raise SummaryError('official_history_required')
    old = _ordered_room(past, source, room)
    rows = _ordered_room(current, source, room)
    if (len(rows) < len(old) or any(r[0]['position'] != 0 or not _official_leaf(r[0]['branch_id'])
                                  for r in (old, rows))):
        raise SummaryError('room_prefix_changed')
    tail, oversized = deque(maxlen=LOOKBACK), []
    for before, now in zip(old, rows):
        identity = _official_record(current, now)
        if _official_record(past, before) != identity:
            raise SummaryError('room_prefix_changed')
        if now['chars'] > trial.MAX_SOURCE_CHARS:
            oversized.append(now['position'])
            tail.clear()
        elif identity[3] in ('user', 'assistant') and identity[4] not in trial.PROCESS_PHASES:
            tail.append(now['position'])
    for now in rows[len(old):]:
        _official_record(current, now)
    added = len(rows) - len(old)
    prior = dict(prior_records=len(old), prior_dialogue=list(tail), prior_oversized=oversized,
                 previous_branch_sha256=past.revision((old[0]['branch_id'], room, source)))
    info = dict(prior, new_records=added, first_new=len(old) if added else None,
                prior_summary_status='not_assessed', inherited_reviews=0)
    if added and save:
        plan = _prepare(current, directory, source, room, rows, len(old), added, continuation=prior)
        info.update(plan=trial.fingerprint(plan), windows=len(plan['jobs']), reserved_usd=plan['reserved_usd'])
    return info


def prepare_append(gateway, directory, previous, *, save=False):
    """Freeze only a verified new suffix. Never transfer a verdict from an older branch revision."""
    if not previous or directory.resolve() in {p.resolve() for p in previous}:
        raise SummaryError('distinct_previous_room_trials_required')
    plans = [trial._read(p / 'room-plan.json') for p in previous]
    base = plans[0]
    if base['principal'] != gateway.agent_id or base.get('selection') or base.get('continuation'):
        raise SummaryError('complete_original_room_required')
    with trial.room_snapshot(gateway) as snapshot:
        rows = _ordered_room(snapshot, base['source'], base['room'])
        first = cursor = rows[0]['position']
        branch = rows[0]['branch_id']
        scope = (branch, base['room'], base['source'])
        # The official adapter hashes the current leaf into the branch name.
        # A new leaf can rename an otherwise identical single, linear history.
        # This exception is only for planning new work, never for using old verdicts.
        renamed = any(p['branch'] != branch for p in plans)
        if any(r['conflict_group_id'] for r in rows):
            raise SummaryError('room_prefix_conflict')
        if renamed and not (
                base['source'] == 'chatgpt-official-export-v1' and base['room'].startswith('chatgpt-official:')
                and all(_official_leaf(b) for b in [branch, *(p['branch'] for p in plans)])
                and all(r['verified'] and r['authority'] == 'official' for r in rows)):
            raise SummaryError('room_prefix_changed')
        history, missing = [], []
        tail = deque(maxlen=LOOKBACK)
        for path, plan in zip(previous, plans, strict=True):
            if (plan['principal'] != gateway.agent_id or any(plan[k] != base[k] for k in ('source', 'room'))
                    or not plan['jobs'] or plan['jobs'][0]['start'] != cursor
                    or plan.get('continuation', {}).get('plans', []) != history):
                raise SummaryError('room_append_chain_mismatch')
            stop = cursor + plan['records']
            if (stop > first + len(rows) or (branch != plan['branch'] and stop == first + len(rows))
                    or branch_fingerprint(snapshot.conn, scope, before=stop) != plan['branch_sha256']):
                raise SummaryError('room_prefix_changed')
            for job in plan['jobs']:
                case = window_dir(path, cursor)
                old = trial._read(case / 'window.json')
                selector = dict(source=base['source'], room=base['room'], branch=plan['branch'],
                                start=cursor, count=job['count'])
                if (job['start'] != cursor or old['selector'] != selector or old['edition'] in trial.JOINED_EDITIONS
                        or trial.fingerprint(old) != job['window'] or old['branch_sha256'] != plan['branch_sha256']):
                    raise SummaryError('room_append_chain_mismatch')
                active = {**selector, 'branch': branch}
                current, records, _ = trial.load_window(gateway, active, edition=old['edition'], snapshot=snapshot)
                # Compare the actual source, roles, clocks, contract and author input.
                if current != {**old, 'selector': active, 'branch_sha256': current['branch_sha256']}:
                    raise SummaryError('room_prefix_changed')
                for record in records:
                    if record['role'] in ('user', 'assistant') and trial.process_record_kind(record) is None:
                        tail.append(current['links'][record['record_id']]['position'])
                if not any((case / name).is_file() and trial._read(case / name).get('window') == job['window']
                           for name in ('revised-answer.json', 'first-answer.json')):
                    missing.append(cursor)
                cursor += job['count']
            if cursor != stop:
                raise SummaryError('room_append_chain_mismatch')
            history.append(trial.fingerprint(plan))
        count = first + len(rows) - cursor
        if any(not can_read_record(snapshot.conn, gateway.agent_id, r['id']) for r in rows[cursor-first:]):
            raise SummaryError('original_window_unavailable')
        info = dict(prior_records=cursor-first, prior_windows_without_answer=missing, new_records=count,
                    changed_official_leaf=renamed,
                    first_new=cursor if count else None, prior_dialogue=list(tail), inherited_reviews=0)
        if count and save:
            continuation = dict(plans=history, prior_records=cursor-first, prior_dialogue=list(tail))
            plan = _prepare(snapshot, directory, base['source'], base['room'], rows, cursor, count,
                            continuation=continuation)
            info.update(plan=trial.fingerprint(plan), windows=len(plan['jobs']), reserved_usd=plan['reserved_usd'])
        return info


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
    plan = _room_plan(manifest, [_job(manifest, prepared)], selection)
    return _publish_plan(directory, plan, [manifest])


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
    if not (Decimal(0) < amount <= room_limit <= min(cumulative_limit, Decimal(20))
            and cumulative_limit <= DeepSeekRoomLedger.ceiling):
        raise SummaryError('room_exceeds_authorized_limit')
    child = directory / 'room-budget.json'
    allocation = 'room-allocation:' + approved
    binding_path, binding = allocation_binding(directory, approved)
    cabinet_id = binding['cabinet']
    requests = {j['window']: j['request'] for j in plan['jobs']}
    with DeepSeekRoomLedger(parent_path) as parent:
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


def _current_job(gateway, directory, plan, job, *, snapshot=None):
    case_dir = window_dir(directory, job['start'])
    window = trial.current(gateway, case_dir, snapshot=snapshot)
    expected = dict(source=plan['source'], room=plan['room'], branch=plan['branch'],
                    start=job['start'], count=job['count'])
    if (trial.fingerprint(window[0]) != job['window'] or window[0]['selector'] != expected
            or window[0]['branch_sha256'] != plan['branch_sha256']):
        raise SummaryError('room_window_no_longer_matches')
    return case_dir, window


def _inspect_room(gateway, directory, plan, *, observe=None, snapshot=None, assistant=None):
    """Replay current originals once. The audit always describes the preserved first drafts."""
    if gateway.agent_id != plan['principal']:
        raise SummaryError('original_window_unavailable')
    groups, missing_phases, issues = Counter(), Counter(), Counter()
    required_phases = Counter()
    activity_originals = 0
    compression = Counter()
    bands = Counter()
    rewrite_queue = []
    routes = Counter()
    annotated = Counter()
    latest = Counter()
    fallback = Counter()
    correction_target_count = 0
    source_reviews = Counter()
    details, cited_spans, source_records, source_chars = [], 0, 0, 0
    adjacent_corrections = []
    for index, job in enumerate(plan['jobs']):
        case_dir, window = _current_job(gateway, directory, plan, job, snapshot=snapshot)
        row = dict(start=job['start'], window=job['window'])
        revised = (case_dir / 'revised-answer.json').is_file()
        ready = False
        audit = diagnostics = None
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
                first = trial.inspect_answer(case_dir, window)
                receipt, audit, _, diagnostics, eligible = first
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
                effective = first
                if not revised:
                    effective = trial.with_process_notes(case_dir, window, first)
                    ready = effective[-1]
                attached = effective[0].get('process_notes')
                if attached:
                    row['process_appendix'] = trial.fingerprint(attached)
                    annotated.update(windows=1, records=len(missing), notes=len(attached['entries']))
                else:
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
                    elif attached and rid in missing:
                        pointer = {**pointer, 'delivery': 'process_note', 'id': rid}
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
                    if verdict['answer'] == trial.fingerprint(effective[0]):
                        source_reviews['first_pass' if verdict['passed'] else 'first_fail'] += 1
        if (case_dir / 'revision-review.json').is_file():
            if trial.read_trial(case_dir, window).get('reviewed_for_window'):
                source_reviews['reviewed_local_revision'] += 1
        if row['state'] in ('no_parseable_first_draft', 'invalid_draft'):
            row['fallback_originals'] = [pointers[record['record_id']] for record in window[1]]
        # Keep initial defects visible, even when a distinct revision now passes.
        if revised:
            try:
                current = trial.checked_answer(case_dir, window, revised=True)
            except SummaryError as exc:
                row['revision_error'] = str(exc)
            else:
                row['revision'] = trial.fingerprint(current[0])
                ready = current[-1]
        if window[0]['edition'] in sparse.EDITIONS and (case_dir / 'deepseek-final.json').is_file():
            # Account for first replies, including interrupted ones. Never turn a
            # size verdict into semantic approval or overwrite the repair queue.
            route = 'check_originals'
            if row.get('reason') == 'first_response_incomplete_use_original_recall':
                route = 'split_incomplete'
            elif audit is not None and receipt['provider'] == 'deepseek':
                response = trial._read(case_dir / 'deepseek-final.json')['final']['final_content']
                dialogue = (r['content'] for r in window[1] if trial.process_record_kind(r) is None)
                sizes = sparse.measure(receipt['answer'], window[0]['source_chars'], len(response), dialogue=dialogue)
                if window[0]['edition'] in sparse.CONCISE_EDITIONS:
                    # A hypothetical local layout is not a discount on the wire budget.
                    sizes.update(sparse.table_measure(receipt['answer']))
                    sizes.update(source_bytes=sum(len(r['content'].encode('utf-8')) for r in window[1]),
                                 response_bytes=len(response.encode('utf-8')))
                size_route = sizes.pop('route')
                if eligible and not row.get('correction_targets_to_review'):
                    route = size_route
                row['first_size'] = sizes
                check = sparse.body_check(sizes)
                row['body_check'] = check
                bands[check['band']] += 1
                if check['rewrite']:
                    # Keep only a pointer, including any higher priority source check.
                    rewrite_queue.append(dict(start=job['start'], window=job['window'],
                                              first_answer=row['first_answer'], route=route))
                compression.update(sizes)
            row['first_route'] = route
            routes[route] += 1
        # A window isolated between held originals can contain nothing but app
        # activity. Keep the failed draft and original fallback, not an invented event.
        if not ready:
            kinds = {trial.process_record_kind(r) for r in window[1]}
            if kinds <= {'elapsed_time', 'activity_label'}:
                row['display_only'] = True
                latest['display_only_unresolved'] += 1
                reason = 'display_only'
            elif None in kinds:
                reason = 'contains_dialogue'
            else:
                reason = 'process_only'
            fallback[reason] += 1
            row['current_fallback'] = reason
        latest['ready_for_source_review' if ready else 'unresolved'] += 1
        if revised:
            latest['revisions'] += 1
        groups[row['state']] += 1
        details.append(row)
        if observe is not None:
            observe(case_dir, window, row, corrections)
        if assistant is not None:
            assistant.observe(window, row, audit, diagnostics)
    if (source_records, source_chars) != (plan['records'], plan['chars']):
        raise SummaryError('room_window_totals_changed')
    totals = dict(windows=dict(groups), current_drafts=dict(latest), current_fallback=dict(fallback),
                  source_records=source_records, source_chars=source_chars,
                  uncited_records_by_phase=dict(missing_phases), uncited_activity_in_originals=activity_originals,
                  still_requires_citation_by_phase=dict(required_phases),
                  diagnostic_counts=dict(issues), exact_cited_spans=cited_spans, source_reviews=dict(source_reviews),
                  adjacent_correction_pairs=len(adjacent_corrections), correction_targets_to_review=correction_target_count)
    if routes:
        totals['first_routes'] = dict(routes)
        totals['measured_drafts'] = dict(compression)
        totals['body_bands'] = dict(bands)
        totals['rewrite_count'] = len(rewrite_queue)
        totals['body_percent'] = sparse.body_percent(compression)
    if annotated:
        totals['process_appendix'] = dict(annotated)
    report = dict(schema='echo-room-summary-source-audit-v4', plan=trial.fingerprint(plan), totals=totals,
                  first_drafts=details, adjacent_correction_reviews=adjacent_corrections, semantic_approval_granted=False)
    if routes:
        report['rewrite_queue'] = rewrite_queue
    return report


def audit_room(gateway, directory, plan):
    with trial.room_snapshot(gateway) as snapshot:
        saved = _inspect_room(gateway, directory, plan, snapshot=snapshot)
    path = directory / ('audit-' + trial.fingerprint(saved) + '.json')
    trial._publish(path, saved)
    return {**saved['totals'], 'file': path.name}


def triage_room(gateway, directory, plan, *, joined=()):
    """Count each source position once, even when a reviewed edition spans multiple drafts."""
    with trial.room_snapshot(gateway) as snapshot:
        queue, _ = collect_reviews(snapshot, directory, plan, joined)
        return queue


def collect_reviews(snapshot, directory, plan, joined, *, assistant=None):
    """Build the queue and its exact underlying audit in one pass over the same originals."""
    gateway = snapshot.gateway
    batches = []

    def observe(case_dir, window, row, corrections):
        batches.append(review_queue.observe(case_dir, window, row, corrections))

    audit = _inspect_room(gateway, directory, plan, observe=observe, snapshot=snapshot, assistant=assistant)
    supplements = []
    for other in joined:
        alternate = trial._read(other / 'room-plan.json')
        if (len(alternate['jobs']) != 1 or any(alternate[k] != plan[k] for k in
                ('principal', 'source', 'room', 'branch', 'branch_sha256'))):
            raise SummaryError('joined_review_scope_mismatch')
        case_dir, window = _current_job(gateway, other, alternate, alternate['jobs'][0], snapshot=snapshot)
        supplements.append(review_queue.joined_credit(case_dir, window))
    return review_queue.build(audit, batches, supplements), audit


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
            for key in ('process_record_count', 'process_note_count'):
                if key in card:
                    entry[key] = card[key]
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
    append = actions.add_parser('prepare-append', help='Check previous plans, then freeze only newly added records.')
    append.add_argument('--from-trial', action='append', required=True, help='Repeat in order, starting with the whole room.')
    append.add_argument('--save', action='store_true', help='Freeze new windows only. No funding or model calls.')
    since = actions.add_parser('prepare-since-export', help='Compare an older official snapshot without needing old summaries.')
    since.add_argument('--previous-db', required=True, type=Path)
    since.add_argument('--room', required=True)
    since.add_argument('--save', action='store_true', help='Freeze new windows only. No funding or model calls.')
    compare = actions.add_parser('compare-exports', help='Find changed official rooms. No author requests.')
    compare.add_argument('--previous-db', required=True, type=Path)
    compare.add_argument('--save', action='store_true', help='Store a private change list without chat text.')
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
    if args.action == 'prepare-append':
        names.extend(args.from_trial)
    if args.action == 'triage':
        names.extend(args.joined)
    if not all(re.fullmatch(r'[a-z0-9][a-z0-9-]{0,45}', name) for name in names):
        parser.error('invalid trial name')
    directory = single.transport.protected(single.PRIVATE_ROOT / 'real-summary-rooms' / args.trial)
    if args.action == 'compare-exports':
        gateway = ReadonlyGateway.from_environment()
        earlier = ReadonlyGateway(str(args.previous_db.resolve(strict=True)), gateway.agent_id)
        report = compare_exports(earlier, gateway)
        result = {k: report[k] for k in ('actions', 'new_in_existing', 'new_needing_review',
                                         'in_new_rooms', 'inherited_reviews')}
        if args.save:
            directory.mkdir(parents=True, exist_ok=True)
            path = directory / ('export-changes-' + trial.fingerprint(report) + '.json')
            if not trial._publish(path, report) and path.read_bytes() != trial.compact(report):
                raise SummaryError('existing_export_comparison_differs')
            result['file'] = path.name
    elif args.action == 'prepare-since-export':
        gateway = ReadonlyGateway.from_environment()
        earlier = ReadonlyGateway(str(args.previous_db.resolve(strict=True)), gateway.agent_id)
        result = prepare_since_export(earlier, gateway, directory, args.room, save=args.save)
    elif args.action == 'prepare-append':
        previous = [single.transport.protected(directory.parent / name) for name in args.from_trial]
        result = prepare_append(ReadonlyGateway.from_environment(), directory, previous, save=args.save)
    elif args.action in ('prepare', 'prepare-joined'):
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
