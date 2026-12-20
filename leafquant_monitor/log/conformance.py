"""Conformance checks of a recorded run against the trading log format (the release gate of every adapter combination).

``check(lines, expect=...)`` returns a list of failures (empty = conforming). Run it on the local segment files of a real
node run (TL + official IB / TL + tl-store MT5 / TL + tl-store cTrader)::

    python -m leafquant_monitor.log.conformance <files or dirs> --source MT5 --require-fill-detail
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .decode import Decoder, InvalidRecord, LegacyRecord
from .timing import TimingIndex

RESPONSE = ('order_accepted', 'order_rejected')
ORDER_EVENTS = {'order_initialized', 'order_denied', 'order_submitted', 'order_accepted', 'order_rejected',
                'order_canceled', 'order_expired', 'order_updated', 'order_filled', 'order_pending_update',
                'order_pending_cancel', 'order_modify_rejected', 'order_cancel_rejected', 'order_triggered',
                'order_emulated', 'order_released'}
HEARTBEAT_SLACK_NS = 75 * 10**9   # account_snapshot heartbeat is 60 s


def check(lines, *, source=None, account_id=None, require_fill_detail=False, require_account=True,
          require_delays=True, expect_session_close=False):
    failures, decoder, index, records = [], Decoder(), TimingIndex(), []
    for number, line in enumerate(lines, 1):
        try:
            record = decoder.feed(line)
        except LegacyRecord:
            failures.append(f'line {number}: legacy-format line in a new-format run')
            continue
        except InvalidRecord as exc:
            failures.append(f'line {number}: {exc}')
            continue
        records.append(record)
        index.feed(record)
    if not records:
        return failures + ['no records']
    if records[0].kind != 'run_start':
        failures.append('the first record is not run_start')
    starts = [r for r in records if r.kind == 'run_start']
    for r in starts:
        if source and r.payload.get('source') != source:
            failures.append(f'run_start source {r.payload.get("source")!r} != {source!r}')
        if account_id and r.payload.get('account_id') != account_id:
            failures.append(f'run_start account_id {r.payload.get("account_id")!r} != {account_id!r}')
        if r.payload.get('clock_domain') in (None, 'legacy_unspecified'):
            failures.append('run_start clock_domain is not declared (delays cannot be computed)')
    if any(r.kind.startswith('position_') or r.kind in ('order_context', 'submit_request') for r in records):
        failures.append('a kind of the old format was written')
    # orders: intent before any event, response for orders that fill, details
    first_seq, intent_seq, fills = {}, {}, {}
    for r in records:
        cid = r.payload.get('client_order_id')
        if cid is None:
            continue
        key = (r.run, cid)
        if r.kind == 'order_intent':
            intent_seq.setdefault(key, r.seq)
        elif r.kind in ORDER_EVENTS:
            first_seq.setdefault(key, r.seq)
            if r.kind == 'order_filled':
                fills.setdefault(key, []).append(r)
    for key, seq in first_seq.items():
        if key not in intent_seq:
            failures.append(f'order {key[1]}: events without an order_intent')
        elif intent_seq[key] > seq:
            failures.append(f'order {key[1]}: order_intent (seq {intent_seq[key]}) written after its first event (seq {seq})')
    details = {(r.run, r.payload['client_order_id'], r.payload['trade_id']) for r in records if r.kind == 'fill_detail'}
    for key, rows in fills.items():
        responses = [r for r in records if r.run == key[0] and r.payload.get('client_order_id') == key[1]
                     and r.kind in RESPONSE]
        if key in intent_seq and not responses:
            failures.append(f'order {key[1]}: a fill without an OrderAccepted/OrderRejected response')
        for r in rows:
            if r.mono is None:
                failures.append(f'order {key[1]}: order_filled without a monotonic receipt clock')
            if require_fill_detail and (key[0], key[1], r.payload.get('trade_id')) not in details:
                failures.append(f'order {key[1]} trade {r.payload.get("trade_id")}: no fill_detail')
    # startup flatten: every flatten order is an ordinary traceable order
    flatten = [r for r in records if r.kind == 'lifecycle' and r.payload.get('phase') == 'startup_flatten']
    if flatten and not any(r.payload.get('state') == 'released' for r in flatten):
        failures.append('startup_flatten engaged but never released')
    # rebalance batches: nothing may follow a terminal phase of the same batch
    ended = set()
    for r in records:
        if r.kind != 'rebalance_batch':
            continue
        key = (r.run, r.payload['batch_id'])
        if key in ended:
            failures.append(f'rebalance batch {key[1]}: phase {r.payload["phase"]} after its terminal phase')
        if r.payload['phase'] in ('completed', 'aborted'):
            ended.add(key)
    # account snapshots
    snaps = [r for r in records if r.kind == 'account_snapshot']
    if require_account:
        if not snaps:
            failures.append('no account_snapshot')
        elif not any(s.payload['positions']['complete'] and s.payload['open_orders']['complete'] for s in snaps):
            failures.append('no complete account_snapshot (positions and open_orders)')
        for a, b in zip(snaps, snaps[1:]):
            if a.run == b.run and b.obs - a.obs > HEARTBEAT_SLACK_NS and records[-1].obs - b.obs > 0:
                failures.append(f'account_snapshot gap of {(b.obs - a.obs) / 1e9:.0f} s (heartbeat is 60 s)')
                break
    if expect_session_close and not any(r.kind == 'session_close' for r in records):
        failures.append('no session_close although a session closed during the run')
    if require_delays and fills:
        computed = [index.for_fill(r) for rows in fills.values() for r in rows]
        if not any(t.get('response_ms') is not None and t.get('reported_ms') is not None for t in computed):
            failures.append('no fill has a computable response and fill delay')
    return failures


def _read(paths):
    from .cli import find_files
    for path in find_files(paths):
        for line in path.read_text(encoding='utf-8').splitlines():
            if line.strip():
                yield line


def main(argv=None):
    parser = argparse.ArgumentParser(prog='python -m leafquant_monitor.log.conformance')
    parser.add_argument('paths', nargs='+')
    parser.add_argument('--source')
    parser.add_argument('--account-id')
    parser.add_argument('--require-fill-detail', action='store_true')
    parser.add_argument('--no-account', action='store_true')
    parser.add_argument('--expect-session-close', action='store_true')
    args = parser.parse_args(argv)
    failures = check(_read(args.paths), source=args.source, account_id=args.account_id,
                     require_fill_detail=args.require_fill_detail, require_account=not args.no_account,
                     expect_session_close=args.expect_session_close)
    for failure in failures:
        print('FAIL', failure)
    print('conforming' if not failures else f'{len(failures)} failure(s)')
    return 1 if failures else 0


if __name__ == '__main__':
    sys.exit(main())
