"""One-off conversion of legacy-format records (2026-12 and earlier) into the trading log format.

Used for the daily input snapshots (precondition for removing the legacy decoder, REMOVE_AFTER=2027-01-25) and for
paired demo samples. ``convert(lines)`` takes the raw legacy lines of one day (any number of runs) and returns new-format
lines. Principles:

* nothing is invented: a legacy fact that has a form in the new format is mapped to it; a legacy fact that has none
  (``mt5_deal``, ``fill_fact``, ``account_flow_coverage``, position events, funds-only account observations, ...) is carried
  losslessly as ``ext`` records ``{"name": <legacy kind>, "fields": <non-null legacy fields>}``, so a reader decides what
  it needs; the snapshot tool only replaces a day when the readers' digests of both sides are equal;
* identity is lifted into one ``run_start`` per legacy run; every line is validated against the format file, and a
  record that does not validate is carried as ``ext`` instead of being dropped.
"""
from __future__ import annotations

import json

from .decode import InvalidRecord, _validate_payload
from .emit import bar_payload, dumps, envelope, order_intent_payload, without_nulls

NAUTILUS = {'order_initialized': 'OrderInitialized', 'order_denied': 'OrderDenied', 'order_submitted': 'OrderSubmitted',
            'order_accepted': 'OrderAccepted', 'order_rejected': 'OrderRejected', 'order_canceled': 'OrderCanceled',
            'order_expired': 'OrderExpired', 'order_updated': 'OrderUpdated', 'order_filled': 'OrderFilled'}
GENERIC_EVENT = {'SUBMITTED': 'order_submitted', 'ACCEPTED': 'order_accepted', 'REJECTED': 'order_rejected',
                 'CANCELED': 'order_canceled', 'EXPIRED': 'order_expired'}
PASS_THROUGH = {'heartbeat', 'market_health', 'risk_check', 'signal', 'calculation', 'exception', 'lifecycle'}
_EVENT_MAPPED = {'client_order_id', 'venue_order_id', 'instrument_id', 'account_id', 'strategy_id', 'event_id', 'ts_event',
                 'ts_init', 'trade_id', 'order_side', 'side', 'last_qty', 'quantity', 'last_px', 'price', 'currency',
                 'position_id', 'liquidity_side', 'reconciliation', 'commission', 'commission_currency',
                 'framework_strategy_id', 'framework_account_id', 'order_reference', 'trace_id', 'phase',
                 'instrument_metadata', 'clock_domain', 'timing_origin', 'revision', 'correction_of', 'correction_kind',
                 'execution_source_ts_ns'}


def _is_legacy(obj):
    return isinstance(obj, dict) and 'schema_version' in obj


def _valid(kind, payload):
    try:
        _validate_payload(kind, payload)
        return True
    except InvalidRecord:
        return False


def _event_body(kind, f):
    body = {'type': NAUTILUS[kind], 'strategy_id': f.get('framework_strategy_id') or f.get('strategy_id'),
            'instrument_id': f.get('instrument_id'), 'client_order_id': f.get('client_order_id'),
            'venue_order_id': f.get('venue_order_id'), 'account_id': f.get('framework_account_id') or f.get('account_id'),
            'event_id': f.get('event_id'), 'ts_event': f.get('ts_event'), 'ts_init': f.get('ts_init')}
    if kind == 'order_filled':
        body.update(trade_id=f.get('trade_id'), order_side=f.get('order_side') or f.get('side'),
                    last_qty=f.get('last_qty') or f.get('quantity'), last_px=f.get('last_px') or f.get('price'),
                    currency=f.get('currency'), position_id=f.get('position_id'),
                    liquidity_side=f.get('liquidity_side'), reconciliation=f.get('reconciliation'))
        if f.get('commission') is not None:
            body['commission'] = f"{f['commission']} {f.get('commission_currency') or f.get('currency')}"
    return body


class _Run:
    def __init__(self, record):
        self.run = record['run_id']
        self.seq = 0
        self.record = record
        self.requests, self.references, self.decisions, self.quotes, self.started = {}, {}, {}, {}, False


def convert(lines):
    records = [json.loads(line) for line in lines if line.strip()]
    for record in records:
        if not _is_legacy(record):
            raise ValueError('convert() takes legacy-format records only')
    native = {(r['fields'].get('client_order_id'), r['kind']) for r in records if r['kind'] in NAUTILUS}
    out, runs = [], {}

    def emit(state, kind, obs, payload, **kw):
        payload = without_nulls(payload)
        if not _valid(kind, payload):
            raise InvalidRecord(f'{kind} payload does not satisfy the format file')
        state.seq += 1
        out.append(dumps(envelope(state.run, state.seq, kind, obs, payload, **kw)))

    def carry(state, record):
        emit(state, 'ext', record['observed_ts_ns'], {'name': record['kind'], 'fields': without_nulls(record.get('fields', {}))},
             ts=record.get('source_ts_ns'), mono=record.get('observed_mono_ns'))

    def attempt(state, record, kind, obs, payload, **kw):
        """Emit the mapped record, or carry the legacy fact whole when it does not satisfy the format."""
        try:
            emit(state, kind, obs, payload, **kw)
        except InvalidRecord:
            carry(state, record)

    def intent(state, cid, dispatch):
        slot = state.requests.pop(cid, None)
        if slot is None:
            return
        reference = state.references.get(cid)
        quote = state.quotes.get(cid)
        payload = order_intent_payload(slot, dispatch, decision=state.decisions.pop(cid, None), reference=reference)
        if quote and 'quote' in payload:
            payload['quote'].update({k: quote[k] for k in ('bid_price', 'ask_price') if quote.get(k) is not None})
        elif quote:
            payload['quote'] = {k: quote[k] for k in ('bid_price', 'ask_price') if quote.get(k) is not None}
        mono = dispatch.get('__mono') or slot.get('submit_mono_ns')
        emit(state, 'order_intent', dispatch.get('__obs') or slot.get('__obs'), payload, mono=mono)

    for record in records:
        kind, f = record['kind'], record.get('fields', {})
        state = runs.get(record['run_id'])
        if state is None:
            state = runs[record['run_id']] = _Run(record)
            emit(state, 'run_start', record['observed_ts_ns'], {
                'source': record['source'], 'strategy_id': record['strategy_id'], 'account_id': record['account_id'],
                'trade_learn': 'legacy-converted', 'nautilus': 'unknown', 'clock_domain': 'unknown',
                'framework_strategy_id': f.get('framework_strategy_id'), 'framework_account_id': f.get('framework_account_id'),
                'volume_available': True})
        obs, ts, mono = record['observed_ts_ns'], record.get('source_ts_ns'), record.get('observed_mono_ns')
        if kind == 'bar_observation':
            try:
                attempt(state, record, 'bar', obs, bar_payload(f), ts=ts)
            except KeyError:
                carry(state, record)
        elif kind in NAUTILUS:
            body = _event_body(kind, f)
            ext = {}
            if kind == 'order_filled' and f.get('order_reference'):
                ext['order_reference'] = f['order_reference']
            legacy = {k: v for k, v in f.items() if k not in _EVENT_MAPPED and v is not None}
            if legacy:
                ext['adapter'] = {'legacy_fields': legacy}
            for name in ('revision', 'correction_of', 'correction_kind', 'execution_source_ts_ns'):
                if f.get(name) is not None:
                    body[name] = f[name]
            attempt(state, record, kind, obs, body, ts=ts, mono=mono, ext=ext or None)
        elif kind == 'order_event':
            mapped = GENERIC_EVENT.get(f.get('kind'))
            if mapped and (f.get('client_order_id'), mapped) not in native:
                body = {'type': NAUTILUS[mapped], 'instrument_id': f.get('instrument'),
                        'client_order_id': f.get('client_order_id'), 'venue_order_id': f.get('venue_order_id'),
                        'account_id': f.get('account_id'), 'event_id': 'legacy:' + record['record_id'],
                        'ts_event': f.get('source_ts_ns') or ts, 'ts_init': f.get('recorded_ns') or obs}
                attempt(state, record, mapped, obs, body, ts=ts, mono=mono)
            elif not mapped:
                carry(state, record)
            # a generic event whose native counterpart exists is the same fact: not written twice
        elif kind == 'submit_request':
            state.requests[f['client_order_id']] = dict(f, submit_mono_ns=f.get('submit_mono_ns', mono), __obs=obs)
        elif kind == 'order_context' and f.get('context_type') == 'submit_reference':
            state.references[f['client_order_id']] = dict(f['reference'], reference_id=f.get('reference_id'))
        elif kind == 'order_context' and f.get('stage') == 'tl_submit_entry':
            state.decisions[f['client_order_id']] = dict(observed_mono_ns=mono, observed_ts_ns=obs,
                                                         market_callback_entry=f.get('market_callback_entry'))
        elif kind == 'order_context' and f.get('stage') == 'tl_order_notification_entry':
            ev = f.get('native_evidence') or {}
            attempt(state, record, 'order_notify', obs, {
                'client_order_id': f['client_order_id'], 'instrument_id': f.get('instrument_id'),
                'status': str(f['tl_status']) if f.get('tl_status') is not None else None,
                'cumulative_filled_qty': f.get('tl_cumulative_filled_qty'), 'trade_ids': ev.get('trade_ids')}, mono=mono)
        elif kind == 'order_context':
            carry(state, record)  # tradelearn_intent and other contexts: carried whole
        elif kind == 'market_quote':
            state.quotes[f.get('client_order_id')] = f
        elif kind == 'submit_dispatch':
            if f.get('client_order_id') in state.requests:
                intent(state, f['client_order_id'], dict(f, __obs=obs, __mono=mono))
            else:
                carry(state, record)
        elif kind == 'account_observation':
            info = (f.get('native_info') or {}).get('observation_v2')
            if not info:
                carry(state, record)
                continue
            acct, ccy = info['account'], info['account']['currency']
            account_id = f.get('framework_account_id') or f.get('account_id')
            state_body = {'type': 'AccountState', 'account_id': account_id, 'account_type': f.get('account_type') or 'MARGIN',
                          'is_reported': True,
                          'balances': [{'currency': ccy, 'total': acct['equity'], 'locked': acct.get('margin_used'),
                                        'free': acct.get('available_margin')}],
                          'ts_event': f.get('source_ts_ns'), 'ts_init': f.get('source_init_ts_ns') or f.get('source_ts_ns')}
            exposure = None
            if 'positions' in info:
                value = sum(float(p['market_value']) for p in info['positions'])
                exposure = {'value': acct.get('gross_exposure') or format(value, 'f'),
                            'method': info.get('positions_method'), 'ccy': ccy, 'ts': info.get('positions_ts_ns')}
            reports = [{'account_id': account_id, 'instrument_id': p['instrument'], 'position_side': p['side'],
                        'quantity': p['qty'], 'venue_position_id': p.get('position_id'),
                        'ts_last': info.get('positions_ts_ns')} for p in info.get('positions', [])]
            snapshot_seq = state.seq + 1
            attempt(state, record, 'account_snapshot', obs,
                    {'state': state_body, 'positions': {'complete': bool(info.get('positions_complete')), 'reports': reports}},
                    ts=ts, mono=mono,
                    ext={'account': {k: acct.get(k) for k in ('equity', 'balance', 'available_margin', 'margin_used',
                                                              'unrealized_pnl', 'margin_position_initial')},
                         'gross_exposure': exposure,
                         'positions': {p['instrument']: {'market_value': p['market_value'], 'valuation': p['valuation'],
                                                         'avg_price': p.get('avg_price'), 'qty_unit': p.get('qty_unit'),
                                                         'mark_price': p.get('mark_price'), 'position_id': p.get('position_id'),
                                                         'unrealized_pnl': p.get('unrealized_pnl')}
                                       for p in info.get('positions', [])} or None})
            close = info.get('session_close')
            if close:
                attempt(state, record, 'session_close', obs, {
                    'calendar': close['calendar'], 'close_ts_ns': close['close_ts_ns'], 'trade_date': close['day'],
                    'previous_day': close.get('previous_day'), 'pnl': close.get('pnl'),
                    'valid_until_ts_ns': close.get('valid_until_ts_ns'), 'benchmark': close.get('benchmark'),
                    'late_sample': close.get('late_sample'), 'snapshot_seq': snapshot_seq,
                    'account': dict({k: v for k, v in acct.items() if k in ('equity', 'balance', 'available_margin',
                                                                            'margin_used', 'unrealized_pnl') and v is not None}, ccy=ccy)})
        elif kind in PASS_THROUGH:
            payload = {k: v for k, v in f.items() if v is not None}
            if kind == 'heartbeat':
                payload = {}
            elif kind == 'lifecycle':
                payload = {'phase': payload.get('state', 'unknown')}
            attempt(state, record, kind, obs, payload, ts=ts, mono=mono)
        else:
            carry(state, record)  # fill_fact, mt5_deal, mt5_deal_coverage, account_flow_coverage, position_*, clock_calibration, ...
    for state in runs.values():  # a request that never dispatched keeps its decision/submit clocks
        for cid, slot in list(state.requests.items()):
            intent(state, cid, {'__obs': slot.get('__obs'), '__mono': slot.get('submit_mono_ns')})
    return out
