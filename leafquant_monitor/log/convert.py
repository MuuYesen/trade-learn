"""One-off conversion of legacy-format records (2026-12 and earlier) into the trading log format.

Used for the daily input snapshots (precondition for removing the legacy decoder, REMOVE_AFTER=2027-01-25) and for
paired demo samples. ``convert(lines, run_suffix=...)`` takes the raw legacy lines of one segment (a day, a file; any number of
runs) and returns new-format lines. Each converted run is named ``<original run>~<run_suffix>``: two segments of
the same original run converted separately restart their ``seq`` at 1 and must not collide in one decoder stream. Principles:

* nothing is invented: a legacy fact that has a form in the new format is mapped to it; a legacy fact that has none
  (``mt5_deal``, ``fill_fact``, ``account_flow_coverage``, position events, funds-only account observations, ...) is carried
  losslessly as ``ext`` records ``{"name": <legacy kind>, "fields": <non-null legacy fields>}``, so a reader decides what
  it needs; the snapshot tool only replaces a day when the readers' digests of both sides are equal;
* identity is lifted into one ``run_start`` per legacy run; every line is validated against the format file, and a
  record that does not validate is carried as ``ext`` instead of being dropped.
"""
from __future__ import annotations

import json
import re

from .decode import InvalidRecord, _validate_payload
from .emit import bar_payload, dumps, envelope, order_intent_payload, without_nulls

# A converted run whose legacy records carry no clock domain: the monotonic clocks are of an unknown domain, so readers
# must not subtract them (latency stays missing, exactly as in the legacy calculation). Declared, never guessed.
LEGACY_CLOCK_DOMAIN = 'legacy_unspecified'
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


def _order_report(o):
    """Legacy strategy-cache open order -> OrderStatusReport-shaped dict (names of the Nautilus report)."""
    return without_nulls({'account_id': o.get('account_id'), 'instrument_id': o.get('instrument_id'),
                          'client_order_id': o.get('client_order_id'), 'venue_order_id': o.get('venue_order_id'),
                          'order_side': o.get('side'), 'quantity': o.get('quantity'), 'price': o.get('price'),
                          'filled_qty': o.get('filled_qty'), 'order_status': o.get('status'), 'ts_last': o.get('ts_last')})


def _plain(value):
    return format(value, 'f') if not isinstance(value, str) else value


def _realized_from_fill_fact(f):
    out = {'status': f.get('pnl_status') or 'unknown', 'position_effect': f.get('position_effect') or 'OPEN'}
    if f.get('realized_pnl') is not None:
        out.update(amount=f['realized_pnl'], ccy=f.get('pnl_ccy') or f.get('quote_ccy'))
    for key in ('fee_gross_paid', 'fee_gross_rebate'):
        if f.get(key) is not None:
            out[key] = f[key]
    if out['status'] == 'complete' and 'amount' not in out:
        out['status'] = 'unknown'
    return out


def _text_abs(text):
    return str(text).lstrip('+-')


def _realized_from_deal(f):
    """Native MT5 deal: net = profit + swap + commission + fee (native sign: negative = charged).

    Number texts are kept as the broker wrote them: a component that is the only charge/rebate is carried verbatim; a
    sum is only formed where two components really add up.
    """
    from decimal import Decimal
    close = f['entry'] == 1
    commission, fee = Decimal(f['commission']), Decimal(f['fee'])
    charged = [t for t, v in ((f['commission'], commission), (f['fee'], fee)) if v < 0]
    returned = [t for t, v in ((f['commission'], commission), (f['fee'], fee)) if v > 0]

    def side(parts, zero_text):
        if not parts:
            return _text_abs(zero_text)
        if len(parts) == 1:
            return _text_abs(parts[0])
        return format(sum(Decimal(_text_abs(t)) for t in parts), 'f')

    out = {'status': 'complete' if close else 'not_applicable', 'position_effect': 'CLOSE' if close else 'OPEN',
           'fee_gross_paid': side(charged, f['commission']), 'fee_gross_rebate': side(returned, f['commission'])}
    if close:
        net = Decimal(f['profit']) + Decimal(f['swap']) + commission + fee
        out.update(amount=format(net, 'f'), ccy=f.get('currency') or 'USD', gross_realized_pnl=f['profit'], swap=f['swap'])
    return out


class _Run:
    def __init__(self, record, run_suffix):
        self.run = f"{record['run_id']}~{run_suffix}"
        self.seq = 0
        self.record = record
        self.requests, self.references, self.decisions, self.quotes, self.started = {}, {}, {}, {}, False
        self.reference_records, self.used_references = {}, set()
        self.details, self.detail_records, self.used_details = {}, {}, set()


def _fill_detail(state, record, trade, client_order_id, instrument_id, realized, attempt):
    done = state.__dict__.setdefault('details_done', set())
    if trade in done:
        return  # one detail per execution, whatever number of native fill revisions or replays carried it
    done.add(trade)
    attempt(state, record, 'fill_detail', record['observed_ts_ns'],
            {'trade_id': trade, 'client_order_id': client_order_id, 'instrument_id': instrument_id, 'realized': realized},
            ts=record.get('source_ts_ns'))


def _synthesize_fill(state, record, kind, f, trade, extra, attempt, facts):
    """A native execution without a native order_filled that day: a standard order_filled (Nautilus shape); the source
    legacy record is named in ext.adapter.legacy_source for audit only."""
    obs, ts = record['observed_ts_ns'], record.get('source_ts_ns')
    if kind == 'fill_fact':
        body = {'type': 'OrderFilled', 'instrument_id': f['instrument'], 'client_order_id': f['client_order_id'],
                'venue_order_id': f.get('venue_order_id'), 'strategy_id': facts['strategy'],
                'account_id': facts['account'] or f['account_id'], 'trade_id': trade,
                'order_side': f['side'], 'last_qty': f['qty'], 'last_px': f['price'], 'currency': f['quote_ccy'],
                'ts_event': f['event_ts_ns'], 'ts_init': f['recorded_ns'], 'event_id': 'legacy:' + record['record_id']}
        if f.get('fee') is not None:
            body['commission'] = f"{f['fee']} {f.get('fee_ccy') or f['quote_ccy']}"
    else:
        body = {'type': 'OrderFilled', 'instrument_id': f['symbol'] + '.MT5', 'venue_order_id': str(f['order']),
                'client_order_id': 'unknown:' + str(f['order']), 'strategy_id': facts['strategy'],
                'account_id': facts['account'] or record['account_id'], 'trade_id': trade,
                'order_side': 'BUY' if f['type'] == 0 else 'SELL', 'last_qty': f['volume'], 'last_px': f['price'],
                'currency': f.get('currency') or 'USD', 'position_id': str(f['position_id']),
                'ts_event': ts, 'ts_init': obs, 'event_id': 'legacy:' + record['record_id']}
    ext = {'adapter': {'legacy_source': kind}}
    attempt(state, record, 'order_filled', obs, body, ts=ts, mono=record.get('observed_mono_ns'), ext=ext)
    if extra:
        _fill_detail(state, record, trade, body['client_order_id'], body['instrument_id'], extra, attempt)


def _realized_map(records):
    """``(realized, revisions)``: trade id -> the realized of its fill_detail, from the legacy fill_fact (the highest revision of the fill's fee/PnL wins,
    preferred) or the native mt5_deal; ``revisions`` holds the revision of the fill_fact behind each entry (a deal-only entry has none)."""
    revisions, realized, deals = {}, {}, {}
    for r in records:
        f = r.get('fields', {})
        if r['kind'] == 'fill_fact':
            if f['fill_id'] not in realized or f.get('rev', 0) >= revisions.get(f['fill_id'], 0):
                realized[f['fill_id']] = _realized_from_fill_fact(f)
                revisions[f['fill_id']] = f.get('rev', 0)
        elif r['kind'] == 'mt5_deal':
            deals[str(f['ticket'])] = f
    for ticket, f in deals.items():
        realized.setdefault(ticket, _realized_from_deal(f))
    return realized, revisions


def scan_executions(lines):
    """``(native_trades, fill_fact_trades, realized)`` of one legacy file: the trade ids that have a native ``order_filled``, the ids that
    have a ``fill_fact`` and ``{trade id: (revision, realized)}`` (revision -1: from a mt5_deal only). A day is converted file by
    file, but one execution can be recorded in different files (a fill_fact in one, the native order_filled in another);
    ``convert(..., known_executions=<merge_executions of the day's scans>)`` then converts each execution once and the native
    order_filled gets the fee/PnL of its fill_fact wherever that was recorded."""
    records = [json.loads(line) for line in lines if line.strip()]
    native = {r['fields'].get('trade_id') for r in records if r['kind'] == 'order_filled' and r['fields'].get('trade_id')}
    realized, revisions = _realized_map(records)
    return native, {r['fields']['fill_id'] for r in records if r['kind'] == 'fill_fact'}, \
        {trade: (revisions.get(trade, -1), value) for trade, value in realized.items()}


def merge_executions(known, scan):
    """Fold one file's ``scan_executions`` into the day's (``known`` may be None); the highest fill_fact revision of a trade wins."""
    if known is None:
        return scan[0], scan[1], dict(scan[2])
    merged = dict(known[2])
    for trade, (revision, value) in scan[2].items():
        if trade not in merged or revision > merged[trade][0]:
            merged[trade] = (revision, value)
    return known[0] | scan[0], known[1] | scan[1], merged


def convert(lines, *, run_suffix, known_executions=None):
    if not isinstance(run_suffix, str) or re.fullmatch(r'[A-Za-z0-9._-]{1,64}', run_suffix) is None:
        raise ValueError('run_suffix (a segment id such as the day or the file id) is required')
    records = [json.loads(line) for line in lines if line.strip()]
    for record in records:
        if not _is_legacy(record):
            raise ValueError('convert() takes legacy-format records only')
    native = {(r['fields'].get('client_order_id'), r['kind']) for r in records if r['kind'] in NAUTILUS}
    native_trades = {r['fields'].get('trade_id') for r in records if r['kind'] == 'order_filled' and r['fields'].get('trade_id')}
    if known_executions is not None:  # executions recorded in the other files of the same day: the native order_filled is authoritative
        native_trades |= known_executions[0]
    realized, revisions = _realized_map(records)   # trade id -> ext.realized, from the legacy fill_fact (preferred) or native mt5_deal
    if known_executions is not None:   # the fee/PnL of a fill_fact recorded in another file of the day
        for trade, (revision, value) in known_executions[2].items():
            if trade not in realized or (revision > revisions.get(trade, -1)):
                realized[trade] = value
                revisions[trade] = revision
    fill_fact_trades = {r['fields']['fill_id'] for r in records if r['kind'] == 'fill_fact'}
    if known_executions is not None:
        fill_fact_trades |= known_executions[1]
    synthesized = set()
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
        details = state.details.get(cid)
        if details is not None:
            state.used_details.add(cid)
        if reference is not None:
            state.used_references.add(cid)
        quote = state.quotes.get(cid)
        payload = order_intent_payload(slot, dispatch, decision=state.decisions.pop(cid, None), reference=reference,
                                       details=details)
        if quote and 'quote' in payload:
            payload['quote'].update({k: quote[k] for k in ('bid_price', 'ask_price') if quote.get(k) is not None})
        elif quote:
            payload['quote'] = {k: quote[k] for k in ('bid_price', 'ask_price') if quote.get(k) is not None}
        mono = dispatch.get('__mono') or slot.get('submit_mono_ns')
        emit(state, 'order_intent', dispatch.get('__obs') or slot.get('__obs'), payload, mono=mono)

    run_facts = {}  # run -> framework ids, clock domain, instrument metadata found anywhere in the run's legacy records
    for record in records:
        found = run_facts.setdefault(record['run_id'], dict(clock_domain=None, strategy=None, account=None, instruments={}))
        f = record.get('fields', {})
        found['clock_domain'] = found['clock_domain'] or f.get('clock_domain') or f.get('nautilus_api_clock_domain')
        found['strategy'] = found['strategy'] or f.get('framework_strategy_id')
        found['account'] = found['account'] or f.get('framework_account_id')
        meta = f.get('instrument_metadata')
        if isinstance(meta, dict) and meta.get('id'):
            found['instruments'].setdefault(meta['id'], without_nulls(meta))
    contexts = {}   # run -> _Run-like holder of order contexts, collected up front (their order vs submit is not fixed)
    for record in records:
        kind, f = record['kind'], record.get('fields', {})
        holder = contexts.setdefault(record['run_id'], _Run(record, run_suffix))
        if kind == 'order_context' and f.get('context_type') == 'submit_reference':
            holder.references[f['client_order_id']] = dict(f['reference'], reference_id=f.get('reference_id'))
            holder.reference_records[f['client_order_id']] = record
        elif kind == 'order_context' and f.get('stage') == 'tl_submit_entry':
            holder.decisions[f['client_order_id']] = dict(
                observed_mono_ns=record.get('observed_mono_ns'), observed_ts_ns=record['observed_ts_ns'],
                market_callback_entry=f.get('market_callback_entry'), instrument_id=f.get('instrument_id'))
        elif kind == 'order_context' and f.get('context_type') == 'tradelearn_intent':
            details = f.get('details') or {}
            cid = (details.get('order') or {}).get('client_oid') or (details.get('controls') or {}).get('client_oid')
            if cid:
                holder.details[cid] = details
                holder.detail_records[cid] = record
        elif kind == 'market_quote':
            holder.quotes[f.get('client_order_id')] = f
    for record in records:
        kind, f = record['kind'], record.get('fields', {})
        state = runs.get(record['run_id'])
        if state is None:
            state = runs[record['run_id']] = contexts[record['run_id']]
            emit(state, 'run_start', record['observed_ts_ns'], {
                'source': record['source'], 'strategy_id': record['strategy_id'], 'account_id': record['account_id'],
                'trade_learn': 'legacy-converted', 'nautilus': 'unknown',
                'clock_domain': run_facts[record['run_id']]['clock_domain'] or LEGACY_CLOCK_DOMAIN,
                'framework_strategy_id': run_facts[record['run_id']]['strategy'],
                'framework_account_id': run_facts[record['run_id']]['account'],
                'instruments': list(run_facts[record['run_id']]['instruments'].values()) or None,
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
            if kind == 'order_filled' and f.get('trade_id') in realized:
                _fill_detail(state, record, f['trade_id'], f.get('client_order_id'), f.get('instrument_id'),
                             realized[f['trade_id']], attempt)
        elif kind == 'order_event':
            mapped = GENERIC_EVENT.get(f.get('kind'))
            if mapped and (f.get('client_order_id'), mapped) not in native:
                body = {'type': NAUTILUS[mapped], 'instrument_id': f.get('instrument'),
                        'strategy_id': run_facts[record['run_id']]['strategy'],
                        'client_order_id': f.get('client_order_id'), 'venue_order_id': f.get('venue_order_id'),
                        'account_id': run_facts[record['run_id']]['account'] or f.get('account_id'),
                        'event_id': 'legacy:' + record['record_id'],
                        'ts_event': f.get('source_ts_ns') or ts, 'ts_init': f.get('recorded_ns') or obs}
                attempt(state, record, mapped, obs, body, ts=ts, mono=mono)
            elif not mapped:
                carry(state, record)
            # a generic event whose native counterpart exists is the same fact: not written twice
        elif kind == 'submit_request':
            state.requests[f['client_order_id']] = dict(f, submit_mono_ns=f.get('submit_mono_ns', mono), __obs=obs)
        elif kind == 'order_context' and (f.get('context_type') == 'submit_reference' or f.get('stage') == 'tl_submit_entry'):
            pass  # collected up front into the order_intent
        elif kind == 'order_context' and f.get('stage') == 'tl_order_notification_entry':
            ev = f.get('native_evidence') or {}
            attempt(state, record, 'order_notify', obs, {
                'client_order_id': f['client_order_id'], 'instrument_id': f.get('instrument_id'),
                'status': str(f['tl_status']) if f.get('tl_status') is not None else None,
                'cumulative_filled_qty': f.get('tl_cumulative_filled_qty'), 'trade_ids': ev.get('trade_ids')}, mono=mono)
        elif kind == 'order_context' and f.get('context_type') == 'tradelearn_intent':
            details = f.get('details') or {}
            if not ((details.get('order') or {}).get('client_oid') or (details.get('controls') or {}).get('client_oid')):
                carry(state, record)
        elif kind == 'order_context' and f.get('context_type') == 'opening_margin_estimate':
            est = dict(f['estimate'])
            est.pop('account_id', None)
            body = {'client_order_id': est.pop('client_order_id'), 'fill_id': est.pop('fill_id'),
                    'instrument_id': est.pop('instrument'), 'margin': est.pop('margin'), 'margin_ccy': est.pop('margin_ccy'),
                    'method': est.pop('method'), 'calculated_at_ns': est.pop('calculated_at_ns')}
            body.update({k: v for k, v in est.items() if k in ('venue_order_id', 'side', 'qty', 'qty_unit', 'price', 'quote_ccy', 'event_ts_ns')})
            attempt(state, record, 'order_margin', obs, body, ts=ts, mono=mono)
        elif kind == 'order_context':
            carry(state, record)  # other contexts: carried whole
        elif kind == 'market_quote':
            pass  # collected up front into the order_intent quote
        elif kind == 'submit_dispatch':
            if f.get('client_order_id') in state.requests:
                intent(state, f['client_order_id'], dict(f, __obs=obs, __mono=mono))
            else:
                carry(state, record)
        elif kind == 'account_observation':
            native_info = f.get('native_info') or {}
            info = native_info.get('observation_v2')
            if not info and isinstance(native_info.get('mt5_funds'), dict) and f.get('balances'):
                # funds-only observation (before the account block existed): equity/margin/free map onto the
                # account_snapshot rules; positions are unknown, so the snapshot is marked incomplete.
                funds, balance = native_info['mt5_funds'], f['balances'][0]
                info = {'account': {'currency': balance['currency'], 'equity': funds['equity'],
                                    'margin_used': funds['margin'], 'available_margin': funds['margin_free']},
                        'positions': [], 'positions_complete': False}
            if not info:
                carry(state, record)
                continue
            acct, ccy = info['account'], info['account']['currency']
            account_id = f.get('framework_account_id') or f.get('account_id')
            state_body = {'type': 'AccountState', 'account_id': account_id, 'account_type': f.get('account_type') or 'MARGIN',
                          'reported': True,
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
            orders = f.get('open_orders')
            open_orders = {'complete': isinstance(orders, list) and f.get('open_orders_scope') == 'strategy_cache',
                           'reports': [_order_report(o) for o in orders] if isinstance(orders, list) else []}
            snapshot_seq = state.seq + 1
            attempt(state, record, 'account_snapshot', obs,
                    {'state': state_body, 'positions': {'complete': bool(info.get('positions_complete')), 'reports': reports},
                     'open_orders': open_orders},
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
                payload = {k: v for k, v in dict(phase=payload.get('state', 'unknown'), event=payload.get('event'),
                                                 symbol=payload.get('symbol')).items() if v is not None}
            attempt(state, record, kind, obs, payload, ts=ts, mono=mono)
        elif kind in ('fill_fact', 'mt5_deal'):
            trade = f['fill_id'] if kind == 'fill_fact' else str(f['ticket'])
            if (trade in native_trades or (kind == 'mt5_deal' and trade in fill_fact_trades)
                    or (record['run_id'], trade) in synthesized):
                continue  # already a native order_filled, or one synthesized for this execution (revisions, replays)
            synthesized.add((record['run_id'], trade))
            _synthesize_fill(state, record, kind, f, trade, realized.get(trade), attempt, run_facts[record['run_id']])
        else:
            carry(state, record)  # mt5_deal_coverage, account_flow_coverage, position_*, clock_calibration, instrument_status
    for state in runs.values():
        # A TL decision entry (+ its submit reference) whose submit request/dispatch were not retained (daily input
        # snapshots keep only the order contexts): still one order_intent; the Nautilus submit entry clock is then the
        # decision clock itself (nothing later is known).
        for cid, decision in list(state.decisions.items()):
            reference = state.references.get(cid) or {}
            instrument = decision.get('instrument_id') or reference.get('instrument_id')
            if not instrument or not reference.get('side'):
                continue
            slot = {'client_order_id': cid, 'instrument_id': instrument, 'side': reference['side'],
                    'submit_mono_ns': decision['observed_mono_ns'], '__obs': decision['observed_ts_ns']}
            state.requests[cid] = slot
            intent(state, cid, {'__obs': decision['observed_ts_ns'], '__mono': decision['observed_mono_ns']})
        for cid, record in state.detail_records.items():
            if cid not in state.used_details:
                carry(state, record)  # intent details of an order that has no decision clock: kept whole
        for cid, record in state.reference_records.items():
            if cid not in state.used_references:
                carry(state, record)  # a submit reference whose order has no decision clock: kept whole
    for state in runs.values():  # a request that never dispatched keeps its decision/submit clocks
        for cid, slot in list(state.requests.items()):
            intent(state, cid, {'__obs': slot.get('__obs'), '__mono': slot.get('submit_mono_ns')})
    return out
