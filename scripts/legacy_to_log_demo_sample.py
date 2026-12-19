"""Offline tool: convert a window of real legacy-format originals into new-format lines (paired samples for reader work).

Not a production path and not a reader: it exists so that the same demo window can be compared legacy vs new.
Usage: legacy_to_log_demo_sample.py <legacy.jsonl> <out.jsonl>
"""
import json
import sys

from leafquant_monitor.log.emit import bar_payload, dumps, envelope, order_intent_payload, order_event_payload, without_nulls

DROP = {'position_opened', 'position_changed', 'position_closed', 'fill_fact', 'order_event', 'mt5_deal',
        'mt5_deal_coverage', 'account_flow_coverage', 'market_quote', 'instrument_status', 'clock_calibration'}
NAUTILUS = {'order_initialized': 'OrderInitialized', 'order_denied': 'OrderDenied', 'order_submitted': 'OrderSubmitted',
            'order_accepted': 'OrderAccepted', 'order_rejected': 'OrderRejected', 'order_canceled': 'OrderCanceled',
            'order_expired': 'OrderExpired', 'order_updated': 'OrderUpdated', 'order_filled': 'OrderFilled'}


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


def convert(lines):
    out, seq, run, started = [], 0, None, False
    pending = {}
    decisions = {}   # cid -> dict(request, dispatch, reference)
    def emit(kind, obs, payload, **kw):
        nonlocal seq
        seq += 1
        out.append(dumps(envelope(run, seq, kind, obs, payload, **kw)))
    for raw in lines:
        r = json.loads(raw)
        kind, f = r['kind'], r.get('fields', {})
        if run is None:
            run = r['run_id']
        if not started:
            started = True
            emit('run_start', r['observed_ts_ns'], {
                'source': r['source'], 'strategy_id': r['strategy_id'], 'account_id': r['account_id'],
                'trade_learn': '0.5.2', 'nautilus': '2.0.0rc7', 'clock_domain': 'POSIX_MONOTONIC',
                'framework_strategy_id': f.get('framework_strategy_id'), 'framework_account_id': f.get('framework_account_id'),
                'volume_available': True})
        obs, ts, mono = r['observed_ts_ns'], r.get('source_ts_ns'), r.get('observed_mono_ns')
        if kind in DROP:
            continue
        if kind == 'bar_observation':
            emit('bar', obs, bar_payload(f), ts=ts)
        elif kind in NAUTILUS:
            ref = f.get('order_reference')
            emit(kind, obs, order_event_payload(_event_body(kind, f), f), ts=ts, mono=mono,
                 ext={'order_reference': ref} if kind == 'order_filled' and ref else None)
        elif kind == 'submit_request':
            pending.setdefault(f['client_order_id'], {})['request'] = dict(f, submit_mono_ns=f.get('submit_mono_ns', mono))
        elif kind == 'order_context' and f.get('context_type') == 'submit_reference':
            pending.setdefault(f['client_order_id'], {})['reference'] = dict(f['reference'], reference_id=f.get('reference_id'))
        elif kind == 'order_context' and f.get('stage') == 'tl_submit_entry':
            decisions[f['client_order_id']] = dict(observed_mono_ns=mono, observed_ts_ns=obs,
                                                   market_callback_entry=f.get('market_callback_entry'))
        elif kind == 'order_context' and f.get('stage') == 'tl_order_notification_entry':
            ev = f.get('native_evidence') or {}
            emit('order_notify', obs, {'client_order_id': f['client_order_id'], 'instrument_id': f.get('instrument_id'),
                                       'status': str(f['tl_status']) if f.get('tl_status') is not None else None,
                                       'cumulative_filled_qty': f.get('tl_cumulative_filled_qty'),
                                       'trade_ids': ev.get('trade_ids')}, mono=mono)
        elif kind == 'submit_dispatch':
            slot = pending.pop(f['client_order_id'], {})
            if 'request' in slot:
                payload = order_intent_payload(slot['request'], f, decision=decisions.pop(f['client_order_id'], None),
                                               reference=slot.get('reference'))
                emit('order_intent', obs, payload, mono=mono)
        elif kind == 'account_observation':
            info = (f.get('native_info') or {}).get('observation_v2')
            if not info:
                continue
            acct = info['account']
            ccy = acct['currency']
            state = {'type': 'AccountState', 'account_id': f.get('framework_account_id') or f.get('account_id'),
                     'account_type': f.get('account_type') or 'MARGIN', 'is_reported': True,
                     'balances': [{'currency': ccy, 'total': acct['equity'], 'locked': acct.get('margin_used'),
                                   'free': acct.get('available_margin')}],
                     'ts_event': f.get('source_ts_ns'), 'ts_init': f.get('source_init_ts_ns') or f.get('source_ts_ns')}
            exposure = None
            if 'positions' in info:
                value = sum(float(p['market_value']) for p in info['positions'])
                exposure = {'value': acct.get('gross_exposure') or format(value, 'f'),
                            'method': info.get('positions_method'), 'ccy': ccy, 'ts': info.get('positions_ts_ns')}
            reports = [{'account_id': state['account_id'], 'instrument_id': p['instrument'], 'position_side': p['side'],
                        'quantity': p['qty'], 'venue_position_id': p.get('position_id'),
                        'ts_last': info.get('positions_ts_ns')} for p in info.get('positions', [])]
            emit('account_snapshot', obs, {'state': state, 'positions': {'complete': bool(info.get('positions_complete')),
                                                                         'reports': reports}},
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
                emit('session_close', obs, {'calendar': close['calendar'], 'close_ts_ns': close['close_ts_ns'],
                                            'trade_date': close['day'], 'previous_day': close.get('previous_day'),
                                            'pnl': close.get('pnl'), 'valid_until_ts_ns': close.get('valid_until_ts_ns'),
                                            'account': dict({k: v for k, v in acct.items() if k in ('equity', 'balance', 'available_margin', 'margin_used', 'unrealized_pnl') and v is not None}, ccy=ccy),
                                            'snapshot_seq': seq,
                                            'benchmark': close.get('benchmark'), 'late_sample': close.get('late_sample')})
        elif kind in ('heartbeat', 'market_health', 'risk_check', 'signal', 'calculation', 'exception', 'lifecycle'):
            payload = {k: v for k, v in f.items() if v is not None}
            if kind == 'market_health':
                payload = {k: payload[k] for k in ('session_active', 'subscription_expected', 'last_callback_ts_ns') if k in payload}
            if kind == 'heartbeat':
                payload = {}
            if kind == 'lifecycle':
                payload = {'phase': payload.get('state', 'unknown')}
            emit(kind, obs, payload, ts=ts, mono=mono)
    return out


if __name__ == '__main__':
    lines = [l for l in open(sys.argv[1]).read().splitlines() if l.strip()]
    open(sys.argv[2], 'w').write('\n'.join(convert(lines)) + '\n')
