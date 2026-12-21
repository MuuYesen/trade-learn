"""Producer side of the trading log format: legacy-shaped internal facts -> envelope lines (the only writer of the trading log format).

The logger keeps its internal bookkeeping (fill revisions, order references, account event identity) in the
shapes it already has; this module is the single place that turns them into what is written. Nothing here
reads or writes the legacy format.
"""
from __future__ import annotations

import json
from collections.abc import Mapping
from decimal import Decimal

# Kinds that are never written: positions are derived from fills + position_report, the framework cache
# snapshot is replaced by account_state / position_report, and the submit/context records are merged into order_intent.
DROPPED = frozenset({'position_opened', 'position_changed', 'position_closed', 'clock_calibration'})


def without_nulls(value):
    if isinstance(value, dict):
        return {k: without_nulls(v) for k, v in value.items() if v is not None}
    if isinstance(value, list):
        return [without_nulls(v) for v in value]
    return value


def envelope(run, seq, kind, obs, payload, *, ts=None, mono=None, ext=None):
    line = {'run': run, 'seq': seq, 'kind': kind, 'obs': obs}
    if ts is not None:
        line['ts'] = ts
    if mono is not None:
        line['mono'] = mono
    line['p'] = without_nulls(payload)
    if ext:
        line['ext'] = without_nulls(ext)
    return line


def dumps(line):
    return json.dumps(line, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


def bar_payload(fields):
    """Compact bar: no metadata, no repeated declarations (``bar_type`` and the price currency live in run_start)."""
    out = {'i': fields['instrument_id'], 'o': fields['open'], 'h': fields['high'], 'l': fields['low'],
           'c': fields['close'], 'v': fields.get('volume') or '0'}
    if fields.get('closed') is not None:
        out['closed'] = fields['closed']
    if fields.get('close_ts_ns') is not None:
        out['c_ts'] = fields['close_ts_ns']
    return out


def order_event_payload(event_dict, extra=None):
    """Nautilus ``to_dict`` body (nulls removed) plus the logger-owned correction keys, if any."""
    payload = without_nulls(dict(event_dict))
    for name in ('revision', 'correction_of', 'correction_kind', 'execution_source_ts_ns'):
        if extra and extra.get(name) is not None:
            payload[name] = extra[name]
    return payload


def _position(value):
    """The signed pre-submit position (TL observer detail) as the format's ``{"quantity", "side"}``."""
    if isinstance(value, Mapping):
        return value
    number = Decimal(str(value))
    return {'quantity': format(abs(number).normalize(), 'f') if number else '0',
            'side': 'LONG' if number > 0 else 'SHORT' if number < 0 else 'FLAT'}


def order_intent_payload(request, dispatch, *, decision=None, reference=None, intent=None, details=None):
    """One record per order: the strategy's decision/submit clocks, the quote it consumed and its purpose."""
    cid = request['client_order_id']
    # ``decision`` is the strategy decision entry clock (legacy tl_submit_entry); without one (SDK-origin sources) the
    # SDK submit entry of the request is the decision clock.
    d_mono = decision['observed_mono_ns'] if decision else request['submit_mono_ns']
    d_ts = decision['observed_ts_ns'] if decision else request.get('submit_utc_ns')
    out = {'client_order_id': cid, 'instrument_id': request['instrument_id'], 'side': request['side'],
           'decision_mono_ns': d_mono, 'decision_ts_ns': d_ts,
           'timing_origin': 'tl_callback_entry' if decision else 'sdk_submit_call',
           'submit_mono_ns': dispatch.get('nautilus_api_entry_mono_ns', request['submit_mono_ns']),
           'nautilus_api_entry_utc_ns': dispatch.get('nautilus_api_entry_utc_ns')}
    if decision and decision.get('market_callback_entry') is not None:
        out['causal_market'] = decision['market_callback_entry']
    for src, dst in (('quantity', 'quantity'), ('price', 'price'), ('trace_id', 'trace_id')):
        if request.get(src) is not None:
            out[dst] = request[src]
    if reference:
        out['quote'] = {k: reference[k] for k in ('price', 'price_currency', 'quantity_unit', 'source_ts_ns',
                                                   'source_reference') if k in reference}
        out['reference_id'] = reference.get('reference_id')
    if request.get('causal_market') is not None and 'causal_market' not in out:
        out['causal_market'] = request['causal_market']
    if details:
        out['details'] = details
    # The TL submit entry carries the order's purpose/target/pre_position (observer ``intent.submit_order`` details).
    intent = intent if intent is not None else (decision or {}).get('details')
    if intent:
        for key in ('purpose', 'target', 'pre_position'):
            if intent.get(key) is not None:
                out[key] = _position(intent[key]) if key == 'pre_position' else intent[key]
        extra = {key: intent[key] for key in ('target_position', 'parent_order', 'replaces') if intent.get(key) is not None}
        if extra:
            out['details'] = {**out.get('details', {}), **extra}
    return without_nulls(out)
