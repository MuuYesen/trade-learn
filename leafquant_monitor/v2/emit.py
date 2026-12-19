"""Producer side of log v2: v1-shaped internal facts -> v2 envelope lines (the only writer of the v2 format).

The logger keeps its internal bookkeeping (fill revisions, order references, account event identity) in the
shapes it already has; this module is the single place that turns them into what is written. Nothing here
reads or writes v1.
"""
from __future__ import annotations

import json

VERSION = 2

# Kinds that are never written in v2: positions are derived from fills + position_report, the framework cache
# snapshot is replaced by account_state / position_report, and the submit/context records are merged into order_intent.
DROPPED = frozenset({'position_opened', 'position_changed', 'position_closed', 'instrument_status', 'clock_calibration'})


def without_nulls(value):
    if isinstance(value, dict):
        return {k: without_nulls(v) for k, v in value.items() if v is not None}
    if isinstance(value, list):
        return [without_nulls(v) for v in value]
    return value


def envelope(run, seq, kind, obs, payload, *, ts=None, mono=None, ext=None):
    line = {'v': VERSION, 'run': run, 'seq': seq, 'kind': kind, 'obs': obs}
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
           'c': fields['close']}
    if fields.get('volume') not in (None, '0', '0.0', '0.000'):
        out['v'] = fields['volume']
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


def order_intent_payload(request, dispatch, *, reference=None, intent=None):
    """One record per order: the strategy's decision/submit clocks, the quote it consumed and its purpose."""
    cid = request['client_order_id']
    out = {'client_order_id': cid, 'instrument_id': request['instrument_id'], 'side': request['side'],
           'decision_mono_ns': request['submit_mono_ns'], 'submit_mono_ns': dispatch.get(
               'nautilus_api_entry_mono_ns', request['submit_mono_ns'])}
    for src, dst in (('quantity', 'quantity'), ('price', 'price'), ('trace_id', 'trace_id')):
        if request.get(src) is not None:
            out[dst] = request[src]
    if reference:
        out['quote'] = {k: reference[k] for k in ('price', 'price_currency', 'quantity_unit', 'source_ts_ns',
                                                   'source_reference') if k in reference}
        out['reference_id'] = reference.get('reference_id')
    if request.get('causal_market') is not None:
        out['causal_market'] = request['causal_market']
    if intent:
        for key in ('purpose', 'target', 'pre_position'):
            if intent.get(key) is not None:
                out[key] = intent[key]
    return without_nulls(out)
