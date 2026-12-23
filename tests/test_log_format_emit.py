import json

from leafquant_monitor.log import Decoder
from leafquant_monitor.log.emit import bar_payload, dumps, envelope, order_event_payload, order_intent_payload, without_nulls


def _start():
    return dumps(envelope('r1', 1, 'run_start', 1797670100000000000, {
        'source': 'TESTSRC', 'strategy_id': 's', 'account_id': 'a', 'trade_learn': '0.5.2', 'nautilus': '2.0.0rc7',
        'clock_domain': 'POSIX_MONOTONIC'}))


def test_emitted_lines_decode_and_carry_no_nulls():
    decoder = Decoder()
    decoder.feed(_start())
    bar = bar_payload({'instrument_id': 'BTCUSD.TESTVENUE', 'open': '1.0', 'high': '2.0', 'low': '0.5', 'close': '1.5',
                       'volume': '0.000', 'closed': True, 'close_ts_ns': None, 'instrument_metadata': {'id': 'x'}})
    assert bar == {'i': 'BTCUSD.TESTVENUE', 'o': '1.0', 'h': '2.0', 'l': '0.5', 'c': '1.5', 'v': '0.000', 'closed': True}
    record = decoder.feed(dumps(envelope('r1', 2, 'bar', 1797670148001158943, bar, ts=1797670148000000000)))
    assert record.identity['strategy_id'] == 's' and record.ts == 1797670148000000000


def test_order_event_payload_is_nautilus_body_plus_corrections_without_nulls():
    body = {'type': 'OrderFilled', 'info': None, 'last_px': '1', 'commission': None}
    assert order_event_payload(body, {'revision': 1, 'correction_of': 'e0', 'correction_kind': None}) == {
        'type': 'OrderFilled', 'last_px': '1', 'revision': 1, 'correction_of': 'e0'}


def test_order_intent_merges_request_dispatch_reference_and_intent():
    out = order_intent_payload(
        {'client_order_id': 'C1', 'instrument_id': 'X.Y', 'side': 'BUY', 'quantity': '1', 'price': None,
         'submit_mono_ns': 10, 'trace_id': 't'},
        {'nautilus_api_entry_mono_ns': 12},
        reference={'price': '5', 'price_currency': 'USD', 'quantity_unit': 'BTC', 'source_ts_ns': 99,
                   'source_reference': 'q', 'reference_id': 'rid'},
        intent={'purpose': 'entry', 'target': None})
    assert out['decision_mono_ns'] == 10 and out['submit_mono_ns'] == 12 and out['timing_origin'] == 'sdk_submit_call'
    tl = order_intent_payload(
        {'client_order_id': 'C2', 'instrument_id': 'X.Y', 'side': 'BUY', 'submit_mono_ns': 50},
        {'nautilus_api_entry_mono_ns': 60, 'nautilus_api_entry_utc_ns': 1797670154005411627},
        decision={'observed_mono_ns': 40, 'observed_ts_ns': 1797670154004898186, 'market_callback_entry': {'callback': 'x'}})
    assert (tl['decision_mono_ns'], tl['submit_mono_ns'], tl['timing_origin']) == (40, 60, 'tl_callback_entry')
    assert tl['causal_market'] == {'callback': 'x'} and tl['nautilus_api_entry_utc_ns'] == 1797670154005411627
    assert out['quote']['price'] == '5' and out['purpose'] == 'entry' and 'target' not in out and 'price' not in out
    decoder = Decoder()
    decoder.feed(_start())
    decoder.feed(dumps(envelope('r1', 2, 'order_intent', 1797670154001000000, out)))
    assert json.loads(dumps(envelope('r1', 3, 'bar', 1797670148001158943, {}))) is not None


def test_without_nulls_recursion():
    assert without_nulls({'a': None, 'b': [{'c': None, 'd': 0}]}) == {'b': [{'d': 0}]}


def test_order_intent_takes_purpose_and_pre_position_from_the_tl_submit_entry():
    out = order_intent_payload(
        {'client_order_id': 'C3', 'instrument_id': 'X.Y', 'side': 'BUY', 'submit_mono_ns': 50},
        {'nautilus_api_entry_mono_ns': 60},
        decision={'observed_mono_ns': 40, 'observed_ts_ns': 1797670154004898186,
                  'details': {'purpose': 'trade', 'target': None, 'pre_position': 0.0,
                              'target_position': 2.0, 'parent_order': {'ref': 7}}})
    assert out['purpose'] == 'trade' and out['pre_position'] == {'quantity': '0', 'side': 'FLAT'} and 'target' not in out
    assert out['details'] == {'target_position': 2.0, 'parent_order': {'ref': 7}}
    short = order_intent_payload({'client_order_id': 'C4', 'instrument_id': 'X.Y', 'side': 'SELL', 'submit_mono_ns': 5},
                                 {}, decision={'observed_mono_ns': 1, 'observed_ts_ns': 2, 'details': {'pre_position': -0.25}})
    assert short['pre_position'] == {'quantity': '0.25', 'side': 'SHORT'}
