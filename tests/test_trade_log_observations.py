"""Exact source observations, immutable references and explicitly named hook timing."""
from pathlib import Path
from types import SimpleNamespace as NS
import json
import pytest
pytest.importorskip("nautilus_trader")

from nautilus_trader.model import Bar, BarType, Price, Quantity, QuoteTick, InstrumentId
from leafquant_monitor import MonitorSettings, TradeLogger, TradeLogStrategy
from nautilus_trader.trading import StrategyConfig
from nautilus_trader.model import StrategyId
from tests.log_recorder import Recorder
from tests.windows_private_directory import make_private_test_directory


@pytest.fixture(autouse=True)
def _private_tmp_directory(tmp_path):
    make_private_test_directory(tmp_path)

TS=1792886400_000000000


def reference():
    return dict(instrument_id='BTCUSDT.TESTVENUE',side='BUY',price='100.01',price_currency='USDT',
        quantity_unit='BTC',source_ts_ns=TS,source_reference='strategy_quote_at_submit')


def settings(path):return MonitorSettings('TESTSRC','actor-001','TESTSRC-001',str(path),account_source='framework')


def make(path,cls=TradeLogStrategy):
    recorder=Recorder()
    return cls(StrategyConfig(strategy_id=StrategyId('actor-001')),monitor=settings(path),recorder=recorder),recorder


def bar(source='INTERNAL'):
    return Bar(BarType.from_str('BTCUSDT.TESTVENUE-1-MINUTE-LAST-'+source),Price.from_str('100.00'),
        Price.from_str('101.00'),Price.from_str('99.00'),Price.from_str('100.50'),Quantity.from_str('2.000'),TS,TS+60_000000000)










def test_measurement_clock_failure_keeps_business_hook_and_exception(tmp_path):
    seen=[]
    class User(TradeLogStrategy):
        def on_strategy_quote(self,quote):
            seen.append(True)
            raise LookupError('original business exception')
    strategy,recorder=make(tmp_path,User)
    strategy._event_monotonic_ns=lambda: (_ for _ in ()).throw(OSError('clock unavailable'))
    with pytest.raises(LookupError,match='original business'):strategy.on_quote(NS(instrument_id='instrument',ts_event=TS))
    assert seen==[True] and strategy.monitor_error is not None
    assert strategy.logger._active_calculation is None






def test_reference_budget_fails_visible_without_evicting_old_bindings(tmp_path):
    from dataclasses import replace
    logger=TradeLogger(replace(settings(tmp_path),max_event_history=1),recorder=Recorder())
    logger.bind_order('first','trace',reference=reference())
    with pytest.raises(RuntimeError,match='budget'):
        logger.bind_order('second','trace',reference=reference())
    assert set(logger._order_references)=={'first'}
    assert logger.health()['error']=='OrderReferenceCapacityExhausted'


def _kinds(recorder, kind):
    return [r for r in recorder.records if r['kind'] == kind]


def test_internal_bar_records_ohlcv_with_proven_completed_aggregation(tmp_path):
    # INTERNAL completion is based on the pinned aggregator contract; the interval start stays a separate unknown.
    strategy, recorder = make(tmp_path)
    strategy.on_bar(bar())
    [row] = _kinds(recorder, 'bar')
    assert [row['p'][k] for k in ('o', 'h', 'l', 'c', 'v')] == ['100.00', '101.00', '99.00', '100.50', '2.000']
    assert row['p']['closed'] is True and 'c_ts' not in row['p']
    assert row['ts'] == TS


def test_external_bar_keeps_data_without_inventing_closure_and_accepts_an_explicit_source(tmp_path):
    strategy, recorder = make(tmp_path)
    strategy.on_bar(bar('EXTERNAL'))
    assert 'closed' not in _kinds(recorder, 'bar')[-1]['p']
    strategy.register_bar_source(bar('EXTERNAL').bar_type, closed_on_callback=True, timestamp_basis='close',
                                 source_reference='official_confirmed_kline', price_currency='USDT', quantity_unit='BTC')
    strategy.on_bar(bar('EXTERNAL'))
    row = _kinds(recorder, 'bar')[-1]['p']
    assert row['closed'] is True and row['c_ts'] == TS


def test_a_delayed_internal_bar_build_time_never_becomes_the_assumed_close(tmp_path):
    strategy, recorder = make(tmp_path)
    value = Bar(bar().bar_type, bar().open, bar().high, bar().low, bar().close, bar().volume, TS, TS + 61_000000000)
    strategy.on_bar(value)
    row = _kinds(recorder, 'bar')[-1]
    assert row['p']['closed'] is True and 'c_ts' not in row['p']
    assert row['ts'] == TS


def test_the_signal_and_the_hook_calculation_share_one_run_and_survive_a_business_exception(tmp_path):
    class User(TradeLogStrategy):
        def on_strategy_quote(self, quote):
            self.logger.signal({'logic': 'test'})
            raise LookupError('business failure')
    strategy, recorder = make(tmp_path, User)
    quote = QuoteTick(InstrumentId.from_str('BTCUSDT.TESTVENUE'), Price.from_str('100'), Price.from_str('101'),
                      Quantity.from_str('1'), Quantity.from_str('1'), TS, TS)
    with pytest.raises(LookupError):
        strategy.on_quote(quote)
    [calc] = _kinds(recorder, 'calculation')
    [signal] = _kinds(recorder, 'signal')
    assert calc['run'] == signal['run'] == strategy.logger.run_id
    assert calc['p']['stage'] == 'business_hook' and calc['p']['hook'] == 'on_strategy_quote'
    assert calc['p']['trace_ids'] == [signal['p']['trace_id']]
    assert calc['p']['calculation_id'] == signal['p']['calculation_id']
    assert _kinds(recorder, 'exception')[0]['p']['exception_type'] == 'LookupError'
    assert strategy.logger._active_calculation is None


def test_every_record_of_the_strategy_logger_uses_the_declared_monotonic_domain(tmp_path):
    class User(TradeLogStrategy):
        monitor_clock_domain = 'POSIX_MONOTONIC'

        def _event_monotonic_ns(self):
            return 123
    strategy, recorder = make(tmp_path, User)
    strategy.logger.record('heartbeat', {'role': 'strategy'})
    assert recorder.records[-1]['mono'] == 123
    assert recorder.records[0]['p']['clock_domain'] == 'POSIX_MONOTONIC'


def test_a_bound_reference_is_immutable_and_its_budget_fails_visibly(tmp_path):
    from dataclasses import replace
    logger = TradeLogger(replace(settings(tmp_path), max_event_history=1), recorder=Recorder())
    logger.bind_order('first', 'trace', reference=reference())
    with pytest.raises(ValueError, match='reference'):
        logger.bind_order('first', 'trace', reference=dict(reference(), price='99'))
    with pytest.raises(RuntimeError, match='budget'):
        logger.bind_order('second', 'trace', reference=reference())
    assert set(logger._order_references) == {'first'}
    assert logger.health()['error'] == 'OrderReferenceCapacityExhausted'


def _bound_logger(tmp_path):
    from dataclasses import replace
    config = replace(settings(tmp_path), framework_strategy_id='IC-001', framework_account_id='TESTSRC-123')
    recorder = Recorder()
    logger = TradeLogger(config, recorder=recorder)
    logger.bind_order('C1', 'trace', reference=reference())
    logger.log_order_intent(dict(client_order_id='C1', instrument_id='BTCUSDT.TESTVENUE', side='BUY', quantity='1',
                                 submit_mono_ns=10, trace_id='trace'),
                            dispatch={'nautilus_api_entry_mono_ns': 12}, observed_ts_ns=TS, observed_mono_ns=12)
    return config, logger, recorder


def test_a_reference_is_written_with_the_intent_restored_after_restart_and_cannot_be_rebound(tmp_path):
    from tests.log_events import order_filled
    config, logger, recorder = _bound_logger(tmp_path)
    logger.record_event('order_filled', order_filled('C1', 'T1', instrument='BTCUSDT.TESTVENUE', venue_order_id='V1'))
    ref = recorder.records[-1]['ext']['order_reference']
    assert ref['price'] == '100.01' and ref['origin_run_id'] == logger.run_id
    assert _kinds(recorder, 'order_intent')[0]['p']['reference_id'] == ref['reference_id']
    (tmp_path / 'segments').mkdir()
    (tmp_path / 'segments/sealed.log').write_text('\n'.join(map(json.dumps, recorder.records)) + '\n')
    other = Recorder()
    other.status = lambda: '{"run_id":"next-run"}'
    restored = TradeLogger(config, recorder=other)
    assert set(restored._order_references) == {'C1'}
    with pytest.raises(ValueError, match='reference|reuse'):
        restored.bind_order('C1', 'trace', reference=reference())


def test_an_extra_cannot_erase_an_existing_immutable_order_reference(tmp_path):
    from tests.log_events import order_accepted
    _, logger, _ = _bound_logger(tmp_path)
    with pytest.raises(ValueError, match='identity'):
        logger.record_event('order_accepted', order_accepted('C1', strategy='IC-001', account='TESTSRC-123'),
                            extra={'order_reference': None})


def test_a_recovered_reference_with_changed_content_under_the_same_id_is_rejected(tmp_path):
    config, logger, recorder = _bound_logger(tmp_path)
    lines = [json.loads(json.dumps(r)) for r in recorder.records]
    intent = next(r for r in lines if r['kind'] == 'order_intent')
    intent['p']['quote']['price'] = '99'
    (tmp_path / 'segments').mkdir()
    (tmp_path / 'segments/sealed.log').write_text('\n'.join(map(json.dumps, lines)) + '\n')
    with pytest.raises(ValueError, match='reference'):
        TradeLogger(config, recorder=Recorder())


def test_framework_binds_the_submit_touch_as_the_order_reference_when_the_strategy_did_not():
    from types import SimpleNamespace as NS
    from leafquant_monitor.strategy import TradeLogStrategy

    quote = NS(bid_price="183.70", ask_price="183.76", ts_event=1_000)
    meta = dict(quote_currency="USD", quantity_unit="shares")
    host = NS(_monitor_cache=NS(quote=lambda instrument: quote), _instrument_metadata=lambda order: meta)

    def reference(side, **kw):
        return TradeLogStrategy._submit_touch_reference(host, NS(instrument_id="ALLE.SMART", side=side, **kw))
    buy, sell = reference("BUY"), reference("SELL")
    assert (buy["price"], buy["side"], buy["source_ts_ns"]) == ("183.76", "BUY", 1_000)   # buy hits the ask
    assert (sell["price"], sell["side"]) == ("183.70", "SELL")                            # sell hits the bid
    assert buy["source_reference"] == "strategy_consumed_quote_at_submit" and buy["price_currency"] == "USD"
    from leafquant_monitor.logger import TradeLogger
    assert TradeLogger._validate_reference(buy) == buy                                    # a complete, valid reference
    host._monitor_cache = NS(quote=lambda instrument: None)
    assert reference("BUY") is None                                                       # no quote: nothing written
    host._monitor_cache, host._instrument_metadata = NS(quote=lambda i: quote), lambda order: dict(quote_currency="USD")
    assert reference("BUY") is None                                                       # incomplete instrument facts


def test_reconciliation_fill_decisions_keep_own_orders_and_flag_unknown_broker_fills():
    from types import SimpleNamespace as NS
    from leafquant_monitor.logger import TradeLogger
    logger = NS(_fills={("ALLE.X", "C1", "T1"): {}}, _order_traces={"C2": "t"}, _order_references={},
                owns_order=lambda cid, venue: cid == "C3")

    def decide(**kw):
        return TradeLogger.reconciled_fill_decision(logger, NS(
            instrument_id="ALLE.X", client_order_id=kw.get("cid", "C1"), trade_id=kw.get("trade", "T1"),
            venue_order_id=kw.get("venue", "PERM-1"), reconciliation=kw.get("reconciliation", True)))
    assert decide(reconciliation=False, trade="T9", cid="CX", venue="S-1") == "keep"   # a normal fill is never filtered
    assert decide() == "replay"                                         # already recorded: no duplicate trade
    assert decide(cid="CX", trade="T7", venue="S-1") == "synthetic"     # made up by reconciliation for a rebuilt position
    assert decide(cid="CX", trade="T7") == "unrecognised"               # real broker fill of an order we never saw
    assert decide(cid="C2", trade="T8") == "keep"                       # our own order, fill missed while the node was down
    assert decide(cid="C1", trade="T3") == "keep"                       # same known order, a new execution id
    assert decide(cid="C3", trade="T4") == "keep"                       # an order the log only saw accepted


def test_skipped_reconciliation_fills_leave_no_trade_record_and_unknown_real_ones_are_reported_together():
    from types import SimpleNamespace as NS
    from leafquant_monitor.strategy import TradeLogStrategy
    written, events, clock = [], [], dict(now=0)
    decisions = {"FAKE": "synthetic", "REAL": "keep"}
    logger = NS(reconciled_fill_decision=lambda event: decisions.get(event.trade_id, "unrecognised"),
                record_event=lambda *a, **k: written.append(a), record=lambda kind, fields: events.append(fields))
    host = NS(logger=logger, _event_monotonic_ns=lambda: 1, _wall_ns=lambda: clock["now"], _monitor_callback_observation=None,
              _observe=lambda operation, *a, **k: operation(*a, **k))
    host._note_unrecognised_fill = lambda event, **kw: TradeLogStrategy._note_unrecognised_fill(host, event, **kw)
    host.UNRECOGNISED_FILL_REPORT_NS = TradeLogStrategy.UNRECOGNISED_FILL_REPORT_NS
    def fill(trade):
        TradeLogStrategy._capture_event(host, "on_order_filled", NS(trade_id=trade, instrument_id="ALLE.X", client_order_id="C"))
    for trade in ("FAKE", "REAL"):
        fill(trade)
    assert len(written) == 1 and events == []                                  # synthetic: silent; real own fill: written
    for number in range(80):                                                    # a day of executions comes back at start-up
        clock["now"] = number * 10**8
        fill(f"ODD{number}")
    assert len(events) == 1 and events[0]["fills"] == 1                        # the first one is reported at once
    clock["now"] = 61 * 10**9
    fill("ODD-LATE")
    assert len(events) == 2 and events[1]["fills"] == 80 and len(events[1]["sample"]) == 5
    clock["now"] = 62 * 10**9
    fill("ODD-END")
    TradeLogStrategy._note_unrecognised_fill(host, None, flush=True)           # reported at stop
    assert len(events) == 3 and events[2]["fills"] == 1
