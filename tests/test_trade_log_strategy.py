"""Offline tests against the installed official 2.0.0rc7, never the private fork."""
import json
from types import SimpleNamespace

import pytest
pytest.importorskip("nautilus_trader")

from nautilus_trader.trading import Strategy, StrategyConfig
from nautilus_trader.model import (StrategyId, TraderId, InstrumentId, ClientOrderId,
    VenueOrderId, AccountId, OrderAccepted, QuoteTick, Price, Quantity)
from nautilus_trader.core import UUID4
from nautilus_trader.backtest import BacktestEngine, BacktestEngineConfig

from leafquant_monitor.logger import MonitorSettings
from leafquant_monitor.strategy import TradeLogStrategy
from tests.log_recorder import Recorder
from tests.windows_private_directory import make_private_test_directory


@pytest.fixture(autouse=True)
def _private_tmp_directory(tmp_path):
    make_private_test_directory(tmp_path)


def settings(tmp_path, *, account_source='framework'):
    return MonitorSettings('TESTSRC', 'strategy-001', 'TESTSRC-001', str(tmp_path), account_source=account_source)


def make(tmp_path, cls=TradeLogStrategy, **kwargs):
    recorder = Recorder()
    strategy = cls(StrategyConfig(strategy_id=StrategyId('strategy-001')),
                   monitor=settings(tmp_path, **kwargs), recorder=recorder)
    return strategy, recorder


def event():
    return OrderAccepted(TraderId('TRADER-001'), StrategyId('strategy-001'),
        InstrumentId.from_str('BTCUSDT.TESTVENUE'), ClientOrderId('cid'), VenueOrderId('venue'),
        AccountId('TESTSRC-001'), UUID4(), 100, 101, False)


@pytest.mark.parametrize('name', [name for name in dir(Strategy) if name.startswith('on_')]
                         + ['on_order_cancelled', 'submit_order', 'submit_order_list'])
def test_raw_callbacks_cannot_be_overridden(name):
    with pytest.raises(TypeError, match='on_strategy_'):
        type('Unsafe', (TradeLogStrategy,), {name: lambda self, *args: None})




def test_record_failure_does_not_swallow_business_exception_or_hook(tmp_path):
    called = []
    class User(TradeLogStrategy):
        def on_strategy_order_accepted(self, item):
            called.append(True)
            raise LookupError('business failure')
    strategy, recorder = make(tmp_path, User)
    recorder.append = lambda raw: False
    with pytest.raises(LookupError, match='business failure'):
        strategy.on_order_accepted(event())
    assert called == [True]
    assert strategy.monitor_error is not None






def test_registered_official_lifecycle_stop_keeps_recorder_for_residual(tmp_path):
    lifecycle = []
    class User(TradeLogStrategy):
        def on_strategy_start(self):
            lifecycle.append('start')
        def on_strategy_stop(self):
            lifecycle.append('stop')
        def on_strategy_dispose(self):
            lifecycle.append('dispose')
    strategy, recorder = make(tmp_path, User)
    closed = []
    recorder.close = lambda: closed.append(True) or recorder.status()
    engine = BacktestEngine(BacktestEngineConfig(bypass_logging=True))
    try:
        engine.add_strategy(strategy)
        strategy.prepare_monitor()
        strategy.start()
        assert strategy.is_running()
        assert strategy._monitor_timer in strategy.clock.timer_names()
        strategy.stop()
        assert strategy.is_stopped()
        assert strategy._monitor_timer not in strategy.clock.timer_names()
        assert closed == []
        # Direct callback coverage is honest: the stopped engine may suppress dispatch.
        strategy.on_order_accepted(event())
        assert recorder.records[-1]['kind'] == 'order_accepted'
        strategy.dispose()
        assert closed == [True]
        assert lifecycle == ['start', 'stop', 'dispose']
    finally:
        engine.dispose()


def test_identity_mismatch_refuses_start(tmp_path):
    strategy = TradeLogStrategy(StrategyConfig(strategy_id=StrategyId('other-001')),
                               monitor=settings(tmp_path), recorder=Recorder())
    with pytest.raises(ValueError, match='strategy'):
        strategy.on_start()


def backtest_engine():
    from nautilus_trader.testkit.providers import TestInstrumentProvider
    from nautilus_trader.execution import FixedFeeModel
    from nautilus_trader.model import Venue, OmsType, AccountType, Money, Currency
    instrument = TestInstrumentProvider.btcusdt_binance()
    engine = BacktestEngine(BacktestEngineConfig(bypass_logging=True))
    currency = Currency.from_str('USDT')
    engine.add_venue(Venue('BINANCE'), OmsType.NETTING, AccountType.CASH,
                     [Money(10000, currency)], fee_model=FixedFeeModel(Money(0, currency)))
    engine.add_instrument(instrument)
    engine.add_data([QuoteTick(instrument.id, Price.from_str('10000.00'), Price.from_str('10001.00'),
        Quantity.from_str('1.000000'), Quantity.from_str('1.000000'), (1792886400 + second) * 1_000_000_000,
        (1792886400 + second) * 1_000_000_000) for second in (1, 12, 24)])
    return engine, instrument




def test_configuration_file_and_missing_configuration(tmp_path, monkeypatch):
    from dataclasses import asdict
    path = tmp_path / 'monitor.json'
    path.write_text(json.dumps(asdict(settings(tmp_path))))
    monkeypatch.setenv('LEAFQUANT_MONITOR_CONFIG', str(path))
    strategy = TradeLogStrategy(StrategyConfig(strategy_id=StrategyId('strategy-001')), recorder=Recorder())
    assert str(strategy.id) == 'strategy-001'
    monkeypatch.delenv('LEAFQUANT_MONITOR_CONFIG')
    with pytest.raises(ValueError, match='explicit monitor'):
        TradeLogStrategy(StrategyConfig(strategy_id=StrategyId('strategy-001')), recorder=Recorder())


def test_monitor_clock_failure_cannot_block_business_callback(tmp_path):
    called = []
    class User(TradeLogStrategy):
        def on_strategy_order_accepted(self, item):
            called.append(item)
    strategy, _ = make(tmp_path, User)
    class BrokenClock:
        def timestamp_ns(self):
            raise RuntimeError('clock unavailable')
    strategy._monitor_clock = BrokenClock()
    item = event()
    strategy.on_order_accepted(item)
    strategy._monitor_tick(None)
    assert called == [item]
    assert strategy.monitor_error == 'RuntimeError'






def test_official_engine_with_real_rust_recorder_persists_producer_facts(tmp_path, monkeypatch):
    import importlib.machinery
    import importlib.util
    import os
    from pathlib import Path
    import sys
    from nautilus_trader.model import OrderSide
    binary = os.environ.get('LEAFQUANT_NATIVE_LIBRARY')
    if not binary:
        pytest.skip('set LEAFQUANT_NATIVE_LIBRARY to a target-ABI native build')
    name = 'tradelearn._rust'
    spec = importlib.util.spec_from_file_location(name, binary,
        loader=importlib.machinery.ExtensionFileLoader(name, binary))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setitem(sys.modules, name, module)
    class User(TradeLogStrategy):
        def on_strategy_start(self):
            self.subscribe_quotes(instrument.id)
        def on_strategy_quote(self, quote):
            if not getattr(self, '_native_test_order_sent', False):
                self._native_test_order_sent = True
                self.submit_order(self.order_factory.market(instrument.id, OrderSide.BUY, Quantity.from_str('0.001000')))
    strategy = User(StrategyConfig(strategy_id=StrategyId('strategy-001')),
        monitor=MonitorSettings('BINANCE', 'strategy-001', 'BINANCE-001', str(tmp_path), account_source='framework', segment_bytes=4096))
    engine, instrument = backtest_engine()
    try:
        engine.add_strategy(strategy)
        engine.run()
        assert strategy.monitor_error is None
    finally:
        engine.dispose()
    status = strategy.logger.health()
    assert status['closed'] is True
    assert status['accepted'] == status['durable']
    rows = [json.loads(line) for path in Path(tmp_path, 'segments').glob('*.log') for line in path.read_text().splitlines()]
    kinds = {row['kind'] for row in rows}
    assert {'heartbeat', 'account_observation', 'submit_request', 'submit_dispatch', 'order_submitted', 'order_filled'} <= kinds
    assert all(row['strategy_id'] == 'strategy-001' and row['account_id'] == 'BINANCE-001' for row in rows)
    snapshots = [row for row in rows if row['kind'] == 'account_observation'
                 and row['fields'].get('scope') == 'framework_cache']
    native_events = [row for row in rows if row['kind'] == 'account_observation'
                     and row['fields'].get('scope') == 'framework_account_event']
    assert snapshots and all(row['fields']['equity'] is None for row in snapshots)
    assert native_events and all('native_event_id' in row['fields']
                                 and 'native_info' in row['fields'] for row in native_events)


@pytest.mark.parametrize('name', ['on_quote_tick', 'on_order_book_deltas'])
def test_legacy_market_callback_names_cannot_silently_bypass_official_hooks(name):
    with pytest.raises(TypeError, match='on_strategy_'):
        type('UnmigratedGrid', (TradeLogStrategy,), {name: lambda self, item: None})


# --- rewritten for the trading log format (records are {run,seq,kind,obs,ts,mono,p,ext}; run_start comes first) ---

def test_concrete_capture_precedes_hook_and_aggregate_does_not_duplicate(tmp_path):
    seen = []
    class User(TradeLogStrategy):
        def on_strategy_order_accepted(self, item):
            seen.append(self.logger.recorder.records[-1]['kind'])
        def on_strategy_order_event(self, item):
            seen.append('aggregate')
    strategy, recorder = make(tmp_path, User)
    item = event()
    strategy.on_order_accepted(item)
    strategy.on_order_event(item)
    assert seen == ['order_accepted', 'aggregate']
    rows = [row for row in recorder.records if row['kind'] != 'run_start']
    assert len(rows) == 1 and rows[0]['ts'] == 100
    assert 'strategy_latency_ns' not in rows[0]['p']


def test_business_exception_is_recorded_and_reraised(tmp_path):
    class User(TradeLogStrategy):
        def on_strategy_order_accepted(self, item):
            raise LookupError('business failure')
    strategy, recorder = make(tmp_path, User)
    with pytest.raises(LookupError):
        strategy.on_order_accepted(event())
    assert [row['kind'] for row in recorder.records if row['kind'] != 'run_start'] == ['order_accepted', 'exception']


def test_market_callbacks_only_cache_qualified_summary(tmp_path):
    strategy, recorder = make(tmp_path)
    quote = QuoteTick(InstrumentId.from_str('BTCUSDT.TESTVENUE'), Price.from_str('100.1'),
                      Price.from_str('100.2'), Quantity.from_str('1'), Quantity.from_str('1'), 10, 11)
    strategy.on_quote(quote)
    assert [row for row in recorder.records if row['kind'] != 'run_start'] == []
    strategy._monitor_tick(None)
    row = next(row for row in recorder.records if row['kind'] == 'market_health')
    assert row['p']['bid_price'] == '100.1'
    assert row['p']['ask_price'] == '100.2'
    assert row['ts'] == 10
    assert not {'valid', 'state', 'age_ns', 'sequence_gap'} & row['p'].keys()
    strategy.expect_market(quote.instrument_id, session_active=True, subscription_expected=True)
    strategy._monitor_tick(None)
    assert recorder.records[-1]['p']['session_active'] is True
    assert recorder.records[-1]['p']['subscription_expected'] is True


def test_official_engine_run_automatic_lifecycle_and_framework_timer(tmp_path):
    lifecycle = []
    class User(TradeLogStrategy):
        def on_strategy_start(self):
            lifecycle.append('start')
            self.subscribe_quotes(instrument.id)
        def on_strategy_quote(self, quote):
            lifecycle.append('quote')
        def on_strategy_stop(self):
            lifecycle.append('stop')
    strategy, recorder = make(tmp_path, User)
    engine, instrument = backtest_engine()
    try:
        engine.add_strategy(strategy)
        # No prepare_monitor/start wrapper: this exercises real engine dispatch.
        engine.run()
        assert lifecycle == ['start', 'quote', 'quote', 'quote', 'stop']
        assert strategy.monitor_error is None
        heartbeats = [row for row in recorder.records if row['kind'] == 'heartbeat']
        assert len(heartbeats) >= 3
        assert all(row['p'] == {'role': 'strategy', 'expected_running': True} for row in heartbeats)
        assert any(row['kind'] == 'market_health' for row in recorder.records)
        assert all(row['kind'] != 'account_observation' for row in recorder.records)
        assert strategy.is_stopped()
    finally:
        engine.dispose()


@pytest.mark.parametrize('batch', [False, True])
def test_real_official_submits_write_one_intent_per_order_before_the_order_event(tmp_path, batch):
    from nautilus_trader.model import OrderSide
    recorder = Recorder()
    class User(TradeLogStrategy):
        def on_strategy_start(self):
            self.subscribe_quotes(instrument.id)
            if batch:
                orders = self.order_factory.bracket(instrument.id, OrderSide.BUY,
                    Quantity.from_str('0.001000'), tp_price=Price.from_str('11000.00'),
                    sl_trigger_price=Price.from_str('9000.00'))
                self.submit_order_list(orders)
            else:
                order = self.order_factory.market(instrument.id, OrderSide.BUY, Quantity.from_str('0.001000'))
                self.submit_order(order)
    strategy = User(StrategyConfig(strategy_id=StrategyId('strategy-001')),
        monitor=MonitorSettings('BINANCE', 'strategy-001', 'BINANCE-001', str(tmp_path)),
        recorder=recorder)
    engine, instrument = backtest_engine()
    try:
        engine.add_strategy(strategy)
        engine.run()
        intents = [row for row in recorder.records if row['kind'] == 'order_intent']
        assert len(intents) == (3 if batch else 1)
        assert len({row['p']['client_order_id'] for row in intents}) == len(intents)
        assert all(row['p']['timing_origin'] == 'sdk_submit_call' for row in intents)
        assert all(type(row['p']['submit_mono_ns']) is int and 0 < row['p']['submit_mono_ns'] <= row['mono'] for row in intents)
        assert recorder.records[0]['p']['clock_domain'] == 'POSIX_MONOTONIC'
        for intent in intents:  # the intent precedes every later order event of its client order id
            later = [row['seq'] for row in recorder.records if row['kind'] != 'order_intent'
                     and row['p'].get('client_order_id') == intent['p']['client_order_id']]
            assert all(seq > intent['seq'] for seq in later)
        assert strategy.monitor_error is None
    finally:
        engine.dispose()


def test_framework_account_sampling_uses_registered_official_cache(tmp_path):
    recorder = Recorder()
    strategy = TradeLogStrategy(StrategyConfig(strategy_id=StrategyId('strategy-001')),
        monitor=MonitorSettings('BINANCE', 'strategy-001', 'BINANCE-001', str(tmp_path)),
        recorder=recorder)
    engine, _ = backtest_engine()
    try:
        engine.add_strategy(strategy)
        engine.run()
        rows = [row for row in recorder.records if row['kind'] == 'account_snapshot']
        assert rows and rows[0]['p']['state']['balances']
        assert all(row['kind'] != 'account_observation' for row in recorder.records)
        assert strategy.monitor_error is None
    finally:
        engine.dispose()


def test_official_book_deltas_cache_receipt_before_business_without_persisting_full_book(tmp_path):
    from nautilus_trader.model import BookOrder, BookAction, OrderBookDelta, OrderBookDeltas, OrderSide
    seen = []
    class User(TradeLogStrategy):
        def on_strategy_book_deltas(self, item):
            seen.append(self._monitor_market[str(item.instrument_id)]['source_ts_ns'])
    strategy, recorder = make(tmp_path, User)
    instrument = InstrumentId.from_str('BTCUSDT.TESTVENUE')
    delta = OrderBookDelta(instrument, BookAction.ADD,
        BookOrder(OrderSide.BUY, Price.from_str('100.00'), Quantity.from_str('1.000'), 1), 0, 1, 100, 101)
    item = OrderBookDeltas(instrument, [delta])
    strategy.on_book_deltas(item)
    assert seen == [100]
    assert [row for row in recorder.records if row['kind'] != 'run_start'] == []
    strategy._monitor_tick(None)
    row = next(row for row in recorder.records if row['kind'] == 'market_health')
    fields = row['p']
    assert fields['kind'] == 'book_deltas'
    assert row['ts'] == 100
    assert 'sequence_gap' not in fields
    assert 'deltas' not in fields


def test_reported_instrument_metadata_comes_from_the_public_cache(tmp_path):
    from nautilus_trader.model import OrderSide
    recorder=Recorder()
    class User(TradeLogStrategy):
        def on_strategy_start(self):
            self.subscribe_quotes(instrument.id)
        def on_strategy_quote(self,item):
            if not getattr(self,'placed',False):
                self.placed=True
                self.submit_order(self.order_factory.market(instrument.id,OrderSide.BUY,Quantity.from_str('0.001000')))
    strategy=User(StrategyConfig(strategy_id=StrategyId('strategy-001')),
        monitor=MonitorSettings('BINANCE','strategy-001','BINANCE-001',str(tmp_path),account_source='framework'),recorder=recorder)
    engine,instrument=backtest_engine()
    engine.add_strategy(strategy)
    engine.run()
    assert any(row['kind']=='order_filled' for row in recorder.records)
    metadata=strategy._instrument_metadata(SimpleNamespace(instrument_id=instrument.id))
    assert metadata['id']=='BTCUSDT.BINANCE'
    assert metadata['base_currency']=='BTC' and metadata['quote_currency']=='USDT'
    assert metadata['size_precision']==instrument.size_precision
    assert not any(row['kind']=='account_observation' for row in recorder.records)
    engine.dispose()


def test_framework_actor_binding_can_differ_from_stable_business_binding(tmp_path):
    monitor=MonitorSettings('TESTSRC','business-grid','TESTSRC-001',str(tmp_path),account_source='framework',framework_strategy_id='NativeGrid-000')
    strategy=TradeLogStrategy(StrategyConfig(strategy_id=StrategyId('NativeGrid-000')),monitor=monitor,recorder=Recorder())
    strategy.on_start()
    assert strategy.monitor_error is not None  # unregistered clock is diagnostic; no trading starts.
    assert next(r for r in strategy.logger.recorder.records if r['kind']=='run_start')['p']['strategy_id']=='business-grid'
    wrong=TradeLogStrategy(StrategyConfig(strategy_id=StrategyId('OtherGrid-000')),monitor=monitor,recorder=Recorder())
    with pytest.raises(ValueError,match='strategy'):
        wrong.on_start()


def test_public_entry_diagnostic_failure_does_not_change_real_submission(tmp_path, monkeypatch):
    from nautilus_trader.model import OrderSide
    recorder = Recorder()
    class User(TradeLogStrategy):
        def on_strategy_start(self):
            order = self.order_factory.market(instrument.id, OrderSide.BUY, Quantity.from_str('0.001000'))
            self.submit_order(order)
    strategy = User(StrategyConfig(strategy_id=StrategyId('strategy-001')),
        monitor=MonitorSettings('BINANCE','strategy-001','BINANCE-001',str(tmp_path),account_source='framework'),recorder=recorder)
    def broken(*args):
        raise RuntimeError('diagnostic unavailable')
    monkeypatch.setattr(strategy, '_write_intent', broken)
    engine,instrument=backtest_engine()
    try:
        engine.add_strategy(strategy);engine.run()
        assert strategy.monitor_error == 'RuntimeError'
        assert any(r['kind']=='order_submitted' for r in recorder.records)
    finally:
        engine.dispose()


def test_missing_public_clock_writes_no_intent_instead_of_inventing_an_entry(tmp_path):
    strategy,recorder=make(tmp_path)
    order=SimpleNamespace(client_order_id='cid',instrument_id='BTCUSDT.TESTVENUE',side='BUY',quantity='1',price=None)
    strategy._write_intent(order,(1,2),None)
    assert not [row for row in recorder.records if row['kind']=='order_intent']


def test_a_failed_first_intent_does_not_skip_the_later_orders_of_a_batch(tmp_path):
    from nautilus_trader.model import OrderSide
    recorder = Recorder()
    class User(TradeLogStrategy):
        def on_strategy_start(self):
            orders = self.order_factory.bracket(instrument.id, OrderSide.BUY, Quantity.from_str('0.001000'),
                tp_price=Price.from_str('11000.00'), sl_trigger_price=Price.from_str('9000.00'))
            self.submit_order_list(orders)
    strategy = User(StrategyConfig(strategy_id=StrategyId('strategy-001')),
        monitor=MonitorSettings('BINANCE', 'strategy-001', 'BINANCE-001', str(tmp_path)), recorder=recorder)
    original = strategy._write_intent
    calls = []
    def failing_first(order, anchor, public_anchor):
        calls.append(str(order.client_order_id))
        if len(calls) == 1:
            raise OSError('local observation failure')
        return original(order, anchor, public_anchor)
    strategy._write_intent = failing_first
    engine, instrument = backtest_engine()
    try:
        engine.add_strategy(strategy)
        engine.run()
        assert len(calls) == 3
        assert len([row for row in recorder.records if row['kind'] == 'order_intent']) == 2
        assert strategy.monitor_error == 'OSError'
    finally:
        engine.dispose()



@pytest.mark.parametrize('after_quote', [True, False])
def test_the_best_bid_ask_in_the_cache_at_submit_is_written_per_order_and_never_guessed(tmp_path, after_quote):
    from nautilus_trader.model import OrderSide
    recorder = Recorder()

    class User(TradeLogStrategy):
        sent = False

        def on_strategy_start(self):
            self.subscribe_quotes(instrument.id)
            if not after_quote:  # no quote has reached the cache yet
                self.submit_order(self.order_factory.market(instrument.id, OrderSide.BUY, Quantity.from_str('0.001000')))
                User.sent = True

        def on_strategy_quote(self, quote):
            if after_quote and not User.sent:
                User.sent = True
                self.submit_order(self.order_factory.market(instrument.id, OrderSide.BUY, Quantity.from_str('0.001000')))
    strategy = User(StrategyConfig(strategy_id=StrategyId('strategy-001')),
        monitor=MonitorSettings('BINANCE', 'strategy-001', 'BINANCE-001', str(tmp_path)), recorder=recorder)
    engine, instrument = backtest_engine()
    try:
        engine.add_strategy(strategy)
        engine.run()
        quotes = [row for row in recorder.records if row['kind'] == 'market_quote']
        intents = [row for row in recorder.records if row['kind'] == 'order_intent']
        assert len(intents) == 1 and User.sent
        if after_quote:
            (quote,) = quotes
            assert quote['p']['client_order_id'] == intents[0]['p']['client_order_id']
            assert (quote['p']['bid_price'], quote['p']['ask_price']) == ('10000.00', '10001.00')
            assert quote['p']['quote_source'] == 'strategy_consumed_bbo_at_submit' and quote['p']['ts_event_ns'] > 0
            assert quote['seq'] > intents[0]['seq'] and len(json.dumps(quote)) < 400
        else:
            assert quotes == []
        assert strategy.monitor_error is None
    finally:
        User.sent = False
        engine.dispose()
