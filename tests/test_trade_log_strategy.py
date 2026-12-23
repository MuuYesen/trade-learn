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
    return MonitorSettings('BYBIT', 'strategy-001', 'BYBIT-001', str(tmp_path), account_source=account_source)


def make(tmp_path, cls=TradeLogStrategy, **kwargs):
    recorder = Recorder()
    strategy = cls(StrategyConfig(strategy_id=StrategyId('strategy-001')),
                   monitor=settings(tmp_path, **kwargs), recorder=recorder)
    return strategy, recorder


def event():
    return OrderAccepted(TraderId('TRADER-001'), StrategyId('strategy-001'),
        InstrumentId.from_str('BTCUSDT.BYBIT'), ClientOrderId('cid'), VenueOrderId('venue'),
        AccountId('BYBIT-001'), UUID4(), 100, 101, False)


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









