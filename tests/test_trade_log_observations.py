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

TS=1792886400_000000000


def reference():
    return dict(instrument_id='BTCUSDT.BYBIT',side='BUY',price='100.01',price_currency='USDT',
        quantity_unit='BTC',source_ts_ns=TS,source_reference='strategy_quote_at_submit')


def settings(path):return MonitorSettings('BYBIT','actor-001','BYBIT-001',str(path),account_source='framework')


def make(path,cls=TradeLogStrategy):
    recorder=Recorder()
    return cls(StrategyConfig(strategy_id=StrategyId('actor-001')),monitor=settings(path),recorder=recorder),recorder


def bar(source='INTERNAL'):
    return Bar(BarType.from_str('BTCUSDT.BYBIT-1-MINUTE-LAST-'+source),Price.from_str('100.00'),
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




