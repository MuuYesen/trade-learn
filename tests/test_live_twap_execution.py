"""TL execution= API through the real ExecutionHost and the pinned Nautilus simulator (no venue)."""
from decimal import Decimal as D
from types import SimpleNamespace as NS

import pytest

pytest.importorskip("nautilus_trader")
from nautilus_trader.backtest import BacktestEngine, BacktestEngineConfig
from nautilus_trader.config import StrategyConfig
from nautilus_trader.execution import FixedFeeModel
from nautilus_trader.model import AccountType, Bar, BarType, Currency, Money, OmsType, QuoteTick, StrategyId
from nautilus_trader.testkit.providers import TestInstrumentProvider

from tradelearn import engine as bt
from tradelearn_runtime.exec_algorithms import create_twap_algorithm
from tradelearn_runtime.execution import create_execution_host

MINUTE = 60_000_000_000


def build(business, *, bind=True, minutes=9):
    instrument = TestInstrumentProvider.btcusdt_perp_binance()
    symbol = str(instrument.id)
    bars = BarType.from_str(symbol + "-1-MINUTE-LAST-EXTERNAL")
    engine = BacktestEngine(BacktestEngineConfig(bypass_logging=True, run_analysis=False))
    engine.add_venue(
        instrument.id.venue, OmsType.NETTING, AccountType.MARGIN, [Money(1_000_000_000, Currency.from_str("USDT"))],
        fee_model=FixedFeeModel(Money(0, Currency.from_str("USDT"))),
    )
    engine.add_instrument(instrument)
    for index in range(minutes):
        ts = (index + 1) * MINUTE
        engine.add_data([QuoteTick(instrument.id, instrument.make_price(999.0), instrument.make_price(1000.0),
                                   instrument.make_qty(1000), instrument.make_qty(1000), ts - 1, ts - 1)])
        engine.add_data([Bar(bars, *[instrument.make_price(1000.0)] * 4, instrument.make_qty(10), ts, ts)])
    host = create_execution_host(
        StrategyConfig(strategy_id=StrategyId("TWAP-001"), oms_type=OmsType.NETTING),
        business_cls=business, feeds={symbol: "bar"}, instruments={symbol: instrument.id},
        subscriptions=[bars], account_id="BINANCE-001", offline_test=True,
    )
    algorithm = create_twap_algorithm()
    engine.add_exec_algorithm(algorithm)
    if bind:
        host.bind_exec_algorithm(algorithm)
    engine.add_strategy(host)
    return engine, host, algorithm


def children(host):
    orders = sorted(host.cache.orders(), key=lambda o: (("-E" not in str(o.client_order_id)), str(o.client_order_id)))
    return [(str(o.client_order_id).rsplit("-E", 1)[-1] if "-E" in str(o.client_order_id) else "P",
             D(str(o.quantity)), o.status.name) for o in orders]


def test_per_order_twap_splits_through_the_host_and_projects_one_parent():
    notices = []

    class Business(bt.Strategy):
        def next(self):
            if len(self) == 1:
                self.order = self.buy(size=9, execution="twap", horizon_secs=180, interval_secs=60)

        def notify_order(self, order):
            notices.append(order.status)

    engine, host, _ = build(Business)
    try:
        engine.run()
        assert children(host) == [("1", D("3.000"), "FILLED"), ("2", D("3.000"), "FILLED"), ("P", D("3.000"), "FILLED")]
        parent = host.frontend.strategy.order
        assert parent.status == bt.Order.Completed
        assert parent.executed.size == 9
        assert notices.count(bt.Order.Completed) == 1
    finally:
        engine.dispose()


def test_broker_default_applies_to_market_and_execution_none_opts_out():
    class Business(bt.Strategy):
        def __init__(self):
            self.broker.setexecution("twap", horizon_secs=120, interval_secs=60)

        def next(self):
            if len(self) == 1:
                self.first = self.buy(size=4)
            if len(self) == 4:
                self.second = self.buy(size=4, execution=None)

    engine, host, _ = build(Business)
    try:
        engine.run()
        orders = {str(o.client_order_id): o for o in host.cache.orders()}
        split = [o for o in orders.values() if o.exec_spawn_id is not None]
        plain = [o for o in orders.values() if o.exec_spawn_id is None and o.exec_algorithm_id is None]
        assert len(split) == 2 and len(plain) == 1
    finally:
        engine.dispose()


def test_twap_without_a_registered_algorithm_is_rejected_before_any_route():
    errors = []

    class Business(bt.Strategy):
        def next(self):
            if len(self) == 1:
                try:
                    self.buy(size=9, execution="twap", horizon_secs=180, interval_secs=60)
                except ValueError as error:
                    errors.append(str(error))

    engine, host, _ = build(Business, bind=False)
    try:
        engine.run()
        assert errors == ["TWAP execution algorithm is not registered on this node"]
        assert host.cache.orders() == []
    finally:
        engine.dispose()


def test_not_running_algorithm_is_rejected_not_dropped():
    class Stopped:
        exec_algorithm_id = "TWAP"

        def is_running(self):
            return False

    from tradelearn_runtime.execution import ExecutionHost

    shim = NS()  # the two methods only touch the instance dict
    ExecutionHost.bind_exec_algorithm(shim, Stopped())
    request = NS(order_type="market")
    with pytest.raises(ValueError, match="not running"):
        ExecutionHost._require_tl_exec_algorithm(shim, request, "TWAP")
    with pytest.raises(ValueError, match="Market orders only"):
        ExecutionHost._require_tl_exec_algorithm(shim, NS(order_type="limit"), "TWAP")


@pytest.mark.parametrize("kwargs,message", [
    (dict(execution="twap", horizon_secs=10, interval_secs=20), "greater than or equal"),
    (dict(execution="twap"), "requires both"),
    (dict(horizon_secs=60), "require execution='twap'"),
    (dict(execution="twap", horizon_secs=60, interval_secs=20, exectype=bt.Order.Limit, price=900.0), "standalone Market"),
])
def test_invalid_execution_arguments_fail_before_routing(kwargs, message):
    errors = []

    class Business(bt.Strategy):
        def next(self):
            if len(self) == 1:
                try:
                    self.buy(size=9, **kwargs)
                except ValueError as error:
                    errors.append(str(error))

    engine, host, _ = build(Business)
    try:
        engine.run()
        assert len(errors) == 1 and message in errors[0]
        assert host.cache.orders() == []
    finally:
        engine.dispose()
