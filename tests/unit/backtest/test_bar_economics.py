"""Exercise optional bar economics through Engine and the native broker."""

import pandas as pd
import pytest

from tradelearn import engine as bt


def bars(prices=(100, 100, 100), **columns):
    return pd.DataFrame(
        {"open": [p - 1 for p in prices], "high": [p + 2 for p in prices],
         "low": [p - 2 for p in prices], "close": prices, "volume": 100, **columns},
        index=pd.date_range("2025-01-01", periods=len(prices), freq="D"),
    )


def run(frame, strategy, configure=None):
    cerebro = bt.Cerebro()
    cerebro.adddata(bt.feeds.PandasData(dataname=frame))
    cerebro.addstrategy(strategy)
    if configure:
        configure(cerebro.broker)
    return cerebro.run()[0]


class BuyOne(bt.Strategy):
    def next(self):
        if len(self) == 1:
            self.buy(size=1)


def test_market_spread_uses_execution_bar_close():
    strategy = run(bars(spread=[20, 2, 4]), BuyOne)
    assert strategy.broker.fills_frame()["price"].tolist() == [101]


def test_fixed_spread_is_used_when_the_column_is_absent():
    strategy = run(bars(), BuyOne, lambda broker: broker.setspread(points=2))
    assert strategy.broker.fills_frame()["price"].tolist() == [101]


def test_invalid_spread_is_rejected_before_matching():
    with pytest.raises(ValueError, match="spread"):
        run(bars(spread=[0, float("nan"), 0]), BuyOne)


def test_instrument_projection_uses_existing_feed_metadata():
    frame = bars()
    frame.attrs["instrument_metadata"] = {
        "size_increment": 0.25, "min_quantity": 0.5, "max_quantity": 10,
        "size_precision": 2, "settlement_currency": "USD",
    }
    data = bt.feeds.PandasData(dataname=frame)
    broker = bt.Cerebro().broker
    broker.bind_datas([data])
    metadata = broker.getinstrument(data)
    assert broker.getaccount()["currency"] == "USD"
    assert dict(metadata) == {
        "size_increment": 0.25, "min_quantity": 0.5, "max_quantity": 10,
        "size_precision": 2, "settlement_currency": "USD", "multiplier": 1,
    }
    with pytest.raises(TypeError):
        metadata["min_quantity"] = 1


def test_size_precision_is_optional_and_never_inferred():
    data = bt.feeds.PandasData(dataname=bars())
    broker = bt.Cerebro().broker
    broker.bind_datas([data])
    assert broker.getinstrument(data)["size_precision"] is None


@pytest.mark.parametrize("bad", [True, False, -1, 1.5, "2", float("nan")])
def test_invalid_size_precision_is_rejected(bad):
    frame = bars()
    frame.attrs["instrument_metadata"] = {"size_precision": bad}
    with pytest.raises(ValueError, match="size_precision"):
        bt.Cerebro().broker.bind_datas([bt.feeds.PandasData(dataname=frame)])


class BuyTwo(bt.Strategy):
    def next(self):
        if len(self) == 1:
            self.buy(size=2)


def test_nautilus_margin_rates_release_order_reserve_and_lock_position_margin():
    def configure(broker):
        broker.setcash(150)
        broker.setcommission(margin_init=0.25, margin_maint=0.125, mult=10, leverage=5)

    strategy = run(bars(open=100), BuyTwo, configure)
    account = strategy.broker.getaccount()
    assert strategy.broker.fills_frame()["size"].tolist() == [2]
    assert account["balance"] == 150
    assert account["equity"] == 150
    assert account["margin_init"] == 0
    assert account["margin_maint"] == 50
    assert account["cash"] == 100
    assert strategy.stats.equity.tolist() == [150, 150, 150]


def test_insufficient_initial_margin_blocks_an_entry():
    def configure(broker):
        broker.setcash(75)
        broker.setcommission(margin_init=0.25, margin_maint=0.125, mult=10, leverage=5)

    strategy = run(bars(open=100), BuyTwo, configure)
    assert strategy.broker.fills_frame().empty
    assert strategy.broker.get_orders_history()[0].status == bt.Order.Margin


def test_backtrader_fixed_margin_keeps_fixed_per_contract_commission():
    def configure(broker):
        broker.setcash(40)
        broker.setcommission(commission=2, margin=25, mult=10)

    strategy = run(bars(open=100), BuyOne, configure)
    assert strategy.broker.getcommissioninfo(strategy.data).get_margin(200) == 25
    assert strategy.broker.fills_frame()["commission"].tolist() == [2]
    assert strategy.broker.getaccount()["margin_maint"] == 25
    assert strategy.broker.getaccount()["equity"] == 38


def test_stopout_closes_long_at_eligible_bar_close_and_keeps_loss():
    def configure(broker):
        broker.setcash(150)
        broker.setcommission(margin_init=0.25, margin_maint=0.125, mult=10, leverage=5)
        broker.setstopout(level=0.5)

    strategy = run(bars((100, 100, 90, 91), open=[100, 100, 100, 91]), BuyTwo, configure)
    fills = strategy.broker.fills_frame()
    assert list(zip(fills["size"], fills["price"], strict=True)) == [(2, 100), (-2, 90)]
    assert strategy.broker.getvalue() == -50
    assert strategy.stats.config["broker"]["liquidations"][0]["reason"] == "maintenance_margin_stopout"


def test_swap_is_once_per_utc_boundary_and_remains_in_equity():
    def configure(broker):
        broker.setcash(100000)
        broker.setcommission(margin_init=0.25, swap_long=-0.01)

    strategy = run(bars((100, 100, 100, 100), open=100), BuyOne, configure)
    assert strategy.broker.getaccount()["balance"] == 99998
    assert strategy.stats.equity.tolist() == [100000, 100000, 99999, 99998]


class SellOne(bt.Strategy):
    def next(self):
        if len(self) == 1:
            self.sell(size=1)


def test_sell_market_uses_bid_and_stats_disclose_spread_source():
    strategy = run(bars(spread=[2, 2, 2]), SellOne)
    assert strategy.broker.fills_frame()["price"].tolist() == [99]
    assert strategy.stats.config["broker"]["spread"][0]["status"] == "计入点差"


def test_missing_spread_model_is_disclosed_as_not_modelled():
    strategy = run(bars(), BuyOne)
    assert strategy.broker.fills_frame()["price"].tolist() == [99]
    assert strategy.stats.config["broker"]["spread"][0]["status"] == "未计点差"


def test_unused_fixed_spread_is_rejected_when_every_feed_has_a_column():
    with pytest.raises(ValueError, match="unused"):
        run(bars(spread=[0, 0, 0]), BuyOne, lambda broker: broker.setspread(points=2))


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"margin_maint": 0.1}, "margin_init"),
        ({"margin_init": 0.25, "margin_maint": 0.5}, "margin_maint"),
        ({"margin_init": 1.5}, "margin_init"),
        ({"margin_init": float("nan")}, "finite"),
        ({"margin_init": 0.25, "leverage": 0.5}, "leverage"),
        ({"margin_init": 0.25, "mult": 0}, "mult"),
        ({"margin_init": 0.25, "margin": 10}, "cannot be combined"),
        ({"margin_init": 0.25, "swap_long": float("inf")}, "finite"),
    ],
)
def test_invalid_rate_margin_configuration_is_rejected(kwargs, message):
    with pytest.raises(ValueError, match=message):
        run(bars(), BuyOne, lambda broker: broker.setcommission(**kwargs))


def test_stopout_without_a_margin_model_is_rejected_at_start():
    with pytest.raises(ValueError, match="require"):
        run(bars(), BuyOne, lambda broker: broker.setstopout(level=0.5))


def test_swap_runs_on_a_cash_account_without_margin():
    strategy = run(bars((100, 100, 100)), BuyOne, lambda broker: broker.setcommission(swap_long=-0.01))
    assert [record["amount"] for record in strategy.broker._swap_records] == pytest.approx([-1.0])


def test_stopout_level_must_be_positive_and_finite():
    for level in (0, -1, float("nan")):
        with pytest.raises(ValueError, match="stopout level"):
            run(bars(), BuyOne, lambda broker, level=level: broker.setstopout(level=level))


def test_historical_only_account_settings_are_rejected_on_a_live_broker():
    from tradelearn_runtime.broker import NautilusBroker

    broker = object.__new__(NautilusBroker)
    with pytest.raises(NotImplementedError, match="historical"):
        broker.setcommission(margin_init=0.25)
    with pytest.raises(NotImplementedError, match="historical"):
        broker.setcommission(swap_long=-0.01)
    with pytest.raises(NotImplementedError, match="historical"):
        broker.setstopout(level=0.5)
    with pytest.raises(NotImplementedError, match="historical"):
        broker.set_filler(None)


def test_equal_to_threshold_does_not_stop_out():
    def configure(broker):
        broker.setcash(150)
        broker.setcommission(margin_init=0.25, margin_maint=0.125, mult=10, leverage=5)
        broker.setstopout(level=0.5)

    # close 92.5 -> unrealized -150 -> equity 0 ... use 97.5: equity 100 == 2 * 50
    strategy = run(bars((100, 100, 97.5, 97.5), open=[100, 100, 100, 97.5]), BuyTwo, configure)
    assert strategy.broker.fills_frame()["size"].tolist() == [2]
    assert strategy.stats.config["broker"]["liquidations"] == []


def test_stopout_fill_is_a_normal_completed_order_and_counts_once():
    def configure(broker):
        broker.setcash(150)
        broker.setcommission(margin_init=0.25, margin_maint=0.125, mult=10, leverage=5)
        broker.setstopout(level=0.5)

    strategy = run(bars((100, 100, 90, 91), open=[100, 100, 100, 91]), BuyTwo, configure)
    liquidation = [r for r in strategy.stats.config["broker"]["liquidations"] if r["phase"] == "filled"]
    assert len(liquidation) == 1
    assert liquidation[0]["source"] == "simulation"
    assert liquidation[0]["price"] == 90
    assert len(strategy.broker.fills_frame()) == 2
    assert strategy.getposition().size == 0
    assert strategy.broker.getaccount()["margin_maint"] == 0
