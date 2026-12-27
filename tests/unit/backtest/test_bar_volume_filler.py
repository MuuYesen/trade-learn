"""Bar volume limit: FixedBarPerc against official backtrader and the TL shared-budget rules."""

import backtrader as official
import pandas as pd
import pytest

from tradelearn import engine as bt


def bars(volumes, prices=None):
    prices = prices or [100.0] * len(volumes)
    return pd.DataFrame(
        {"open": prices, "high": [p + 1 for p in prices], "low": [p - 1 for p in prices],
         "close": prices, "volume": volumes},
        index=pd.date_range("2025-01-01", periods=len(volumes), freq="D"),
    )


def trace(module, frame, schedule, perc=None, cash=100000.0):
    rows = []

    class Script(module.Strategy):
        def next(self):
            rows.append((self.position.size, round(self.broker.getcash(), 6)))
            for size in schedule.get(len(self), ()):
                (self.buy if size > 0 else self.sell)(size=abs(size))

    cerebro = module.Cerebro()
    cerebro.adddata(module.feeds.PandasData(dataname=frame))
    cerebro.broker.setcash(cash)
    if perc is not None:
        cerebro.broker.set_filler(module.fillers.FixedBarPerc(perc=perc))
    cerebro.addstrategy(Script)
    cerebro.run()
    return rows


@pytest.mark.parametrize("volumes,perc,size", [
    ([100] * 8, 10, 25), ([35, 35, 35, 35, 35, 35], 10, 7), ([100, 5, 100, 100, 100], 10, 15),
    ([100] * 6, 100, 30), ([100] * 6, 0.5, 2),
])
def test_single_order_matches_official_backtrader(volumes, perc, size):
    schedule = {1: [size]}
    assert trace(bt, bars(volumes), schedule, perc) == trace(official, bars(volumes), schedule, perc)


def test_sell_side_and_reduction_match_official():
    schedule = {1: [30], 6: [-30]}
    frame = bars([100] * 12)
    assert trace(bt, frame, schedule, 10) == trace(official, frame, schedule, 10)


def run(frame, schedule, perc=10, configure=None, strategy=None):
    class Script(bt.Strategy):
        def __init__(self):
            self.states = []

        def notify_order(self, order):
            self.states.append((len(self), order.ref, order.getstatusname(), order.executed.size,
                                order.executed.remsize))

        def next(self):
            for size in schedule.get(len(self), ()):
                (self.buy if size > 0 else self.sell)(size=abs(size))

    cerebro = bt.Cerebro()
    cerebro.adddata(bt.feeds.PandasData(dataname=frame))
    cerebro.broker.setcash(100000)
    if perc is not None:
        cerebro.broker.set_filler(bt.fillers.FixedBarPerc(perc=perc))
    if configure:
        configure(cerebro.broker)
    cerebro.addstrategy(strategy or Script)
    return cerebro.run()[0]


def test_orders_on_one_bar_share_the_volume_budget():
    strategy = run(bars([100] * 5), {1: [7, 8]})
    fills = strategy.broker.fills_frame()
    assert fills["size"].tolist() == [7, 3, 5]  # bar budget 10: 7 + 3, then the rest next bar
    assert fills["ref"].tolist() == [1, 2, 2]


def test_partial_then_completed_notifications_carry_the_remainder():
    strategy = run(bars([100] * 6), {1: [25]})
    states = [state[2:] for state in strategy.states if state[2] in ("Partial", "Completed")]
    assert states == [("Partial", 10, 15), ("Partial", 20, 5), ("Completed", 25, 0)]


def test_bar_with_zero_capacity_waits_without_a_fill_or_rejection():
    strategy = run(bars([100, 5, 100, 100]), {1: [5]})  # 10% of 5 floors to 0 units
    assert strategy.broker.fills_frame()["size"].tolist() == [5]
    assert not [state for state in strategy.states if state[2] in ("Rejected", "Margin", "Canceled")]


def test_default_and_none_keep_whole_order_fills():
    whole = run(bars([1] * 3), {1: [25]}, perc=None)
    assert whole.broker.fills_frame()["size"].tolist() == [25]
    unlimited = run(bars([100] * 3), {1: [25]}, perc=None, configure=lambda b: b.set_filler(None))
    assert unlimited.broker.fills_frame()["size"].tolist() == [25]


def test_size_increment_floors_the_capacity():
    frame = bars([100.5] * 5)
    frame.attrs["instrument_metadata"] = {"size_increment": 0.25}
    strategy = run(frame, {1: [25]})
    assert strategy.broker.fills_frame()["size"].tolist()[0] == 10.0


def test_total_commission_matches_a_single_whole_fill():
    configure = lambda broker: broker.setcommission(commission=0.001)
    split = run(bars([100] * 6), {1: [25]}, configure=configure)
    whole = run(bars([100] * 6), {1: [25]}, perc=None, configure=configure)
    assert split.broker.fills_frame()["commission"].sum() == pytest.approx(
        whole.broker.fills_frame()["commission"].sum())
    assert split.broker.getvalue() == pytest.approx(whole.broker.getvalue())


def test_margin_account_partial_fill_matches_whole_fill_economics():
    configure = lambda broker: broker.setcommission(commission=0.001, margin_init=0.5)
    split = run(bars([100] * 6), {1: [25]}, configure=configure)
    whole = run(bars([100] * 6), {1: [25]}, perc=None, configure=configure)
    assert split.broker.getvalue() == pytest.approx(whole.broker.getvalue())
    assert split.broker.getaccount()["margin_maint"] == pytest.approx(whole.broker.getaccount()["margin_maint"])


def test_oco_first_partial_fill_cancels_the_sibling():
    class Oco(bt.Strategy):
        def next(self):
            if len(self) == 1:
                first = self.buy(size=25, exectype=bt.Order.Limit, price=101)
                self.buy(size=25, exectype=bt.Order.Limit, price=101, oco=first)

    strategy = run(bars([100] * 6), {}, strategy=Oco)
    assert strategy.broker.fills_frame()["ref"].nunique() == 1


def test_bracket_children_wait_for_the_parent_to_complete():
    class Bracket(bt.Strategy):
        def next(self):
            if len(self) == 1:
                self.buy_bracket(size=25, price=None, exectype=bt.Order.Market,
                                 stopprice=50.0, limitprice=500.0)
            self.alive = len([o for o in self.broker.get_orders_open() if o.status == bt.Order.Accepted])

    strategy = run(bars([100] * 4), {}, strategy=Bracket)
    fills = strategy.broker.fills_frame()
    assert fills["size"].tolist()[:3] == [10, 10, 5]


@pytest.mark.parametrize("perc", [-1, 101, float("nan"), True, "10"])
def test_invalid_percentages_are_rejected(perc):
    with pytest.raises(ValueError, match="perc"):
        bt.fillers.FixedBarPerc(perc=perc)


def test_unsupported_fillers_and_bad_volume_fail_loudly():
    with pytest.raises(NotImplementedError, match="FixedBarPerc"):
        run(bars([100] * 3), {}, perc=None, configure=lambda b: b.set_filler(lambda *a: 1))
    frame = bars([100, float("nan"), 100])
    with pytest.raises(ValueError, match="volume"):
        run(frame, {}, perc=10)
    with pytest.raises(ValueError, match="volume"):
        run(bars([100, -1, 100]), {}, perc=10)


def test_stopout_liquidation_shares_the_bar_budget():
    def configure(broker):
        broker.setcommission(commission=0.0, margin_init=0.5)
        broker.setstopout(level=1.0)

    class Big(bt.Strategy):
        def next(self):
            if len(self) == 1:
                self.buy(size=100)

    prices = [100, 100, 100, 100, 40, 40, 40, 40, 40, 40, 40, 40]
    frame = bars([1000] * len(prices), prices)
    cerebro = bt.Cerebro()
    cerebro.adddata(bt.feeds.PandasData(dataname=frame))
    cerebro.broker.setcash(10000)
    configure(cerebro.broker)
    cerebro.broker.set_filler(bt.fillers.FixedBarPerc(perc=5))  # 50 units per bar
    cerebro.addstrategy(Big)
    strategy = cerebro.run()[0]
    sizes = strategy.broker.fills_frame()["size"].tolist()
    assert all(abs(size) <= 50 + 1e-9 for size in sizes)
    assert sum(sizes) <= 100


def test_filler_unsupported_on_live_broker():
    from tradelearn_runtime.broker import NautilusBroker

    with pytest.raises(NotImplementedError, match="historical"):
        NautilusBroker.set_filler(object.__new__(NautilusBroker), None)
