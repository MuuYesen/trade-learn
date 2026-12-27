"""RiskSizer through a real Cerebro, the native broker and its margin admission."""

import pandas as pd
import pytest

from tradelearn import engine as bt

TERMS = {"size_increment": 0.3, "min_quantity": 0.3, "settlement_currency": "USD"}


def bars(prices=(100, 100, 100)):
    frame = pd.DataFrame(
        {"open": prices, "high": [p + 2 for p in prices], "low": [p - 2 for p in prices],
         "close": prices, "volume": 100},
        index=pd.date_range("2025-01-01", periods=len(prices), freq="D"),
    )
    frame.attrs["instrument_metadata"] = dict(TERMS)
    return frame


class Entry(bt.Strategy):
    def next(self):
        if len(self) == 1:
            self.buy()


class Bracket(bt.Strategy):
    def next(self):
        if len(self) == 1:
            self.orders = self.buy_bracket(
                price=100, stopprice=96, limitprice=120, exectype=bt.Order.Market,
            )


def run(strategy, configure, *, stop=96, frame=None):
    cerebro = bt.Cerebro()
    cerebro.adddata(bt.feeds.PandasData(dataname=frame if frame is not None else bars()))
    cerebro.addstrategy(strategy)
    cerebro.addsizer(bt.sizers.RiskSizer, risk_per_trade=0.01, stop=stop)
    configure(cerebro.broker)
    return cerebro.run()[0]


def commission(broker, *, leverage):
    broker.setcash(10_000)
    broker.setcommission(margin_init=0.25, margin_maint=0.125, mult=10, leverage=leverage)


@pytest.mark.parametrize("leverage", [1, 5, 20])
def test_quantity_is_independent_of_leverage(leverage):
    strategy = run(Entry, lambda broker: commission(broker, leverage=leverage))
    assert strategy.broker.fills_frame()["size"].tolist() == [2.4]


def test_margin_decides_admission_not_the_sizer():
    """A tight stop gives a large quantity whose initial margin exceeds equity."""
    strategy = run(Entry, lambda broker: commission(broker, leverage=1), stop=99.9)
    assert strategy.broker.fills_frame().empty
    order = strategy.broker.get_orders_history()[0]
    assert order.status == bt.Order.Margin
    assert order.size == pytest.approx(99.9)


def test_bracket_legs_share_one_size_and_orders_fill_once():
    strategy = run(Bracket, lambda broker: commission(broker, leverage=5))
    sizes = {abs(order.size) for order in strategy.orders}
    assert sizes == {2.4}
    assert strategy.broker.fills_frame()["size"].tolist()[0] == 2.4


def test_bracket_with_a_different_protective_stop_submits_nothing():
    class Bad(bt.Strategy):
        def next(self):
            if len(self) == 1:
                self.buy_bracket(price=100, stopprice=95, limitprice=120)

    with pytest.raises(ValueError, match="bracket Stop"):
        run(Bad, lambda broker: commission(broker, leverage=5))


def test_missing_instrument_terms_stop_the_order():
    frame = bars()
    frame.attrs["instrument_metadata"] = {"settlement_currency": "USD"}
    with pytest.raises(ValueError, match="size_increment"):
        run(Entry, lambda broker: commission(broker, leverage=5), frame=frame)


def test_explicit_size_and_close_bypass_the_sizer():
    class Explicit(bt.Strategy):
        def next(self):
            if len(self) == 1:
                self.buy(size=1)
            elif len(self) == 2:
                self.close()

    strategy = run(Explicit, lambda broker: commission(broker, leverage=5))
    assert strategy.broker.fills_frame()["size"].abs().tolist() == [1, 1]
