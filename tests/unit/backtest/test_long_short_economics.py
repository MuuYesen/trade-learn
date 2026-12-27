"""Short-cash and interest economics, checked bar by bar against official backtrader."""

import backtrader as official
import pandas as pd
import pytest

from tradelearn import engine as bt


def frame(closes, start="2025-01-01", freq="D"):
    return pd.DataFrame(
        {"open": closes, "high": [c + 1 for c in closes], "low": [c - 1 for c in closes],
         "close": closes, "volume": 1000.0},
        index=pd.date_range(start, periods=len(closes), freq=freq),
    )


def trace(module, frames, schedule, configure=None, cash=10000.0):
    """Run ``schedule`` ({bar number: [(data index, signed size)]}) and record cash/value per bar."""
    rows = []

    class Script(module.Strategy):
        def next(self):
            rows.append((round(self.broker.getcash(), 6), round(self.broker.getvalue(), 6)))
            for index, size in schedule.get(len(self), ()):
                (self.buy if size > 0 else self.sell)(data=self.datas[index], size=abs(size))

    cerebro = module.Cerebro()
    for item in frames:
        cerebro.adddata(module.feeds.PandasData(dataname=item))
    cerebro.broker.setcash(cash)
    if configure:
        configure(cerebro.broker)
    cerebro.addstrategy(Script)
    cerebro.run()
    return rows


SCENARIOS = {
    "short_then_cover": ([100, 100, 90, 95, 80, 80, 85], {2: [(0, -10)], 5: [(0, 10)]}),
    "partial_cover": ([100, 100, 90, 95, 80, 80, 85], {2: [(0, -10)], 4: [(0, 4)], 6: [(0, 6)]}),
    "cross_zero": ([100, 100, 90, 95, 80, 80, 85], {2: [(0, 5)], 4: [(0, -12)], 6: [(0, 7)]}),
    "add_to_short": ([100, 100, 90, 95, 80, 80, 85], {2: [(0, -4)], 3: [(0, -6)], 6: [(0, 10)]}),
}


@pytest.mark.parametrize("shortcash", [True, False])
@pytest.mark.parametrize("name", sorted(SCENARIOS))
def test_shortcash_matches_official_backtrader(name, shortcash):
    closes, schedule = SCENARIOS[name]
    configure = lambda broker: broker.set_shortcash(shortcash)
    assert trace(bt, [frame(closes)], schedule, configure) == trace(
        official, [frame(closes)], schedule, configure)


def test_shortcash_one_long_one_short_symbol_matches_official():
    frames = [frame([100, 100, 90, 95, 80, 80, 85]), frame([50, 50, 55, 60, 58, 57, 56])]
    schedule = {2: [(0, -10), (1, 20)], 5: [(0, 10), (1, -20)]}
    for shortcash in (True, False):
        configure = lambda broker: broker.set_shortcash(shortcash)
        assert trace(bt, frames, schedule, configure) == trace(official, frames, schedule, configure)


def test_equity_is_identical_for_both_shortcash_modes():
    closes, schedule = SCENARIOS["short_then_cover"]
    on = trace(bt, [frame(closes)], schedule, lambda b: b.set_shortcash(True))
    off = trace(bt, [frame(closes)], schedule, lambda b: b.set_shortcash(False))
    assert [value for _, value in on] == [value for _, value in off]
    assert on != off


def test_shortcash_default_is_true():
    closes, schedule = SCENARIOS["short_then_cover"]
    assert trace(bt, [frame(closes)], schedule) == trace(
        bt, [frame(closes)], schedule, lambda b: b.set_shortcash(True))


def test_shortcash_false_rejects_short_exceeding_cash():
    closes = [100, 100, 100]
    configure = lambda broker: broker.set_shortcash(False)
    assert trace(bt, [frame(closes)], {1: [(0, -200)]}, configure, cash=1000) == trace(
        official, [frame(closes)], {1: [(0, -200)]}, configure, cash=1000)


@pytest.mark.parametrize("value", [1, "yes", None])
def test_shortcash_requires_a_bool(value):
    with pytest.raises(ValueError, match="shortcash"):
        bt.Cerebro().broker.set_shortcash(value)


def test_shortcash_conflicts_with_margin_accounts():
    broker = bt.Cerebro().broker
    broker.setcommission(commission=0.0, margin_init=0.5)
    broker.set_shortcash(False)
    cerebro = bt.Cerebro()
    cerebro.adddata(bt.feeds.PandasData(dataname=frame([100, 100, 100])))
    cerebro.broker.setcommission(commission=0.0, margin_init=0.5)
    cerebro.broker.set_shortcash(False)
    cerebro.addstrategy(bt.Strategy)
    with pytest.raises(ValueError, match="shortcash"):
        cerebro.run()


def test_shortcash_unsupported_on_live_broker():
    from tradelearn_runtime.broker import NautilusBroker

    with pytest.raises(NotImplementedError, match="historical"):
        NautilusBroker.set_shortcash(object.__new__(NautilusBroker), False)


# ---- interest -------------------------------------------------------------------------------

INTEREST_CASES = {
    "short_multi_day": ([100, 100, 90, 95, 80, 80, 85], {2: [(0, -10)], 6: [(0, 10)]}, {}),
    "long_not_charged": ([100, 100, 90, 95, 80, 80, 85], {2: [(0, 10)], 6: [(0, -10)]}, {}),
    "long_charged": ([100, 100, 90, 95, 80, 80, 85], {2: [(0, 10)], 6: [(0, -10)]},
                     {"interest_long": True}),
    "add_changes_average": ([100, 100, 90, 95, 80, 80, 85],
                            {2: [(0, -4)], 4: [(0, -6)], 6: [(0, 10)]}, {}),
    "open_close_same_day_not_charged": ([100, 100, 90, 95], {2: [(0, -10)]}, {}),
}


@pytest.mark.parametrize("name", sorted(INTEREST_CASES))
def test_interest_matches_official_backtrader(name):
    closes, schedule, extra = INTEREST_CASES[name]
    configure = lambda broker: broker.setcommission(commission=0.0, interest=0.36, **extra)
    mine = trace(bt, [frame(closes)], schedule, configure)
    assert mine == trace(official, [frame(closes)], schedule, configure)


def test_interest_over_a_weekend_charges_calendar_days():
    index = pd.to_datetime(["2025-01-02", "2025-01-03", "2025-01-06", "2025-01-07"])
    data = frame([100, 100, 100, 100])
    data.index = index
    configure = lambda broker: broker.setcommission(commission=0.0, interest=0.365)
    schedule = {1: [(0, -10)]}
    assert trace(bt, [data], schedule, configure) == trace(official, [data], schedule, configure)


def test_intraday_bars_charge_once_per_calendar_day():
    data = frame([100.0] * 12, start="2025-01-01 12:00", freq="12h")
    configure = lambda broker: broker.setcommission(commission=0.0, interest=0.365)
    schedule = {1: [(0, -10)], 10: [(0, 10)]}
    assert trace(bt, [data], schedule, configure) == trace(official, [data], schedule, configure)


def test_interest_two_symbols_matches_official():
    frames = [frame([100, 100, 90, 95, 80, 80, 85]), frame([50, 50, 55, 60, 58, 57, 56])]
    schedule = {2: [(0, -10), (1, -20)], 5: [(0, 10)]}
    configure = lambda broker: broker.setcommission(commission=0.0, interest=0.2)
    assert trace(bt, frames, schedule, configure) == trace(official, frames, schedule, configure)


def test_interest_is_the_swap_ledger_with_average_price_basis():
    cerebro = bt.Cerebro()
    cerebro.adddata(bt.feeds.PandasData(dataname=frame([100, 100, 90, 95])))
    cerebro.broker.setcash(10000)
    cerebro.broker.setcommission(commission=0.0, interest=0.365)

    class Short(bt.Strategy):
        def next(self):
            if len(self) == 2:
                self.sell(size=10)

    cerebro.addstrategy(Short)
    strategy = cerebro.run()[0]
    records = strategy.broker._swap_records
    assert [record["days"] for record in records] == [1]
    assert {record["basis"] for record in records} == {"avg_price"}
    assert {record["source"] for record in records} == {"interest"}
    assert records[0]["notional"] == 10 * 90  # entry fill is the day-2 open (= close 90)
    assert records[0]["amount"] == pytest.approx(-0.9)


def test_interest_and_swap_rates_cannot_both_be_configured():
    broker = bt.Cerebro().broker
    with pytest.raises(ValueError, match="interest"):
        broker.setcommission(commission=0.0, interest=0.03, swap_short=-0.0001)


def test_interest_equals_equivalent_swap_ledger_amounts():
    def run(configure):
        cerebro = bt.Cerebro()
        cerebro.adddata(bt.feeds.PandasData(dataname=frame([100, 100, 100, 100, 100])))
        cerebro.broker.setcash(10000)
        configure(cerebro.broker)

        class Short(bt.Strategy):
            def next(self):
                if len(self) == 2:
                    self.sell(size=10)

        cerebro.addstrategy(Short)
        return cerebro.run()[0].broker._swap_records

    interest = run(lambda b: b.setcommission(commission=0.0, interest=0.365))
    swap = run(lambda b: b.setcommission(commission=0.0, swap_short=-0.365 / 365))
    assert [r["amount"] for r in interest] == pytest.approx([r["amount"] for r in swap])
    assert {r["basis"] for r in swap} == {"mark"}


def test_interest_unsupported_on_live_broker():
    from tradelearn_runtime.broker import NautilusBroker

    with pytest.raises(NotImplementedError, match="historical"):
        NautilusBroker.setcommission(object.__new__(NautilusBroker), interest=0.03)


def test_set_int2pnl_still_rejected():
    with pytest.raises(NotImplementedError, match="int2pnl"):
        bt.Cerebro().broker.set_int2pnl(False)
