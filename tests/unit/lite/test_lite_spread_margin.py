"""Engine vs Lite parity and official backtesting.py contract tests for spread & margin."""

from __future__ import annotations

import inspect

import pandas as pd
import pytest

from tradelearn import engine as bt
from tradelearn import lite as tl


def _bars(
    closes: tuple[float, ...] = (100.0, 100.0, 110.0, 105.0, 108.0),
    *,
    opens: tuple[float, ...] | None = None,
    spread_col: tuple[float, ...] | None = None,
) -> pd.DataFrame:
    opens = closes if opens is None else opens
    data = {
        "open": list(opens),
        "high": [max(o, c) + 5.0 for o, c in zip(opens, closes, strict=True)],
        "low": [min(o, c) - 5.0 for o, c in zip(opens, closes, strict=True)],
        "close": list(closes),
        "volume": [1000.0] * len(closes),
    }
    if spread_col is not None:
        data["spread"] = list(spread_col)
    return pd.DataFrame(
        data, index=pd.date_range("2026-01-01", periods=len(closes), freq="D", tz="UTC")
    )


def test_lite_spread_and_margin_defaults_match_official_backtesting_py() -> None:
    backtesting = pytest.importorskip("backtesting")
    official_sig = inspect.signature(backtesting.Backtest.__init__)
    lite_sig = inspect.signature(tl.Backtest.__init__)

    assert lite_sig.parameters["spread"].default == official_sig.parameters["spread"].default == 0.0
    assert lite_sig.parameters["margin"].default == official_sig.parameters["margin"].default == 1.0


@pytest.mark.parametrize("bad_spread", [-0.01, float("nan"), float("inf"), True])
def test_lite_rejects_invalid_spread_values(bad_spread: object) -> None:
    class Noop(tl.Strategy):
        def next(self) -> None:
            pass

    with pytest.raises(ValueError, match="spread"):
        tl.Backtest(_bars(), Noop, spread=bad_spread)


def test_lite_rejects_non_numeric_spread_and_margin() -> None:
    class Noop(tl.Strategy):
        def next(self) -> None:
            pass

    with pytest.raises(TypeError, match="spread"):
        tl.Backtest(_bars(), Noop, spread="0.01")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="margin"):
        tl.Backtest(_bars(), Noop, margin="0.5")  # type: ignore[arg-type]


@pytest.mark.parametrize("bad_margin", [0.0, -0.5, 1.5, float("nan"), float("inf"), True])
def test_lite_rejects_invalid_margin_values(bad_margin: object) -> None:
    class Noop(tl.Strategy):
        def next(self) -> None:
            pass

    with pytest.raises(ValueError, match="margin"):
        tl.Backtest(_bars(), Noop, margin=bad_margin)


def test_lite_rejects_excessive_spread_and_unused_spread_when_column_present() -> None:
    class Noop(tl.Strategy):
        def next(self) -> None:
            pass

    with pytest.raises(ValueError, match="invalid spread"):
        tl.Backtest(_bars((100.0, 100.0)), Noop, spread=2.5).run()

    with pytest.raises(ValueError, match="unused"):
        tl.Backtest(_bars((100.0, 100.0), spread_col=(1.0, 1.0)), Noop, spread=0.01).run()


def test_lite_relative_spread_matches_engine_bar_by_bar_without_mutating_df() -> None:
    frame = _bars((100.0, 100.0, 200.0, 200.0, 150.0))
    spread_rate = 0.02
    seen_lite_cols: list[list[str]] = []

    class EngineStrat(bt.Strategy):
        def __init__(self) -> None:
            self.seen: list[tuple[int, float, float]] = []
            self.notifications: list[tuple[str, bool, float, float]] = []

        def next(self) -> None:
            self.seen.append((len(self), self.broker.getcash(), self.broker.getvalue()))
            if len(self) == 1:
                self.buy(size=2)
            elif len(self) == 3:
                self.sell(size=3)
            elif len(self) == 4:
                self.close()

        def notify_order(self, order: bt.Order) -> None:
            self.notifications.append(
                (order.getstatusname(), order.isbuy(), order.size, order.executed.price)
            )

    class LiteStrat(tl.Strategy):
        def init(self) -> None:
            self.seen: list[tuple[int, float, float]] = []
            self.notifications: list[tuple[str, bool, float, float]] = []

        def next(self) -> None:
            seen_lite_cols.append(list(self.data.df.columns))
            self.seen.append((len(self), self.broker.getcash(), self.broker.getvalue()))
            if len(self) == 1:
                self.buy(size=2)
            elif len(self) == 3:
                self.sell(size=3)
            elif len(self) == 4:
                self.close()

        def notify_order(self, order: object) -> None:
            self.notifications.append(
                (order.getstatusname(), order.isbuy(), order.size, order.executed.price)
            )

    engine_frame = frame.assign(spread=frame["close"] * spread_rate)
    cerebro = bt.Cerebro()
    cerebro.broker.setcash(10_000.0)
    cerebro.broker.setcommission(commission=0.001)
    cerebro.adddata(bt.feeds.PandasData(dataname=engine_frame))
    cerebro.addstrategy(EngineStrat)
    engine_strat = cerebro.run()[0]

    lite_stats = tl.Backtest(
        frame, LiteStrat, cash=10_000.0, commission=0.001, spread=spread_rate
    ).run()
    lite_strat = lite_stats.strategy

    assert all(cols == ["open", "high", "low", "close", "volume"] for cols in seen_lite_cols)
    assert engine_strat.seen == lite_strat.seen
    assert engine_strat.notifications == lite_strat.notifications
    # Bar 2 close=100 (spread=2 -> buy at 101); Bar 4 close=200 (spread=4 -> sell at 198);
    # Bar 5 close=150 (spread=3 -> close short by buying at 151.5).
    assert lite_stats.fills["price"].tolist() == pytest.approx([101.0, 198.0, 151.5])
    pd.testing.assert_frame_equal(
        engine_strat.stats.fills[["datetime", "side", "size", "price", "commission", "spread"]],
        lite_stats.fills[["datetime", "side", "size", "price", "commission", "spread"]],
    )
    pd.testing.assert_series_equal(engine_strat.stats.equity, lite_stats.equity)
    assert engine_strat.stats.summary["final_value"] == pytest.approx(lite_stats["final_value"])
    assert lite_stats.config["broker"]["spread"][0]["status"] == "计入点差"
    assert lite_stats.config["broker"]["spread_rate"] == spread_rate


def test_lite_constant_price_spread_matches_engine_setspread_points() -> None:
    frame = _bars((100.0, 100.0, 100.0, 100.0))

    class EngineStrat(bt.Strategy):
        def next(self) -> None:
            if len(self) == 1:
                self.buy(size=1)
            elif len(self) == 2:
                self.sell(size=1)

    class LiteStrat(tl.Strategy):
        def next(self) -> None:
            if len(self) == 1:
                self.buy(size=1)
            elif len(self) == 2:
                self.sell(size=1)

    cerebro = bt.Cerebro()
    cerebro.broker.setcash(1000.0)
    cerebro.broker.setspread(points=2.0)
    cerebro.adddata(bt.feeds.PandasData(dataname=frame))
    cerebro.addstrategy(EngineStrat)
    engine_strat = cerebro.run()[0]

    lite_stats = tl.Backtest(frame, LiteStrat, cash=1000.0, spread=0.02).run()

    assert lite_stats.fills["price"].tolist() == pytest.approx([101.0, 99.0])
    assert engine_strat.stats.fills["price"].tolist() == lite_stats.fills["price"].tolist()
    assert engine_strat.stats.summary["final_value"] == pytest.approx(
        lite_stats["final_value"]
    )
    assert lite_stats["final_value"] == pytest.approx(998.0)


def test_lite_margin_matches_engine_nautilus_rate_model_and_rejects_underfunded() -> None:
    frame = _bars((100.0, 100.0, 120.0, 110.0), opens=(100.0, 100.0, 120.0, 110.0))

    class EngineStrat(bt.Strategy):
        def __init__(self) -> None:
            self.seen: list[tuple[int, float, float, float]] = []

        def next(self) -> None:
            self.seen.append(
                (len(self), self.broker.getcash(), self.broker.getvalue(), self.position.size)
            )
            if len(self) == 1:
                self.buy(size=2)
            elif len(self) == 3:
                self.sell(size=3)

    class LiteStrat(tl.Strategy):
        def init(self) -> None:
            self.seen: list[tuple[int, float, float, float]] = []

        def next(self) -> None:
            self.seen.append(
                (len(self), self.broker.getcash(), self.broker.getvalue(), self.position().size)
            )
            if len(self) == 1:
                self.buy(size=2)
            elif len(self) == 3:
                self.sell(size=3)

    cerebro = bt.Cerebro()
    cerebro.broker.setcash(150.0)
    cerebro.broker.setcommission(
        commission=0.001, margin_init=0.5, margin_maint=0.5, mult=1.0, leverage=1.0
    )
    cerebro.adddata(bt.feeds.PandasData(dataname=frame))
    cerebro.addstrategy(EngineStrat)
    engine_strat = cerebro.run()[0]

    lite_stats = tl.Backtest(frame, LiteStrat, cash=150.0, commission=0.001, margin=0.5).run()
    lite_strat = lite_stats.strategy

    assert engine_strat.seen == lite_strat.seen
    assert engine_strat.broker.getaccount() == lite_strat.broker.getaccount()
    pd.testing.assert_frame_equal(
        engine_strat.stats.fills[["datetime", "side", "size", "price", "commission"]],
        lite_stats.fills[["datetime", "side", "size", "price", "commission"]],
    )
    pd.testing.assert_series_equal(engine_strat.stats.equity, lite_stats.equity)
    assert engine_strat.stats.summary["final_value"] == pytest.approx(lite_stats["final_value"])

    # Insufficient margin (need 100 + commission for 2 units @ 100 with margin=0.5, cash=75):
    class BuyTwoLite(tl.Strategy):
        def next(self) -> None:
            if len(self) == 1:
                self.buy(size=2)

    class BuyTwoEngine(bt.Strategy):
        def next(self) -> None:
            if len(self) == 1:
                self.buy(size=2)

    c_rej = bt.Cerebro()
    c_rej.broker.setcash(75.0)
    c_rej.broker.setcommission(margin_init=0.5, margin_maint=0.5, mult=1.0, leverage=1.0)
    c_rej.adddata(bt.feeds.PandasData(dataname=frame))
    c_rej.addstrategy(BuyTwoEngine)
    e_rej = c_rej.run()[0]

    l_rej = tl.Backtest(frame, BuyTwoLite, cash=75.0, margin=0.5).run()
    assert l_rej.fills.empty and e_rej.stats.fills.empty
    assert l_rej.orders.iloc[0]["status"] == "Margin"
    assert e_rej.stats.orders.iloc[0]["status"] == "Margin"


def test_lite_combined_spread_and_margin_parity_with_engine_and_optimize() -> None:
    frame = _bars((100.0, 100.0, 105.0, 110.0), opens=(100.0, 100.0, 105.0, 110.0))

    class EngineStrat(bt.Strategy):
        params = (("qty", 2),)

        def next(self) -> None:
            if len(self) == 1:
                self.buy(size=self.p.qty)
            elif len(self) == 3:
                self.close()

    class LiteStrat(tl.Strategy):
        qty = 2

        def next(self) -> None:
            if len(self) == 1:
                self.buy(size=self.qty)
            elif len(self) == 3:
                self.close()

    cerebro = bt.Cerebro()
    cerebro.broker.setcash(150.0)
    cerebro.broker.setcommission(
        commission=0.001, margin_init=0.5, margin_maint=0.5, mult=1.0, leverage=1.0
    )
    cerebro.adddata(bt.feeds.PandasData(dataname=frame.assign(spread=frame["close"] * 0.02)))
    cerebro.addstrategy(EngineStrat, qty=2)
    e = cerebro.run()[0]

    bt_lite = tl.Backtest(frame, LiteStrat, cash=150.0, commission=0.001, margin=0.5, spread=0.02)
    l_run = bt_lite.run(qty=2)
    l_opt = bt_lite.optimize(qty=[1, 2])

    assert l_run.fills["price"].tolist() == pytest.approx([101.0, 108.9])
    assert e.stats.fills["price"].tolist() == pytest.approx(l_run.fills["price"].tolist())
    assert e.stats.summary["final_value"] == pytest.approx(l_run["final_value"])
    assert l_opt["final_value"] == pytest.approx(l_run["final_value"])
    pd.testing.assert_frame_equal(l_opt.fills, l_run.fills)
    pd.testing.assert_series_equal(l_opt.equity, l_run.equity)


def test_lite_limit_and_stop_orders_with_spread_match_engine() -> None:
    frame = pd.DataFrame(
        {
            "open": [100.0, 100.0, 96.0, 104.0],
            "high": [102.0, 101.0, 98.0, 107.0],
            "low": [98.0, 95.0, 94.0, 102.0],
            "close": [100.0, 97.0, 96.0, 105.0],
            "volume": [1000.0] * 4,
        },
        index=pd.date_range("2026-01-01", periods=4, freq="D", tz="UTC"),
    )
    spread_rate = 0.02

    class EngineStrat(bt.Strategy):
        def next(self) -> None:
            if len(self) == 1:
                self.buy(size=1, exectype=bt.Order.Limit, price=97.0)
            elif len(self) == 3:
                self.sell(size=1, exectype=bt.Order.Stop, price=102.0)

    class LiteStrat(tl.Strategy):
        def next(self) -> None:
            if len(self.data) == 1:
                self.buy(size=1, limit=97.0)
            elif len(self.data) == 3:
                self.sell(size=1, stop=102.0)

    c = bt.Cerebro()
    c.broker.setcash(1000.0)
    c.adddata(bt.feeds.PandasData(dataname=frame.assign(spread=frame["close"] * spread_rate)))
    c.addstrategy(EngineStrat)
    e = c.run()[0]

    l_stats = tl.Backtest(frame, LiteStrat, cash=1000.0, spread=spread_rate).run()
    pd.testing.assert_frame_equal(
        e.stats.fills[["datetime", "side", "size", "price", "spread"]],
        l_stats.fills[["datetime", "side", "size", "price", "spread"]],
    )
    pd.testing.assert_series_equal(e.stats.equity, l_stats.equity)


def test_lite_multi_asset_partial_column_spread_and_margin_match_engine() -> None:
    aaa = _bars((100.0, 100.0, 105.0, 110.0), spread_col=(1.0, 1.0, 1.0, 1.0))
    bbb = _bars((200.0, 200.0, 190.0, 180.0))
    spread_rate = 0.02

    class EngineStrat(bt.Strategy):
        def next(self) -> None:
            if len(self) == 1:
                self.buy(data=self.getdatabyname("AAA"), size=2)
                self.sell(data=self.getdatabyname("BBB"), size=1)

    class LiteStrat(tl.Strategy):
        def next(self) -> None:
            if len(self.data) == 1:
                self.buy(ticker="AAA", size=2)
                self.sell(ticker="BBB", size=1)

    engine_bbb = bbb.assign(spread=bbb["close"] * spread_rate)
    c = bt.Cerebro()
    c.broker.setcash(500.0)
    c.broker.setcommission(margin_init=0.5, margin_maint=0.5, mult=1.0, leverage=1.0)
    c.adddata(bt.feeds.PandasData(dataname=aaa), name="AAA")
    c.adddata(bt.feeds.PandasData(dataname=engine_bbb), name="BBB")
    c.addstrategy(EngineStrat)
    e = c.run()[0]

    l_stats = tl.Backtest(
        {"AAA": aaa, "BBB": bbb}, LiteStrat, cash=500.0, margin=0.5, spread=spread_rate
    ).run()
    pd.testing.assert_frame_equal(
        e.stats.fills[["datetime", "data", "side", "size", "price", "spread"]],
        l_stats.fills[["datetime", "data", "side", "size", "price", "spread"]],
    )
    pd.testing.assert_series_equal(e.stats.equity, l_stats.equity)
    assert e.broker.getaccount() == l_stats.strategy.broker.getaccount()


def test_lite_trade_on_close_with_spread_and_margin_matches_engine() -> None:
    frame = _bars((100.0, 105.0, 110.0, 108.0))

    class EngineStrat(bt.Strategy):
        def next(self) -> None:
            if len(self) == 1:
                self.buy(size=2)
            elif len(self) == 3:
                self.close()

    class LiteStrat(tl.Strategy):
        def next(self) -> None:
            if len(self.data) == 1:
                self.buy(size=2)
            elif len(self.data) == 3:
                self.close()

    c = bt.Cerebro()
    c.broker.setcash(150.0)
    c.broker.set_coc(True)
    c.broker.setcommission(margin_init=0.5, margin_maint=0.5, mult=1.0, leverage=1.0)
    c.adddata(bt.feeds.PandasData(dataname=frame.assign(spread=frame["close"] * 0.02)))
    c.addstrategy(EngineStrat)
    e = c.run()[0]

    l_stats = tl.Backtest(
        frame, LiteStrat, cash=150.0, margin=0.5, spread=0.02, trade_on_close=True
    ).run()
    assert e.stats.fills["price"].tolist() == pytest.approx(l_stats.fills["price"].tolist())
    assert e.stats.summary["final_value"] == pytest.approx(l_stats["final_value"])


def test_lite_margin_and_spread_roundtrip_oracle_against_backtesting_py() -> None:
    backtesting = pytest.importorskip("backtesting")
    frame = pd.DataFrame(
        {
            "Open": [100.0, 100.0, 100.0, 100.0],
            "High": [101.0, 101.0, 101.0, 101.0],
            "Low": [99.0, 99.0, 99.0, 99.0],
            "Close": [100.0, 100.0, 100.0, 100.0],
            "Volume": [1000.0] * 4,
        },
        index=pd.date_range("2026-01-01", periods=4, freq="D", tz="UTC"),
    )

    class BtStrat(backtesting.Strategy):
        def init(self) -> None:
            pass

        def next(self) -> None:
            if len(self.data) == 2:
                self.buy(size=2)
            elif len(self.data) == 3:
                self.position.close()

    class LiteStrat(tl.Strategy):
        def next(self) -> None:
            if len(self.data) == 2:
                self.buy(size=2)
            elif len(self.data) == 3:
                self.position().close()

    bt_res = backtesting.Backtest(
        frame, BtStrat, cash=150.0, spread=0.02, margin=0.5, trade_on_close=True
    ).run()
    tl_res = tl.Backtest(
        frame, LiteStrat, cash=150.0, spread=0.02, margin=0.5, trade_on_close=True
    ).run()

    # On flat 100.0 price, round-trip spread cost is 2 * (100 * 0.02) = 4.0 in both.
    assert bt_res["Equity Final [$]"] == pytest.approx(tl_res["final_value"])
    assert tl_res["final_value"] == pytest.approx(146.0)

