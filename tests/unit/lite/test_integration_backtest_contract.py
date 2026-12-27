"""Regression cases for final Lite integration gaps."""

import concurrent.futures

import pandas as pd
import pytest

from tradelearn.lite import Backtest, Strategy


def bars():
    return pd.DataFrame(
        {
            "open": [10.0, 12.0, 14.0, 16.0],
            "high": [11.0, 13.0, 15.0, 17.0],
            "low": [9.0, 11.0, 13.0, 15.0],
            "close": [10.0, 12.0, 14.0, 16.0],
            "volume": [100.0] * 4,
        },
        index=pd.date_range("2026-01-01", periods=4, tz="UTC"),
    )


class BuyOnce(Strategy):
    amount = 1

    def next(self):
        if len(self) == 1:
            self.buy(size=self.amount)


@pytest.mark.parametrize(
    "options",
    [
        {"hedging": True},
        {"exclusive_orders": True},
        {"holding": {"Asset": 1}},
        {"trade_start_date": "2026-01-02"},
        {"lot_size": 10},
        {"fail_fast": False},
    ],
)
def test_unimplemented_economic_modes_reject_before_run(options):
    with pytest.raises(NotImplementedError, match=next(iter(options))):
        Backtest(bars(), BuyOnce, **options)


def test_lite_refuses_engine_only_economics_and_risk_controls():
    bt = Backtest(bars(), BuyOnce)
    with pytest.raises(NotImplementedError, match="set_filler"):
        bt.broker.set_filler(None)
    with pytest.raises(NotImplementedError, match="setstopout"):
        bt.broker.setstopout(level=0.5)
    with pytest.raises(NotImplementedError, match="swap|interest"):
        bt.broker.setcommission(swap_long=-0.01)
    with pytest.raises(NotImplementedError, match="swap|interest"):
        bt.broker.setcommission(interest=0.05)
    with pytest.raises(NotImplementedError, match="swap|interest"):
        bt.broker.setcommission(interest_long=True)
    with pytest.raises(NotImplementedError, match="setrisk"):
        bt.broker.setrisk(max_drawdown=0.2)
    with pytest.raises(NotImplementedError, match="execution"):
        bt.broker.setexecution("twap", horizon_secs=60, interval_secs=30)

    class CustomSizerStrategy(Strategy):
        def init(self):
            self.setsizer(object())

        def next(self):
            pass

    with pytest.raises(NotImplementedError, match="sizer"):
        Backtest(bars(), CustomSizerStrategy).run()


def test_grid_keeps_execution_configuration_and_runs_without_serializing_runtime(monkeypatch):
    def no_pool(*args, **kwargs):
        pytest.fail("native runtime must stay in process")

    monkeypatch.setattr(concurrent.futures, "ProcessPoolExecutor", no_pool)
    options = dict(
        cash=1000, commission=0.01, trade_on_close=True, match_mode="exact", stats_mode="lazy"
    )
    expected = Backtest(bars(), BuyOnce, **options).run(amount=2)
    actual = Backtest(bars(), BuyOnce, **options).optimize(amount=[1, 2])
    pd.testing.assert_frame_equal(actual.fills, expected.fills)
    pd.testing.assert_series_equal(actual.equity, expected.equity)
    assert actual.strategy.amount == 2
    assert actual.config == expected.config


def test_grid_rejects_shared_mutable_storage():
    with pytest.raises(NotImplementedError, match="storage"):
        Backtest(bars(), BuyOnce, storage={"counter": 1}).optimize(amount=[1, 2])
