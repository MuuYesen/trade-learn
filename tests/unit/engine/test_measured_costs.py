import pandas as pd
import pytest

from tradelearn.core.costs import MeasuredCosts
from tradelearn.engine import Cerebro, Strategy, feeds


class RoundTrip(Strategy):
    def next(self):
        if len(self) == 1:
            self.buy(size=1)
        elif len(self) == 2:
            self.sell(size=1)


def _run(costs):
    engine = Cerebro(stdstats=False)
    prices = [100.0, 100.0, 110.0]
    bars = pd.DataFrame({"open": prices, "close": prices, "high": [105.0, 105.0, 115.0],
                         "low": [95.0, 95.0, 105.0], "volume": 1000.0},
                        index=pd.date_range("2024-01-01", periods=3))
    engine.adddata(feeds.PandasData(dataname=bars))
    engine.addstrategy(RoundTrip)
    if costs is not None:
        costs.configure(engine.broker)
    return engine.run()[0].stats.fills


def test_measured_costs_drive_fill_price_and_fee():
    costs = MeasuredCosts.from_params(
        dict(version="20261219", slippage_bps=100, commission_bps=10, samples=40))
    fills = _run(costs)
    assert fills["price"].tolist() == pytest.approx([101.0, 108.9])
    assert fills["commission"].tolist() == pytest.approx([101.0 * 0.001, 108.9 * 0.001])
    assert costs.round_trip_bps == pytest.approx(220.0)


def test_zero_costs_equal_unconfigured_run():
    zero = _run(MeasuredCosts(version="zero"))
    assert zero["price"].tolist() == pytest.approx(_run(None)["price"].tolist())


@pytest.mark.parametrize("bad", [
                         dict(version=""), dict(version="v", slippage_ratio=-0.1),
                                 dict(version="v", commission_ratio=float("nan")),
                                 dict(version="v", slippage_ratio=1.0), dict(version="v", samples=-1)])
def test_invalid_measurements_are_rejected(bad):
    with pytest.raises(ValueError):
        MeasuredCosts(**bad)
