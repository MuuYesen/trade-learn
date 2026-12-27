"""Contract tests for Engine order sizing."""
from types import SimpleNamespace

import pytest

from tradelearn import engine as bt
from tradelearn.backtest.models import Position


def _bind(sizer, *, cash=1000, close=30, position=0, primary_position=0):
    data = SimpleNamespace(close=[close])
    broker = SimpleNamespace(
        getcash=lambda: cash,
        getcommissioninfo=lambda data: None,
        getposition=lambda data: Position(position),
    )
    strategy = SimpleNamespace(
        getposition=broker.getposition,
        position=Position(primary_position),
    )
    sizer.set(strategy, broker)
    return data


@pytest.mark.parametrize(
    ("name", "flat", "long", "short"),
    [
        ("PercentSizer", 6.666666666666668, 2.75, -2.75),
        ("AllInSizer", 33.333333333333336, 2.75, -2.75),
        ("PercentSizerInt", 6, 2, -2),
        ("AllInSizerInt", 33, 2, -2),
    ],
)
def test_percent_family_matches_backtrader_wheel(name, flat, long, short):
    """Exercise both sides at the three holdings checked against BT 1.9.78.123."""
    sizer = getattr(bt.sizers, name)()
    for position, expected in [(0, flat), (2.75, long), (-2.75, short)]:
        data = _bind(sizer, position=position)
        assert sizer.getsizing(data, isbuy=True) == expected
        assert sizer.getsizing(data, isbuy=False) == expected


def test_percent_integer_truncates_after_backtrader_arithmetic():
    sizer = bt.sizers.PercentSizer(percents=29, retint=True)
    data = _bind(sizer, cash=100 / 29, close=1)
    assert sizer.getsizing(data, isbuy=True) == 0


def test_all_in_integer_parameters_remain_overridable():
    sizer = bt.sizers.AllInSizerInt(percents=25, retint=False)
    data = _bind(sizer, cash=90, close=10)
    assert sizer.getsizing(data, isbuy=False) == 2.25


@pytest.mark.parametrize(("position", "expected"), [(0, 3), (7, 6), (-7, 6)])
def test_fixed_reverser_uses_target_feed_position(position, expected):
    sizer = bt.sizers.FixedReverser(stake=3)
    data = _bind(sizer, position=position, primary_position=9)
    assert sizer.getsizing(data, isbuy=True) == expected
    assert sizer.getsizing(data, isbuy=False) == expected


def test_fixed_size_target_uses_signed_position_on_primary_feed():
    sizer = bt.sizers.FixedSizeTarget(stake=11, tranches=3)
    data = _bind(sizer, position=3, primary_position=-5)
    assert sizer.getsizing(data, isbuy=True) == -2
    sizer.setsizing(100)
    assert sizer.p.stake == -2
    one_tranche = bt.sizers.FixedSizeTarget()
    data = _bind(one_tranche, position=3, primary_position=-5)
    one_tranche.setsizing(10)
    assert one_tranche.getsizing(data, isbuy=False) == 10
