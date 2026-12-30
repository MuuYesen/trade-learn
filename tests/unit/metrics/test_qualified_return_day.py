import math
from decimal import Decimal

from tradelearn.metrics import qualified_return_day


def test_closed_observation_is_linked_and_sampled():
    assert qualified_return_day(0.01) == (0.01, True)
    assert qualified_return_day(Decimal("-0.5")) == (-0.5, True)
    assert qualified_return_day("0.02") == (0.02, True)


def test_unqualified_values_are_neither_linked_nor_sampled():
    for value in (None, -1.0, -2, math.nan, math.inf, "n/a"):
        assert qualified_return_day(value) == (None, False)
    assert qualified_return_day(0.01, coverage_gap=True) == (None, False)


def test_interval_returns_and_open_days_chain_but_are_not_samples():
    assert qualified_return_day(0.01, daily_observation=False) == (0.01, False)
    assert qualified_return_day(0.01, open_day=True) == (0.01, False)
