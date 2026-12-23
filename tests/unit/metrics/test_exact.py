"""Exact (type-preserving) trade statistics."""

from decimal import Decimal

import pytest

from tradelearn.metrics import exact


def test_pnl_totals_keep_decimal_and_count_flat_trades():
    totals = exact.pnl_totals([Decimal("10.5"), Decimal("-4"), Decimal("0"), Decimal("2")])
    assert totals == dict(
        closed=4,
        wins=2,
        losses=1,
        flat=1,
        positive_pnl=Decimal("12.5"),
        negative_pnl=Decimal("4"),
    )
    floats = exact.pnl_totals([1.5, -0.5])
    assert floats["positive_pnl"] == 1.5 and isinstance(floats["positive_pnl"], float)
    assert exact.pnl_totals([])["closed"] == 0


@pytest.mark.parametrize("bad", [True, None, float("nan"), float("inf"), Decimal("NaN"), "x"])
def test_non_finite_or_non_numeric_pnl_is_rejected(bad):
    with pytest.raises(ValueError, match="finite"):
        exact.pnl_totals([bad])


def test_ratios_are_none_when_undefined_and_exact_otherwise():
    assert exact.win_rate_from_counts(1, 0) is None
    assert exact.win_rate_from_counts(1, 4) == 0.25
    assert exact.win_rate_from_counts(1, 4, as_decimal=True) == Decimal("0.25")
    assert exact.payoff_ratio_from_totals(10, 0, 5, 1) is None
    assert exact.payoff_ratio_from_totals(10, 2, 5, 1) == 1.0
    assert exact.payoff_ratio_from_totals(Decimal("10"), 2, Decimal("5"), 1) == Decimal(1)
    assert exact.profit_factor_from_totals(10, 0) is None
    assert exact.profit_factor_from_totals(None, 5) is None
    assert exact.profit_factor_from_totals(Decimal("10"), Decimal("4")) == Decimal("2.5")


def test_quantile_interpolates_and_keeps_the_numeric_type():
    assert exact.quantile_exact([], 0.5) is None
    assert exact.quantile_exact([Decimal("3")], 0.5) == Decimal("3")
    assert exact.quantile_exact([4, 1, 3, 2], 0.5) == 2.5
    assert exact.quantile_exact([Decimal("1"), Decimal("2")], 1) == Decimal("2")
    assert exact.quantile_exact([Decimal("1"), Decimal("3")], 0.25) == Decimal("1.5")


def test_daily_win_rate_counts_only_days_that_moved():
    # zero-return days are not in the denominator
    assert exact.daily_win_rate([0.01, -0.02, 0.0, 0.03, 0.0]) == 2 / 3
    assert exact.daily_win_rate([0, 0.0]) is None and exact.daily_win_rate([]) is None
    assert exact.daily_win_rate([None, float("nan"), 0.5]) == 1.0
    assert exact.daily_win_rate(Decimal(x) for x in ("1", "-1", "-2")) == 1 / 3
