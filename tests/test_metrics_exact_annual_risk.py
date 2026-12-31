from decimal import Decimal as D

import pytest

from tradelearn.metrics import (annual_risk, payoff_ratio_from_totals, pnl_totals, profit_factor_from_totals,
                                quantile_exact, win_rate_from_counts)


def test_documented_trade_example_keeps_decimal():
    totals = pnl_totals([D(100), D(-50), D(0), D(25)])
    assert totals == dict(closed=4, wins=2, losses=1, flat=1, positive_pnl=D(125), negative_pnl=D(50))
    assert win_rate_from_counts(totals["wins"], totals["closed"]) == D("0.5")
    assert win_rate_from_counts(1, 3, as_decimal=True) == D(1) / D(3)
    assert isinstance(win_rate_from_counts(2, 4), float) and win_rate_from_counts(2, 4) == 0.5
    assert payoff_ratio_from_totals(D(125), 2, D(50), 1) == D("1.25")
    assert profit_factor_from_totals(D(125), D(50)) == D("2.5")


def test_undefined_is_none_not_zero():
    assert win_rate_from_counts(0, 0) is None
    assert payoff_ratio_from_totals(D(10), 1, D(0), 0) is None
    assert profit_factor_from_totals(D(10), D(0)) is None
    assert pnl_totals([])["closed"] == 0
    with pytest.raises(ValueError):
        pnl_totals([float("nan")])


def test_quantile_linear_and_type_preserving():
    assert quantile_exact([D(1), D(2), D(3), D(4)], D("0.5")) == D("2.5")
    assert quantile_exact([3.0, 1.0], 0.25) == 1.5
    assert quantile_exact([], 0.5) is None and quantile_exact([D(7)], D("0.9")) == D(7)


def test_annual_risk_rules():
    noisy = [0.01, -0.02, 0.015, -0.005, 0.02] * 4
    out = annual_risk(noisy, 252)
    assert set(out) == {"volatility", "sharpe", "sortino", "calmar"} and all(v[1] is None for v in out.values())
    # 19 days annualise nothing, 20 do (all five published risk figures come from this one rule)
    assert set(annual_risk(noisy[:19], 252).values()) == {(None, "insufficient_annualization_samples")}
    assert annual_risk(noisy, None)["volatility"] == (None, "missing_registered_annualization_periods")
    flat = annual_risk([0.0001] * 20, 365)
    assert flat["sharpe"] == (None, "volatility_too_small") and flat["volatility"][1] is None
    assert annual_risk([0.02, 0.03, 0.04, 0.05] * 5, 252)["sortino"] == (None, "no_downside_returns")
    assert list(annual_risk(noisy, 252, ratios=("sharpe",))) == ["volatility", "sharpe"]


def test_empty_loss_total_is_plain_zero_not_negative_zero():
    assert str(pnl_totals([D(5)])["negative_pnl"]) == "0"
    assert str(pnl_totals([2.0])["negative_pnl"]) == "0.0"
