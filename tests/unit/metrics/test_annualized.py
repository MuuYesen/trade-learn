"""Annualised risk ratios under one publication rule."""

import pytest

from tradelearn.metrics import annualized


def test_unknown_ratios_and_insufficient_inputs_are_stable_codes():
    with pytest.raises(ValueError, match="unknown ratios"):
        annualized.annual_risk([0.01, -0.01], 252, ratios=("nope",))
    one = annualized.annual_risk([0.01], 252)
    assert one["volatility"] == (None, annualized.INSUFFICIENT_SAMPLES)
    assert set(one) == {"volatility", "sharpe", "sortino", "calmar"}
    for periods in (0, True, "252", None):
        out = annualized.annual_risk([0.01, -0.01] * 10, periods, ratios=("sharpe",))
        assert out == {
            "volatility": (None, annualized.MISSING_PERIODS),
            "sharpe": (None, annualized.MISSING_PERIODS),
        }


def test_values_and_reasons_for_a_normal_sample():
    samples = [0.01, -0.02, 0.015, -0.005, 0.02, -0.01] * 4
    out = annualized.annual_risk(samples, 252)
    assert out["volatility"][1] is None and out["volatility"][0] > annualized.MIN_ANNUAL_VOLATILITY
    for key in ("sharpe", "sortino", "calmar"):
        value, reason = out[key]
        assert (isinstance(value, float) and reason is None) or (
            value is None and reason is not None
        )


def test_near_constant_series_reports_volatility_too_small_for_ratios():
    out = annualized.annual_risk([0.0001] * 20, 252)
    assert (
        out["volatility"][0] is not None and out["volatility"][0] < annualized.MIN_ANNUAL_VOLATILITY
    )
    assert out["sharpe"] == (None, annualized.VOLATILITY_TOO_SMALL)


def test_sortino_without_downside_and_undefined_volatility():
    gains = annualized.annual_risk([0.01, 0.02, 0.03, 0.04] * 5, 252, ratios=("sortino",))
    assert gains["sortino"] == (None, annualized.NO_DOWNSIDE)
    constant = annualized.annual_risk([float("nan")] * 20, 252, ratios=("sharpe",))
    assert constant["volatility"] == (None, annualized.UNDEFINED)
    assert constant["sharpe"][0] is None


def test_non_finite_ratio_is_reported_as_undefined(monkeypatch):
    monkeypatch.setattr(annualized, "sharpe", lambda daily, periods: float("inf"))
    # the registry of functions is built per call from the module globals
    out = annualized.annual_risk([0.02, -0.03, 0.04, 0.01] * 5, 252, ratios=("sharpe",))
    assert out["sharpe"] == (None, annualized.UNDEFINED)
