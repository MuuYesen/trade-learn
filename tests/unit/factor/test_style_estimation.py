import numpy as np
import pandas as pd
import pytest

from tests.fixtures.smartbeta_legacy_estimation import estimate_market_model as legacy_estimate
from tradelearn.factor import (
    PerformanceAttribution,
    approximate_market_cap,
    estimate_market_model,
    estimate_style_exposures,
    estimate_style_factor_returns,
    estimate_style_model,
)


def _panel(periods, n=40, seed=42):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2023-01-02", periods=periods)
    assets = [f"s{i}" for i in range(n)]
    benchmark = pd.Series(100 * np.cumprod(1 + rng.normal(0, 0.01, periods)), index=dates)
    closes = pd.DataFrame(
        100 * np.cumprod(1 + rng.normal(0, 0.02, (periods, n)), axis=0), index=dates, columns=assets
    )
    cap = pd.Series(np.exp(rng.normal(size=n)), index=assets)
    amount = pd.DataFrame(np.exp(rng.normal(size=(periods, n))), index=dates, columns=assets)
    industry = pd.Series([f"g{i % 4}" for i in range(n)], index=assets)
    return dates, benchmark, closes, cap, amount, industry


@pytest.mark.parametrize(
    "horizon,periods,styles",
    [
        ("short", 80, ["size", "momentum", "reversal", "volatility", "beta", "liquidity"]),
        ("long", 270, ["size", "momentum", "volatility", "beta", "liquidity"]),
    ],
)
def test_style_model_recovers_factor_returns_and_residuals(horizon, periods, styles):
    dates, benchmark, closes, cap, amount, industry = _panel(periods)
    cutoff = dates[-2]
    exposures = estimate_style_exposures(
        closes, benchmark, cap, amount, industry, as_of=cutoff, horizon=horizon
    )
    industries = [f"industry:g{i}" for i in range(4)]
    assert list(exposures) == ["market", *industries, *styles]
    # cap-weighted centering: every style has ~zero benchmark exposure
    w = cap / cap.sum()
    np.testing.assert_allclose(w @ exposures[styles], 0, atol=1e-9)
    assert exposures[styles].abs().max().max() <= 3.5
    # volatility/liquidity/reversal are orthogonal to what they were purified against
    wls = np.sqrt(cap)
    for style, base in [("volatility", "beta"), ("liquidity", "size")]:
        x, z = exposures[style], exposures[base]
        assert abs((wls * x * z).sum()) / np.sqrt((wls * x**2).sum() * (wls * z**2).sum()) < 0.2
    premium = pd.Series(0.0, index=exposures.columns)
    premium["market"] = 0.004
    premium[industries] = [0.003, -0.001, 0.002, 0.0]
    premium[industries[-1]] = (
        -(
            cap.groupby(industry).sum()[["g0", "g1", "g2"]].to_numpy()
            @ premium[industries[:3]].to_numpy()
        )
        / cap.groupby(industry).sum()["g3"]
    )
    premium[styles] = np.linspace(0.01, 0.02, len(styles))
    realized = exposures @ premium
    closes.loc[dates[-1]] = closes.loc[cutoff] * (1 + realized)
    fitted, residual = estimate_style_factor_returns(exposures, realized, cap)
    np.testing.assert_allclose(fitted, premium, atol=1e-9)
    np.testing.assert_allclose(residual, 0, atol=1e-9)
    loadings, returns, residuals = estimate_style_model(
        closes,
        benchmark,
        cap,
        amount,
        industry,
        as_of=cutoff,
        return_date=dates[-1],
        horizon=horizon,
    )
    assert loadings.index.names == ["date", "symbol"]
    assert residuals.index.names == ["date", "symbol"]
    pd.testing.assert_frame_equal(loadings.loc[dates[-1]], exposures.rename_axis("symbol"))
    np.testing.assert_allclose(returns.iloc[0], premium, atol=1e-9)
    day = dates[-1:]
    analyzed = (
        PerformanceAttribution(
            pd.Series([0.04], index=day),
            pd.DataFrame({industry.index[0]: [1.0]}, index=day),
            returns,
            loadings,
        )
        .attribution()
        .iloc[0]
    )
    assert analyzed["size"] == pytest.approx(exposures.iloc[0]["size"] * premium["size"])
    assert analyzed["common_returns"] + analyzed["specific_returns"] == pytest.approx(0.04)


def test_value_only_with_book_to_price_and_reversal_only_short():
    dates, benchmark, closes, cap, amount, industry = _panel(80)
    cutoff = dates[-2]
    base = estimate_style_exposures(closes, benchmark, cap, amount, industry, as_of=cutoff)
    assert "value" not in base
    pb = pd.Series(np.exp(np.random.default_rng(1).normal(size=len(cap))), index=cap.index)
    pb.iloc[0] = -1.0
    with_value = estimate_style_exposures(
        closes, benchmark, cap, amount, industry, as_of=cutoff, pb=pb
    )
    assert np.isnan(with_value.loc["s0", "value"])
    assert with_value.drop(columns="value").equals(base)
    with pytest.raises(ValueError, match="horizon"):
        estimate_style_exposures(
            closes, benchmark, cap, amount, industry, as_of=cutoff, horizon="x"
        )


def test_approximate_market_cap_holds_implied_shares_fixed():
    dates = pd.bdate_range("2024-01-01", periods=3)
    close = pd.DataFrame({"a": [10.0, 20.0, 40.0], "b": [5.0, 5.0, 5.0]}, index=dates)
    proxy = approximate_market_cap(close, pd.Series({"a": 0.6, "b": 0.4}), dates[1])
    np.testing.assert_allclose(proxy["a"], [0.3, 0.6, 1.2])
    np.testing.assert_allclose(proxy["b"], 0.4)


def test_estimated_market_model_parity_uses_only_history():
    dates = pd.date_range("2024-01-01", periods=8)
    daily = np.array([0.02, -0.03, 0.04, 0.02, -0.02, 0.01, 0.07])
    benchmark = pd.Series(np.r_[100.0, 100 * np.cumprod(1 + daily)], index=dates)
    asset = pd.DataFrame(
        {"stock": np.r_[100.0, 100 * np.cumprod(1 + 0.001 + 1.5 * daily)]}, index=dates
    )
    options = dict(
        as_of=dates[-2].strftime("%Y-%m-%d"), required_assets=["stock"], min_observations=4
    )
    model = estimate_market_model(asset, benchmark, **options)
    assert model == legacy_estimate(asset, benchmark, **options)
    assert model["exposures"]["stock"]["market"] == pytest.approx(1.5)
    assert model["metadata"]["alphas"]["stock"] == pytest.approx(0.001)
    assert model["metadata"]["observations"] == 6


def test_style_exposures_do_not_depend_on_cap_unit():
    """cap is any one consistent unit: only its log, its ratio to volume and weights matter."""
    dates, benchmark, closes, cap, amount, industry = _panel(80, n=20, seed=7)
    args = dict(as_of=dates[-1], horizon="short")
    base = estimate_style_exposures(closes, benchmark, cap, amount, industry, **args)
    other = estimate_style_exposures(closes, benchmark, cap * 1e6, amount * 1e6, industry, **args)
    pd.testing.assert_frame_equal(base, other)
