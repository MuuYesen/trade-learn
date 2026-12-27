import numpy as np
import pandas as pd
import pytest

from tests.fixtures.smartbeta_legacy_estimation import estimate_market_model as legacy_estimate
from tradelearn.factor import (
    PerformanceAttribution,
    estimate_market_model,
    estimate_style_exposures,
    estimate_style_factor_returns,
    estimate_style_model,
)


def test_style_model_uses_previous_close_and_feeds_daily_contributions():
    rng = np.random.default_rng(42)
    dates = pd.date_range("2024-01-01", periods=31)
    assets = [f"s{i}" for i in range(12)]
    benchmark = pd.Series(100 * np.cumprod(1 + rng.normal(0, 0.02, len(dates))), index=dates)
    closes = pd.DataFrame(
        100 * np.cumprod(1 + rng.normal(0, 0.02, (31, 12)), axis=0), index=dates, columns=assets
    )
    latest = pd.DataFrame(
        {"total_mv": np.exp(rng.normal(size=12)), "pb": np.exp(rng.normal(size=12))},
        index=assets,
    )
    turnover = pd.DataFrame(rng.uniform(size=(31, 12)), index=dates, columns=assets)
    cutoff = dates[-2]
    exposures = estimate_style_exposures(
        closes, benchmark, latest, turnover, as_of=cutoff, lookback=20
    )
    assert list(exposures) == ["size", "value", "momentum", "volatility", "beta", "liquidity"]
    premium = pd.Series([0.01, 0.02, 0.03, 0.04, 0.05, 0.06], index=exposures.columns)
    realized = 0.005 + exposures @ premium
    closes.loc[dates[-1]] = closes.loc[cutoff] * (1 + realized)
    pd.testing.assert_frame_equal(
        exposures,
        estimate_style_exposures(closes, benchmark, latest, turnover, as_of=cutoff, lookback=20),
    )
    fitted = estimate_style_factor_returns(exposures, realized)
    np.testing.assert_allclose(fitted, premium)
    loadings, returns = estimate_style_model(
        closes,
        benchmark,
        latest,
        turnover,
        as_of=cutoff,
        return_date=dates[-1],
        lookback=20,
    )
    assert loadings.index.names == ["date", "symbol"]
    pd.testing.assert_frame_equal(loadings.loc[dates[-1]], exposures.rename_axis("symbol"))
    np.testing.assert_allclose(returns.iloc[0], premium)
    day = dates[-1:]
    analyzed = (
        PerformanceAttribution(
            pd.Series([0.04], index=day),
            pd.DataFrame({assets[0]: [1.0]}, index=day),
            returns,
            loadings,
        )
        .attribution()
        .iloc[0]
    )
    assert analyzed["size"] == pytest.approx(exposures.iloc[0]["size"] * 0.01)
    assert analyzed["common_returns"] + analyzed["specific_returns"] == pytest.approx(0.04)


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


def test_style_exposures_do_not_depend_on_market_value_currency_unit():
    """total_mv is any one consistent currency unit: only its standardized log is used."""
    rng = np.random.default_rng(7)
    dates = pd.date_range("2024-01-01", periods=22)
    assets = [f"s{i}" for i in range(10)]
    benchmark = pd.Series(100 * np.cumprod(1 + rng.normal(0, 0.02, len(dates))), index=dates)
    closes = pd.DataFrame(
        100 * np.cumprod(1 + rng.normal(0, 0.02, (22, 10)), axis=0), index=dates, columns=assets
    )
    basic = pd.DataFrame(
        {"total_mv": np.exp(rng.normal(size=10)), "pb": np.exp(rng.normal(size=10))}, index=assets
    )
    turnover = pd.DataFrame(rng.uniform(size=(22, 10)), index=dates, columns=assets)
    args = dict(as_of=dates[-1], lookback=20)
    base = estimate_style_exposures(closes, benchmark, basic, turnover, **args)
    scaled = basic.assign(total_mv=basic["total_mv"] * 1e6)
    other = estimate_style_exposures(closes, benchmark, scaled, turnover, **args)
    pd.testing.assert_frame_equal(base, other)


def test_neutral_value_gives_nonpositive_book_a_zero_value_exposure_only_when_asked():
    rng = np.random.default_rng(11)
    dates = pd.date_range("2024-01-01", periods=22)
    assets = [f"s{i}" for i in range(10)]
    benchmark = pd.Series(100 * np.cumprod(1 + rng.normal(0, 0.02, len(dates))), index=dates)
    closes = pd.DataFrame(
        100 * np.cumprod(1 + rng.normal(0, 0.02, (22, 10)), axis=0), index=dates, columns=assets
    )
    basic = pd.DataFrame(
        {"total_mv": np.exp(rng.normal(size=10)), "pb": np.exp(rng.normal(size=10))}, index=assets
    )
    basic.loc["s0", "pb"] = -2.0
    basic.loc["s1", "pb"] = np.nan
    turnover = pd.DataFrame(rng.uniform(size=(22, 10)), index=dates, columns=assets)
    args = dict(as_of=dates[-1], lookback=20)
    kept = estimate_style_exposures(closes, benchmark, basic, turnover, **args)
    assert np.isnan(kept.loc["s0", "value"]) and np.isnan(kept.loc["s1", "value"])
    neutral = estimate_style_exposures(
        closes, benchmark, basic, turnover, neutral_value=True, **args
    )
    assert neutral.loc["s0", "value"] == 0.0 and np.isnan(neutral.loc["s1", "value"])
    pd.testing.assert_frame_equal(kept.drop(index="s0"), neutral.drop(index="s0"))
