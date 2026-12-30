"""Tests for factor covariance / specific risk estimation and bias validation."""

import numpy as np
import pandas as pd
import pytest

from tradelearn.factor import (
    FactorRiskModel,
    bias_summary,
    estimate_factor_covariance,
    estimate_risk_model,
    estimate_specific_risk,
    forecast_table,
    largest_deviations,
    predicted_vs_realized,
    random_portfolios,
    rolling_model_builder,
)

FACTORS = ["market", "industry:A", "industry:B", "size"]
TRUE_VOL = np.array([0.010, 0.004, 0.005, 0.003])


def _world(days=900, assets=80, seed=1):
    rng = np.random.default_rng(seed)
    corr = np.array([[1, 0.2, 0.2, 0.1], [0.2, 1, -0.3, 0], [0.2, -0.3, 1, 0], [0.1, 0, 0, 1]])
    cov = corr * np.outer(TRUE_VOL, TRUE_VOL)
    dates = pd.bdate_range("2020-01-01", periods=days)
    symbols = [f"S{i:03d}" for i in range(assets)]
    f = pd.DataFrame(rng.multivariate_normal(np.zeros(4), cov, days), index=dates, columns=FACTORS)
    industry = np.arange(assets) % 2
    x = pd.DataFrame(
        {
            "market": 1.0,
            "industry:A": (industry == 0) * 1.0,
            "industry:B": (industry == 1) * 1.0,
            "size": rng.normal(size=assets),
        },
        index=symbols,
    )
    spec_vol = rng.uniform(0.01, 0.03, assets)
    eps = pd.DataFrame(rng.normal(size=(days, assets)) * spec_vol, index=dates, columns=symbols)
    returns = f.to_numpy() @ x.to_numpy().T + eps.to_numpy()
    returns = pd.DataFrame(returns, index=dates, columns=symbols)
    cap = pd.Series(rng.lognormal(size=assets), index=symbols)
    return f, eps, x, returns, cap, cov, spec_vol


def test_factor_covariance_recovers_truth_and_is_psd():
    f, *_, cov = _world()
    est = estimate_factor_covariance(f, horizon="long")
    assert list(est.index) == FACTORS
    assert np.linalg.eigvalsh(est.to_numpy()).min() > 0
    np.testing.assert_allclose(np.sqrt(np.diag(est)), TRUE_VOL, rtol=0.25)
    sd = np.sqrt(np.diag(est))
    corr = est.to_numpy() / np.outer(sd, sd)
    assert abs(corr[1, 2] - (-0.3)) < 0.15


def test_short_horizon_reacts_faster_than_long():
    f, *_ = _world()
    f = f.copy()
    f.iloc[-30:] *= 3.0
    short = estimate_factor_covariance(f, horizon="short").loc["market", "market"]
    long = estimate_factor_covariance(f, horizon="long").loc["market", "market"]
    assert short > long


def test_newey_west_inflates_autocorrelated_variance():
    rng = np.random.default_rng(3)
    e = rng.normal(size=1500) * 0.01
    ar = pd.DataFrame({"x": e[1:] + 0.6 * e[:-1]}, index=pd.bdate_range("2018-01-01", periods=1499))
    plain = estimate_factor_covariance(ar, nw_lags=0).iloc[0, 0]
    corrected = estimate_factor_covariance(ar, nw_lags=3).iloc[0, 0]
    assert corrected > plain


def test_missing_factor_return_is_zero_and_dead_factor_raises():
    f, *_ = _world(days=200)
    f.iloc[:50, 1] = np.nan
    assert np.isfinite(estimate_factor_covariance(f).to_numpy()).all()
    f["size"] = np.nan
    with pytest.raises(ValueError, match="without any return"):
        estimate_factor_covariance(f)
    with pytest.raises(ValueError, match="at least"):
        estimate_factor_covariance(f.iloc[:10].drop(columns="size"))
    with pytest.raises(ValueError, match="horizon"):
        estimate_factor_covariance(f, horizon="x")


def test_specific_risk_shrinks_short_history_and_floors():
    f, eps, x, returns, cap, cov, spec_vol = _world()
    eps = eps.copy()
    eps.iloc[:-5, 0] = np.nan  # S000 has 5 observations only
    eps.iloc[:, 1] *= 0.0001  # S001 absurdly quiet
    var = estimate_specific_risk(eps, x, cap)
    assert list(var.index) == list(x.index)
    group = np.sqrt(var).median()
    # short history: close to group level, nowhere near its tiny/zero sample
    assert 0.5 * group < np.sqrt(var["S000"]) < 2 * group
    # floor binds for the quiet name
    assert np.sqrt(var["S001"]) == pytest.approx(0.3 * np.sqrt(var).median(), rel=1e-6)
    # full-history names track truth
    ok = var.index[2:]
    ratio = np.sqrt(var[ok].to_numpy()) / spec_vol[2:]
    assert 0.8 < np.median(ratio) < 1.2


def test_specific_risk_symbol_without_residuals_gets_group_value_from_multiindex():
    f, eps, x, returns, cap, *_ = _world(days=300)
    stacked = eps.drop(columns="S010").stack()
    stacked.index.names = ["date", "symbol"]
    var = estimate_specific_risk(stacked, x, cap)
    assert np.isfinite(var["S010"]) and var["S010"] > 0


def test_estimate_risk_model_returns_factor_risk_model():
    f, eps, x, returns, cap, cov, spec_vol = _world()
    model = estimate_risk_model(f, eps, x, cap, horizon="long")
    assert isinstance(model, FactorRiskModel)
    w = pd.Series(1.0 / len(x), index=x.index)
    truth = float(
        np.sqrt((w @ x).to_numpy() @ cov @ (w @ x).to_numpy() + (w**2 * spec_vol**2).sum())
    )
    assert model.portfolio_risk(w) == pytest.approx(truth, rel=0.25)
    bad = x.assign(extra=1.0)
    with pytest.raises(ValueError, match="without factor returns"):
        estimate_risk_model(f, eps, bad, cap)


def test_bias_statistic_near_one_on_random_portfolios():
    f, eps, x, returns, cap, *_ = _world(days=900)
    panel = pd.concat({d: x for d in f.index}, names=["date", "symbol"])
    caps = pd.DataFrame([cap] * len(f), index=f.index)
    build = rolling_model_builder(f, eps, panel, caps, horizon="long")
    eligible = pd.DataFrame(True, index=f.index, columns=x.index)
    portfolios = random_portfolios(eligible, count=5, names=20, seed=2)
    dates = f.index[300::3]
    table = forecast_table(build, returns, portfolios, dates)
    assert set(table.columns) == {"date", "portfolio", "forecast", "realized", "z"}
    summary = bias_summary(table, window=150)
    assert 0.85 < summary["50%"] < 1.15
    assert 0 <= summary["within_ci"] <= 1
    blocks = predicted_vs_realized(table, block=21)
    assert 0.7 < blocks["ratio"].median() < 1.3


def test_random_portfolios_follow_eligibility_and_benchmark():
    idx = pd.bdate_range("2021-01-01", periods=3)
    eligible = pd.DataFrame(True, index=idx, columns=list("abcdef"))
    eligible.loc[idx[1] :, "a"] = False
    bench = pd.DataFrame(1 / 6, index=idx, columns=eligible.columns)
    plain = random_portfolios(eligible, count=3, names=2, seed=0)
    for frame in plain.values():
        assert (frame.sum(axis=1).round(10) == 1.0).all()
        assert (frame.loc[idx[1] :, "a"] == 0).all()
        assert ((frame > 0).sum(axis=1) == 2).all()
    active = random_portfolios(eligible, count=1, names=2, seed=0, benchmark=bench)["random_00"]
    assert active.sum(axis=1).abs().max() < 1e-12


def test_robust_and_split_bias_statistics():
    f, eps, x, returns, cap, *_ = _world(days=700)
    panel = pd.concat({d: x for d in f.index}, names=["date", "symbol"])
    caps = pd.DataFrame([cap] * len(f), index=f.index)
    build = rolling_model_builder(f, eps, panel, caps, horizon="long")
    eligible = pd.DataFrame(True, index=f.index, columns=x.index)
    portfolios = random_portfolios(eligible, count=3, names=20, seed=2)
    table = forecast_table(build, returns, portfolios, f.index[300::3], factor_returns=f)
    assert {"z_factor", "z_specific"} <= set(table.columns)
    for column in ("z", "z_factor", "z_specific"):
        assert 0.7 < bias_summary(table, 100, column=column)["50%"] < 1.3
    assert 0.7 < bias_summary(table, 100, robust=True)["50%"] < 1.3
    top = largest_deviations(table, 2)
    assert len(top) == 2 and top["z"].abs().iloc[0] >= top["z"].abs().iloc[1]
