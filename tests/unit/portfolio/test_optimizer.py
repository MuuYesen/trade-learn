import numpy as np
import pandas as pd
import pytest

pytest.importorskip("cvxpy")

from tradelearn.factor import (  # noqa: E402
    FactorRiskModel,
    add_alpha_factor,
    add_statistical_factors,
)
from tradelearn.portfolio import alpha_from_scores, optimize_portfolio  # noqa: E402

N = 60


@pytest.fixture()
def world():
    rng = np.random.default_rng(1)
    syms = [f"S{i:02d}" for i in range(N)]
    industry = np.arange(N) % 3
    expo = pd.DataFrame(
        0.0, index=syms, columns=["market", "industry:a", "industry:b", "industry:c", "size", "mom"]
    )
    expo["market"] = 1.0
    for k, c in enumerate(["industry:a", "industry:b", "industry:c"]):
        expo[c] = (industry == k).astype(float)
    expo[["size", "mom"]] = rng.standard_normal((N, 2))
    names = list(expo.columns)
    cov = np.diag([1e-5, 4e-6, 4e-6, 4e-6, 2e-6, 2e-6])
    model = FactorRiskModel(
        expo,
        pd.DataFrame(cov, index=names, columns=names),
        pd.Series(rng.uniform(1e-4, 3e-4, N), index=syms),
    )
    bench = pd.Series(rng.uniform(0.5, 1.5, N), index=syms)
    bench /= bench.sum()
    alpha = pd.Series(rng.standard_normal(N) * 0.002, index=syms)
    return model, bench, alpha


def test_feasible_and_budget(world):
    model, bench, alpha = world
    r = optimize_portfolio(alpha, model, bench)
    assert r.status == "optimal"
    assert r.weights.sum() == pytest.approx(1.0)
    assert (r.weights >= 0).all() and r.weights.max() <= 0.05 + 1e-6


def test_tracking_error_cap_binds(world):
    model, bench, alpha = world
    loose = optimize_portfolio(
        alpha * 10, model, bench, max_tracking_error=None, risk_aversion=0.01
    )
    tight = optimize_portfolio(
        alpha * 10, model, bench, max_tracking_error=0.01, risk_aversion=0.01
    )
    assert tight.tracking_error <= 0.01 + 1e-4
    assert loose.tracking_error > tight.tracking_error


def test_industry_and_style_bands(world):
    model, bench, alpha = world
    r = optimize_portfolio(
        alpha * 10,
        model,
        bench,
        max_tracking_error=None,
        risk_aversion=0.01,
        industry_band=0.02,
        style_band={"size": 0.1, "mom": 0.1},
    )
    active = r.weights.reindex(bench.index).fillna(0.0) - bench
    expo = model.exposures
    for c in ["industry:a", "industry:b", "industry:c"]:
        assert abs(expo[c] @ active) <= 0.02 + 1e-5
    for c in ["size", "mom"]:
        assert abs(expo[c] @ active) <= 0.1 + 1e-5


def test_max_names(world):
    model, bench, alpha = world
    r = optimize_portfolio(
        alpha * 10,
        model,
        bench,
        max_names=15,
        max_weight=0.2,
        max_tracking_error=None,
        risk_aversion=0.01,
        industry_band=None,
        style_band=None,
    )
    assert r.n_names <= 15 and r.weights.sum() == pytest.approx(1.0)


def test_zero_alpha_returns_benchmark(world):
    model, bench, alpha = world
    r = optimize_portfolio(alpha * 0, model, bench, max_weight=1.0)
    assert r.weights.reindex(bench.index).fillna(0).sub(bench).abs().max() < 1e-4
    assert r.tracking_error < 1e-3


def test_huge_risk_aversion_returns_benchmark(world):
    model, bench, alpha = world
    r = optimize_portfolio(alpha, model, bench, risk_aversion=1e8, max_weight=1.0, turnover_cost=0)
    assert r.weights.reindex(bench.index).fillna(0).sub(bench).abs().max() < 1e-3


def test_equal_weight_consistency(world):
    """Equal alpha and equal specific risk and benchmark: the optimum is the benchmark itself."""
    model, bench, _ = world
    flat = FactorRiskModel(model.exposures, model.factor_cov, pd.Series(2e-4, index=bench.index))
    eq = pd.Series(1.0 / N, index=bench.index)
    r = optimize_portfolio(pd.Series(0.001, index=bench.index), flat, eq, max_weight=0.2)
    assert r.weights.reindex(eq.index).sub(eq).abs().max() < 1e-4


def test_turnover_cost_reduces_trading(world):
    model, bench, alpha = world
    start = bench.copy()
    free = optimize_portfolio(
        alpha * 10,
        model,
        bench,
        start,
        turnover_cost=0,
        max_tracking_error=None,
        risk_aversion=0.01,
    )
    costly = optimize_portfolio(
        alpha * 10,
        model,
        bench,
        start,
        turnover_cost=0.01,
        max_tracking_error=None,
        risk_aversion=0.01,
    )
    assert costly.turnover < free.turnover


def test_infeasible_relaxes_or_raises(world):
    model, bench, alpha = world
    kwargs = dict(industry_band=1e-9, style_band=1e-9, max_weight=0.0167)
    with pytest.raises(ValueError):
        optimize_portfolio(alpha, model, bench, on_infeasible="raise", **kwargs)
    r = optimize_portfolio(alpha, model, bench, **kwargs)
    assert r.status == "relaxed" and r.relaxed


def test_alpha_from_scores_scales_with_vol(world):
    model, _, alpha = world
    a = alpha_from_scores(alpha, model, ic=0.05, horizon=5)
    assert np.corrcoef(a, alpha)[0, 1] > 0.9


def test_statistical_and_alpha_factor_extend_model(world):
    model, bench, alpha = world
    rng = np.random.default_rng(2)
    theme = rng.standard_normal(300)
    res = pd.DataFrame(rng.standard_normal((300, N)) * 0.01, columns=model.exposures.index)
    res.iloc[:, :10] += np.outer(theme, np.ones(10)) * 0.01
    res.index = pd.bdate_range("2024-01-01", periods=300)
    ext = add_statistical_factors(model, res, n_factors=1)
    assert (
        "stat1" in ext.factor_cov.index and ext.exposures.shape[1] == model.exposures.shape[1] + 1
    )
    theme_book = pd.Series(0.0, index=model.exposures.index)
    theme_book.iloc[:10] = 0.1
    assert ext.portfolio_risk(theme_book) > model.portfolio_risk(theme_book)
    hist = pd.DataFrame(rng.standard_normal((300, N)), index=res.index, columns=res.columns)
    ext2 = add_alpha_factor(model, alpha, hist, res)
    assert "alpha" in ext2.factor_cov.index
    r = optimize_portfolio(alpha, ext2, bench)
    assert r.weights.sum() == pytest.approx(1.0)


def test_min_variance_special_case_matches_closed_form():
    from tradelearn.portfolio import min_variance_weights

    rng = np.random.default_rng(5)
    returns = pd.DataFrame(rng.normal(0, 0.01, (120, 3)) * [1.0, 2.0, 3.0], columns=list("ABC"))
    weights = min_variance_weights(returns)
    inverse = np.linalg.solve(np.cov(returns.to_numpy(), rowvar=False), np.ones(3))
    assert weights.to_numpy() == pytest.approx(inverse / inverse.sum(), abs=1e-4)
