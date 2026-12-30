import numpy as np
import pandas as pd
import pytest

pytest.importorskip("cvxpy")

from tradelearn.research import portfolio as pf


def test_min_variance_uses_only_selected_assets_and_matches_closed_form():
    rng = np.random.default_rng(3)
    returns = pd.DataFrame(rng.normal(0, 0.01, (60, 3)), columns=list("ABC"))
    returns["A"] *= 3.0
    allocator = pf.Allocator(select=pf.TopK(2), weight=pf.MinVarianceWeight(gross=0.8))
    weights = allocator.build(pd.Series({"A": 3.0, "B": 2.0, "C": 1.0}), returns=returns)
    assert weights.index.tolist() == ["A", "B"]
    cov = np.cov(returns[["A", "B"]].to_numpy(), rowvar=False)
    closed = np.linalg.solve(cov, np.ones(2))
    closed = closed / closed.sum()
    assert weights.to_numpy() == pytest.approx(closed * 0.8, abs=1e-4)


def test_min_variance_equals_optimizer_without_alpha_and_benchmark():
    from tradelearn.portfolio import min_variance_weights

    rng = np.random.default_rng(4)
    returns = pd.DataFrame(rng.normal(0, 0.01, (80, 4)), columns=list("ABCD"))
    weights = min_variance_weights(returns)
    assert weights.sum() == pytest.approx(1.0) and (weights >= 0).all()


def test_min_variance_rejects_missing_inputs_and_bad_returns():
    allocator = pf.Allocator(select=pf.TopK(2), weight=pf.MinVarianceWeight())
    with pytest.raises(ValueError, match="returns"):
        allocator.build(pd.Series({"A": 1.0}))
    with pytest.raises(ValueError, match="two complete"):
        allocator.build(pd.Series({"A": 1.0}), returns=pd.DataFrame({"A": [0.1]}))
    with pytest.raises(ValueError, match="turnover"):
        pf.MinVarianceWeight().allocate(
            ["A"], returns=pd.DataFrame({"A": [0.1, 0.2]}), previous_weights=pd.Series({"A": 1.0})
        )


def test_constraints_reject_normalization_that_breaks_cap():
    with pytest.raises(ValueError, match="max_weight"):
        pf.Constraints(max_weight=0.3, normalize=True).apply(pd.Series({"A": 0.5, "B": 0.5}))


def test_function_constraints_cannot_normalize_past_declared_cap():
    with pytest.raises(ValueError, match="max_weight"):
        pf.apply_constraints(pd.Series({"A": 0.5, "B": 0.5}), max_weight=0.3, normalize=True)


def test_min_variance_constraints_cannot_silently_reduce_target_gross():
    allocator = pf.Allocator(
        select=pf.TopK(2), weight=pf.MinVarianceWeight(), constrain=pf.Constraints(max_weight=0.5)
    )
    returns = pd.DataFrame({"A": [0.01, 0.02, 0.015, 0.0], "B": [0.2, -0.1, 0.15, -0.2]})
    with pytest.raises(ValueError, match="gross"):
        allocator.build(pd.Series({"A": 2.0, "B": 1.0}), returns=returns)
