"""Market independent mean-variance optimizer for index enhancement.

Maximizes ``alpha . a - risk_aversion * a' Sigma a - turnover_cost * |w - w_current|_1`` over the
active weight ``a = w - benchmark`` with the covariance of a ``FactorRiskModel``. Nothing in here
knows a market: symbols, industries (``industry:*`` exposure columns) and styles come from the
risk model, alpha and benchmark from the caller.

Units: ``alpha`` is the expected return over the holding period until the next rebalance and the
risk model is daily, so ``horizon`` (sessions between rebalances) scales the variance to the same
period. ``max_tracking_error`` is annualized. The solver is cvxpy (Clarabel), a direct
``research`` extra dependency; it is imported lazily.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from tradelearn.factor.risk_model import FactorRiskModel, _exposure_slice

_PCT = 100.0  # internal scale: returns in percent keeps solver tolerances meaningful


@dataclass(frozen=True)
class OptimizationResult:
    """Optimized portfolio and diagnostics.

    ``weights`` are long-only weights summing to one (zeros dropped). ``tracking_error`` is the
    annualized predicted active risk. ``turnover`` is one-way, ``0.5 * |w - w_current|_1``.
    ``relaxed`` lists constraint groups dropped to reach feasibility (empty when none).
    """

    weights: pd.Series
    status: str
    expected_alpha: float
    tracking_error: float
    turnover: float
    n_names: int
    relaxed: list[str] = field(default_factory=list)
    dropped: list[str] = field(default_factory=list)


def alpha_from_scores(
    scores: pd.Series,
    risk_model: FactorRiskModel,
    *,
    ic: float = 0.05,
    horizon: int = 5,
    date=None,
) -> pd.Series:
    """Grinold rule: ``alpha = ic * volatility * z`` over ``horizon`` sessions.

    ``scores`` are cross-sectionally standardized here. ``volatility`` is each symbol's total
    risk from the model; ``ic`` is the information coefficient the user trusts for the score.
    """
    z = (scores - scores.mean()) / scores.std(ddof=0)
    exposure = _exposure_slice(risk_model.exposures, date).reindex(z.index).fillna(0.0)
    cov = risk_model.factor_cov.reindex(index=exposure.columns, columns=exposure.columns)
    var = (exposure.to_numpy() @ cov.fillna(0.0).to_numpy() * exposure.to_numpy()).sum(axis=1)
    if risk_model.specific_var is not None:
        var = var + risk_model.specific_var.reindex(z.index).fillna(0.0).to_numpy()
    return ic * np.sqrt(var * horizon) * z


def optimize_portfolio(
    alpha: pd.Series | None,
    risk_model: FactorRiskModel,
    benchmark: pd.Series | None,
    current: pd.Series | None = None,
    *,
    date=None,
    risk_aversion: float = 10.0,
    horizon: int = 1,
    turnover_cost: float = 0.0005,
    max_tracking_error: float | None = 0.04,
    max_weight: float = 0.05,
    max_active_weight: float | None = None,
    industry_band: float | None = 0.03,
    style_band: float | dict[str, float] | None = 0.5,
    max_names: int | None = None,
    min_weight: float = 1e-4,
    periods_per_year: int = 252,
    on_infeasible: str = "relax",
    solver: str = "CLARABEL",
) -> OptimizationResult:
    """Solve one rebalance. Long-only, fully invested, defaults are overridable.

    Parameters
    ----------
    alpha
        Expected return per symbol over the holding period (see ``alpha_from_scores``).
        ``None`` means no view: with ``benchmark=None`` too this is the minimum-variance
        portfolio (see ``min_variance_weights``).
    risk_model, date
        Covariance, specific risk and exposures; ``date`` selects dated exposures.
    benchmark
        Benchmark weights; renormalized over the symbols the model covers. ``None`` means
        no benchmark: risk is total (not active) risk and the candidates are the symbols of
        ``alpha`` (or of the model when ``alpha`` is ``None``).
    current
        Current weights for the turnover cost; ``None`` means no cost.
    risk_aversion
        Weight of the active variance over ``horizon`` sessions.
    turnover_cost
        Cost per unit of one-way traded weight, in return units (0.0005 = 5 bp), one-off.
    max_tracking_error
        Annualized active risk cap; ``None`` disables it.
    max_weight, max_active_weight
        Absolute weight cap and optional cap on ``|w - benchmark|`` per name.
    industry_band
        Cap on absolute active weight of each ``industry:*`` exposure; ``None`` disables.
    style_band
        Cap on absolute active exposure of each style factor (a float for all, or a dict by
        factor name); ``None`` disables. The ``market`` column and ``industry:*`` are not styles.
    max_names
        Maximum holdings. Solved in two stages: relaxed solve, keep the largest ``max_names``,
        re-solve restricted to them (the set grows 25% at a time if that is infeasible).
    min_weight
        Weights below this are treated as zero in the cardinality stage and the output.
    on_infeasible
        ``"relax"`` drops the style band, the industry band, then the tracking-error cap in turn
        (recorded in ``relaxed``); ``"raise"`` raises ``ValueError``.
    """
    cp = _cvxpy()
    if on_infeasible not in ("relax", "raise"):
        raise ValueError("on_infeasible must be 'relax' or 'raise'")
    exposure = _exposure_slice(risk_model.exposures, date)
    covered = exposure.dropna(how="all").index
    if alpha is None and benchmark is None:
        alpha_index = covered
    else:
        alpha_index = alpha.dropna().index if alpha is not None else pd.Index([])
    symbols = alpha_index.intersection(covered)
    if benchmark is not None:
        symbols = symbols.union(benchmark[benchmark > 0].index.intersection(exposure.index))
    dropped = [str(s) for s in alpha_index.difference(symbols)]
    if len(symbols) == 0:
        raise ValueError("no symbol has both alpha/benchmark and risk-model exposure")
    x = exposure.reindex(symbols).fillna(0.0)
    factors = [c for c in risk_model.factor_cov.index if c in x.columns]
    x = x[factors]
    cov = risk_model.factor_cov.reindex(index=factors, columns=factors).fillna(0.0).to_numpy()
    values, vectors = np.linalg.eigh((cov + cov.T) / 2.0)
    loading = vectors * np.sqrt(values.clip(min=0.0))
    spec = (
        risk_model.specific_var.reindex(symbols).fillna(0.0)
        if risk_model.specific_var is not None
        else pd.Series(0.0, index=symbols)
    )
    if benchmark is None:
        bench = pd.Series(0.0, index=symbols)
    else:
        bench = benchmark.reindex(symbols).fillna(0.0).clip(lower=0.0)
        if bench.sum() <= 0:
            raise ValueError("benchmark has no weight on the covered symbols")
        bench = bench / bench.sum()
    a_vec = alpha.reindex(symbols).fillna(0.0) if alpha is not None else bench * 0.0
    cur = None
    if current is not None:
        cur = current.reindex(symbols).fillna(0.0).to_numpy()
    n = len(symbols)
    if max_weight * n < 1.0 - 1e-9:
        raise ValueError("max_weight is too small to be fully invested")

    xv = x.to_numpy()
    names = list(symbols)
    industry_cols = [i for i, f in enumerate(factors) if str(f).startswith("industry:")]
    style_cols = [
        i for i, f in enumerate(factors) if f != "market" and not str(f).startswith("industry:")
    ]

    def solve(allowed: np.ndarray, groups: set[str]):
        w = cp.Variable(n)
        act = w - bench.to_numpy()
        factor_risk = cp.sum_squares(loading.T @ (xv.T @ act)) * _PCT**2
        spec_risk = cp.sum_squares(cp.multiply(np.sqrt(spec.to_numpy()), act)) * _PCT**2
        variance = horizon * (factor_risk + spec_risk)
        objective = a_vec.to_numpy() @ act * _PCT - risk_aversion * variance
        if cur is not None and turnover_cost > 0:
            objective = objective - turnover_cost * _PCT * cp.norm1(w - cur)
        cons = [cp.sum(w) == 1.0, w >= 0.0, w <= max_weight]
        if not allowed.all():
            cons.append(w[np.flatnonzero(~allowed)] == 0.0)
        if max_active_weight is not None:
            cons.append(cp.abs(act) <= max_active_weight)
        if "te" in groups and max_tracking_error is not None:
            daily = max_tracking_error / np.sqrt(periods_per_year)
            cons.append(
                cp.sum_squares(loading.T @ (xv.T @ act)) * _PCT**2
                + cp.sum_squares(cp.multiply(np.sqrt(spec.to_numpy()), act)) * _PCT**2
                <= (daily * _PCT) ** 2
            )
        if "industry" in groups and industry_band is not None and industry_cols:
            cons.append(cp.abs(xv[:, industry_cols].T @ act) <= industry_band)
        if "style" in groups and style_band is not None and style_cols:
            for i in style_cols:
                band = style_band.get(factors[i]) if isinstance(style_band, dict) else style_band
                if band is not None:
                    cons.append(cp.abs(xv[:, i] @ act) <= band)
        problem = cp.Problem(cp.Maximize(objective), cons)
        try:
            problem.solve(solver=solver)
        except cp.error.SolverError:
            return None
        if problem.status not in ("optimal", "optimal_inaccurate") or w.value is None:
            return None
        return np.clip(w.value, 0.0, None)

    everything = np.ones(n, dtype=bool)
    ladder = [{"te", "industry", "style"}, {"te", "industry"}, {"te"}, set()]
    relaxed: list[str] = []
    weights = None
    for step, groups in enumerate(ladder):
        weights = solve(everything, groups)
        if weights is not None:
            break
        if on_infeasible == "raise":
            raise ValueError("optimization infeasible with the given constraints")
        relaxed.append(("style", "industry", "te")[step] if step < 3 else "all")
    if weights is None:
        raise ValueError("optimization infeasible even without risk constraints")

    if max_names is not None and int((weights > min_weight).sum()) > max_names:
        size = max_names
        while True:
            keep = np.zeros(n, dtype=bool)
            keep[np.argsort(-weights)[:size]] = True
            second = solve(keep, ladder[len(relaxed)])
            if second is not None:
                weights = second
                break
            if size >= n:
                raise ValueError("cardinality stage infeasible")
            size = min(n, int(np.ceil(size * 1.25)) + 1)
        # the re-solve can leave dust above max_names only through ties; trim and renormalize
        order = np.argsort(-weights)
        weights[order[max_names:]] = 0.0

    weights = np.where(weights < min_weight, 0.0, weights)
    weights = weights / weights.sum()
    w_series = pd.Series(weights, index=names).loc[lambda s: s > 0]
    act = pd.Series(weights, index=names) - bench
    beta = x.mul(act, axis=0).sum(axis=0).to_numpy()
    var = float(beta @ cov @ beta + (act.pow(2) * spec).sum())
    turnover = float(0.5 * np.abs(weights - cur).sum()) if cur is not None else float("nan")
    return OptimizationResult(
        weights=w_series,
        status="optimal" if not relaxed else "relaxed",
        expected_alpha=float((a_vec * act).sum()),
        tracking_error=float(np.sqrt(max(var, 0.0) * periods_per_year)),
        turnover=turnover,
        n_names=int(len(w_series)),
        relaxed=relaxed,
        dropped=dropped,
    )


def min_variance_weights(
    returns: pd.DataFrame,
    *,
    max_weight: float = 1.0,
    solver: str = "CLARABEL",
) -> pd.Series:
    """Long-only minimum-variance weights (sum 1) from the sample covariance of ``returns``.

    The special case of ``optimize_portfolio`` without alpha, benchmark or constraints beyond
    the budget: the "risk model" is the historical covariance with identity exposures.
    ``returns`` is date by symbol, complete and finite.
    """
    names = returns.columns
    cov = pd.DataFrame(np.atleast_2d(np.cov(returns.to_numpy(float), rowvar=False)), names, names)
    model = FactorRiskModel(pd.DataFrame(np.eye(len(names)), index=names, columns=names), cov)
    result = optimize_portfolio(
        None,
        model,
        None,
        max_weight=max_weight,
        max_tracking_error=None,
        industry_band=None,
        style_band=None,
        turnover_cost=0.0,
        min_weight=0.0,
        on_infeasible="raise",
        solver=solver,
    )
    return result.weights.reindex(returns.columns).fillna(0.0)


def _cvxpy():
    try:
        import cvxpy
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise ImportError(
            "optimize_portfolio needs cvxpy (installed with the 'research' extra)"
        ) from exc
    return cvxpy
