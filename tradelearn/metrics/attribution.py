"""Daily attribution effects and range-local Carino linking."""

import math

import numpy as np
import pandas as pd


def _brinson_effects(
    portfolio_weights,
    benchmark_weights,
    portfolio_group_returns,
    benchmark_group_returns,
    portfolio_return,
    benchmark_return,
):
    """Validate aligned group inputs and return per-group Brinson–Fachler effect vectors plus the group index."""
    vectors = (
        portfolio_weights,
        benchmark_weights,
        portfolio_group_returns,
        benchmark_group_returns,
    )
    index = None
    if any(isinstance(vector, pd.Series) for vector in vectors):
        index = next(vector.index for vector in vectors if isinstance(vector, pd.Series))
        if not index.is_unique or not all(
            isinstance(vector, pd.Series) and vector.index.equals(index) for vector in vectors
        ):
            raise ValueError("group Series must have identical unique indexes")
    values = np.asarray(vectors, dtype=float)
    if values.ndim != 2 or not values.shape[1] or not np.isfinite(values).all():
        raise ValueError("finite nonempty aligned group inputs are required")
    wp, wb, rp, rb = values
    if (
        (wp < 0).any()
        or (wb < 0).any()
        or not np.allclose([wp.sum(), wb.sum()], 1, rtol=0, atol=1e-6)
    ):
        raise ValueError("group weights must include cash and sum to one")
    if not np.allclose([wp @ rp, wb @ rb], [portfolio_return, benchmark_return], rtol=0, atol=1e-6):
        raise ValueError("group returns do not reconcile to portfolio and benchmark")
    effects = {
        "allocation": (wp - wb) * (rb - benchmark_return),
        "selection": wb * (rp - rb),
        "interaction": (wp - wb) * (rp - rb),
    }
    return effects, index


def brinson_daily(
    portfolio_weights,
    benchmark_weights,
    portfolio_group_returns,
    benchmark_group_returns,
    portfolio_return,
    benchmark_return,
):
    """Compute daily Brinson–Fachler effects for aligned groups including cash.

    Group returns must reconcile to the supplied daily total returns. Inputs
    may be positional vectors or Series with the same unique group index.
    """
    effects, _ = _brinson_effects(
        portfolio_weights, benchmark_weights, portfolio_group_returns,
        benchmark_group_returns, portfolio_return, benchmark_return,
    )
    return {name: float(values.sum()) for name, values in effects.items()}


def brinson_daily_by_group(
    portfolio_weights,
    benchmark_weights,
    portfolio_group_returns,
    benchmark_group_returns,
    portfolio_return,
    benchmark_return,
):
    """Per-group daily Brinson–Fachler effects; each effect column sums to the :func:`brinson_daily` total.

    Returns a DataFrame with columns ``allocation``, ``selection``, ``interaction``, indexed by the group labels
    when the inputs are Series (positional otherwise).
    """
    effects, index = _brinson_effects(
        portfolio_weights, benchmark_weights, portfolio_group_returns,
        benchmark_group_returns, portfolio_return, benchmark_return,
    )
    return pd.DataFrame(effects, index=index)


def carino_coefficient(portfolio_return, benchmark_return):
    """Logarithmic coefficient with its continuous equal-return limit."""
    p, b = float(portfolio_return), float(benchmark_return)
    if not math.isfinite(p) or not math.isfinite(b) or min(p, b) <= -1:
        raise ValueError("Carino requires finite returns greater than -100%")
    delta = p - b
    if delta == 0:
        return 1 / (1 + b)
    relative = delta / (1 + b)
    if abs(relative) < 0.5:
        return math.log1p(relative) / delta
    return (math.log1p(p) - math.log1p(b)) / delta


def carino_link(
    effects: pd.DataFrame,
    portfolio_returns: pd.Series,
    benchmark_returns: pd.Series,
    *,
    start=None,
    end=None,
) -> pd.Series:
    """Link complete daily effects within an inclusive slice of the daily index.

    Results reconcile to compounded portfolio minus compounded benchmark
    when daily effects sum to Rp − Rb. Omit explicitly excluded days from all
    three inputs together. Missing observations within the slice raise.
    """
    if not effects.index.is_unique or not effects.index.is_monotonic_increasing:
        raise ValueError("daily effects require a unique increasing index")
    if not effects.columns.is_unique or not len(effects.columns):
        raise ValueError("daily effects require unique effect names")
    if not all(
        series.index.equals(effects.index) for series in (portfolio_returns, benchmark_returns)
    ):
        raise ValueError("daily effects and returns require identical indexes")
    selected = effects.loc[start:end].astype(float)
    if selected.empty or not np.isfinite(selected.to_numpy()).all():
        raise ValueError("Carino requires a nonempty slice of finite daily effects")
    rp = portfolio_returns.loc[selected.index].astype(float)
    rb = benchmark_returns.loc[selected.index].astype(float)
    daily = [carino_coefficient(p, b) for p, b in zip(rp, rb, strict=True)]
    cumulative = [math.expm1(math.fsum(math.log1p(r) for r in returns)) for returns in (rp, rb)]
    linked = selected.mul(daily, axis=0).sum(axis=0) / carino_coefficient(*cumulative)
    linked.name = "effect"
    return linked
