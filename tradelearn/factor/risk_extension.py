"""Optional extra risk factors for ``FactorRiskModel``.

Two additions cover risk the style/industry model cannot see:

* ``add_statistical_factors``: principal components of the regression residuals (theme moves
  shared by many names, e.g. a sector theme inside one industry). 1-3 components.
* ``add_alpha_factor``: the strategy's own alpha score as a risk factor, so an optimizer that
  leans on the score also sees the risk of that lean (the "factor mismatch": a bet on a
  factor absent from the risk model looks free to the optimizer).

Both use only history strictly before the forecast session passed in by the caller, and keep
the base model's exposures, covariance and specific risk otherwise unchanged. The extra factors
are assumed uncorrelated with the base factors (they are built from regression residuals), so
the covariance gains a block; specific variance is reduced by what the new factors explain.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from tradelearn.factor.risk_estimation import estimate_factor_covariance
from tradelearn.factor.risk_model import FactorRiskModel, _exposure_slice


def add_statistical_factors(
    model: FactorRiskModel,
    residuals: pd.DataFrame,
    *,
    n_factors: int = 2,
    window: int = 252,
    min_observations: int = 126,
    horizon: str = "short",
    specific_floor: float = 0.25,
    date=None,
) -> FactorRiskModel:
    """Add ``n_factors`` PCA factors of the residual correlation (``stat1``, ``stat2`` ...).

    ``residuals`` is date by symbol (history known at the forecast time). Each symbol residual
    is scaled by its own volatility before the decomposition so a few volatile names do not
    own the components. Loadings are the unit-norm eigenvectors; factor returns are their
    cross-sectional projections of the raw residual returns. Specific variance is reduced by
    the variance the new factors explain, floored at ``specific_floor`` of its old value.
    """
    exposure = _exposure_slice(model.exposures, date)
    wide = residuals.sort_index().tail(window)
    wide = wide.rename(columns=str).reindex(columns=exposure.index.astype(str))
    if len(wide) < min_observations:
        raise ValueError(f"need at least {min_observations} residual sessions, got {len(wide)}")
    values = wide.to_numpy(dtype=float)
    sigma = np.nanstd(values, axis=0)
    ok = np.isfinite(sigma) & (sigma > 0) & (np.isfinite(values).mean(axis=0) > 0.5)
    scaled = np.where(np.isfinite(values), values, 0.0)[:, ok] / sigma[ok]
    corr = scaled.T @ scaled / len(scaled)
    eigenvalues, eigenvectors = np.linalg.eigh(corr)
    top = eigenvectors[:, np.argsort(-eigenvalues)[:n_factors]]
    loadings = np.zeros((len(sigma), n_factors))
    loadings[ok] = top
    names = [f"stat{i + 1}" for i in range(n_factors)]
    raw = np.where(np.isfinite(values), values, 0.0)
    returns = pd.DataFrame(raw @ loadings, index=wide.index, columns=names)
    block = pd.DataFrame(loadings, index=exposure.index, columns=names)
    return _extend(model, exposure, block, returns, horizon, specific_floor)


def add_alpha_factor(
    model: FactorRiskModel,
    scores: pd.Series,
    score_history: pd.DataFrame,
    residuals: pd.DataFrame,
    *,
    name: str = "alpha",
    window: int = 252,
    min_observations: int = 60,
    horizon: str = "short",
    specific_floor: float = 0.25,
    date=None,
) -> FactorRiskModel:
    """Add the alpha score as a risk factor named ``name``.

    ``scores`` is today's score by symbol (the exposure). ``score_history`` and ``residuals``
    are date by symbol and aligned so that row ``d`` of the score is the exposure that applied
    to residual return ``d`` (the caller lags it to avoid look-ahead). The factor return on a
    day is the cross-sectional regression slope of the residual on the standardized score;
    its variance is the EWMA risk of that series, so a score with an unstable payoff costs risk.
    """
    exposure = _exposure_slice(model.exposures, date)
    symbols = exposure.index.astype(str)

    def zscore(frame: pd.DataFrame) -> pd.DataFrame:
        """Cross-sectional z-score of ``frame`` on the model's symbols."""
        frame = frame.rename(columns=str).reindex(columns=symbols)
        return frame.sub(frame.mean(axis=1), axis=0).div(frame.std(axis=1, ddof=0), axis=0)

    z = zscore(score_history).tail(window)
    r = residuals.rename(columns=str).reindex(index=z.index, columns=symbols)
    z, r = z.to_numpy(float), r.to_numpy(float)
    both = np.isfinite(z) & np.isfinite(r)
    zz = np.where(both, z, 0.0)
    rr = np.where(both, r, 0.0)
    slope = (zz * rr).sum(axis=1) / np.maximum((zz * zz).sum(axis=1), 1e-12)
    returns = pd.DataFrame({name: slope}, index=score_history.sort_index().tail(window).index)
    today = scores.rename(index=str).reindex(symbols)
    today = ((today - today.mean()) / today.std(ddof=0)).fillna(0.0)
    block = pd.DataFrame({name: today})
    return _extend(model, exposure, block, returns, horizon, specific_floor)


def _extend(model, exposure, block, returns, horizon, specific_floor) -> FactorRiskModel:
    cov = estimate_factor_covariance(returns, horizon=horizon, min_observations=30)
    merged = pd.concat([exposure.reset_index(drop=True), block.reset_index(drop=True)], axis=1)
    merged.index = exposure.index
    base = model.factor_cov
    names = list(base.index) + list(cov.index)
    full = pd.DataFrame(0.0, index=names, columns=names)
    full.loc[base.index, base.columns] = base.to_numpy()
    full.loc[cov.index, cov.columns] = cov.to_numpy()
    specific = model.specific_var
    if specific is not None:
        loading = block.reindex(specific.index).fillna(0.0).to_numpy()
        explained = (loading @ cov.to_numpy() * loading).sum(axis=1)
        specific = np.maximum(specific - explained, specific_floor * specific)
    return FactorRiskModel(merged, full, specific)
