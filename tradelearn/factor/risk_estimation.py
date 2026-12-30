"""Estimate factor covariance and specific risk for ``FactorRiskModel``.

Market independent: inputs are the daily factor returns, per-security residuals and
exposures produced by a cross-sectional factor regression (see
``tradelearn.factor.estimation``). Returns are daily, so the model is daily.

Extension points (not implemented): eigenfactor adjustment of the covariance and
volatility-regime adjustment. Both would transform ``_factor_covariance``'s result.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from tradelearn.factor.risk_model import FactorRiskModel

# Half-lives are in sessions. Rationale: a half-life of roughly 1-4 holding periods
# tracks the volatility regime the position will actually live through, while
# correlations need a longer memory because ~K(K+1)/2 pairwise values (K ~ 17 with 11
# industries) are noisy on a short sample; the effective sample of an EWMA is about
# 2.9 half-lives, hence corr_half_life >= 126 for K ~ 17. "short" suits holdings of 1-20
# sessions, "long" holdings of 20+ sessions. Newey-West lags cover the daily factor
# return autocorrelation (2 sessions short, 5 long ~ one trading week). They are
# defaults to be checked by the bias-statistic tool, not tuned constants.
RISK_HORIZONS = {
    "short": {"vol_half_life": 42, "corr_half_life": 126, "nw_lags": 2, "specific_half_life": 42},
    "long": {"vol_half_life": 84, "corr_half_life": 252, "nw_lags": 5, "specific_half_life": 126},
}


def _decay(length: int, half_life: float) -> np.ndarray:
    """Weights over ``length`` sessions, newest last, summing to one."""
    w = 0.5 ** ((length - 1 - np.arange(length)) / half_life)
    return w / w.sum()


def _newey_west(f: np.ndarray, w: np.ndarray, lags: int) -> np.ndarray:
    """EWMA second-moment matrix of zero-mean returns with Bartlett-kernel lag terms."""
    cov = f.T @ (f * w[:, None])
    for lag in range(1, min(lags, len(f) - 1) + 1):
        gamma = (f[lag:] * w[lag:, None]).T @ f[:-lag] / w[lag:].sum()
        cov += (1.0 - lag / (lags + 1.0)) * (gamma + gamma.T)
    return cov


def _factor_covariance(f: np.ndarray, vol_half_life, corr_half_life, nw_lags) -> np.ndarray:
    """Volatilities from the vol half-life, correlations from the corr half-life."""
    n = len(f)
    var = np.diag(_newey_west(f, _decay(n, vol_half_life), nw_lags)).clip(min=0.0)
    corr_cov = _newey_west(f, _decay(n, corr_half_life), nw_lags)
    sd = np.sqrt(np.diag(corr_cov).clip(min=1e-18))
    corr = corr_cov / np.outer(sd, sd)
    values, vectors = np.linalg.eigh((corr + corr.T) / 2.0)
    corr = (vectors * values.clip(min=1e-8)) @ vectors.T
    unit = np.sqrt(np.diag(corr))
    corr = corr / np.outer(unit, unit)
    vol = np.sqrt(var)
    return corr * np.outer(vol, vol)


def estimate_factor_covariance(
    factor_returns: pd.DataFrame,
    *,
    horizon: str = "short",
    vol_half_life: float | None = None,
    corr_half_life: float | None = None,
    nw_lags: int | None = None,
    window: int = 756,
    min_observations: int = 60,
) -> pd.DataFrame:
    """Daily factor covariance: EWMA volatility and correlation, Newey-West corrected.

    ``factor_returns`` is date by factor; the newest ``window`` rows are used. A missing
    return (factor without members that day) counts as zero. Returns are not demeaned.
    Unset parameters take the ``RISK_HORIZONS[horizon]`` default.
    """
    spec = _spec(horizon)
    vol_half_life = spec["vol_half_life"] if vol_half_life is None else vol_half_life
    corr_half_life = spec["corr_half_life"] if corr_half_life is None else corr_half_life
    nw_lags = spec["nw_lags"] if nw_lags is None else nw_lags
    frame = factor_returns.sort_index().dropna(how="all").tail(window)
    if len(frame) < min_observations:
        raise ValueError(
            f"need at least {min_observations} factor-return sessions, got {len(frame)}"
        )
    dead = frame.columns[frame.isna().all()]
    if len(dead):
        raise ValueError(f"factors without any return in the window: {list(dead)}")
    cov = _factor_covariance(
        frame.fillna(0.0).to_numpy(dtype=float), vol_half_life, corr_half_life, nw_lags
    )
    return pd.DataFrame(cov, index=frame.columns, columns=frame.columns)


def estimate_specific_risk(
    residuals: pd.Series | pd.DataFrame,
    exposures: pd.DataFrame,
    cap: pd.Series,
    *,
    horizon: str = "short",
    half_life: float | None = None,
    window: int = 504,
    min_observations: int = 20,
    prior_observations: float = 60.0,
    cap_buckets: int = 3,
    min_group_size: int = 5,
    floor_ratio: float = 0.3,
) -> pd.Series:
    """Daily specific variance by symbol (rows of ``exposures``).

    Sample variance is the EWMA of squared residuals over the newest ``window`` sessions.
    It is shrunk towards the mean volatility of its group, industry by ``cap_buckets``
    capitalization buckets (falling back to the industry, then to everyone, when a group
    has fewer than ``min_group_size`` members with at least ``min_observations`` residuals):
    ``sigma = a * sample + (1 - a) * group`` with ``a = n_eff / (n_eff + prior_observations)``,
    where ``n_eff`` is the EWMA effective sample size. Symbols without residuals get
    the group value. Volatility is floored at ``floor_ratio`` of the cross-sectional median.
    ``residuals`` is a ``(date, symbol)`` Series or a date by symbol frame.
    """
    spec = _spec(horizon)
    half_life = spec["specific_half_life"] if half_life is None else half_life
    wide = residuals.unstack("symbol") if isinstance(residuals, pd.Series) else residuals
    wide = wide.sort_index().tail(window)
    symbols = exposures.index.astype(str)
    wide = wide.rename(columns=str).reindex(columns=symbols)
    values = wide.to_numpy(dtype=float)
    valid = np.isfinite(values)
    w = 0.5 ** ((len(wide) - 1 - np.arange(len(wide))) / half_life)
    wv = valid * w[:, None]
    mass = wv.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        sample_var = (np.where(valid, values, 0.0) ** 2 * w[:, None]).sum(axis=0) / mass
        n_eff = mass**2 / (valid * w[:, None] ** 2).sum(axis=0)
    sample_sigma = pd.Series(np.sqrt(sample_var), index=symbols)
    n_eff = pd.Series(np.nan_to_num(n_eff), index=symbols)
    enough = pd.Series(valid.sum(axis=0) >= min_observations, index=symbols) & sample_sigma.notna()

    industry = _industry(exposures).set_axis(symbols)
    capital = cap.rename(index=str).reindex(symbols)
    ranks = capital.rank(pct=True)
    bucket = np.ceil(ranks * cap_buckets).clip(1, cap_buckets)
    key = industry.astype(str) + "|" + bucket.astype(str)
    target = _group_mean(sample_sigma, enough, key, min_group_size)
    target = target.fillna(_group_mean(sample_sigma, enough, industry.astype(str), min_group_size))
    target = target.fillna(sample_sigma[enough].mean())
    if target.isna().all():
        raise ValueError("no security has enough residual history to anchor specific risk")
    weight = (n_eff / (n_eff + prior_observations)).where(enough, 0.0)
    sigma = weight * sample_sigma.fillna(0.0) + (1.0 - weight) * target
    sigma = sigma.clip(lower=floor_ratio * float(sigma.median()))
    return (sigma**2).rename("specific_var")


def _group_mean(sigma: pd.Series, enough: pd.Series, key: pd.Series, min_size: int) -> pd.Series:
    """Per-symbol mean volatility of its group; missing where the group is too small."""
    pool = pd.DataFrame({"sigma": sigma[enough], "key": key[enough]})
    stats = pool.groupby("key")["sigma"].agg(["mean", "size"])
    stats = stats[stats["size"] >= min_size]["mean"]
    return key.map(stats).astype(float)


def _industry(exposures: pd.DataFrame) -> pd.Series:
    """Industry label per symbol from ``industry:*`` dummies; ``unknown`` when absent."""
    columns = [c for c in exposures.columns if str(c).startswith("industry:")]
    if not columns:
        return pd.Series("unknown", index=exposures.index)
    block = exposures[columns].fillna(0.0)
    label = block.idxmax(axis=1).astype(str)
    return label.where(block.max(axis=1) > 0, "unknown")


def _spec(horizon: str) -> dict:
    if horizon not in RISK_HORIZONS:
        raise ValueError(f"horizon must be one of {sorted(RISK_HORIZONS)}")
    return RISK_HORIZONS[horizon]


def estimate_risk_model(
    factor_returns: pd.DataFrame,
    residuals: pd.Series | pd.DataFrame,
    exposures: pd.DataFrame,
    cap: pd.Series,
    *,
    horizon: str = "short",
    covariance: dict | None = None,
    specific: dict | None = None,
) -> FactorRiskModel:
    """Build a daily ``FactorRiskModel`` for the symbols in ``exposures``.

    ``factor_returns`` and ``residuals`` hold the history known at the forecast time.
    ``exposures`` are the symbol-indexed loadings for the forecast session and ``cap`` a
    capitalization proxy for the same date. Factors absent from ``exposures`` are dropped from
    the covariance; an exposure column without factor returns raises.
    ``covariance`` / ``specific`` override the keyword parameters of
    ``estimate_factor_covariance`` / ``estimate_specific_risk``.
    """
    exposures = exposures.copy()
    exposures.index = exposures.index.astype(str)
    missing = [c for c in exposures.columns if c not in factor_returns.columns]
    if missing:
        raise ValueError(f"exposure factors without factor returns: {missing}")
    used = [c for c in exposures.columns if exposures[c].fillna(0.0).ne(0.0).any()]
    cov = estimate_factor_covariance(factor_returns[used], horizon=horizon, **(covariance or {}))
    spec = estimate_specific_risk(residuals, exposures, cap, horizon=horizon, **(specific or {}))
    return FactorRiskModel(exposures[used], cov, spec)
