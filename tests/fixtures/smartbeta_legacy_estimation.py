"""Explicit estimated market-factor model and observed security P&L accounting.

These functions prepare inputs for TradeLearn; they neither simulate trades nor
claim a commercial multi-factor model. Missing observations are never filled.
"""

import hashlib
import json

import numpy as np
import pandas as pd


class InsufficientObservations(ValueError):
    def __init__(self, counts):
        self.counts = counts
        super().__init__("insufficient asset observations: " + json.dumps(counts, sort_keys=True))


def _series_dates(value, name):
    result = value.copy()
    dates = pd.to_datetime(result.index, errors="raise")
    if dates.tz is not None:
        raise ValueError(f"{name} index must contain timezone-free daily dates")
    if not (dates == dates.normalize()).all() or dates.has_duplicates:
        raise ValueError(f"{name} requires unique daily dates")
    result.index = dates
    return result.sort_index()


def estimate_market_model(
    adjusted_close: pd.DataFrame,
    benchmark_close: pd.Series,
    *,
    as_of: str,
    required_assets,
    min_observations: int = 120,
    max_observations: int = 504,
    universe_scope: str = "current_portfolio_and_benchmark",
    data_known_at: str | None = None,
):
    """Estimate r_i = alpha_i + beta_i*r_market + epsilon_i on each asset’s valid daily dates.

    Caller supplies a point-in-time adjusted price panel, not a present-day
    retrospectively rebased panel with undisclosed future corporate actions.
    `required_assets` must be the UNION of holdings and benchmark constituents.
    Current-universe training has survivorship bias and is explicitly labelled.
    Returned daily model matches Review/TradeLearn FactorRiskModel inputs.
    """
    cutoff = pd.Timestamp(as_of)
    if cutoff.tz is not None or cutoff != cutoff.normalize():
        raise ValueError("as_of must be a timezone-free daily date")
    if data_known_at is not None and pd.Timestamp(data_known_at) > cutoff:
        raise ValueError("source data was not known as of model date")
    if min_observations < 3 or max_observations < min_observations:
        raise ValueError("invalid observation window")
    if universe_scope not in (
        "current_portfolio_and_benchmark",
        "historical_point_in_time",
    ):
        raise ValueError("explicit training universe scope required")
    assets = sorted(set(required_assets))
    if not assets or any(not isinstance(a, str) for a in assets):
        raise ValueError("required assets must be nonempty symbol strings")
    prices = _series_dates(adjusted_close, "adjusted_close")
    benchmark = _series_dates(benchmark_close, "benchmark_close")
    if prices.columns.has_duplicates or not set(assets) <= set(prices.columns):
        raise ValueError("model asset coverage incomplete")
    prices = prices.loc[prices.index <= cutoff, assets].astype(float)
    benchmark = benchmark.loc[benchmark.index <= cutoff].astype(float)
    # Matching price dates must precede calculating returns: otherwise one stock's
    # multi-day return can be regressed against a one-day index return.
    if benchmark.empty or benchmark.index[-1] != cutoff:
        raise ValueError("benchmark does not cover as_of date")
    calendar = benchmark.index
    prices = prices.reindex(calendar)
    joined = prices.copy()
    market_name = "__benchmark__"
    if market_name in assets:
        raise ValueError("reserved asset symbol")
    joined[market_name] = benchmark
    if ((joined <= 0) & joined.notna()).any().any():
        raise ValueError("prices must be positive")
    if np.isinf(joined.to_numpy()).any():
        raise ValueError("nonfinite prices")
    returns = joined.pct_change(fill_method=None).tail(max_observations)
    market_returns = returns[market_name].dropna()
    if len(market_returns) < min_observations:
        raise ValueError("insufficient historical benchmark observations")
    variance = float(market_returns.var(ddof=1))
    if variance <= 1e-16:
        raise ValueError("benchmark variance insufficient")
    coefficients = {}
    specific = {}
    asset_samples = {}
    missing_samples = {}
    for asset in assets:
        sample = returns[[asset, market_name]].dropna()
        if len(sample) < min_observations:
            missing_samples[asset] = len(sample)
            continue
        x = sample[market_name].to_numpy()
        if np.var(x, ddof=1) <= 1e-16:
            raise ValueError("asset benchmark variance insufficient")
        design = np.column_stack([np.ones(len(x)), x])
        fit = np.linalg.lstsq(design, sample[asset].to_numpy(), rcond=None)[0]
        residual = sample[asset].to_numpy() - design @ fit
        coefficients[asset] = fit
        specific[asset] = float(np.sum(residual**2) / (len(x) - 2))
        asset_samples[asset] = {
            "observations": len(sample),
            "sample_start": sample.index[0].strftime("%Y-%m-%d"),
            "sample_end": sample.index[-1].strftime("%Y-%m-%d"),
        }
    if missing_samples:
        raise InsufficientObservations(missing_samples)
    model = {
        "covariance_frequency": "daily",
        "exposures": {a: {"market": float(coefficients[a][1])} for a in assets},
        "factor_cov": {"market": {"market": variance}},
        "specific_var": {a: float(max(0, specific[a])) for a in assets},
        "metadata": {
            "model": "estimated_market_ols_v2",
            "estimated": True,
            "as_of": cutoff.strftime("%Y-%m-%d"),
            "source_known_at": data_known_at,
            "sample_start": market_returns.index[0].strftime("%Y-%m-%d"),
            "sample_end": market_returns.index[-1].strftime("%Y-%m-%d"),
            "observations": len(market_returns),
            "asset_samples": asset_samples,
            "sampling_method": "per_asset_same_daily_intervals_within_common_market_window",
            "universe_scope": universe_scope,
            "survivorship_bias_possible": universe_scope != "historical_point_in_time",
            "covariance_method": "sample_1factor_psd_no_shrinkage_needed",
            "specific_method": "ols_residual_variance_df_n_minus_2_diagonal",
            "price_method": "caller_point_in_time_adjusted_close_no_fill",
            "alphas": {a: float(coefficients[a][0]) for a in assets},
            "limitations": ["single_market_factor", "residual_cross_correlations_ignored"],
        },
    }
    evidence = returns.to_json(orient="split", double_precision=15) + json.dumps(model, sort_keys=True)
    model["metadata"]["version"] = hashlib.sha256(evidence.encode()).hexdigest()[:20]
    return model
