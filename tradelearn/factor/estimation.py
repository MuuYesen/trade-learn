"""Point-in-time daily factor model estimation."""

import hashlib
import json

import numpy as np
import pandas as pd


class InsufficientObservations(ValueError):
    """Raised when too few observations exist for a requested estimate."""

    def __init__(self, counts):
        self.counts = counts
        super().__init__("insufficient asset observations: " + json.dumps(counts, sort_keys=True))


def _series_dates(value, name):
    """Return a copy of ``value`` indexed by validated datetimes."""
    result = value.copy()
    dates = pd.to_datetime(result.index, errors="raise")
    if dates.hasnans or dates.tz is not None:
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
    Returned daily model matches FactorRiskModel inputs.
    """
    cutoff = pd.Timestamp(as_of)
    if pd.isna(cutoff) or cutoff.tz is not None or cutoff != cutoff.normalize():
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
    evidence = returns.to_json(orient="split", double_precision=15) + json.dumps(
        model, sort_keys=True
    )
    model["metadata"]["version"] = hashlib.sha256(evidence.encode()).hexdigest()[:20]
    return model


def estimate_style_exposures(
    adjusted_close: pd.DataFrame,
    benchmark_close: pd.Series,
    daily_basic: pd.DataFrame,
    turnover: pd.DataFrame,
    *,
    as_of,
    lookback: int = 60,
    neutral_value: bool = False,
) -> pd.DataFrame:
    """Estimate six cross-sectional standardized exposures at the as-of close.

    With ``neutral_value`` a security whose book value is not positive (``pb <= 0``, so the log is
    undefined) gets the neutral value exposure 0 after standardization instead of staying missing;
    a missing ``pb`` stays missing either way.

    daily_basic must be indexed by symbol at as_of, with total_mv (market capitalization in any
    one consistent currency unit; only its standardized log is used) and pb (price to book). The
    contract is market-neutral: Tushare and Sharadar provider outputs both satisfy it unchanged.
    turnover is a date-by-symbol panel of daily turnover rates. Missing prices,
    valuations and liquidity remain missing for the affected security.
    """
    cutoff = pd.Timestamp(as_of)
    if pd.isna(cutoff) or cutoff.tz is not None or cutoff != cutoff.normalize():
        raise ValueError("as_of must be a timezone-free daily date")
    if not isinstance(lookback, int) or lookback < 3:
        raise ValueError("lookback must be at least three sessions")
    market = _series_dates(benchmark_close, "benchmark_close").loc[:cutoff].tail(lookback + 1)
    if len(market) != lookback + 1 or market.index[-1] != cutoff:
        raise ValueError("benchmark requires a complete window ending at as_of")
    market = market.astype(float)
    if not np.isfinite(market).all() or (market <= 0).any():
        raise ValueError("benchmark closes must be finite and positive")
    close = _series_dates(adjusted_close, "adjusted_close").reindex(market.index).astype(float)
    if not close.columns.is_unique or not daily_basic.index.is_unique or close.empty:
        raise ValueError("unique nonempty security universe required")
    close = close.where(np.isfinite(close) & (close > 0))
    returns = close.pct_change(fill_method=None).iloc[1:]
    market_returns = market.pct_change(fill_method=None).iloc[1:]
    variance = market_returns.var()
    if variance <= 1e-16:
        raise ValueError("benchmark variance insufficient")
    valuations = daily_basic.reindex(close.columns).astype(float)
    cap = valuations["total_mv"]
    pb = valuations["pb"]
    liquidity = (
        _series_dates(turnover, "turnover")
        .reindex(index=market.index[1:], columns=close.columns)
        .astype(float)
    )
    liquidity = liquidity.where(np.isfinite(liquidity) & (liquidity >= 0))
    complete = close.notna().all()
    raw = pd.DataFrame(
        {
            "size": np.log(cap.where(cap > 0)),
            "value": -np.log(pb.where(pb > 0)),
            "momentum": (close.iloc[-1] / close.iloc[0] - 1).where(complete),
            "volatility": returns.std().where(complete),
            "beta": (
                returns.apply(lambda asset: asset.cov(market_returns)).div(variance).where(complete)
            ),
            "liquidity": np.log1p(liquidity.mean(skipna=False)),
        }
    )
    raw = raw.where(np.isfinite(raw))
    scale = raw.std(ddof=0)
    exposures = (raw - raw.mean()).div(scale.mask(scale == 0, 1))
    if neutral_value:
        exposures.loc[pb.notna() & (pb <= 0), "value"] = 0.0
    return exposures


def estimate_style_factor_returns(exposures: pd.DataFrame, asset_returns: pd.Series) -> pd.Series:
    """Fit same-session cross-sectional factor returns on prior-close exposures."""
    if (
        not exposures.index.is_unique
        or not exposures.columns.is_unique
        or not asset_returns.index.is_unique
        or not len(exposures.columns)
    ):
        raise ValueError("unique security and factor names required")
    y = asset_returns.reindex(exposures.index).to_numpy(dtype=float)
    x = exposures.to_numpy(dtype=float)
    known = np.isfinite(y) & np.isfinite(x).all(axis=1)
    design = np.column_stack([np.ones(known.sum()), x[known]])
    if len(design) <= design.shape[1]:
        raise ValueError("insufficient securities for style factor regression")
    fit, _, rank, _ = np.linalg.lstsq(design, y[known], rcond=None)
    if rank != design.shape[1]:
        raise ValueError("style exposure matrix is rank deficient")
    return pd.Series(fit[1:], index=exposures.columns, name="factor_return")


def estimate_style_model(
    adjusted_close: pd.DataFrame,
    benchmark_close: pd.Series,
    daily_basic: pd.DataFrame,
    turnover: pd.DataFrame,
    *,
    as_of,
    return_date,
    lookback: int = 60,
    neutral_value: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build one session of inputs for PerformanceAttribution.

    `as_of` is the immediately preceding benchmark session. The first result
    holds those prior-close loadings indexed by (return_date, symbol); the second
    holds the cross-sectional factor returns indexed by return_date. Concatenate
    daily results on each axis-0 index before passing to PerformanceAttribution.
    """
    exposures = estimate_style_exposures(
        adjusted_close,
        benchmark_close,
        daily_basic,
        turnover,
        as_of=as_of,
        lookback=lookback,
        neutral_value=neutral_value,
    )
    as_of, return_date = pd.Timestamp(as_of), pd.Timestamp(return_date)
    sessions = _series_dates(benchmark_close, "benchmark_close").index
    if return_date.tz is not None or not sessions[sessions > as_of][:1].equals(
        pd.DatetimeIndex([return_date])
    ):
        raise ValueError("return_date must immediately follow as_of on the benchmark calendar")

    prices = _series_dates(adjusted_close, "adjusted_close").reindex([as_of, return_date])
    prices = prices.astype(float)
    prices = prices.where(np.isfinite(prices) & (prices > 0))
    realized_returns = prices.iloc[1] / prices.iloc[0] - 1
    premiums = estimate_style_factor_returns(exposures, realized_returns)
    date_index = pd.DatetimeIndex([return_date], name="date")
    loadings = pd.concat([exposures.rename_axis("symbol")], keys=date_index, names=["date"])
    factor_returns = premiums.to_frame().T.set_axis(date_index)
    return loadings, factor_returns
