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


HORIZONS = {
    # window: return sessions; vol_half_life: beta/volatility weight half-life (None = equal)
    "short": {"window": 60, "vol_half_life": None},
    "long": {"window": 252, "vol_half_life": 63},
}
REVERSAL_WINDOW = 21
REVERSAL_HALF_LIFE = 5
LONG_SKIP = 21
CLIP_SIGMA = 3.0


def _horizon(horizon):
    if horizon not in HORIZONS:
        raise ValueError(f"horizon must be one of {sorted(HORIZONS)}")
    return HORIZONS[horizon]


def _decay_weights(length, half_life):
    """Normalized weights over ``length`` sessions, newest last; ``None`` means equal."""
    if half_life is None:
        return np.full(length, 1.0 / length)
    weights = 0.5 ** ((length - 1 - np.arange(length)) / half_life)
    return weights / weights.sum()


def _weighted_mean(values, cap):
    ok = np.isfinite(values) & np.isfinite(cap) & (cap > 0)
    return float(np.sum(values[ok] * cap[ok]) / np.sum(cap[ok])) if ok.any() else np.nan


def _standardize(raw, cap):
    """Cap-weighted centering, equal-weight unit scale, +-3 sigma clipping, then re-normalize.

    Weights are the market-capitalization proxy, so the benchmark exposure of every
    standardized style is zero up to the securities missing the style.
    """
    x = raw.to_numpy(dtype=float)
    w = cap.reindex(raw.index).to_numpy(dtype=float)
    ok = np.isfinite(x) & np.isfinite(w) & (w > 0)
    if ok.sum() < 3:
        return pd.Series(np.nan, index=raw.index)
    out = np.full(len(x), np.nan)
    z = x[ok] - _weighted_mean(x[ok], w[ok])
    scale = z.std()
    if scale == 0:
        out[ok] = 0.0
        return pd.Series(out, index=raw.index)
    z = np.clip(z / scale, -CLIP_SIGMA, CLIP_SIGMA)
    z = z - _weighted_mean(z, w[ok])
    scale = z.std()
    out[ok] = z / scale if scale > 0 else 0.0
    return pd.Series(out, index=raw.index)


def _orthogonalize(style, others, cap):
    """Standardized sqrt-cap weighted regression residual of ``style`` on ``others``."""
    frame = pd.concat([style.rename("y"), others], axis=1)
    w = np.sqrt(cap.reindex(frame.index).to_numpy(dtype=float))
    ok = frame.notna().all(axis=1).to_numpy() & np.isfinite(w) & (w > 0)
    residual = pd.Series(np.nan, index=style.index)
    if ok.sum() <= others.shape[1] + 1:
        return residual
    design = np.column_stack([np.ones(ok.sum()), frame.loc[ok, others.columns].to_numpy()])
    y = frame.loc[ok, "y"].to_numpy()
    root = np.sqrt(w[ok])
    fit = np.linalg.lstsq(design * root[:, None], y * root, rcond=None)[0]
    residual[ok] = y - design @ fit
    return _standardize(residual, cap)


def approximate_market_cap(close, weights, anchor_date):
    """Market-capitalization proxy for dates without a published weight.

    ``weights`` are the benchmark weights on ``anchor_date`` (for example the SSGA SPY
    holdings, proportional to free-float capitalization). The share count implied by the anchor
    weight and anchor close is held fixed: the proxy on date t is close_t * weights / close_anchor,
    in weight units. It ignores share-count changes between t and the anchor; pass split-adjusted
    closes. Securities without an anchor weight or close are missing.
    """
    prices = _series_dates(close, "close").astype(float)
    anchor = pd.Timestamp(anchor_date)
    base = prices.loc[anchor].where(lambda s: s > 0)
    shares = weights.reindex(prices.columns).astype(float) / base
    return prices.mul(shares, axis=1)


def estimate_style_exposures(
    adjusted_close: pd.DataFrame,
    benchmark_close: pd.Series,
    cap: pd.Series,
    amount: pd.DataFrame,
    industry: pd.Series,
    *,
    as_of,
    horizon: str = "short",
    pb: pd.Series | None = None,
) -> pd.DataFrame:
    """Estimate cross-sectional exposures at the as-of close for one holding-period horizon.

    Columns are ``market`` (1), one ``industry:<name>`` dummy per industry present, then the
    styles: size, value (only when ``pb`` has positive values), momentum, reversal (short only),
    volatility, beta, liquidity.

    ``cap`` (indexed by symbol) is any positive capitalization proxy at as_of, such as the SSGA
    benchmark weight or ``approximate_market_cap``; only its log (size), its ratio to dollar
    volume (liquidity) and the regression weights are used. ``amount`` is a date-by-symbol panel
    of dollar volume. ``industry`` maps symbol to GICS sector; unmapped symbols stay missing.

    short: 60-session momentum, equal-weight 60-session beta and residual volatility, and
    reversal (negative 21-session return, half-life 5 sessions). long: Barra-style 12-1 momentum
    (log return from 252 to 21 sessions ago), 252-session beta and residual volatility with a
    63-session half-life. Both: styles are cap-weighted centered, clipped at +-3 sigma, residual
    volatility is orthogonalized to beta and size, liquidity to size, reversal to momentum.
    Securities with an incomplete price window are missing for the price-based styles.
    """
    spec = _horizon(horizon)
    window = spec["window"]
    cutoff = pd.Timestamp(as_of)
    if pd.isna(cutoff) or cutoff.tz is not None or cutoff != cutoff.normalize():
        raise ValueError("as_of must be a timezone-free daily date")
    market = _series_dates(benchmark_close, "benchmark_close").loc[:cutoff].tail(window + 1)
    if len(market) != window + 1 or market.index[-1] != cutoff:
        raise ValueError("benchmark requires a complete window ending at as_of")
    market = market.astype(float)
    if not np.isfinite(market).all() or (market <= 0).any():
        raise ValueError("benchmark closes must be finite and positive")
    close = _series_dates(adjusted_close, "adjusted_close").reindex(market.index).astype(float)
    if not close.columns.is_unique or not cap.index.is_unique or close.empty:
        raise ValueError("unique nonempty security universe required")
    close = close.where(np.isfinite(close) & (close > 0))
    cap = cap.reindex(close.columns).astype(float)
    cap = cap.where(np.isfinite(cap) & (cap > 0))
    returns = close.pct_change(fill_method=None).iloc[1:]
    m = market.pct_change(fill_method=None).iloc[1:].to_numpy()
    complete = close.notna().all()
    w = _decay_weights(window, spec["vol_half_life"])
    mm = w @ m
    var = w @ (m - mm) ** 2
    if var <= 1e-16:
        raise ValueError("benchmark variance insufficient")
    r = returns.to_numpy()
    rm = w @ r
    beta = (w[:, None] * (r - rm) * (m - mm)[:, None]).sum(axis=0) / var
    resid = (r - rm) - beta * (m - mm)[:, None]
    volatility = np.sqrt(w @ resid**2)
    flow = (
        _series_dates(amount, "amount")
        .reindex(index=market.index[1:], columns=close.columns)
        .astype(float)
    )
    flow = flow.where(np.isfinite(flow) & (flow >= 0))
    ratio = (flow.mean(skipna=False) / cap).where(lambda s: s > 0)
    if horizon == "long":
        momentum = np.log(close.iloc[-1 - LONG_SKIP] / close.iloc[0])
    else:
        momentum = close.iloc[-1] / close.iloc[0] - 1
    raw = pd.DataFrame(
        {
            "size": np.log(cap),
            "momentum": momentum.where(complete),
            "volatility": pd.Series(volatility, index=close.columns).where(complete),
            "beta": pd.Series(beta, index=close.columns).where(complete),
            "liquidity": np.log(ratio),
        }
    )
    if horizon == "short":
        recent = returns.iloc[-REVERSAL_WINDOW:]
        raw["reversal"] = -(
            recent.mul(_decay_weights(REVERSAL_WINDOW, REVERSAL_HALF_LIFE), axis=0).sum(
                min_count=REVERSAL_WINDOW
            )
        ).where(complete)
    value = None
    if pb is not None:
        pb = pb.reindex(close.columns).astype(float)
        if (pb > 0).any():
            value = -np.log(pb.where(pb > 0))
            raw["value"] = value
    raw = raw.where(np.isfinite(raw))
    z = pd.DataFrame({name: _standardize(raw[name], cap) for name in raw})
    z["volatility"] = _orthogonalize(z["volatility"], z[["beta", "size"]], cap)
    z["liquidity"] = _orthogonalize(z["liquidity"], z[["size"]], cap)
    if "reversal" in z:
        z["reversal"] = _orthogonalize(z["reversal"], z[["momentum"]], cap)
    styles = [
        c
        for c in ("size", "value", "momentum", "reversal", "volatility", "beta", "liquidity")
        if c in z
    ]
    group = industry.reindex(close.columns)
    names = sorted(group.dropna().unique())
    dummies = pd.DataFrame(
        {f"industry:{n}": (group == n).astype(float).where(group.notna()) for n in names},
        index=close.columns,
    )
    market_col = pd.DataFrame({"market": 1.0}, index=close.columns)
    return pd.concat([market_col, dummies, z[styles]], axis=1)


def estimate_style_factor_returns(
    exposures: pd.DataFrame, asset_returns: pd.Series, cap: pd.Series
) -> tuple[pd.Series, pd.Series]:
    """Fit same-session factor returns on prior-close exposures; return them with residuals.

    The regression is sqrt-cap weighted least squares with a market intercept and industry
    dummies. Industry returns are constrained to cap-weighted sum zero (the largest present
    industry is solved from the constraint), so ``market`` is the cap-weighted average
    return and each industry return is relative to it. Industries without a member in the
    sample get a missing return. Residuals are missing for securities left out of the fit.
    """
    if (
        not exposures.index.is_unique
        or not exposures.columns.is_unique
        or not asset_returns.index.is_unique
        or not len(exposures.columns)
    ):
        raise ValueError("unique security and factor names required")
    y = asset_returns.reindex(exposures.index).to_numpy(dtype=float)
    c = cap.reindex(exposures.index).to_numpy(dtype=float)
    x = exposures.to_numpy(dtype=float)
    known = np.isfinite(y) & np.isfinite(x).all(axis=1) & np.isfinite(c) & (c > 0)
    columns = list(exposures.columns)
    industries = [
        j
        for j, name in enumerate(columns)
        if name.startswith("industry:") and x[known, j].sum() > 0
    ]
    others = [j for j, name in enumerate(columns) if not name.startswith("industry:")]
    design = x[known][:, others]
    totals = {j: float((c[known] * x[known, j]).sum()) for j in industries}
    drop = max(totals, key=totals.get) if industries else None
    kept = [j for j in industries if j != drop]
    if drop is not None:
        extra = x[known][:, kept] - np.outer(
            x[known, drop], [totals[j] / totals[drop] for j in kept]
        )
        design = np.column_stack([design, extra])
    if len(design) <= design.shape[1]:
        raise ValueError("insufficient securities for style factor regression")
    root = np.sqrt(np.sqrt(c[known]))
    fit, _, rank, _ = np.linalg.lstsq(design * root[:, None], y[known] * root, rcond=None)
    if rank != design.shape[1]:
        raise ValueError("style exposure matrix is rank deficient")
    returns = pd.Series(np.nan, index=columns, name="factor_return")
    for position, j in enumerate(others):
        returns.iloc[j] = fit[position]
    for position, j in enumerate(kept):
        returns.iloc[j] = fit[len(others) + position]
    if drop is not None:
        returns.iloc[drop] = -sum(totals[j] * returns.iloc[j] for j in kept) / totals[drop]
    full = returns.fillna(0.0).to_numpy()
    residuals = pd.Series(np.nan, index=exposures.index, name="residual")
    residuals[known] = y[known] - x[known] @ full
    return returns, residuals


def estimate_style_model(
    adjusted_close: pd.DataFrame,
    benchmark_close: pd.Series,
    cap: pd.Series,
    amount: pd.DataFrame,
    industry: pd.Series,
    *,
    as_of,
    return_date,
    horizon: str = "short",
    pb: pd.Series | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Build one session of inputs for PerformanceAttribution plus residuals.

    `as_of` is the immediately preceding benchmark session. Returns the prior-close loadings
    indexed by (return_date, symbol), the factor returns indexed by return_date (market,
    industries, styles) and each security's residual return indexed by (return_date, symbol),
    which a later risk model can use. Concatenate daily results on each axis-0 index.
    """
    exposures = estimate_style_exposures(
        adjusted_close,
        benchmark_close,
        cap,
        amount,
        industry,
        as_of=as_of,
        horizon=horizon,
        pb=pb,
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
    premiums, residuals = estimate_style_factor_returns(exposures, realized_returns, cap)
    date_index = pd.DatetimeIndex([return_date], name="date")
    loadings = pd.concat([exposures.rename_axis("symbol")], keys=date_index, names=["date"])
    factor_returns = premiums.to_frame().T.set_axis(date_index)
    residuals = pd.concat([residuals.rename_axis("symbol")], keys=date_index, names=["date"])
    return loadings, factor_returns, residuals
