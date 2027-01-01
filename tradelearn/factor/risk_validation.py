"""Out-of-sample validation of ``FactorRiskModel`` forecasts with bias statistics.

A forecast for session ``d`` uses only factor returns and residuals before ``d`` and the
exposures valid for ``d``. For a portfolio ``w`` the standardized return is
``z_d = w . r_d / sigma_d`` and the bias statistic over a rolling window is ``std(z)``;
a calibrated model gives values near one (above one: risk underestimated).
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

from tradelearn.factor.risk_estimation import estimate_risk_model
from tradelearn.factor.risk_model import FactorRiskModel


def rolling_model_builder(
    factor_returns: pd.DataFrame,
    residuals: pd.Series | pd.DataFrame,
    exposures: pd.DataFrame,
    cap: pd.DataFrame,
    *,
    horizon: str = "short",
    covariance: dict | None = None,
    specific: dict | None = None,
) -> Callable[[pd.Timestamp], FactorRiskModel]:
    """Return ``build(date)`` that estimates a model from history strictly before ``date``.

    ``exposures`` is indexed by ``(date, symbol)`` with the session the loadings apply to,
    ``cap`` is date by symbol. ``residuals`` is a ``(date, symbol)`` Series or date by symbol.
    """
    wide = residuals.unstack("symbol") if isinstance(residuals, pd.Series) else residuals
    wide = wide.sort_index()
    factors = factor_returns.sort_index()

    def build(date) -> FactorRiskModel:
        """Estimate the risk model from history strictly before ``date``."""
        date = pd.Timestamp(date)
        today = exposures.xs(date, level=0)
        history = wide.loc[wide.index < date]
        return estimate_risk_model(
            factors.loc[factors.index < date],
            history,
            today.dropna(how="all"),
            cap.loc[date],
            horizon=horizon,
            covariance=covariance,
            specific=specific,
        )

    return build


def random_portfolios(
    eligible: pd.DataFrame,
    *,
    count: int = 20,
    names: int = 50,
    seed: int = 0,
    benchmark: pd.DataFrame | None = None,
) -> dict[str, pd.DataFrame]:
    """Equal-weight random portfolios as date by symbol weight frames.

    Each portfolio owns a fixed random ranking of the symbols and holds the ``names``
    best-ranked ones eligible on each date (``eligible``: boolean date by symbol), so
    membership only changes when a holding becomes ineligible. With ``benchmark``
    (date by symbol weights) the frames are active weights, portfolio minus benchmark.
    """
    rng = np.random.default_rng(seed)
    flags = eligible.fillna(False).to_numpy(dtype=bool)
    result = {}
    for k in range(count):
        order = rng.permutation(eligible.shape[1])
        weights = np.zeros(flags.shape)
        for row in range(len(flags)):
            picked = order[flags[row, order]][:names]
            weights[row, picked] = 1.0 / max(len(picked), 1)
        frame = pd.DataFrame(weights, index=eligible.index, columns=eligible.columns)
        if benchmark is not None:
            frame = frame - benchmark.reindex_like(frame).fillna(0.0)
        result[f"random_{k:02d}"] = frame
    return result


def forecast_table(
    build_model: Callable[[pd.Timestamp], FactorRiskModel],
    asset_returns: pd.DataFrame,
    portfolios: dict[str, pd.DataFrame],
    dates,
    factor_returns: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Forecast daily volatility and realized return per portfolio and date.

    ``asset_returns`` is date by symbol, same-session returns. The weights of each portfolio on
    ``date`` are held through that session; symbols without a return contribute zero. Returns
    columns ``date, portfolio, forecast, realized, z``.

    With ``factor_returns`` (date by factor, same session) the table also splits the standardized
    return into ``z_factor`` (factor part over factor volatility) and ``z_specific`` (the rest
    over specific volatility), which shows whether a bias comes from common or specific risk.
    """
    rows = []
    split = factor_returns is not None
    for date in pd.DatetimeIndex(dates):
        model = build_model(date)
        returns = asset_returns.loc[date].fillna(0.0)
        for name, frame in portfolios.items():
            w = frame.loc[date]
            w = w[w != 0.0].dropna()
            if w.empty:
                continue
            sigma = model.portfolio_risk(w)
            realized = float((w * returns.reindex(w.index).fillna(0.0)).sum())
            row = (date, name, sigma, realized, realized / sigma if sigma > 0 else np.nan)
            if split:
                row += _split_z(model, w, realized, factor_returns.loc[date])
            rows.append(row)
    columns = ["date", "portfolio", "forecast", "realized", "z"]
    return pd.DataFrame(rows, columns=columns + (["z_factor", "z_specific"] if split else []))


def _split_z(model: FactorRiskModel, w: pd.Series, realized: float, factors: pd.Series):
    """Standardized factor and specific parts of one portfolio return."""
    cov = model.factor_cov
    x = model.portfolio_exposure(w).reindex(cov.index).fillna(0.0)
    factor_var = float(x.to_numpy() @ cov.to_numpy() @ x.to_numpy())
    specific_var = model.portfolio_variance(w) - factor_var
    factor_part = float((x * factors.reindex(cov.index).fillna(0.0)).sum())
    z_factor = factor_part / np.sqrt(factor_var) if factor_var > 0 else np.nan
    specific = (realized - factor_part) / np.sqrt(specific_var) if specific_var > 0 else np.nan
    return z_factor, specific


def bias_statistics(
    table: pd.DataFrame, window: int = 252, *, robust: bool = False, column: str = "z"
) -> pd.DataFrame:
    """Rolling bias statistic (std of ``z``, ddof 1) per portfolio, date by portfolio.

    ``robust`` uses the interquartile range over 1.349 instead, which a few tail days cannot
    dominate; the gap between the two shows how much of a bias is tail events. ``column`` picks
    ``z``, ``z_factor`` or ``z_specific``. Values only appear once ``window`` forecasts are in
    the window.
    """
    z = table.pivot(index="date", columns="portfolio", values=column).sort_index()
    rolling = z.rolling(window, min_periods=window)
    if robust:
        return (rolling.quantile(0.75) - rolling.quantile(0.25)) / 1.349
    return rolling.std(ddof=1)


def largest_deviations(table: pd.DataFrame, count: int = 5, column: str = "z") -> pd.DataFrame:
    """The ``count`` forecasts with the largest ``|column|``, most extreme first."""
    order = table[column].abs().sort_values(ascending=False).index[:count]
    return table.loc[order]


def bias_summary(
    table: pd.DataFrame, window: int = 252, *, robust: bool = False, column: str = "z"
) -> pd.Series:
    """Distribution of rolling bias statistics across portfolios and windows.

    ``within_ci`` is the share of values inside the approximate 95% interval of a
    calibrated model, ``1 +- 1.96 / sqrt(2 * window)``.
    """
    bias = bias_statistics(table, window, robust=robust, column=column).stack().dropna()
    if bias.empty:
        raise ValueError("fewer forecasts than the rolling window")
    half = 1.96 / np.sqrt(2 * window)
    summary = bias.describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95])
    summary["within_ci"] = float(((bias - 1.0).abs() <= half).mean())
    summary["ci_half_width"] = half
    summary["share_above_1"] = float((bias > 1.0).mean())
    return summary


def predicted_vs_realized(table: pd.DataFrame, block: int = 21) -> pd.DataFrame:
    """Predicted vs realized daily volatility per portfolio over consecutive blocks.

    Per block of ``block`` forecast dates: the mean forecast volatility and the realized
    root-mean-square return (zero-mean, as the model is). Columns ``predicted, realized, ratio``
    indexed by ``(portfolio, block_end)``.
    """
    pieces = []
    for name, group in table.sort_values("date").groupby("portfolio"):
        group = group.reset_index(drop=True)
        block_id = group.index // block
        full = group.groupby(block_id)["date"].transform("size") == block
        grouped = group[full].groupby(block_id[full])
        frame = pd.DataFrame(
            {
                "predicted": grouped["forecast"].mean(),
                "realized": grouped["realized"].apply(lambda r: float(np.sqrt(np.mean(r**2)))),
                "block_end": grouped["date"].last(),
            }
        )
        frame["portfolio"] = name
        pieces.append(frame)
    result = pd.concat(pieces).set_index(["portfolio", "block_end"])
    result["ratio"] = result["realized"] / result["predicted"]
    return result
