"""Annualised risk ratios of a daily-return sample under one publication rule.

Fewer than ``MIN_ANNUAL_SAMPLES`` daily returns annualise nothing (a few days say little about a year).
Beyond that volatility is reported when computable; Sharpe/Sortino/Calmar need an annualised volatility
of at least ``MIN_ANNUAL_VOLATILITY`` (a near-constant series makes them astronomically large and
meaningless). Every value is ``(value, reason)``; ``reason`` is ``None`` for a value and a stable
code otherwise.
"""

import math

import pandas as pd

from .risk import calmar, sharpe, sortino, volatility

MIN_ANNUAL_VOLATILITY = 0.001
MIN_ANNUAL_SAMPLES = 20

INSUFFICIENT_SAMPLES = "insufficient_annualization_samples"
MISSING_PERIODS = "missing_registered_annualization_periods"
VOLATILITY_TOO_SMALL = "volatility_too_small"
NO_DOWNSIDE = "no_downside_returns"
UNDEFINED = "undefined_annualized_metric"


def annual_risk(samples, periods, *, ratios=("sharpe", "sortino", "calmar")):
    """Return ``{"volatility": (v, reason), "sharpe": ..., "sortino": ..., "calmar": ...}`` (only
    requested ratios)."""
    functions = {"sharpe": sharpe, "sortino": sortino, "calmar": calmar}
    unknown = set(ratios) - functions.keys()
    if unknown:
        raise ValueError(f"unknown ratios: {sorted(unknown)}")
    samples = list(samples)
    common = (
        INSUFFICIENT_SAMPLES
        if len(samples) < MIN_ANNUAL_SAMPLES
        else MISSING_PERIODS
        if isinstance(periods, bool) or not isinstance(periods, int) or periods <= 0
        else None
    )
    keys = ("volatility", *ratios)
    if common:
        return {key: (None, common) for key in keys}
    daily = pd.Series(samples, dtype=float)
    vol = float(volatility(daily, periods=periods))
    vol = vol if math.isfinite(vol) else None
    result = {"volatility": (vol, None if vol is not None else UNDEFINED)}
    small = vol is not None and vol < MIN_ANNUAL_VOLATILITY
    for key in ratios:
        if small:
            result[key] = (None, VOLATILITY_TOO_SMALL)
        elif key == "sortino" and not any(value < 0 for value in samples):
            result[key] = (None, NO_DOWNSIDE)
        else:
            value = float(functions[key](daily, periods=periods))
            result[key] = (value, None) if math.isfinite(value) else (None, UNDEFINED)
    return result
