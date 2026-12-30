"""Portfolio and factor metrics, loaded only when their API is requested.

Scalar cash-flow arithmetic uses only the standard library; vector metrics
retain their normal NumPy/pandas requirements when explicitly imported.
"""

from importlib import import_module

__all__ = [
    "annual_risk",
    "qualified_return_day",
    "pnl_totals",
    "win_rate_from_counts",
    "daily_win_rate",
    "payoff_ratio_from_totals",
    "profit_factor_from_totals",
    "quantile_exact",
    "brinson_daily",
    "brinson_daily_by_group",
    "carino_coefficient",
    "carino_link",
    "cash_flow_return",
    "alpha",
    "annual_return",
    "autocorrelation",
    "avg_loss",
    "avg_win",
    "beta",
    "calmar",
    "cum_returns",
    "cvar",
    "downside_risk",
    "drawdown_series",
    "excess_returns",
    "expectancy",
    "factor_returns",
    "ic",
    "ic_ir",
    "information_ratio",
    "log_to_simple",
    "max_consecutive_losses",
    "max_consecutive_wins",
    "max_drawdown",
    "omega",
    "profit_factor",
    "quantile_turnover",
    "quantile_returns",
    "rank_ic",
    "sharpe",
    "simple_returns",
    "sortino",
    "tail_ratio",
    "turnover",
    "var",
    "volatility",
    "win_rate",
    "sharpe_se",
    "hac_mean_se",
    "paired_sharpe_diff",
    "probabilistic_sharpe",
    "deflated_sharpe",
    "minimum_track_record_length",
]

_MODULES = {
    "annual_risk": "annualized",
    "pnl_totals": "exact",
    "qualified_return_day": "exact",
    "win_rate_from_counts": "exact",
    "daily_win_rate": "exact",
    "payoff_ratio_from_totals": "exact",
    "profit_factor_from_totals": "exact",
    "quantile_exact": "exact",
    "brinson_daily": "attribution",
    "brinson_daily_by_group": "attribution",
    "carino_coefficient": "attribution",
    "carino_link": "attribution",
    "cash_flow_return": "cash_flows",
    "autocorrelation": "factor",
    "factor_returns": "factor",
    "ic": "factor",
    "ic_ir": "factor",
    "quantile_returns": "factor",
    "quantile_turnover": "factor",
    "rank_ic": "factor",
    "turnover": "factor",
    "annual_return": "returns",
    "cum_returns": "returns",
    "excess_returns": "returns",
    "log_to_simple": "returns",
    "simple_returns": "returns",
    "alpha": "risk",
    "beta": "risk",
    "calmar": "risk",
    "cvar": "risk",
    "downside_risk": "risk",
    "drawdown_series": "risk",
    "information_ratio": "risk",
    "max_drawdown": "risk",
    "omega": "risk",
    "sharpe_se": "sharpe_inference",
    "hac_mean_se": "sharpe_inference",
    "paired_sharpe_diff": "sharpe_inference",
    "probabilistic_sharpe": "sharpe_inference",
    "deflated_sharpe": "sharpe_inference",
    "minimum_track_record_length": "sharpe_inference",
    "sharpe": "risk",
    "sortino": "risk",
    "tail_ratio": "risk",
    "var": "risk",
    "volatility": "risk",
    "avg_loss": "trade",
    "avg_win": "trade",
    "expectancy": "trade",
    "max_consecutive_losses": "trade",
    "max_consecutive_wins": "trade",
    "profit_factor": "trade",
    "win_rate": "trade",
}


def __getattr__(name):
    module = _MODULES.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f"{__name__}.{module}"), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
