"""Replay the risk-model estimator on a Sharadar-style daily export and print a report.

Usage: python scripts/risk_model_replay.py WORKDIR STOCKS_CSV FUNDS_CSV TICKERS_CSV SP500_CSV \
           SPY_WEIGHTS_PARQUET HOLDINGS_PARQUET

Inputs are private exports (not redistributed). Universe = current index members (survivorship
bias: documented in the report). Style inputs come from ``tradelearn.factor.estimation``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from tradelearn.factor import (
    bias_summary,
    forecast_table,
    largest_deviations,
    predicted_vs_realized,
    random_portfolios,
    rolling_model_builder,
)
from tradelearn.factor.estimation import approximate_market_cap, estimate_style_model

WARMUP = {"short": 61, "long": 253}


def load(stocks, funds, tickers, sp500, weights_path):
    members = pd.read_csv(sp500)
    current = set(members.loc[members.action == "current", "ticker"])
    frames = []
    for chunk in pd.read_csv(
        stocks, usecols=["ticker", "date", "closeadj", "closeunadj", "volume"], chunksize=2_000_000
    ):
        frames.append(chunk[chunk.ticker.isin(current)])
    px = pd.concat(frames)
    px["date"] = pd.to_datetime(px["date"])
    close = px.pivot(index="date", columns="ticker", values="closeadj").sort_index()
    amount = (px.assign(a=px.closeunadj * px.volume)).pivot(
        index="date", columns="ticker", values="a"
    )
    spy = pd.concat(
        c[c.ticker == "SPY"]
        for c in pd.read_csv(funds, usecols=["ticker", "date", "closeadj"], chunksize=2_000_000)
    )
    spy = spy.assign(date=pd.to_datetime(spy.date)).set_index("date")["closeadj"].sort_index()
    info = pd.read_csv(tickers, usecols=["table", "ticker", "sector"])
    info = info[info.table == "SEP"] if (info.table == "SEP").any() else info
    sector = info.drop_duplicates("ticker").set_index("ticker")["sector"]
    weights = pd.read_parquet(weights_path).set_index("symbol")["weight"].astype(float)
    weights = weights[weights > 0]
    keep = [s for s in close.columns if s in weights.index and s in sector.index]
    close = close[keep].dropna(how="all")
    close = close.loc[close.index.isin(spy.index)]
    spy = spy.reindex(close.index)
    return (
        close,
        amount.reindex(index=close.index, columns=keep),
        spy,
        sector.reindex(keep),
        weights.reindex(keep),
    )


def build_panels(work: Path, horizon, close, amount, spy, sector, weights):
    """Daily style-model outputs (cached as parquet in ``work``)."""
    cap = approximate_market_cap(close, weights, close.index[-1])
    base = work / f"panels_{horizon}"
    if base.exists():
        read = lambda n: pd.read_parquet(base / f"{n}.parquet")  # noqa: E731
        return cap, read("loadings"), read("factors"), read("residuals")["residual"]
    loadings, factors, residuals = [], [], []
    dates = close.index
    for i in range(WARMUP[horizon], len(dates)):
        load_, fac, res = estimate_style_model(
            close,
            spy,
            cap.loc[dates[i - 1]],
            amount,
            sector,
            as_of=dates[i - 1],
            return_date=dates[i],
            horizon=horizon,
        )
        loadings.append(load_)
        factors.append(fac)
        residuals.append(res)
    loadings, factors, residuals = pd.concat(loadings), pd.concat(factors), pd.concat(residuals)
    base.mkdir()
    loadings.to_parquet(base / "loadings.parquet")
    factors.to_parquet(base / "factors.parquet")
    residuals.rename("residual").to_frame().to_parquet(base / "residuals.parquet")
    return cap, loadings, factors, residuals


def main(argv):
    work = Path(argv[0])
    close, amount, spy, sector, weights = load(*argv[1:6])
    holdings = pd.read_parquet(argv[6])
    returns = close.pct_change(fill_method=None)
    report = {
        "sessions": [str(close.index[0].date()), str(close.index[-1].date())],
        "symbols": close.shape[1],
    }
    for horizon in ("short", "long"):
        cap, loadings, factors, residuals = build_panels(
            work, horizon, close, amount.loc[close.index], spy, sector, weights
        )
        window = 150
        dates_all = factors.index
        first = dates_all[
            WARMUP[horizon] + 40
        ]  # >= 100 sessions of factor history before first forecast
        dates = dates_all[dates_all >= first][::3]
        caps = cap.shift(1).reindex(dates_all)
        bench = caps.div(caps.sum(axis=1), axis=0)
        eligible = (
            loadings.notna()
            .all(axis=1)
            .unstack("symbol")
            .reindex(index=dates_all, columns=close.columns)
            .fillna(False)
        )
        panel = loadings
        build = rolling_model_builder(factors, residuals, panel, caps, horizon=horizon)
        random_active = random_portfolios(eligible, count=20, names=50, seed=1, benchmark=bench)
        random_long = random_portfolios(eligible, count=20, names=50, seed=2)
        given = holdings.assign(signal_date=pd.to_datetime(holdings.signal_date)).pivot(
            index="signal_date", columns="symbol", values="weight"
        )
        given = (
            given.reindex(dates_all, method="ffill")
            .fillna(0.0)
            .reindex(columns=close.columns)
            .fillna(0.0)
        )
        given_active = given - bench.fillna(0.0)
        given_active = given_active.loc[given.index >= holdings.signal_date.min()]
        res = {}
        for label, pf, d in (
            ("random_active", random_active, dates),
            ("random_long_only", random_long, dates),
            (
                "sp500_strategy_active",
                {"strategy": given_active},
                dates[dates >= given_active.index[0]],
            ),
        ):
            table = forecast_table(build, returns, pf, d, factor_returns=factors)
            win = window if label != "sp500_strategy_active" else 100
            res[label] = {
                "forecasts": int(len(table)),
                "bias": bias_summary(table, win).round(4).to_dict(),
                "bias_robust": bias_summary(table, win, robust=True).round(4).to_dict(),
                "bias_factor": bias_summary(table, win, column="z_factor").round(4).to_dict(),
                "bias_specific": bias_summary(table, win, column="z_specific").round(4).to_dict(),
                "blocks_ratio_median": float(predicted_vs_realized(table, 21)["ratio"].median()),
            }
            if label == "sp500_strategy_active":
                blocks = predicted_vs_realized(table, 21)
                blocks.to_csv(work / f"strategy_blocks_{horizon}.csv")
                res[label]["annualized_predicted_te"] = float(
                    blocks["predicted"].mean() * np.sqrt(252)
                )
                res[label]["annualized_realized_te"] = float(
                    np.sqrt((blocks["realized"] ** 2).mean()) * np.sqrt(252)
                )
            if label == "sp500_strategy_active":
                top = largest_deviations(table, 3)
                res[label]["z_without_3_largest"] = float(table.drop(top.index)["z"].std())
                res[label]["largest_days"] = [str(x.date()) for x in top["date"]]
                res[label]["by_year_z"] = {
                    str(y): float(g["z"].std()) for y, g in table.groupby(table["date"].dt.year)
                }
            table.to_parquet(work / f"table_{label}_{horizon}.parquet")
        report[horizon] = res
    (work / "report.json").write_text(json.dumps(report, indent=1, default=float))
    print(json.dumps(report, indent=1, default=float))


if __name__ == "__main__":
    main(sys.argv[1:])
