"""Daily crowd mood as an extra data feed line.

The mood is the AssetFeed Sentiment Index of one asset: 0 (very bearish) to 100
(very bullish), one value per UTC day. A day with too few posts to tell has no
value; it stays NaN here and the strategy changes nothing on that day.

The script needs a key in ASSETFEED_API_KEY (https://assetfeed.com/market-data/api?utm_source=github&utm_medium=pr&utm_campaign=integrations&utm_content=trade-learn)
and takes daily prices from TradingViewProvider::

    pip install "trade-learn[research]"
    python examples/engine/13_crowd_mood_feed.py --symbol BINANCE:BTCUSDT \
        --asset-class crypto --identifier bitcoin

It reads 7 days of mood by default; ``--days`` asks for a longer period (how far back
you can go depends on the account).

It shows how to feed a new input into a strategy. It is not a trading signal.
"""

from __future__ import annotations

import argparse
import json
import os
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd

import tradelearn.engine as bt

CHART_URL = "https://api.assetfeed.com/api/v2/get_chart_data"
ALLOWED_DAYS = (3, 7, 14, 30, 90, 180, 365)


def explain(error: HTTPError, identifier: str) -> str:
    """Say why the request was turned down, from the status and the error code."""
    try:
        detail = json.load(error)["error"]
        code = detail["code"] if isinstance(detail, dict) else detail
    except (ValueError, KeyError, TypeError):
        code = None
    if error.code == 401 or code == "too_many_invalid_keys":
        reason = "AssetFeed did not accept the key (ASSETFEED_API_KEY)"
    elif code == "rate_limited":
        reason = "Too many AssetFeed requests at once. Wait a minute"
    elif error.code == 429:
        reason = "This AssetFeed key has no requests left for now"
    elif code == "tier_restricted":
        reason = "This key cannot load that many days. Use --days 7"
    elif error.code == 403:
        reason = "AssetFeed did not allow this account to load data"
    elif error.code == 422:
        reason = f"AssetFeed has no mood data for {identifier}"
    else:
        reason = "AssetFeed answered"
    return f"{reason} (HTTP {error.code})"


def fetch_mood(asset_class: str, identifier: str, api_key: str, days: int = 7) -> pd.Series:
    """Return the daily mood of one asset, indexed by UTC day."""
    query = urlencode(
        {"class": asset_class, "identifier": identifier, "kind": "index", "days": days}
    )
    request = Request(
        f"{CHART_URL}?{query}",
        headers={"Authorization": f"Bearer {api_key}", "User-Agent": "trade-learn-example"},
    )
    try:
        with urlopen(request, timeout=30) as response:
            points = json.load(response)["data"]["series"]
    except HTTPError as error:
        raise SystemExit(explain(error, identifier)) from None
    return pd.Series(
        [point["value"] for point in points],
        index=pd.to_datetime([point["date"] for point in points], utc=True),
        dtype="float64",
        name="mood",
    )


def add_mood(bars: pd.DataFrame, mood: pd.Series, lag_days: int = 2) -> pd.DataFrame:
    """Add a "mood" column holding the value from ``lag_days`` days before each bar.

    A day's value is known only after the day is over, and it can arrive up to two
    days late. The default lag keeps the backtest from reading it too early.
    """
    if lag_days < 1:
        raise ValueError("lag_days must be at least 1")
    stamps = pd.DatetimeIndex(bars.index)
    stamps = stamps.tz_localize("UTC") if stamps.tz is None else stamps.tz_convert("UTC")
    wanted = stamps.normalize() - pd.Timedelta(days=lag_days)
    return bars.assign(mood=mood.reindex(wanted).to_numpy())


class MoodData(bt.feeds.PandasData):
    """PandasData with one more line, ``self.data.mood``."""

    lines = ("mood",)
    params = (("mood", -1),)


class CrowdMoodStrategy(bt.Strategy):
    """Buy a rising close while the mood is at least neutral, leave when it is not."""

    params = (("mood_floor", 50.0), ("size", 1))

    def next(self) -> None:
        mood = self.data.mood[0]
        if mood != mood:  # NaN: no mood value for this bar
            return
        if self.position:
            if mood < self.p.mood_floor:
                self.close()
        elif (
            len(self.data) > 1
            and mood >= self.p.mood_floor
            and self.data.close[0] > self.data.close[-1]
        ):
            self.buy(size=self.p.size)


def run_backtest(bars: pd.DataFrame, cash: float = 100_000.0, size: float = 1):
    """Run the strategy on bars that already have a "mood" column."""
    cerebro = bt.Cerebro()
    cerebro.broker.setcash(cash)
    cerebro.adddata(MoodData(dataname=bars))
    cerebro.addstrategy(CrowdMoodStrategy, size=size)
    [strategy] = cerebro.run()
    return strategy


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Backtest with daily crowd mood as a data line.")
    parser.add_argument("--symbol", default="BINANCE:BTCUSDT", help="TradingView EXCHANGE:SYMBOL")
    parser.add_argument(
        "--asset-class",
        default="crypto",
        choices=["crypto", "stock", "etf", "forex", "commodity"],
    )
    parser.add_argument("--identifier", default="bitcoin", help="e.g. bitcoin, AAPL, EUR-USD")
    parser.add_argument(
        "--days", type=int, default=7, choices=ALLOWED_DAYS, help="days of mood to request"
    )
    parser.add_argument("--size", type=float, default=0.01, help="order size in units of the asset")
    args = parser.parse_args(argv)

    api_key = os.environ.get("ASSETFEED_API_KEY")
    if not api_key:
        raise SystemExit("Set ASSETFEED_API_KEY first.")
    mood = fetch_mood(args.asset_class, args.identifier, api_key, days=args.days)
    if mood.isna().all():
        raise SystemExit(f"No mood values for {args.identifier} in the last {args.days} days.")

    from tradelearn.data import TradingViewProvider

    prices = (
        TradingViewProvider(n_bars=max(30, args.days + 5))
        .history_ohlc(args.symbol)
        .droplevel("symbol")
    )
    bars = add_mood(prices, mood)
    if bars["mood"].isna().all():
        raise SystemExit("The price bars and the mood values have no days in common.")
    # Start where the mood starts: earlier bars have nothing to show.
    bars = bars.loc[bars["mood"].first_valid_index() :]

    strategy = run_backtest(bars, size=args.size)
    print(bars[["close", "mood"]].to_string())
    print(f"Bars with a mood value: {bars['mood'].count()} of {len(bars)}")
    print(f"Final value: {strategy.stats.summary['final_value']:.2f}")


if __name__ == "__main__":
    main()
