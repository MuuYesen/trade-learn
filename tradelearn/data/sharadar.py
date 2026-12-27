"""Sharadar (api.sharadar.com) US reference-data adapter: SPY adjusted closes, SEP daily bars, ticker sectors.

Implements the subset of ``ReferenceDataProvider`` the subscription supports. Index constituent weights and
valuation/liquidity observations are not part of the Prices bundle and raise ``ReferenceDataUnavailableError``
instead of returning approximations. The API key is held in memory only and never appears in errors.
"""

from __future__ import annotations

import io

import pandas as pd

from tradelearn.data.bars import normalize_bars
from tradelearn.data.providers import ReferenceDataUnavailableError

_COLUMNS = ["open", "high", "low", "close", "volume", "closeadj"]


class SharadarProvider:
    """Daily US prices and sectors from Sharadar. Adjustment follows ``closeadj`` (splits and dividends)."""

    ENDPOINT = "https://api.sharadar.com/v1.0/data"
    ROW_LIMIT = 20000

    def __init__(self, api_key=None, transport=None, *, cache=None):
        self._key = api_key
        self._transport = transport or self._request
        self._cache = cache

    def _request(self, route, params):
        if not self._key:
            raise ValueError("Sharadar api_key is required")
        import requests

        try:
            response = requests.get(f"{self.ENDPOINT}/{route}", headers={"x-api-key": self._key},
                                    params={"format": "csv", "limit": self.ROW_LIMIT, **params}, timeout=60)
        except Exception as exc:
            raise ConnectionError(f"Sharadar request failed: {type(exc).__name__}") from None
        if response.status_code != 200:
            raise ConnectionError(f"Sharadar {route} answered HTTP {response.status_code}")
        return pd.read_csv(io.BytesIO(response.content), dtype=str, keep_default_na=False, na_values=[""])

    @staticmethod
    def _date(value):
        date = pd.Timestamp(value)
        if pd.isna(date):
            raise ValueError("Invalid Sharadar date")
        return (date.tz_convert("UTC").tz_localize(None) if date.tzinfo else date).normalize()

    def _prices(self, route, symbol, start, end):
        start, end = self._date(start), self._date(end)
        if start > end:
            raise ValueError("Sharadar range must be ordered")
        ticker = str(symbol).strip().upper()
        frame = self._transport(route, {"ticker": ticker, "date.gte": start.strftime("%Y-%m-%d"),
                                        "date.lte": end.strftime("%Y-%m-%d")})
        if len(frame) >= self.ROW_LIMIT:
            raise ValueError("Sharadar result may be truncated; request a shorter range")
        if frame.empty:
            raise ValueError(f"Sharadar returned no rows for {ticker}")
        if not frame["ticker"].eq(ticker).all():
            raise ValueError("Sharadar returned an unexpected symbol")
        dates = pd.to_datetime(frame["date"], format="%Y-%m-%d")
        if dates.duplicated().any() or ((dates < start) | (dates > end)).any():
            raise ValueError("Sharadar returned duplicate or out-of-range dates")
        numbers = frame[_COLUMNS].apply(pd.to_numeric, errors="coerce")
        if numbers.isna().any().any() or (numbers[["close", "closeadj"]] <= 0).any().any():
            raise ValueError("Sharadar price rows must be finite and positive")
        numbers.index = pd.DatetimeIndex(dates, name="date")
        return numbers.sort_index(), ticker

    def index_daily_close(self, index, start, end):
        """Adjusted close (dividends reinvested) of the benchmark fund, e.g. SPY, by session date."""
        numbers, _ = self._prices("funds", index, start, end)
        return numbers["closeadj"]

    def security_daily(self, symbol, start, end, *, adjust="none"):
        """Daily Bars. ``none``: Sharadar split-adjusted prices; ``post``: OHLC scaled by closeadj/close."""
        if adjust not in ("none", "post"):
            raise ValueError("Unsupported Sharadar adjustment")
        numbers, ticker = self._prices("stocks", symbol, start, end)
        ratio = numbers["closeadj"] / numbers["close"] if adjust == "post" else 1.0
        raw = pd.DataFrame({
            "timestamp": numbers.index, "symbol": ticker,
            "open": numbers["open"] * ratio, "high": numbers["high"] * ratio, "low": numbers["low"] * ratio,
            "close": numbers["closeadj"] if adjust == "post" else numbers["close"],
            "volume": numbers["volume"],
        })
        bars = normalize_bars(raw, market="US", freq="1d", engine="sharadar", source=self.ENDPOINT, adjust=adjust)
        bars.attrs.update(adjustment_anchor="none", volume_unit="shares", amount_unit="USD")
        return bars

    def security_industry(self, symbol, as_of):
        """Sharadar sector (current reference snapshot, not point-in-time), or None when absent."""
        ticker = str(symbol).strip().upper()
        frame = self._transport("tickers", {"ticker": ticker})
        rows = frame[frame["ticker"].eq(ticker) & frame["table"].eq("stocks")] if not frame.empty else frame
        sectors = rows["sector"].dropna().unique() if not rows.empty else []
        if len(sectors) > 1:
            raise ValueError("Conflicting Sharadar sectors")
        return {"l1_code": sectors[0], "l1_name": sectors[0]} if len(sectors) else None

    def index_weights(self, index, start, end):
        raise ReferenceDataUnavailableError("US", "index constituent weights")

    def daily_basic(self, symbol, start, end):
        raise ReferenceDataUnavailableError("US", "daily valuation and liquidity (marketcap, pb, turnover)")
