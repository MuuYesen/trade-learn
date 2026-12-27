"""Sharadar (api.sharadar.com) US reference-data adapter: SPY adjusted closes, SEP daily bars, ticker sectors.

Implements ``ReferenceDataProvider`` for US: SPY adjusted closes, SEP bars, ticker sectors, S&P 500 members
weighted by ``marketcap`` (approximation of the float-adjusted index) and ``daily`` valuation/liquidity. The API key is held in memory only and never appears in errors.
"""

from __future__ import annotations

import io
import re

import pandas as pd

from tradelearn.data.bars import normalize_bars

_COLUMNS = ["open", "high", "low", "close", "volume", "closeadj"]


class SharadarProvider:
    """Daily US prices and sectors from Sharadar. Adjustment follows ``closeadj`` (splits and dividends)."""

    ENDPOINT = "https://api.sharadar.com/v1.0/data"
    ROW_LIMIT = 20000

    def __init__(self, api_key=None, transport=None, *, cache=None):
        self._key = api_key
        self._transport = transport or self._request
        self._cache = cache
        self._loaded = {}  # route -> (start, end, tickers, frame) from prefetch()
        self._sectors = None
        self._sp500 = None

    def _request(self, route, params):
        if not self._key:
            raise ValueError("Sharadar api_key is required")
        import requests

        try:
            response = requests.get(
                f"{self.ENDPOINT}/{route}",
                headers={"x-api-key": self._key},
                params={"format": "csv", "limit": self.ROW_LIMIT, **params},
                timeout=60,
            )
        except Exception as exc:
            raise ConnectionError(f"Sharadar request failed: {type(exc).__name__}") from None
        if response.status_code != 200:
            raise ConnectionError(f"Sharadar {route} answered HTTP {response.status_code}")
        return pd.read_csv(
            io.BytesIO(response.content), dtype=str, keep_default_na=False, na_values=[""]
        )

    @staticmethod
    def _date(value):
        date = pd.Timestamp(value)
        if pd.isna(date):
            raise ValueError("Invalid Sharadar date")
        return (date.tz_convert("UTC").tz_localize(None) if date.tzinfo else date).normalize()

    BATCH_TICKERS = 30
    BATCH_CHARS = 190

    def prefetch(self, symbols, start, end):
        """Load daily prices, valuations and sectors of many tickers in a few batched requests.

        Later per-ticker reads inside [start, end] are served from memory; a batch that reaches the row limit
        raises instead of silently truncating.
        """
        start, end = self._date(start), self._date(end)
        tickers = sorted({self._ticker(symbol) for symbol in symbols})
        batches, current = [], []
        for ticker in tickers:  # API limit: at most 30 tickers and 200 characters per request
            if current and (
                len(current) >= self.BATCH_TICKERS
                or len(",".join([*current, ticker])) > self.BATCH_CHARS
            ):
                batches.append(current)
                current = []
            current.append(ticker)
        if current:
            batches.append(current)
        for route in ("stocks", "daily"):
            frames = []
            for batch in batches:
                params = {
                    "ticker": ",".join(batch),
                    "date.gte": start.strftime("%Y-%m-%d"),
                    "date.lte": end.strftime("%Y-%m-%d"),
                }
                frame = self._transport(route, params)
                if len(frame) >= self.ROW_LIMIT:
                    raise ValueError("Sharadar batch may be truncated; use a smaller batch or range")
                frames.append(frame)
            frame = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
            self._loaded[route] = (start, end, frozenset(tickers), frame)
        sectors = [self._transport("tickers", {"ticker": ",".join(batch)}) for batch in batches]
        self._sectors = pd.concat(sectors, ignore_index=True) if sectors else pd.DataFrame()

    def _rows(self, route, ticker, start, end):
        """Raw rows of one ticker: from prefetch() when it covers the request, else one request."""
        loaded = self._loaded.get(route)
        if loaded and loaded[0] <= start and end <= loaded[1] and ticker in loaded[2]:
            frame = loaded[3]
            if frame.empty:
                return frame
            dates = pd.to_datetime(frame["date"], format="%Y-%m-%d")
            return frame[frame["ticker"].eq(ticker) & (dates >= start) & (dates <= end)]
        frame = self._transport(
            route,
            {
                "ticker": ticker,
                "date.gte": start.strftime("%Y-%m-%d"),
                "date.lte": end.strftime("%Y-%m-%d"),
            },
        )
        if len(frame) >= self.ROW_LIMIT:
            raise ValueError("Sharadar result may be truncated; request a shorter range")
        return frame

    def _prices(self, route, symbol, start, end):
        start, end = self._date(start), self._date(end)
        if start > end:
            raise ValueError("Sharadar range must be ordered")
        ticker = str(symbol).strip().upper()
        frame = self._rows(route, ticker, start, end)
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
        raw = pd.DataFrame(
            {
                "timestamp": numbers.index,
                "symbol": ticker,
                "open": numbers["open"] * ratio,
                "high": numbers["high"] * ratio,
                "low": numbers["low"] * ratio,
                "close": numbers["closeadj"] if adjust == "post" else numbers["close"],
                "volume": numbers["volume"],
                "amount": numbers["volume"] * numbers["close"],
            }
        )
        bars = normalize_bars(
            raw, market="US", freq="1d", engine="sharadar", source=self.ENDPOINT, adjust=adjust
        )
        bars.attrs.update(adjustment_anchor="none", volume_unit="shares", amount_unit="USD")
        return bars

    def security_industry(self, symbol, as_of):
        """Sharadar sector (current reference snapshot, not point-in-time), or None when absent."""
        ticker = str(symbol).strip().upper()
        frame = (
            self._sectors
            if self._sectors is not None and ticker in self._loaded.get("stocks", (0, 0, ()))[2]
            else self._transport("tickers", {"ticker": ticker})
        )
        rows = (
            frame[frame["ticker"].eq(ticker) & frame["table"].eq("stocks")]
            if not frame.empty
            else frame
        )
        sectors = rows["sector"].dropna().unique() if not rows.empty else []
        if len(sectors) > 1:
            raise ValueError("Conflicting Sharadar sectors")
        return {"l1_code": sectors[0], "l1_name": sectors[0]} if len(sectors) else None

    @staticmethod
    def _ticker(value):
        return re.sub(r"[\s/_-]+", ".", str(value).strip().upper())

    def _membership(self):
        """(current set, [(date, ticker, +1 added / -1 removed)] newest first) from the SP500 table."""
        if self._sp500 is None:
            self._sp500 = self._transport("sp500", {})
        frame = self._sp500
        if frame.empty:
            raise ValueError("Sharadar SP500 table is empty")
        action = frame["action"].str.strip().str.lower()
        if set(action) - {"current", "added", "removed", "historical"}:
            raise ValueError("Unknown Sharadar SP500 action")
        ticker = frame["ticker"].map(self._ticker)
        current = frozenset(ticker[action == "current"])
        if not current:
            raise ValueError("Sharadar SP500 has no current members")
        net = {}
        for day, kind, name in zip(
            frame["date"][action.isin(("added", "removed"))],
            action[action.isin(("added", "removed"))],
            ticker[action.isin(("added", "removed"))],
        ):
            key = (pd.Timestamp(day).strftime("%Y-%m-%d"), name)
            net[key] = net.get(key, 0) + (1 if kind == "added" else -1)
        return current, sorted(((d, n, v) for (d, n), v in net.items() if v), reverse=True)

    def members_on(self, day):
        """S&P 500 members in force on ``day`` (events dated D are in force on D)."""
        current, events = self._membership()
        wanted = self._date(day).strftime("%Y-%m-%d")
        members = set(current)
        for date, name, change in events:
            if date <= wanted:
                break
            members.discard(name) if change > 0 else members.add(name)  # undo the later event
        return members

    def _snapshot_dates(self, start, end):
        """Last session with published daily values in each month of the range, with that day's rows."""
        out = []
        for month in pd.period_range(start, end, freq="M"):
            day = min(end, month.end_time.normalize())
            for _ in range(7):
                if day < max(start, month.start_time.normalize()):
                    break
                if day.weekday() < 5:
                    frame = self._transport("daily", {"date": day.strftime("%Y-%m-%d")})
                    if len(frame) >= self.ROW_LIMIT:
                        raise ValueError("Sharadar daily result may be truncated")
                    if not frame.empty:
                        out.append((day, frame))
                        break
                day -= pd.Timedelta(days=1)
        return out

    def index_weights(self, index, start, end):
        """Month-end snapshots of S&P 500 members weighted by Sharadar ``marketcap`` (not float-adjusted)."""
        start, end = self._date(start), self._date(end)
        rows = []
        for day, frame in self._snapshot_dates(start, end):
            members = self.members_on(day)
            frame = frame[frame["ticker"].map(self._ticker).isin(members)].copy()
            frame["symbol"] = frame["ticker"].map(self._ticker)
            cap = pd.to_numeric(frame["marketcap"], errors="coerce")
            ok = cap.notna() & (cap > 0)
            if not ok.any() or frame["symbol"][ok].duplicated().any():
                raise ValueError("Sharadar marketcap missing or duplicated for index members")
            weight = cap[ok] / cap[ok].sum()
            rows.append(
                pd.DataFrame({"date": day, "symbol": frame["symbol"][ok], "weight": weight})
            )
        if not rows:
            return pd.DataFrame(columns=["date", "symbol", "weight"])
        return pd.concat(rows).sort_values(["date", "symbol"], ignore_index=True)

    def daily_basic(self, symbol, start, end):
        """``pb``, ``total_mv`` (USD) and ``turnover_rate`` (% of shares; shares = marketcap / close) by date."""
        start, end = self._date(start), self._date(end)
        ticker = self._ticker(symbol)
        frame = self._rows("daily", ticker, start, end)
        if frame.empty:
            raise ValueError(f"Sharadar returned no daily values for {ticker}")
        dates = pd.DatetimeIndex(pd.to_datetime(frame["date"], format="%Y-%m-%d"), name="date")
        if (
            dates.has_duplicates
            or ((dates < start) | (dates > end)).any()
            or not frame["ticker"].eq(ticker).all()
        ):
            raise ValueError("Sharadar returned duplicate, out-of-range or foreign daily rows")
        values = frame[["pb", "marketcap"]].apply(pd.to_numeric, errors="coerce")
        values.index = dates
        prices, _ = self._prices("stocks", ticker, start, end)
        shares = values["marketcap"] * 1e6 / prices["close"].reindex(dates)
        return pd.DataFrame(
            {
                "pb": values["pb"],
                "total_mv": values["marketcap"] * 1e6,
                "turnover_rate": prices["volume"].reindex(dates) / shares * 100,
            }
        ).sort_index()
