"""Sharadar (api.sharadar.com) US reference-data adapter.

Implements ``ReferenceDataProvider`` for US: SPY adjusted closes, SEP bars, ticker sectors, S&P 500
members weighted by ``marketcap`` (approximation of the float-adjusted index) and ``daily``
valuation/liquidity. The API key is held in memory only and never appears in errors.
"""

from __future__ import annotations

import io
import re
import zipfile
from collections.abc import Iterable

import pandas as pd

from tradelearn.data.bars import normalize_bars

TABLES = ("SEP", "SFP", "TICKERS", "SP500", "ACTIONS")
TABLE_ROUTE = {
    "SEP": "stocks",
    "SFP": "funds",
    "TICKERS": "tickers",
    "SP500": "sp500",
    "ACTIONS": "actions",
}
CHUNK_ROWS = 500_000
DAILY_LOOKBACK_DAYS = 14
QUERY_LIMIT = 10_000
BAR_ROW_LIMIT = 100_000

_COLUMNS = ["open", "high", "low", "close", "volume", "closeadj"]


class SharadarProvider:
    """Daily US prices and sectors from Sharadar; adjusted by ``closeadj`` (splits, dividends)."""

    ENDPOINT = "https://api.sharadar.com/v1.0/data"
    ROW_LIMIT = 20000

    def __init__(self, api_key=None, transport=None, *, cache=None, http=None):
        self._key = api_key
        self._http = http
        self._transport = transport or self._request
        self._cache = cache
        self._loaded = {}  # route -> (start, end, tickers, frame) from prefetch()
        self._sectors = None
        self._sp500 = None

    def _get(self, url, *, params=None, headers=None, timeout=60, allow_redirects=False):
        """Issue one GET through the injected HTTP client."""
        import requests

        http = requests if self._http is None else self._http
        try:
            return http.get(
                url,
                params=params,
                headers=headers,
                timeout=timeout,
                allow_redirects=allow_redirects,
            )
        except Exception as exc:
            # Neither the API key nor a pre-signed URL belongs in an exception.
            raise ConnectionError(f"Sharadar request failed: {type(exc).__name__}") from None

    def _auth_headers(self):
        """Return the request headers carrying the API key."""
        if not self._key:
            raise ValueError("Sharadar api_key is required")
        return {"x-api-key": self._key}

    def _request(self, route, params):
        """Request one route and return the decoded JSON body."""
        response = self._get(
            f"{self.ENDPOINT}/{route}",
            headers=self._auth_headers(),
            params={"format": "csv", "limit": self.ROW_LIMIT, **params},
        )
        if response.status_code != 200:
            raise ConnectionError(f"Sharadar {route} answered HTTP {response.status_code}")
        return pd.read_csv(
            io.BytesIO(response.content), dtype=str, keep_default_na=False, na_values=[""]
        )

    def export_table(
        self, table: str, *, years: int = 5, keep_tickers: Iterable[str] | None = None
    ):
        """Read a purchased bulk export, optionally filtering raw ticker strings as it parses."""
        if table not in TABLE_ROUTE:
            raise ValueError(f"unknown Sharadar table {table!r}")
        first = self._get(
            f"{self.ENDPOINT}/{TABLE_ROUTE[table]}",
            params={"years": years},
            headers=self._auth_headers(),
            timeout=600,
        )
        if first.status_code != 302 or not first.headers.get("Location"):
            raise ConnectionError(
                f"{table}: bulk request answered HTTP {first.status_code}, "
                "expected a 302 to the zip"
            )
        second = self._get(first.headers["Location"], timeout=600, allow_redirects=True)
        if second.status_code != 200:
            raise ConnectionError(f"{table}: zip download answered HTTP {second.status_code}")
        return read_export_zip(second.content, table, keep_tickers=keep_tickers)

    def fetch_all(self, *, years: int = 5, benchmark: str = "SPY"):
        """Read the five raw research tables for historical S&P 500 members and the benchmark."""
        sp500 = self.export_table("SP500", years=years)
        if "ticker" not in sp500:
            raise ValueError("SP500: missing columns ['ticker']")
        universe = set(sp500["ticker"].dropna()) | {benchmark}
        return {
            table: sp500
            if table == "SP500"
            else self.export_table(
                table,
                years=years,
                keep_tickers={benchmark} if table == "SFP" else universe,
            )
            for table in TABLES
        }

    def fetch_daily(
        self, day: str, *, window_start: str | None = None, years: int = 5, benchmark: str = "SPY"
    ):
        """Read raw signal-day rows and the full stock window, including revisions to closeadj."""
        first = (pd.Timestamp(day) - pd.Timedelta(days=DAILY_LOOKBACK_DAYS)).strftime("%Y-%m-%d")
        sp500 = self._transport("sp500", {"from": day, "to": day, "limit": QUERY_LIMIT})
        fund = self._transport(
            "funds",
            {"ticker": benchmark, "from": first, "to": day, "limit": QUERY_LIMIT},
        )
        members = sorted(set(sp500["ticker"].dropna())) if "ticker" in sp500 else []
        if not members:
            return {"SP500": sp500, "TICKERS": pd.DataFrame(), "SFP": fund, "SEP": pd.DataFrame()}
        if window_start is None:
            raise ValueError("window_start is required when the day has members")
        tickers = self.export_table("TICKERS", years=years, keep_tickers=members)
        sep = self._query_batches(
            "stocks",
            members,
            {"from": window_start, "to": day, "limit": BAR_ROW_LIMIT},
            BAR_ROW_LIMIT,
        )
        return {"SP500": sp500, "TICKERS": tickers, "SFP": fund, "SEP": sep}

    @staticmethod
    def _date(value):
        """Normalize a date-like value to a Timestamp."""
        date = pd.Timestamp(value)
        if pd.isna(date):
            raise ValueError("Invalid Sharadar date")
        return (date.tz_convert("UTC").tz_localize(None) if date.tzinfo else date).normalize()

    BATCH_TICKERS = 30
    BATCH_CHARS = 190

    def _ticker_batches(self, tickers):
        """Split tickers into batches within the request length limits."""
        current = []
        for ticker in tickers:
            if current and (
                len(current) >= self.BATCH_TICKERS
                or len(",".join([*current, ticker])) > self.BATCH_CHARS
            ):
                yield ",".join(current)
                current = []
            current.append(ticker)
        if current:
            yield ",".join(current)

    def _query_batches(self, route, tickers, params, row_limit):
        """Query a route per ticker batch and concatenate the frames."""
        frames = []
        for batch in self._ticker_batches(tickers):
            frame = self._transport(route, {**params, "ticker": batch})
            if len(frame) >= row_limit:
                raise ValueError(
                    f"Sharadar {route} batch reached the row limit {row_limit}; "
                    "response may be truncated"
                )
            frames.append(frame)
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    def prefetch(self, symbols, start, end):
        """Load daily prices, valuations and sectors of many tickers in a few batched requests.

        Later per-ticker reads inside [start, end] are served from memory; a batch that reaches the
        row limit raises instead of silently truncating.
        """
        start, end = self._date(start), self._date(end)
        tickers = sorted({self._ticker(symbol) for symbol in symbols})
        params = {
            "date.gte": start.strftime("%Y-%m-%d"),
            "date.lte": end.strftime("%Y-%m-%d"),
        }
        for route in ("stocks", "daily"):
            frame = self._query_batches(route, tickers, params, self.ROW_LIMIT)
            self._loaded[route] = (start, end, frozenset(tickers), frame)
        self._sectors = self._query_batches("tickers", tickers, {}, self.ROW_LIMIT)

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
        """Fetch the price rows of one symbol for a date range."""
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
        """Adjusted close (dividends reinvested) of the benchmark fund (e.g. SPY) by session."""
        numbers, _ = self._prices("funds", index, start, end)
        return numbers["closeadj"]

    def security_daily(self, symbol, start, end, *, adjust="none"):
        """Daily Bars. ``none``: split-adjusted prices; ``post``: OHLC scaled by closeadj/close."""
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
        """Normalize a ticker symbol to the dotted upper-case form."""
        return re.sub(r"[\s/_-]+", ".", str(value).strip().upper())

    def _membership(self):
        """(current set, [(date, ticker, +1 added / -1 removed)] newest first), from SP500."""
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
            strict=True,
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
        """Last session with published daily values in each month, with that day's rows."""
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
        """Month-end S&P 500 member snapshots weighted by ``marketcap`` (not float-adjusted)."""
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
        """``pb``, ``total_mv`` (USD), ``turnover_rate`` (% of shares = marketcap / close)."""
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


def read_export_zip(
    content: bytes, table: str = "?", *, keep_tickers: Iterable[str] | None = None
) -> pd.DataFrame:
    """Read one exported table from a zip payload."""
    try:
        archive = zipfile.ZipFile(io.BytesIO(content))
    except zipfile.BadZipFile:
        raise ValueError(f"{table}: download is not a zip") from None
    names = [n for n in archive.namelist() if n.lower().endswith(".csv")]
    if len(names) != 1:
        raise ValueError(
            f"{table}: expected exactly one CSV in the zip, found {archive.namelist()}"
        )
    keep = None if keep_tickers is None else set(keep_tickers)
    parts = []
    with archive, archive.open(names[0]) as handle:
        for chunk in pd.read_csv(
            handle, dtype=str, keep_default_na=False, na_values=[""], chunksize=CHUNK_ROWS
        ):
            if keep is not None:
                if "ticker" not in chunk:
                    raise ValueError(f"{table}: missing columns ['ticker']")
                chunk = chunk[chunk["ticker"].isin(keep)]
            parts.append(chunk)
    if not parts:
        raise ValueError(f"{table}: empty CSV")
    return pd.concat(parts, ignore_index=True)
