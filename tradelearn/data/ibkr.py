"""Regular-session US equity daily bars through the IBKR TWS historical-data API."""

from __future__ import annotations

import hashlib
import math
import re
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd

from tradelearn.data.bars import PRICE_COLUMNS, REQUIRED_COLUMNS, normalize_bars
from tradelearn.data.cache import _write_parquet_atomically


class IBKRDailyProvider:
    """Fetch and cache US equity history using a connected, read-only ib_async.IB client."""

    def __init__(self, *, client, cache_root, contracts=None, volume_multiplier=1, min_interval=2):
        from exchange_calendars import get_calendar

        if not math.isfinite(volume_multiplier) or volume_multiplier <= 0:
            raise ValueError("IBKR volume multiplier must be positive and finite")
        if not math.isfinite(min_interval) or min_interval < 0:
            raise ValueError("IBKR request interval must be nonnegative and finite")
        self._client = client
        self._cache = Path(cache_root) / "ibkr-us-daily"
        self._contracts = dict(contracts or {})
        self._volume_multiplier = volume_multiplier
        self._min_interval = min_interval
        self._next_request = 0.0
        self._requests = threading.Lock()
        self._calendar = get_calendar("XNYS")

    def _sessions(self, start, end):
        """Resolve completed US equity sessions in the requested interval."""
        first, last = pd.Timestamp(start), pd.Timestamp(end)
        if pd.isna(first) or pd.isna(last) or first.date() > last.date():
            raise ValueError("IBKR daily history range must be ordered")
        first, last = pd.Timestamp(first.date()), pd.Timestamp(last.date())
        now = pd.Timestamp.now(tz="UTC")
        local_day = pd.Timestamp(now.tz_convert("America/New_York").date())
        last = min(last, local_day)
        if first > last:
            return pd.DatetimeIndex([])
        sessions = self._calendar.sessions_in_range(first, last)
        if len(sessions) and self._calendar.session_close(sessions[-1]) >= now:
            sessions = sessions[:-1]
        return sessions

    def _request(self, contract, end, duration, what_to_show):
        """Issue one paced request, retrying transient broker failures."""
        from ib_async import RequestError

        with self._requests:
            for cooldown in (20, 45, None):
                time.sleep(max(0.0, self._next_request - time.monotonic()))
                self._next_request = time.monotonic() + self._min_interval
                try:
                    bars = self._client.reqHistoricalData(
                        contract,
                        endDateTime=end,
                        durationStr=duration,
                        barSizeSetting="1 day",
                        whatToShow=what_to_show,
                        useRTH=True,
                        formatDate=1,
                        keepUpToDate=False,
                        timeout=60,
                    )
                    if bars:
                        return bars
                    # ib_async returns an empty collection on a request timeout.
                    error = ConnectionError("IBKR returned no historical bars")
                except (RequestError, TimeoutError, ConnectionError) as exc:
                    if isinstance(exc, RequestError) and (
                        exc.code not in (100, 162, 420) or "pacing" not in str(exc).lower()
                    ):
                        raise
                    error = exc
                if cooldown is None:
                    raise error
                self._next_request = max(self._next_request, time.monotonic() + cooldown)

    def _fetch(self, contract, sessions, adjust):
        """Fetch a validated series for a consecutive set of sessions."""
        first, last = sessions[0], sessions[-1]
        if adjust == "post":
            # IBKR accepts only a current-time anchor for ADJUSTED_LAST.
            days = (pd.Timestamp.now(tz="America/New_York").date() - first.date()).days + 2
            end = ""
            what = "ADJUSTED_LAST"
        else:
            end = (last + pd.Timedelta(days=1)).tz_localize("America/New_York").to_pydatetime()
            days = (last - first).days + 2
            what = "TRADES"
        duration = f"{days} D" if days <= 365 else f"{math.ceil(days / 365)} Y"
        rows = self._request(contract, end, duration, what)
        frame = pd.DataFrame(
            (
                (
                    pd.Timestamp(bar.date).normalize(),
                    bar.open,
                    bar.high,
                    bar.low,
                    bar.close,
                    bar.volume * self._volume_multiplier,
                )
                for bar in rows
            ),
            columns=["date", *REQUIRED_COLUMNS],
        ).set_index("date")
        if frame.index.has_duplicates:
            raise ValueError("IBKR returned duplicate session dates")
        frame = frame.loc[frame.index.isin(sessions)].sort_index().astype(float)
        if (
            not np.isfinite(frame.to_numpy()).all()
            or (frame[list(PRICE_COLUMNS)] <= 0).any().any()
            or (frame["volume"] < 0).any()
            or (frame["low"] > frame[["open", "close"]].min(axis=1)).any()
            or (frame["high"] < frame[["open", "close"]].max(axis=1)).any()
        ):
            raise ValueError("IBKR returned invalid daily prices or volume")
        missing = sessions.difference(frame.index)
        if len(missing):
            raise ValueError(
                f"IBKR daily history missing {len(missing)} sessions "
                f"({missing[0].date()} to {missing[-1].date()})"
            )
        return frame

    def _chunks(self, contract, sessions, adjust):
        """Split dated TRADES requests into bounded ranges."""
        if adjust == "post":
            yield self._fetch(contract, sessions, adjust)
            return
        # At most one calendar year per dated TRADES request.
        remaining = sessions
        while len(remaining):
            stop = remaining[0] + pd.Timedelta(days=363)
            count = int(remaining.searchsorted(stop, side="right"))
            yield self._fetch(contract, remaining[:count], adjust)
            remaining = remaining[count:]

    def _update(self, path, contract, sessions, adjust):
        """Extend one cache entry and refresh it if the overlapping bars were revised."""
        if not path.exists():
            result = pd.DataFrame(columns=REQUIRED_COLUMNS, dtype=float)
        else:
            result = pd.read_parquet(path)
            if not len(sessions.difference(result.index)):
                return result

        first = min(sessions[0], result.index[0]) if len(result) else sessions[0]
        last = max(sessions[-1], result.index[-1]) if len(result) else sessions[-1]
        wanted = self._calendar.sessions_in_range(first, last)
        if len(result):
            missing = wanted.difference(result.index)
            # Include neighbouring cached rows so splits and dividend revisions at the seam
            # cannot silently join bars with different adjustment bases.
            start = max(first, missing[0] - pd.Timedelta(days=7))
            end = min(last, missing[-1] + pd.Timedelta(days=7))
            update = wanted[(wanted >= start) & (wanted <= end)]
            fresh = pd.concat(self._chunks(contract, update, adjust))
            overlap = fresh.index.intersection(result.index)
            revised = not fresh.loc[overlap].equals(result.loc[overlap])
            if revised:
                fresh = pd.concat(self._chunks(contract, wanted, adjust))
                result = result.iloc[:0]
            result = pd.concat(
                [result.drop(index=fresh.index, errors="ignore"), fresh]
            ).sort_index()
            _write_parquet_atomically(result, path)
        else:
            for fresh in self._chunks(contract, wanted, adjust):
                result = pd.concat([result, fresh])
                _write_parquet_atomically(result, path)
        return result

    def security_daily(self, symbol, start, end, *, adjust="none"):
        """Completed daily Bars, using TRADES or the broker's ADJUSTED_LAST series."""
        from filelock import FileLock
        from ib_async import Stock

        symbol = str(symbol).strip().upper()
        if not re.fullmatch(r"[A-Z0-9]+(?:[.][A-Z0-9]+)?", symbol):
            raise ValueError("Invalid IBKR US equity symbol")
        if adjust not in ("none", "post"):
            raise ValueError("IBKR adjustment must be 'none' or 'post'")
        sessions = self._sessions(start, end)
        if len(sessions):
            contract = self._contracts.get(symbol)
            if contract is None:
                contract = Stock(
                    symbol.replace(".", " "),
                    "SMART",
                    "USD",
                    primaryExchange="ARCA" if symbol == "SPY" else "",
                )
            if contract.secType != "STK" or contract.currency != "USD":
                raise ValueError("IBKR daily provider requires a USD stock contract")
            identity = hashlib.sha256(repr(contract).encode()).hexdigest()[:16]
            path = (
                self._cache
                / f"volume-x{self._volume_multiplier:g}"
                / adjust
                / f"{symbol}-{identity}.parquet"
            )
            path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            with FileLock(path.with_suffix(".lock")):
                raw = self._update(path, contract, sessions, adjust).loc[sessions].copy()
        else:
            raw = pd.DataFrame(columns=REQUIRED_COLUMNS, index=sessions, dtype=float)
        raw["timestamp"] = raw.index
        raw["symbol"] = symbol
        if adjust == "none":
            raw["amount"] = raw["close"] * raw["volume"]
        bars = normalize_bars(
            raw, market="US", freq="1d", engine="ibkr", source="TWS", adjust=adjust
        )
        bars.attrs.update(
            adjustment_anchor="broker_latest" if adjust == "post" else "none",
            volume_unit="shares",
        )
        if adjust == "none":
            bars.attrs.update(amount_unit="USD", amount_method="close_times_reported_volume")
        return bars

    def index_daily_close(self, index, start, end):
        """Dividend- and split-adjusted benchmark closes indexed by session date."""
        bars = self.security_daily(index, start, end, adjust="post")
        closes = bars["close"].droplevel("symbol")
        closes.index = closes.index.tz_localize(None).rename("date")
        return closes

    def prefetch(self, symbols, start, end, *, adjust="none"):
        """Populate the disk cache serially; successfully fetched symbols survive retries."""
        for symbol in dict.fromkeys(symbols):
            self.security_daily(symbol, start, end, adjust=adjust)
