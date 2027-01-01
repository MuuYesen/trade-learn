"""Market data provider adapters."""

from __future__ import annotations

import logging
import os
import sys
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import pandas as pd

from tradelearn.core.logging import get_logger
from tradelearn.data._contract import (
    DataProvider,
    UnsupportedOptionError,
    parse_optional_date,
    require_adjust,
)
from tradelearn.data.bars import Frequency, _utc_timestamp, normalize_bars
from tradelearn.utils.console import smart_tqdm as tqdm

LOGGER = get_logger("data.providers")

TDX_PERIOD: dict[str, str] = {
    "5m": "MIN_5",
    "15m": "MIN_15",
    "30m": "MIN_30",
    "1h": "MIN_60",
    "1d": "DAILY",
    "1w": "WEEKLY",
    "1m": "MIN_1",
    "1M": "MONTHLY",
}

TRADINGVIEW_INTERVAL: dict[str, str] = {
    "1m": "in_1_minute",
    "3m": "in_3_minute",
    "5m": "in_5_minute",
    "15m": "in_15_minute",
    "30m": "in_30_minute",
    "45m": "in_45_minute",
    "1h": "in_1_hour",
    "2h": "in_2_hour",
    "3h": "in_3_hour",
    "4h": "in_4_hour",
    "1d": "in_daily",
    "1w": "in_weekly",
    "1M": "in_monthly",
}


def _canonical_frequency(freq: str) -> str:
    """Preserve minute/month case and normalize supported month aliases."""
    return "1M" if freq in {"M", "monthly"} else freq


@dataclass(frozen=True)
class TdxSymbol:
    """Resolved TDX request symbol and canonical output symbol."""

    exchange: str
    market: int
    code: str
    canonical: str


def data_provider(source: str, **options) -> DataProvider:
    """Create a data source by NAME (not by country): ``tdx``, ``tradingview``,
    ``tushare``, ``sharadar`` or ``ssga``.

    Every source exposes the same method names and signatures
    (``history_ohlc``, ``search``, ``resolve``, ``index_daily_close``,
    ``index_weights``, ``security_industry``, ``daily_basic``, ``members_on``,
    ``history_window``); one that lacks a capability raises
    ``UnsupportedCapabilityError`` saying what it does have. ``options`` are
    that source's constructor keywords (see ``docs/guides/data.md``).
    No network is contacted here.
    """
    name = str(source).strip().lower()
    if name == "tdx":
        return TdxProvider(**options)
    if name == "tradingview":
        return TradingViewProvider(**options)
    if name == "tushare":
        from tradelearn.data.tushare import TushareProvider

        return TushareProvider(**options)
    if name == "sharadar":
        from tradelearn.data.sharadar import SharadarProvider

        return SharadarProvider(**options)
    if name == "ssga":
        from tradelearn.data.ssga import SSGASPYProvider

        return SSGASPYProvider(**options)
    raise ValueError(f"不认识的数据源 {source!r}；可选：tdx、tradingview、tushare、sharadar、ssga")


class TdxProvider(DataProvider):
    """TDX-backed A-share OHLCV provider."""

    label = "通达信 TDX"

    def __init__(
        self,
        *,
        host: str | None = None,
        port: int = 7709,
        timeout: float = 5.0,
        count: int = 800,
        client_factory: Callable[[], object] | None = None,
    ) -> None:
        """Create a provider with optional TDX client injection."""
        self.host = host
        self.port = port
        self.timeout = timeout
        self.count = count
        self._client_factory = client_factory

    def history_ohlc(
        self,
        symbol: str | list[str] | tuple[str, ...],
        *,
        start=None,
        end=None,
        freq: Frequency = "1d",
        adjust: str = "none",
        exchange=None,
        anchor=None,
        **legacy,
    ) -> pd.DataFrame:
        """Fetch A-share OHLCV data and return contract-valid Bars
        (TDX serves unadjusted prices only)."""
        self._reject_options(exchange=exchange, anchor=anchor, legacy=legacy)
        require_adjust(self.label, adjust, ("none",), hints={
            value: (
                f"{self.label} 只提供不复权行情（adjust='none'）；"
                "需要复权请用 tushare（pre/post）"
            )
            for value in ("split", "dividend", "pre", "post")
        })
        start, end = parse_optional_date(start, "start"), parse_optional_date(end, "end")
        freq = _canonical_frequency(freq)
        if freq not in TDX_PERIOD:
            raise ValueError(f"Unsupported TDX frequency: {freq}")
        if _is_symbol_collection(symbol):
            LOGGER.info(
                "TDX history_ohlc started symbols=%s start=%s end=%s freq=%s",
                len(symbol),
                start,
                end,
                freq,
            )
            results = []
            for item in tqdm(symbol, desc="TdxProvider.history_ohlc", leave=True, unit="symbol"):
                results.append(
                    self.history_ohlc(item, start=start, end=end, freq=freq, adjust=adjust)
                )
            return _combine_bars(results)

        tdx_symbol = resolve_tdx_symbol(symbol)
        LOGGER.info(
            "TDX history_ohlc started symbol=%s request=%s:%s start=%s end=%s freq=%s",
            symbol,
            tdx_symbol.exchange,
            tdx_symbol.code,
            start,
            end,
            freq,
        )
        client = self._make_client()
        self._prepare_client(client)
        rows = client.stock_kline(
            market=self._market_value(tdx_symbol.market),
            code=tdx_symbol.code,
            period=self._period_value(freq),
            start=0,
            count=self.count,
        )
        if not rows:
            raise ConnectionError(f"TDX returned no rows for {symbol}")
        raw = pd.DataFrame(rows)

        raw = _normalize_tdx_columns(raw, tdx_symbol.canonical)
        raw = _filter_dates(raw, start=start, end=end)
        bars = normalize_bars(
            raw,
            market="CN",
            freq=freq,
            engine="tdx",
            source=self._source_label(client),
            adjust="none",
        )
        LOGGER.info(
            "TDX history_ohlc finished symbol=%s rows=%s columns=%s index=%s",
            tdx_symbol.canonical,
            len(bars),
            len(bars.columns),
            type(bars.index).__name__,
        )
        return bars

    def resolve(self, symbol, *, adjust="none"):
        """Resolve a symbol to TDX's canonical form: ``{symbol, name, exchange, type}``
        (no network; ``name`` is empty, TDX has no directory)."""
        require_adjust(self.label, adjust, ("none",))
        resolved = resolve_tdx_symbol(symbol)
        return {
            "symbol": resolved.canonical, "name": "",
            "exchange": resolved.exchange, "type": "stock",
        }

    def _make_client(self) -> object:
        """Create the underlying TDX client."""
        if self._client_factory is not None:
            return self._client_factory()

        from opentdx.tdxClient import TdxClient

        return TdxClient()

    def _prepare_client(self, client: object) -> None:
        """Connect TDX quotation client following the official default flow."""
        quotation_client = getattr(client, "quotation_client", None)
        connect = getattr(quotation_client, "connect", None)
        if quotation_client is None or connect is None:
            return

        connection = (
            connect(time_out=self.timeout)
            if self.host is None
            else connect(ip=self.host, port=self.port, time_out=self.timeout)
        )
        if connection is None:
            self._raise_connection_error(quotation_client)
        login = getattr(connection, "login", None)
        login_ok = login() if callable(login) else True
        if not getattr(quotation_client, "connected", False):
            self._raise_connection_error(quotation_client)
        if login_ok is False:
            self._raise_connection_error(quotation_client, reason="login failed")

    def _raise_connection_error(
        self,
        quotation_client: object,
        *,
        reason: str = "connection not established",
    ) -> None:
        """Raise a provider error with endpoint diagnostics."""
        selected_ip = getattr(quotation_client, "ip", None)
        selected_port = getattr(quotation_client, "port", None)
        configured = f"{self.host}:{self.port}" if self.host is not None else "auto"
        selected = (
            f"; selected={selected_ip}:{selected_port}"
            if selected_ip is not None or selected_port is not None
            else ""
        )
        raise ConnectionError(f"TDX {reason} for {configured}{selected}")

    @staticmethod
    def _source_label(client: object) -> str:
        """Return the connected TDX endpoint label when available."""
        quotation_client: Any = getattr(client, "quotation_client", None)
        ip = getattr(quotation_client, "ip", None)
        port = getattr(quotation_client, "port", None)
        return f"{ip}:{port}" if ip is not None and port is not None else "tdx:auto"

    @staticmethod
    def _market_value(market: int) -> object:
        """Return a TDX market enum when the library is available."""
        try:
            from opentdx.tdxClient import MARKET
        except ModuleNotFoundError:
            return market
        return MARKET.SH if market == 1 else MARKET.SZ

    @staticmethod
    def _period_value(freq: Frequency) -> object:
        """Return a TDX period enum when the library is available."""
        try:
            from opentdx.tdxClient import PERIOD
        except ModuleNotFoundError:
            period_values = {
                "MIN_1": 7,
                "MIN_5": 0,
                "MIN_15": 1,
                "MIN_30": 2,
                "MIN_60": 3,
                "DAILY": 4,
                "WEEKLY": 5,
                "MONTHLY": 6,
            }
            return period_values[TDX_PERIOD[freq]]
        return getattr(PERIOD, TDX_PERIOD[freq])


class TradingViewProvider(DataProvider):
    """TradeLearn TradingView transport with legacy tvDatafeed client injection."""

    label = "TradingView"

    def __init__(
        self,
        *,
        username: str | None = None,
        password: str | None = None,
        n_bars: int = 5000,
        client_factory: Callable[[], object] | None = None,
    ) -> None:
        self.username = username
        self.password = password
        self.n_bars = int(n_bars)
        self._client_factory = client_factory
        # Quiet the verbose tvDatafeed logger
        logging.getLogger("tvDatafeed").setLevel(logging.ERROR)

    @contextmanager
    def _suppress_stdout(self):
        """Restore stdout after temporarily suppressing the legacy client's console output."""
        with open(os.devnull, "w") as devnull:
            old_stdout = sys.stdout
            sys.stdout = devnull
            try:
                yield
            finally:
                sys.stdout = old_stdout

    def history_ohlc(
        self,
        symbol: str | list[str] | tuple[str, ...],
        *,
        start=None,
        end=None,
        freq: Frequency = "1d",
        adjust: str = "none",
        exchange: str | None = None,
        anchor=None,
        **legacy,
    ) -> pd.DataFrame:
        """Fetch TradingView OHLCV data and return contract-valid Bars
        (``adjust``: none, split, dividend; default none = raw prices)."""
        self._reject_options(anchor=anchor, legacy=legacy, allow=("exchange",))
        adjust = require_adjust(self.label, adjust, ("none", "split", "dividend"), hints={
            value: (
                f"{self.label} 只有 none / split / dividend；"
                f"{value!r} 是 A 股前后复权，请用 tushare"
            )
            for value in ("pre", "post")
        })
        start, end = parse_optional_date(start, "start"), parse_optional_date(end, "end")
        freq = _canonical_frequency(freq)
        if freq not in TRADINGVIEW_INTERVAL:
            raise ValueError(f"Unsupported TradingView frequency: {freq}")
        if _is_symbol_collection(symbol):
            LOGGER.info(
                "TradingView history_ohlc started symbols=%s start=%s end=%s freq=%s",
                len(symbol),
                start,
                end,
                freq,
            )
            results = []
            for item in tqdm(
                symbol, desc="TradingViewProvider.history_ohlc", leave=True, unit="symbol"
            ):
                results.append(
                    self.history_ohlc(
                        item,
                        start=start,
                        end=end,
                        freq=freq,
                        adjust=adjust,
                        exchange=exchange,
                    )
                )
            return _combine_bars(results)

        exchange_name, tv_symbol = _split_tradingview_symbol(symbol, exchange=exchange)
        LOGGER.info(
            "TradingView history_ohlc started symbol=%s request=%s:%s start=%s end=%s freq=%s",
            symbol,
            exchange_name,
            tv_symbol,
            start,
            end,
            freq,
        )
        client = self._make_client()
        from tradelearn.data.tradingview_transport import RESOLUTIONS, TradingViewTransport

        if not isinstance(client, TradingViewTransport) and adjust != "none":
            raise UnsupportedOptionError(
                f"{self.label} 注入的旧客户端不能做复权；"
                "请去掉 client_factory 使用默认 TradingViewTransport，"
                f'或显式 adjust="none"'
            )
        kwargs = dict(
            symbol=tv_symbol,
            exchange=exchange_name,
            interval=(
                RESOLUTIONS[TRADINGVIEW_INTERVAL[freq]]
                if isinstance(client, TradingViewTransport)
                else self._interval_value(freq)
            ),
            n_bars=self.n_bars,
        )
        if isinstance(client, TradingViewTransport):
            kwargs["adjustment"] = {
                "none": "none", "split": "splits", "dividend": "dividends"
            }[adjust]
        if isinstance(client, TradingViewTransport) and end is not None:
            cutoff = pd.Timestamp(end)
            cutoff = (
                cutoff.tz_localize("UTC") if cutoff.tzinfo is None else cutoff.tz_convert("UTC")
            )
            if cutoff == cutoff.normalize():
                cutoff += pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
            kwargs["to"] = int(cutoff.timestamp())
        rows = client.get_hist(**kwargs)
        if rows is None or len(rows) == 0:
            raise ConnectionError(f"TradingView returned no rows for {symbol}")
        raw = _normalize_tradingview_columns(pd.DataFrame(rows), exchange_name, tv_symbol)
        raw = _filter_dates(raw, start=start, end=end)
        bars = normalize_bars(
            raw,
            market="GLOBAL",
            freq=freq,
            engine="tradingview",
            source="tradelearn:tradingview"
            if isinstance(client, TradingViewTransport)
            else "tvdatafeed",
            adjust=adjust if isinstance(client, TradingViewTransport) else "none",
        )
        LOGGER.info(
            "TradingView history_ohlc finished symbol=%s rows=%s columns=%s index=%s",
            f"{exchange_name}:{tv_symbol}",
            len(bars),
            len(bars.columns),
            type(bars.index).__name__,
        )
        return bars

    def _make_client(self) -> object:
        """Construct the injected client or the current explicit TradingView transport."""
        if self._client_factory is not None:
            return self._client_factory()

        from tradelearn.data.tradingview_transport import TradingViewTransport

        return TradingViewTransport(username=self.username, password=self.password)

    def history_window(
        self, symbol, resolution, *, count=300, to=None, forward=False, adjust="none", **legacy
    ):
        """Fetch chart bars with a server-side cutoff or forward replay anchor.

        ``resolution`` is TradingView's own bar-size code
        (``"1"``, ``"60"``, ``"1D"``, ``"1W"``, ``"1M"``...), **not** ``freq``.
        ``to`` is a date
        (``'YYYY-MM-DD'`` / ``'YYYYMMDD'`` / ``date`` / ``datetime``) or epoch seconds.
        """
        self._reject_options(legacy=legacy)
        adjust = require_adjust(self.label, adjust, ("none", "split", "dividend"))
        wire = {"none": "none", "split": "splits", "dividend": "dividends"}[adjust]
        if to is not None and (isinstance(to, bool) or not isinstance(to, (int, float))):
            # a date -> epoch seconds (UTC); numbers are epoch seconds already
            to = int(_utc_timestamp(parse_optional_date(to, "to")).timestamp())
        return self._make_client().history_window(
            symbol,
            resolution,
            count=count,
            to=to,
            forward=forward,
            adjustment=wire,
        )

    def resolve(self, symbol, *, adjust="none"):
        """Return TradingView chart symbol metadata."""
        adjust = require_adjust(self.label, adjust, ("none", "split", "dividend"))
        wire = {"none": "none", "split": "splits", "dividend": "dividends"}[adjust]
        return self._make_client().resolve_symbol(symbol, adjustment=wire)

    def search(self, query):
        """Search TradingView markets through TradeLearn."""
        return self._make_client().search_symbols(query)

    @staticmethod
    def _interval_value(freq: Frequency) -> object:
        """Use a legacy interval enum when available, otherwise the fixed transport value."""
        try:
            from tvDatafeed import Interval

            return getattr(Interval, TRADINGVIEW_INTERVAL[freq])
        except (ImportError, AttributeError):
            return TRADINGVIEW_INTERVAL[freq]


def infer_tdx_market(symbol: str) -> tuple[int, str]:
    """Infer TDX market id and bare code from an A-share symbol."""
    tdx_symbol = resolve_tdx_symbol(symbol)
    return tdx_symbol.market, tdx_symbol.code


def resolve_tdx_symbol(symbol: str) -> TdxSymbol:
    """Resolve a user TDX symbol into request fields and canonical symbol."""
    normalized = symbol.strip().upper()
    exchange, code = _split_tdx_symbol(normalized)
    if exchange is None:
        exchange = _infer_tdx_exchange(code)

    market = 1 if exchange == "SH" else 0
    return TdxSymbol(
        exchange=exchange,
        market=market,
        code=code,
        canonical=f"{exchange}:{code}",
    )


def _split_tdx_symbol(symbol: str) -> tuple[str | None, str]:
    """Split explicit SH/SZ prefixes from a TDX symbol."""
    for separator in (":", "."):
        if separator in symbol:
            exchange, code = symbol.split(separator, 1)
            exchange = exchange.strip().upper()
            code = code.strip().upper()
            if exchange not in {"SH", "SZ"}:
                raise ValueError("TDX symbols only support SH or SZ exchange prefixes")
            return exchange, _normalize_tdx_code(code)
    return None, _normalize_tdx_code(symbol)


def _normalize_tdx_code(code: str) -> str:
    """Validate and normalize a six-digit TDX code."""
    if len(code) != 6 or not code.isdigit():
        raise ValueError("TDX symbols must use a six-digit code")
    return code


def _infer_tdx_exchange(code: str) -> str:
    """Infer TDX exchange from conservative exchange code ranges."""
    if code.startswith(("600", "601", "603", "605", "688", "900")):
        return "SH"
    if code.startswith(
        (
            "500",
            "510",
            "511",
            "512",
            "513",
            "515",
            "516",
            "518",
            "588",
        )
    ):
        return "SH"
    if code.startswith(("000", "001", "002", "003", "200", "300", "301")):
        return "SZ"
    if code.startswith(
        (
            "159",
            "160",
            "161",
            "162",
            "163",
            "164",
            "165",
            "166",
            "167",
            "168",
            "169",
        )
    ):
        return "SZ"
    raise ValueError(
        f"Ambiguous TDX symbol: {code}; use an explicit exchange prefix like SH:{code} or SZ:{code}"
    )


def _split_tradingview_symbol(symbol: str, *, exchange: str | None = None) -> tuple[str, str]:
    """Require an explicit exchange and normalize its symbol spelling."""
    normalized = symbol.strip()
    if exchange is not None:
        return exchange.strip().upper(), normalized.upper()
    if ":" in normalized:
        exchange_name, tv_symbol = normalized.split(":", 1)
        return exchange_name.strip().upper(), tv_symbol.strip().upper()
    raise ValueError("TradingView symbols require an exchange, e.g. 'NASDAQ:AAPL'")


def _normalize_tdx_columns(raw: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """Map TDX row columns to raw Bars input columns."""
    frame = raw.copy()
    if "datetime" in frame.columns:
        frame = frame.rename(columns={"datetime": "timestamp"})
    elif "date" in frame.columns:
        frame = frame.rename(columns={"date": "timestamp"})
    if "vol" in frame.columns:
        frame = frame.rename(columns={"vol": "volume"})
    frame["symbol"] = symbol
    columns = ["timestamp", "symbol", "open", "high", "low", "close", "volume"]
    optional = [column for column in ("amount", "vwap") if column in frame.columns]
    return frame[columns + optional]


def _normalize_tradingview_columns(
    raw: pd.DataFrame,
    exchange: str,
    symbol: str,
) -> pd.DataFrame:
    """Map tvdatafeed rows to raw Bars input columns."""
    frame = raw.copy()
    if "datetime" not in frame.columns:
        frame = frame.reset_index(names="datetime")
    frame = frame.rename(columns={"datetime": "timestamp"})
    frame["symbol"] = f"{exchange}:{symbol}"
    columns = ["timestamp", "symbol", "open", "high", "low", "close", "volume"]
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"TradingView data missing column(s): {missing}")
    return frame[columns]


def _is_symbol_collection(symbol: object) -> bool:
    """Recognize only list/tuple multi-symbol requests, not arbitrary iterables."""
    return isinstance(symbol, list | tuple)


def _combine_bars(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Combine nonempty symbol frames in index order and retain first-source metadata."""
    if not frames:
        raise ValueError("symbol list must not be empty")
    combined = pd.concat(frames).sort_index()
    combined.attrs.update(frames[0].attrs)
    return combined


def _filter_dates(
    raw: pd.DataFrame,
    *,
    start: str | None,
    end: str | None,
) -> pd.DataFrame:
    """Filter raw rows by inclusive start/end timestamps."""
    frame = raw.copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
    if start is not None:
        frame = frame[frame["timestamp"] >= _utc_timestamp(start)]
    if end is not None:
        end_ts = _utc_timestamp(end)
        if end_ts == end_ts.normalize():
            end_ts = end_ts + pd.Timedelta(days=1) - pd.Timedelta(nanoseconds=1)
        frame = frame[frame["timestamp"] <= end_ts]
    return frame


def __getattr__(name):
    """0.6.x entry names are gone (no aliases): say what to call now."""
    from tradelearn.data._contract import REMOVED_ENTRIES

    if name in REMOVED_ENTRIES:
        raise ImportError(
            f"tradelearn.data.providers.{name} 在 0.7.0 已移除，请改用 {REMOVED_ENTRIES[name]}"
        )
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
