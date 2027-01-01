"""The one contract every data provider follows (0.7.0).

* ``DataProvider`` is the base class of all sources. It declares every public
  method with the SAME signature; a source implements the ones it has and
  inherits a Chinese ``UnsupportedCapabilityError`` for the rest
  (never ``AttributeError``/``TypeError``).
* ``parse_date`` is the only place a date argument
  (``start``/``end``/``as_of``/``to``/``day``) is interpreted.
* ``require_adjust`` is the only place an ``adjust`` value is checked
  (one vocabulary: none, split, dividend, pre, post).
* Old names (0.6.x) are not kept as aliases: calling one fails with a message
  that names the new spelling.
"""

from __future__ import annotations

import datetime as _dt
import re
from typing import Any

import numpy as np
import pandas as pd

ADJUST_VALUES = ("none", "split", "dividend", "pre", "post")
CAPABILITIES = (
    "history_ohlc",
    "history_window",
    "search",
    "resolve",
    "index_daily_close",
    "index_weights",
    "security_industry",
    "daily_basic",
    "members_on",
)
_DATE = re.compile(r"\d{8}|\d{4}-\d{2}-\d{2}")
_DATETIME = re.compile(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(:\d{2}(\.\d+)?)?(Z|[+-]\d{2}:?\d{2})?")

# Names removed in 0.7.0 -> what to call now
# (methods, constructor/entry names, parameters and adjust values).
REMOVED_METHODS = {
    "security_daily": "history_ohlc(symbol, start=..., end=..., freq='1d', adjust=...)",
    "resolve_symbol": "resolve(symbol)",
    "search_symbols": "search(query)",
    "stocksearch": "search(query)",
}
REMOVED_ENTRIES = {
    "market_data_provider": (
        'data_provider("tdx" | "tradingview" | "tushare" | "sharadar" | "ssga", ...)'
    ),
    "reference_data_provider": (
        'data_provider("tushare" | "sharadar" | "ssga", ...)（按数据源名选，不再按国家）'
    ),
    "UnsupportedReferenceMarketError": "UnsupportedCapabilityError（某个数据源没有某项能力）",
    "ReferenceDataProvider": "DataProvider",
}
RENAMED_PARAMETERS = {"adjustment": "adjust", "day": "as_of"}
RENAMED_ADJUST = {"splits": "split", "dividends": "dividend"}


class UnsupportedCapabilityError(NotImplementedError):
    """The data source does not have this method."""


class UnsupportedOptionError(ValueError):
    """The data source does not accept this parameter or value."""


def parse_date(value: Any, name: str = "date") -> pd.Timestamp:
    """One date parser for every method: ``'YYYY-MM-DD'``, ``'YYYYMMDD'``,
    an ISO date-time string, ``date``, ``datetime`` or ``Timestamp``.

    Returns a ``pd.Timestamp`` exactly as ``pd.Timestamp(value)`` would
    (no time zone is added or removed here: each source applies its own market clock).
    """
    if isinstance(value, bool) or value is None:
        raise ValueError(_date_error(name, value))
    if isinstance(value, (pd.Timestamp, _dt.datetime, _dt.date, np.datetime64)):
        result = pd.Timestamp(value)
    elif isinstance(value, str):
        text = value.strip()
        if not (_DATE.fullmatch(text) or _DATETIME.fullmatch(text)):
            raise ValueError(_date_error(name, value))
        try:
            result = pd.Timestamp(text)
        except (ValueError, TypeError):
            raise ValueError(_date_error(name, value)) from None
    else:
        raise ValueError(_date_error(name, value))
    if pd.isna(result):
        raise ValueError(_date_error(name, value))
    return result


def parse_optional_date(value: Any, name: str) -> pd.Timestamp | None:
    """``parse_date`` when ``value`` is given; ``None`` stays ``None``."""
    return None if value is None else parse_date(value, name)


def _date_error(name: str, value: Any) -> str:
    shown = repr(value) if not isinstance(value, str) else repr(value[:40])
    return f"{name} 日期格式不支持：{shown}；请用 'YYYY-MM-DD'、'YYYYMMDD'，或 date / datetime 对象"


def require_adjust(
    label: str, adjust: Any, supported: tuple[str, ...], hints: dict[str, str] | None = None
) -> str:
    """Check an ``adjust`` value against what ``label`` offers; the error says
    what to write instead."""
    if not isinstance(adjust, str):
        raise UnsupportedOptionError(
            f"{label} 的 adjust 必须是字符串，可选：{', '.join(supported)}"
        )
    if adjust in supported:
        return adjust
    if hints and adjust in hints:
        raise UnsupportedOptionError(hints[adjust])
    if adjust in RENAMED_ADJUST:
        raise UnsupportedOptionError(
            f"adjust={adjust!r} 已改名为 {RENAMED_ADJUST[adjust]!r}"
            f"（{label} 可选：{', '.join(supported)}）"
        )
    known = "、".join(ADJUST_VALUES)
    if adjust in ADJUST_VALUES:
        raise UnsupportedOptionError(
            f"{label} 不支持 adjust={adjust!r}；可选：{', '.join(supported)}"
        )
    raise UnsupportedOptionError(
        f"{label} 不认识 adjust={adjust!r}；全部取值：{known}，"
        f"{label} 可选：{', '.join(supported)}"
    )


def reject_legacy(label: str, legacy: dict) -> None:
    """Fail on a 0.6.x keyword that was renamed, naming the new one; any other
    unknown keyword is a plain ``TypeError``."""
    for key in legacy:
        if key in RENAMED_PARAMETERS:
            raise UnsupportedOptionError(
                f"{label} 的参数 {key!r} 已改名为 {RENAMED_PARAMETERS[key]!r}"
            )
    if legacy:
        raise TypeError(f"{label} 收到不认识的参数：{', '.join(sorted(legacy))}")


class DataProvider:
    """Base of every source. Subclasses set ``label`` and override the methods they really have."""

    label = "数据源"

    # -- the shared signatures (keyword-only rule: the entity is positional,
    # everything else is keyword-only) ---------------------------------------------
    def history_ohlc(
        self, symbol, *, start=None, end=None, freq="1d", adjust="none",
        exchange=None, anchor=None, **legacy
    ):
        """OHLCV bars for ``symbol`` (or a list) from ``start`` to ``end`` at ``freq``."""
        raise self._unsupported("history_ohlc")

    def history_window(
        self, symbol, resolution, *, count=300, to=None, forward=False,
        adjust="none", **legacy
    ):
        """TradingView window of ``count`` bars at ``resolution``, ending at ``to``."""
        raise self._unsupported("history_window")

    def search(self, query):
        """Search symbols matching ``query``."""
        raise self._unsupported("search")

    def resolve(self, symbol, *, adjust="none"):
        """Resolve ``symbol`` to this source's canonical identifier."""
        raise self._unsupported("resolve")

    def index_daily_close(self, index, *, start, end):
        """Daily close of ``index`` from ``start`` to ``end``."""
        raise self._unsupported("index_daily_close")

    def index_weights(self, index, *, start, end):
        """Constituent weights of ``index`` from ``start`` to ``end``."""
        raise self._unsupported("index_weights")

    def security_industry(self, symbol, *, as_of, **legacy):
        """Industry of ``symbol`` as of ``as_of``."""
        raise self._unsupported("security_industry")

    def daily_basic(self, symbol, *, start, end):
        """Daily valuation fields of ``symbol`` from ``start`` to ``end``."""
        raise self._unsupported("daily_basic")

    def members_on(self, as_of, **legacy):
        """Index or ETF members on ``as_of``."""
        raise self._unsupported("members_on")

    # -- helpers ----------------------------------------------------------------
    @classmethod
    def capabilities(cls) -> tuple[str, ...]:
        """The methods this source really implements."""
        return tuple(
            name for name in CAPABILITIES
            if getattr(cls, name) is not getattr(DataProvider, name)
        )

    def _unsupported(self, method: str) -> UnsupportedCapabilityError:
        have = "、".join(self.capabilities()) or "（无）"
        return UnsupportedCapabilityError(f"{self.label} 不提供 {method}（可用：{have}）")

    def _reject_options(
        self, *, exchange=None, anchor=None, legacy: dict | None = None,
        allow: tuple[str, ...] = ()
    ) -> None:
        """``exchange`` (TradingView only) and ``anchor`` (Tushare only) passed to
        another source, or a renamed 0.6.x keyword, fail in Chinese."""
        if legacy:
            reject_legacy(self.label, legacy)
        for key, value in (("exchange", exchange), ("anchor", anchor)):
            if value is not None and key not in allow:
                owner = {"exchange": "TradingView", "anchor": "Tushare"}[key]
                raise UnsupportedOptionError(f"{self.label} 不支持参数 {key}（仅 {owner} 有）")

    def __getattr__(self, name: str):
        if name in REMOVED_METHODS:
            raise AttributeError(
                f"{type(self).__name__}.{name} 在 0.7.0 已移除，请改用 {REMOVED_METHODS[name]}"
            )
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")
