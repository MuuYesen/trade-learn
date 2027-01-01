"""The strategy's own declarations written into ``run_start`` (registry facts the platform reads from the log).

Pure functions: the strategy layer calls :func:`declared_registry_fields` with its class attributes and writes the
result into the run identity; the decoder calls :func:`check_registry_fields` on every ``run_start``. Nothing is
guessed: an undeclared field is not written, an invalid declaration is refused.
"""
from __future__ import annotations

import re
from datetime import date
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from .decode import FORMAT

_ENUMS = FORMAT["kinds"]["run_start"]["enum"]
_CONTROL = re.compile(r"[\x00-\x1f\x7f]")
FIELDS = ("display_name", "timezone", "market", "trading_calendar",
          "decision_interval_ns", "expected_order_interval_seconds", "log_lead_seconds", "log_tail_seconds")
# The registry facts ``cerebro.run(monitor={...})`` can declare; ``MonitorSettings.declarations`` carries the same for
# a directly built Nautilus strategy. The exchange calendar comes from ``cerebro.addcalendar()`` / the data feeds.
RUN_KEYS = FIELDS
DECLARATION_KEYS = ("calendar", "benchmark") + FIELDS


def check_declarations(values):
    """The validated declaration dict of ``MonitorSettings``; unknown names are refused, never dropped."""
    values = dict(values or {})
    unknown = set(values) - set(DECLARATION_KEYS)
    if unknown:
        raise ValueError(f"unknown monitor declarations: {sorted(unknown)}")
    for key in ("calendar", "benchmark"):
        if key in values and (not isinstance(values[key], str) or not values[key].strip()):
            raise ValueError(f"{key} must be a non-empty string")
    check_registry_fields({k: v for k, v in values.items() if k in FIELDS})
    return values
# When logs are due around a session of the declared exchange calendar: from this long before the open (negative = a grace
# after it) until this long after the close.
_SECONDS = {"log_lead_seconds": (-3600, 3600), "log_tail_seconds": (0, 3600)}
_MARKET = re.compile(r"[A-Z]{2,8}")


def check_registry_fields(payload):
    """Raise ValueError for a present registry field that is not valid; absent fields are fine."""
    name = payload.get("display_name")
    if name is not None and (not isinstance(name, str) or not name.strip() or name != name.strip()
                             or len(name) > 100 or _CONTROL.search(name)):
        raise ValueError("display_name must be a non-empty single-line string of at most 100 characters")
    zone = payload.get("timezone")
    if zone is not None:
        try:
            ZoneInfo(zone)
        except (ZoneInfoNotFoundError, ValueError, TypeError, OSError) as error:
            raise ValueError(f"timezone must be an IANA time zone name: {zone!r}") from error
    market = payload.get("market")
    if market is not None and (not isinstance(market, str) or not _MARKET.fullmatch(market)):
        raise ValueError("market must be a short upper-case code such as US or JP")
    for key, (low, high) in _SECONDS.items():
        value = payload.get(key)
        if value is not None and (type(value) is not int or not low <= value <= high):
            raise ValueError(f"{key} must be an integer number of seconds between {low} and {high}")
    for key, allowed in _ENUMS.items():
        if key in payload and payload[key] not in allowed:
            raise ValueError(f"{key} must be one of {allowed}")
    interval = payload.get("decision_interval_ns")
    if interval is not None and (type(interval) is not int or not 0 < interval <= 2**63 - 1):
        raise ValueError("decision_interval_ns must be a positive integer (nanoseconds)")
    expected = payload.get("expected_order_interval_seconds")
    if expected is not None and (type(expected) is not int or not 0 < expected <= 10**9):
        raise ValueError("expected_order_interval_seconds must be a positive integer (seconds)")
    if "run_type" in payload or any(k in payload for k in ("history_start", "history_end", "bar_interval_ns")):
        _check_backtest_fields(payload)


def declared_registry_fields(**declared):
    """The declared (non-None) registry fields, validated; unknown names are a programming error."""
    unknown = set(declared) - set(FIELDS)
    if unknown:
        raise TypeError(f"unknown registry fields: {sorted(unknown)}")
    fields = {key: value for key, value in declared.items() if value is not None}
    check_registry_fields(fields)
    return fields


def _check_backtest_fields(payload):
    """A backtest summary declares its run type, inclusive history dates and the coarsest bar granularity together."""
    if payload.get("run_type") != "backtest" or not all(k in payload for k in ("history_start", "history_end", "bar_interval_ns")):
        raise ValueError("run_type 'backtest' with history_start, history_end and bar_interval_ns (all together) required")
    try:
        start, end = (date.fromisoformat(payload[k]) for k in ("history_start", "history_end"))
    except (TypeError, ValueError) as error:
        raise ValueError("history_start/history_end must be YYYY-MM-DD dates") from error
    if not start <= end or (end - start).days + 1 > 366:
        raise ValueError("history_start..history_end must be ordered and at most 366 days")
    interval = payload["bar_interval_ns"]
    if type(interval) is not int or not 0 < interval <= 2**63 - 1:
        raise ValueError("bar_interval_ns must be a positive integer (nanoseconds)")


_SHARE_TYPES = frozenset({"Equity"})
_CONTRACT_TYPES = frozenset({"FuturesContract", "FuturesSpread", "OptionContract", "OptionSpread", "BinaryOption",
                            "BettingInstrument"})


def quantity_unit(public_type, base_currency, quote_currency=None):
    """The unit of an instrument's quantity from Nautilus' standard instrument facts, or ``None`` (never guessed):
    equities trade in ``shares``, futures/options in ``contracts``, and an instrument with a base currency (currency
    pair, crypto, CFD) in that base currency's code (BTCUSD CFD -> ``BTC``). A base currency equal to the quote
    currency (an adapter that fills both with the account currency) does not name the traded asset: no unit."""
    if public_type in _SHARE_TYPES:
        return "shares"
    if public_type in _CONTRACT_TYPES:
        return "contracts"
    code = None if base_currency is None else str(getattr(base_currency, "code", base_currency))
    quote = None if quote_currency is None else str(getattr(quote_currency, "code", quote_currency))
    if code and code == quote:
        return None
    return code or None
