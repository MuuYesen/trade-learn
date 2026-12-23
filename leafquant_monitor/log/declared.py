"""The strategy's own declarations written into ``run_start`` (registry facts the platform reads from the log).

Pure functions: the strategy layer calls :func:`declared_registry_fields` with its class attributes and writes the
result into the run identity; the decoder calls :func:`check_registry_fields` on every ``run_start``. Nothing is
guessed: an undeclared field is not written, an invalid declaration is refused.
"""
from __future__ import annotations

import re
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from .decode import FORMAT

_ENUMS = FORMAT["kinds"]["run_start"]["enum"]
_HHMM = re.compile(r"(?:[01]\d|2[0-3]):[0-5]\d")
_CONTROL = re.compile(r"[\x00-\x1f\x7f]")
FIELDS = ("display_name", "timezone", "market", "default_purpose", "trading_calendar", "daily_report_at",
          "decision_interval_ns")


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
    for key, allowed in _ENUMS.items():
        if key in payload and payload[key] not in allowed:
            raise ValueError(f"{key} must be one of {allowed}")
    interval = payload.get("decision_interval_ns")
    if interval is not None and (type(interval) is not int or not 0 < interval <= 2**63 - 1):
        raise ValueError("decision_interval_ns must be a positive integer (nanoseconds)")
    at = payload.get("daily_report_at")
    if at is not None and (not isinstance(at, str) or _HHMM.fullmatch(at) is None):
        raise ValueError('daily_report_at must be "HH:MM"')


def declared_registry_fields(**declared):
    """The declared (non-None) registry fields, validated; unknown names are a programming error."""
    unknown = set(declared) - set(FIELDS)
    if unknown:
        raise TypeError(f"unknown registry fields: {sorted(unknown)}")
    fields = {key: value for key, value in declared.items() if value is not None}
    check_registry_fields(fields)
    return fields
