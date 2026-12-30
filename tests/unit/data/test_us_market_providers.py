"""Offline contract checks for State Street holdings and TWS daily history."""

from datetime import date, timedelta
from io import BytesIO
from types import SimpleNamespace

import pandas as pd
import pytest

from tradelearn.data import market_data_provider

get_calendar = pytest.importorskip("exchange_calendars").get_calendar
RequestError = pytest.importorskip("ib_async").RequestError
Workbook = pytest.importorskip("openpyxl").Workbook
pytest.importorskip("pyarrow")
pytest.importorskip("filelock")


def _workbook(day, holdings):
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "holdings"
    sheet.append(["Ticker Symbol:", "SPY"])
    sheet.append(["Holdings:", day])
    sheet.append(["Name", "Ticker", "Weight", "Sector"])
    for ticker, percent, sector in holdings:
        sheet.append(["Example", ticker, percent, sector])
    output = BytesIO()
    workbook.save(output)
    return output.getvalue()


def test_ssga_only_exposes_observed_snapshots_and_sectors(tmp_path):
    """Archive the workbook date and preserve an unknown industry."""
    data = _workbook(
        "As of 04-Mar-2024",
        [("ALFA", 75, "Information Technology"), ("BETA B", 24, "-"), ("-", 1, "-")],
    )
    provider = market_data_provider("ssga", cache_root=tmp_path, transport=lambda: data)
    assert provider.refresh() == pd.Timestamp("2024-03-04")
    assert provider.members_on("2024-03-04") == {"ALFA", "BETA.B"}
    assert provider.security_industry("ALFA", "2024-03-04") == {
        "l1_code": "45",
        "l1_name": "Information Technology",
    }
    assert provider.security_industry("BETA.B", "2024-03-04") is None
    weights = provider.index_weights("SPY", "2024-03-01", "2024-03-05")
    assert weights["weight"].tolist() == pytest.approx([75 / 99, 24 / 99])
    assert weights["date"].unique().tolist() == [pd.Timestamp("2024-03-04")]
    with pytest.raises(FileNotFoundError):
        provider.snapshot("2024-03-01")


class _HistoricalClient:
    """TWS-compatible test double with explicit simulated response revisions."""

    def __init__(self, today=date(2024, 3, 12)):
        self.calls = []
        self.today = today
        self.variation = 0
        self.missing = None
        self.failures = []
        self.calendar = get_calendar("XNYS")

    def reqHistoricalData(self, contract, **request):
        self.calls.append((contract, request))
        if self.failures:
            raise self.failures.pop(0)
        end = (
            request["endDateTime"].date() - timedelta(days=1)
            if request["endDateTime"]
            else self.today
        )
        count, unit = request["durationStr"].split()
        start = end - timedelta(days=int(count) * (365 if unit == "Y" else 1))
        sessions = self.calendar.sessions_in_range(start, end)
        value = 20.0 + self.variation - (request["whatToShow"] == "ADJUSTED_LAST")
        return [
            SimpleNamespace(
                date=day.date(), open=value, high=value, low=value, close=value, volume=100
            )
            for day in sessions
            if day.date() != self.missing
        ]


def test_ibkr_backfill_incremental_and_adjustment_separate(tmp_path, monkeypatch):
    """Read cached coverage across provider lifetimes and request just the new tail."""
    client = _HistoricalClient()
    provider = market_data_provider("ibkr", client=client, cache_root=tmp_path, min_interval=0)
    first = provider.security_daily("SPY", "2022-03-04", "2024-03-04")
    assert len(first) == len(client.calendar.sessions_in_range("2022-03-04", "2024-03-04"))
    assert len(client.calls) == 3
    assert first["amount"].iat[0] == 2000
    assert client.calls[0][0].primaryExchange == "ARCA"
    provider = market_data_provider("ibkr", client=client, cache_root=tmp_path, min_interval=0)
    assert provider.security_daily("SPY", "2024-03-04", "2024-03-04")["close"].iat[0] == 20
    assert len(client.calls) == 3
    assert len(provider.security_daily("SPY", "2024-03-04", "2024-03-05")) == 2
    assert len(client.calls) == 4
    assert client.calls[-1][1]["durationStr"] == "9 D"
    # A new price basis at the seam forces a consistent rebuild.
    client.variation = 2
    rebuilt = provider.security_daily("SPY", "2022-03-04", "2024-03-06")
    assert set(rebuilt["close"]) == {22.0}
    # Use a recent simulated calendar to exercise the current-time-only adjusted request.
    monkeypatch.setattr(pd.Timestamp, "now", lambda tz: pd.Timestamp("2024-03-12", tz=tz))
    client.today = date(2024, 3, 12)
    adjusted = provider.index_daily_close("SPY", "2024-03-04", "2024-03-06")
    assert adjusted.tolist() == [21.0, 21.0, 21.0]
    assert adjusted.index.tz is None
    assert client.calls[-1][1]["whatToShow"] == "ADJUSTED_LAST"
    assert client.calls[-1][1]["endDateTime"] == ""


def test_ibkr_does_not_cache_missing_session(tmp_path):
    """Fail on gaps and allow the same request to succeed when data arrives."""
    client = _HistoricalClient()
    provider = market_data_provider("ibkr", client=client, cache_root=tmp_path, min_interval=0)
    client.missing = date(2024, 3, 5)
    with pytest.raises(ValueError, match="missing 1 sessions"):
        provider.security_daily("SPY", "2024-03-04", "2024-03-06")
    client.missing = None
    assert len(provider.security_daily("SPY", "2024-03-04", "2024-03-06")) == 3
    assert len(client.calls) == 2


def test_ibkr_retries_pacing_and_excludes_unclosed_session(tmp_path, monkeypatch):
    """Retry a pacing error and exclude an early-close session before its actual close."""
    monkeypatch.setattr(
        pd.Timestamp, "now", lambda tz: pd.Timestamp("2024-07-03T16:00Z").tz_convert(tz)
    )
    sleeps = []
    monkeypatch.setattr("tradelearn.data.ibkr.time.sleep", sleeps.append)
    client = _HistoricalClient()
    client.failures = [RequestError(1, 162, "historical data request pacing violation")]
    provider = market_data_provider("ibkr", client=client, cache_root=tmp_path)
    bars = provider.security_daily("SPY", "2024-07-02", "2024-07-04")
    assert len(bars) == 1
    assert bars.index[0][0].date() == date(2024, 7, 2)
    assert len(client.calls) == 2
    assert max(sleeps) == pytest.approx(20, abs=0.1)
    assert provider.security_daily("SPY", "2024-07-03", "2024-07-04").empty
