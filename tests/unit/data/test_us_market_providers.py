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


def _workbook(fund, day, holdings):
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "holdings"
    sheet.append(["Ticker Symbol:", fund])
    sheet.append(["Holdings:", day])
    sheet.append(["Name", "Ticker", "Weight", "Sector"])
    for ticker, percent, sector in holdings:
        sheet.append(["Example", ticker, percent, sector])
    output = BytesIO()
    workbook.save(output)
    return output.getvalue()


_SECTOR_EXPECTATIONS = [
    ("XLB", "MTRL", "15", "Materials"),
    ("XLC", "COMM", "50", "Communication Services"),
    ("XLE", "ENGY", "10", "Energy"),
    ("XLF", "FNCE", "40", "Financials"),
    ("XLI", "INDS", "20", "Industrials"),
    ("XLK", "TECH B", "45", "Information Technology"),
    ("XLP", "STPL", "30", "Consumer Staples"),
    ("XLRE", "PROP", "60", "Real Estate"),
    ("XLU", "UTIL", "55", "Utilities"),
    ("XLV", "HCAR", "35", "Health Care"),
    ("XLY", "DISC", "25", "Consumer Discretionary"),
]
_HOLDINGS_DAY = "As of 04-Mar-2024"


def _workbooks(*, unmatched=False):
    """Build independent sector workbooks, with a sector-fund-only holding."""
    funds = {
        fund: _workbook(fund, _HOLDINGS_DAY, [(ticker, 90, "-"), ("EXTRA", 9, "-")])
        for fund, ticker, _, _ in _SECTOR_EXPECTATIONS
    }
    spy = [(ticker, 9, "-") for _, ticker, _, _ in _SECTOR_EXPECTATIONS]
    if unmatched:
        spy.append(("NOSECTOR", 1, "-"))
    funds["SPY"] = _workbook("SPY", _HOLDINGS_DAY, [*spy, ("-", 1, "-")])
    return funds


@pytest.mark.parametrize("unmatched", [False, True])
def test_ssga_only_exposes_observed_snapshots_and_sectors(tmp_path, unmatched):
    """Measure coverage against SPY independently of sector-only holdings and labels."""
    funds = _workbooks(unmatched=unmatched)
    provider = market_data_provider("ssga", cache_root=tmp_path, transport=funds.__getitem__)
    day = provider.refresh()
    assert day == pd.Timestamp("2024-03-04")
    expected = {ticker.replace(" ", ".") for _, ticker, _, _ in _SECTOR_EXPECTATIONS}
    if unmatched:
        expected.add("NOSECTOR")
    assert provider.members_on(day) == expected
    snapshot = provider.snapshot(day).set_index("symbol")
    classified = snapshot["l1_code"].notna()
    assert classified.mean() == pytest.approx(11 / len(expected))
    assert snapshot.loc[classified, "weight"].sum() == pytest.approx(0.99 if unmatched else 1.0)
    for _, ticker, code, name in _SECTOR_EXPECTATIONS:
        assert provider.security_industry(ticker.replace(" ", "."), day) == {
            "l1_code": code,
            "l1_name": name,
        }
    assert provider.security_industry("NOSECTOR", day) is None
    weights = provider.index_weights("SPY", "2024-03-01", "2024-03-05")
    assert weights["weight"].sum() == pytest.approx(1.0)
    assert weights["date"].unique().tolist() == [day]
    with pytest.raises(FileNotFoundError):
        provider.snapshot("2024-03-01")


def test_ssga_rejects_future_reclassification_and_mixed_snapshot_dates(tmp_path):
    """Refuse a mixed-date classification or cross-fund conflict without writing a snapshot."""
    funds = _workbooks()
    provider = market_data_provider("ssga", cache_root=tmp_path, transport=funds.__getitem__)
    funds["XLY"] = _workbook("XLY", "As of 05-Mar-2024", [("DISC", 100, "-")])
    with pytest.raises(ValueError, match="differs from SPY"):
        provider.refresh()
    funds["XLY"] = _workbook("XLY", _HOLDINGS_DAY, [("TECH B", 100, "-")])
    with pytest.raises(ValueError, match="multiple sector funds"):
        provider.refresh()
    with pytest.raises(FileNotFoundError):
        provider.snapshot("2024-03-04")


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
