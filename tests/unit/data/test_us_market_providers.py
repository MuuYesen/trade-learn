"""Offline contract checks for State Street SPY and sector-fund holdings."""

from io import BytesIO

import pandas as pd
import pytest

from tradelearn.data import market_data_provider

Workbook = pytest.importorskip("openpyxl").Workbook
pytest.importorskip("pyarrow")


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
    raw = tmp_path / "ssga-spy" / "raw" / "2024-03-04"
    assert sorted(path.name for path in raw.iterdir()) == sorted(f"{fund}.xlsx" for fund in funds)
    assert all((raw / f"{fund}.xlsx").read_bytes() == payload for fund, payload in funds.items())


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
    assert not (tmp_path / "ssga-spy" / "raw").exists()  # nothing is archived from a rejected set
    with pytest.raises(FileNotFoundError):
        provider.snapshot("2024-03-04")


def test_ssga_snapshot_is_rebuilt_from_the_archived_raw_workbooks(tmp_path):
    """Replaying one day's original xlsx set reproduces the parsed snapshot."""
    funds = _workbooks()
    first = market_data_provider("ssga", cache_root=tmp_path / "a", transport=funds.__getitem__)
    day = first.refresh()
    raw = tmp_path / "a" / "ssga-spy" / "raw" / day.date().isoformat()
    replay = market_data_provider(
        "ssga",
        cache_root=tmp_path / "b",
        transport=lambda fund: (raw / f"{fund}.xlsx").read_bytes(),
    )
    assert replay.refresh() == day
    pd.testing.assert_frame_equal(replay.snapshot(day), first.snapshot(day))


def _workbook_with_sedol(fund, rows):
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "holdings"
    sheet.append(["Ticker Symbol:", fund])
    sheet.append(["Holdings:", "As of 30-Dec-2026"])
    sheet.append(["Name", "Ticker", "Identifier", "SEDOL", "Weight", "Sector"])
    for ticker, sedol, percent in rows:
        sheet.append(["Example", ticker, "ID", sedol, percent, "-"])
    output = BytesIO()
    workbook.save(output)
    return output.getvalue()


def test_ssga_accepts_a_short_futures_hedge_line_but_not_a_short_equity(tmp_path):
    """2026-12-30 XLP carried an index-futures line at -0.002286 (no SEDOL): not an equity, so it is left out, not an error."""
    provider = market_data_provider("ssga", cache_root=tmp_path, transport={}.__getitem__)
    day, weights = provider._holdings("XLP", _workbook_with_sedol("XLP", [("AAA", "2000001", 99.9), ("IXRH7", "-", -0.002286)]))
    assert day == pd.Timestamp("2026-12-30") and weights == {"AAA": 99.9}
    with pytest.raises(ValueError, match="equity weight"):
        provider._holdings("XLP", _workbook_with_sedol("XLP", [("AAA", "2000001", 100.1), ("BBB", "2000002", -0.1)]))


def test_ssga_parses_the_real_xlp_workbook_of_2026_12_30(tmp_path):
    from pathlib import Path

    raw = (Path(__file__).parent / "fixtures" / "ssga_xlp_20261230.xlsx").read_bytes()
    provider = market_data_provider("ssga", cache_root=tmp_path, transport={}.__getitem__)
    day, weights = provider._holdings("XLP", raw)
    assert day == pd.Timestamp("2026-12-30")
    assert "IXRH7" not in weights and all(weight >= 0 for weight in weights.values())
    assert 99 < sum(weights.values()) < 100
