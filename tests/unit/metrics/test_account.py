"""Shared account and period figures."""

from datetime import date
from decimal import Decimal

import pandas as pd
import pytest

from tradelearn import metrics


def test_ratios_keep_the_number_type_and_are_unknown_without_a_positive_denominator() -> None:
    assert metrics.rate_bps(Decimal("2.5"), Decimal("1000")) == Decimal("25")
    assert metrics.gross_leverage(150.0, 100.0) == 1.5
    assert metrics.traded_notional_ratio(Decimal("20"), Decimal("100")) == Decimal("0.2")
    assert metrics.one_way_turnover(Decimal("20"), Decimal("100")) == Decimal("0.1")
    for call in (
        metrics.rate_bps,
        metrics.gross_leverage,
        metrics.traded_notional_ratio,
        metrics.one_way_turnover,
    ):
        assert call(None, 100) is None
        assert call(1, None) is None
        assert call(1, 0) is None
    assert metrics.gross_leverage(-1, 100) is None


def test_drawdown_episodes_are_deepest_first_and_keep_the_given_dates() -> None:
    dates = [f"2026-01-{day:02d}" for day in (5, 6, 7, 9, 12, 13, 14)]
    drawdowns = [0.0, -0.1, None, 0.0, -0.3, -0.2, -0.25]
    assert metrics.drawdown_episodes(dates, drawdowns) == [
        dict(
            start="2026-01-09",
            trough="2026-01-12",
            recovered=None,
            depth=-0.3,
            duration_days=5,
            recovery_days=None,
        ),
        dict(
            start="2026-01-05",
            trough="2026-01-06",
            recovered="2026-01-09",
            depth=-0.1,
            duration_days=4,
            recovery_days=3,
        ),
    ]
    assert len(metrics.drawdown_episodes(dates, drawdowns, top=1)) == 1
    stamps = pd.date_range("2026-01-05", periods=3, tz="UTC")
    assert metrics.drawdown_episodes(stamps, [-0.1, -0.2, 0.0])[0]["start"] == stamps[0]


def test_monthly_returns_compound_by_calendar_month() -> None:
    rows = metrics.monthly_returns(
        ["2025-12-31", "2026-01-05", "2026-01-06", date(2026, 3, 2)], [0.1, 0.1, -0.1, None]
    )
    assert [row["year"] for row in rows] == [2025, 2026]
    assert rows[0]["months"][11] == pytest.approx(0.1) and rows[0]["total"] == pytest.approx(0.1)
    assert rows[1]["months"][0] == pytest.approx(-0.01) and rows[1]["months"][2] is None
    assert rows[1]["total"] == pytest.approx(-0.01)


def test_concentration_discloses_missing_weights() -> None:
    assert metrics.concentration([0.5, -0.3, None]) == dict(
        count=3,
        top5=0.8,
        top10=0.8,
        hhi=pytest.approx(0.34),
        max_single=0.5,
        coverage=dict(n=2, of=3),
    )
    assert metrics.concentration([]) == dict(
        count=0, top5=0, top10=0, hhi=0, max_single=0, coverage=None
    )
    assert metrics.concentration([None, None]) == dict(
        count=2, top5=None, top10=None, hhi=None, max_single=None, coverage=None
    )


def test_figures_of_values_that_cannot_be_divided_are_unknown():
    from datetime import datetime

    from tradelearn.metrics import account

    assert account.rate_bps("1", 1) is None
    assert account.gross_leverage("1", 1) is None
    assert account.traded_notional_ratio("1", 1) is None
    assert account.one_way_turnover("1", 1) is None
    assert account._day(datetime(2026, 1, 2, 3)) == datetime(2026, 1, 2).date()
    assert account._day(7) is None  # a label that is not a date
