from datetime import datetime, timezone
import pytest
from tradelearn import metrics


def test_cash_deposit_is_not_investment_return():
    assert metrics.cash_flow_return(100,160,net_flow=50)==pytest.approx(.1)


def test_modified_dietz_weights_actual_timestamps():
    start=datetime(2026,9,1,15,tzinfo=timezone.utc)
    end=datetime(2026,9,2,15,tzinfo=timezone.utc)
    event=datetime(2026,9,2,3,tzinfo=timezone.utc)
    assert metrics.cash_flow_return(100,160,events=[(event,50)],start=start,end=end,
                                   method='modified_dietz')==pytest.approx(.08)


def test_intraday_flow_cannot_claim_end_of_day():
    start=datetime(2026,9,1,15,tzinfo=timezone.utc)
    end=datetime(2026,9,2,15,tzinfo=timezone.utc)
    with pytest.raises(ValueError):
        metrics.cash_flow_return(100,160,events=[(start,50)],start=start,end=end)


def test_modified_dietz_uses_elapsed_time_across_daylight_saving():
    from zoneinfo import ZoneInfo

    local = ZoneInfo("America/New_York")
    start = datetime(2026, 3, 8, 0, tzinfo=local)
    end = datetime(2026, 3, 9, 0, tzinfo=local)
    event = datetime(2026, 3, 8, 12, tzinfo=local)
    expected = 10 / (100 + 50 * 12 / 23)
    assert metrics.cash_flow_return(
        100, 160, events=[(event, 50)], start=start, end=end,
        method="modified_dietz",
    ) == pytest.approx(expected)


def test_repeated_clock_hour_is_a_valid_actual_time_interval():
    from zoneinfo import ZoneInfo

    local = ZoneInfo("America/New_York")
    start = datetime(2026, 11, 1, 1, 30, tzinfo=local, fold=0)
    end = datetime(2026, 11, 1, 1, 30, tzinfo=local, fold=1)
    assert metrics.cash_flow_return(
        100, 160, events=[(end, 50)], start=start, end=end,
    ) == pytest.approx(.1)


@pytest.mark.parametrize("begin,finish,kwargs", [
    (100, 110, {}),
    (0, 10, {"net_flow": 0}),
    (100, 110, {"net_flow": float("nan")}),
    (True, 110, {"net_flow": 0}),
    (100, float("inf"), {"net_flow": 0}),
    (100, 110, {"net_flow": 10, "method": "modified_dietz"}),
    (100, 110, {"net_flow": 0, "method": "unknown"}),
])
def test_rejects_missing_or_invalid_cash_flow_inputs(begin, finish, kwargs):
    with pytest.raises(ValueError):
        metrics.cash_flow_return(begin, finish, **kwargs)


def test_cash_flow_total_must_match_timed_events():
    start = datetime(2026, 9, 1, tzinfo=timezone.utc)
    end = datetime(2026, 9, 2, tzinfo=timezone.utc)
    with pytest.raises(ValueError, match="disagrees"):
        metrics.cash_flow_return(
            100, 160, net_flow=40, events=[(end, 50)], start=start, end=end,
        )
