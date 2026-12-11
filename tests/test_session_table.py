from datetime import datetime
import pytest
from tradelearn.engine.sessions import SessionTable
from tradelearn.core.market_status import status_of, MARKETOPEN, PREOPEN, MARKETHALT, MARKETCLOSED


def test_schedule_returns_the_session_that_contains_or_follows_the_time_in_utc():
    table = SessionTable([(0, '09:00', '12:00'), (0, '13:00', '17:00'), (4, '22:00', '02:00')], tz='Asia/Tokyo')
    # Monday 2026-01-05 09:00-12:00 JST = 00:00-03:00 UTC
    assert table.schedule(datetime(2026, 1, 5, 1)) == (datetime(2026, 1, 5, 0), datetime(2026, 1, 5, 3))
    assert table.schedule(datetime(2026, 1, 5, 3, 30)) == (datetime(2026, 1, 5, 4), datetime(2026, 1, 5, 8))
    # Friday 22:00 JST to Saturday 02:00 JST
    assert table.schedule(datetime(2026, 1, 5, 9)) == (datetime(2026, 1, 9, 13), datetime(2026, 1, 9, 17))


def test_closed_dates_and_validation():
    from datetime import date
    table = SessionTable([(0, '09:00', '10:00')], closed_dates={date(2026, 1, 5)})
    assert table.schedule(datetime(2026, 1, 5, 1)) == (datetime(2026, 1, 12, 9), datetime(2026, 1, 12, 10))
    with pytest.raises(ValueError):
        SessionTable([(7, '09:00', '10:00')])


def test_status_mapping_follows_the_monitor_tables():
    assert status_of('TRADING') == MARKETOPEN and status_of('PRE_OPEN') == PREOPEN
    assert status_of('HALT') == MARKETHALT and status_of('CLOSE') == MARKETCLOSED
    assert status_of('CROSS') is None and status_of('PRE_CLOSE') is None
    assert status_of('PRE_CLOSE', is_trading=False, is_quoting=False) == MARKETCLOSED
    assert status_of('NONE', is_trading=True) == MARKETOPEN


def test_session_window_calendar_follows_the_adapter_window():
    from tradelearn.engine.sessions import SessionWindowCalendar
    window = [(1_767_600_000_000_000_000, 1_767_610_000_000_000_000)]
    calendar = SessionWindowCalendar(lambda: window[0])
    start, end = calendar.schedule(datetime(2026, 1, 5))
    assert (start.year, end - start.replace(microsecond=0)) == (2026, end - start)
    window[0] = None
    start, end = calendar.schedule(datetime(2026, 1, 5))
    assert start == datetime(2026, 1, 5) and (end - start).days == 3650
