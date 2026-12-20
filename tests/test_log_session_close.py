from datetime import datetime, timezone

import pytest

from leafquant_monitor.log import session_close


def utc(hour, minute=0, second=0):
    return datetime(2026, 11, 27, hour, minute, second, tzinfo=timezone.utc)


def test_close_runs_at_early_close_and_retries_until_recorded(tmp_path):
    calendar = session_close.SessionClose('XNYS', tmp_path)
    calls = []

    def observe(session):
        calls.append(session)
        return len(calls) > 1

    assert not calendar.poll(utc(17, 59), observe)
    assert not calendar.poll(utc(18), observe)
    assert calendar.poll(utc(18, 1), observe)
    assert not session_close.SessionClose('XNYS', tmp_path).poll(utc(18, 2), observe)
    assert [session.day.isoformat() for session in calls] == ['2026-11-27', '2026-11-27']
    assert calls[0].close_at == utc(18)
    assert calls[0].previous_day.isoformat() == '2026-11-25'
    assert calls[0].next_close_at == datetime(2026, 11, 30, 21, tzinfo=timezone.utc)


def test_missed_window_is_sampled_late_with_backoff_until_recorded(tmp_path):
    calendar = session_close.SessionClose('XNYS', tmp_path)
    calls = []

    def observe(session):
        calls.append((session.late, session.day.isoformat()))
        if len(calls) < 3:
            raise ConnectionError('gateway down')
        return True

    assert not calendar.poll(utc(18, 5), lambda _: False)  # on-time failure: retried every poll
    with pytest.raises(ConnectionError):
        calendar.poll(utc(18, 16), observe)
    assert not calendar.poll(utc(18, 16, 20), observe)  # inside the first 30 s backoff
    with pytest.raises(ConnectionError):
        calendar.poll(utc(18, 17), observe)
    assert not calendar.poll(utc(18, 17, 30), observe)  # backoff doubled to 60 s
    assert calendar.poll(utc(18, 18), observe)
    assert calls == [(True, '2026-11-27')] * 3
    assert (tmp_path / 'close-XNYS-2026-11-27.recorded').read_text().strip().endswith('late')
    assert not calendar.poll(utc(18, 30), lambda _: pytest.fail('recorded twice'))


def test_restart_samples_the_latest_unrecorded_close_at_once(tmp_path):
    seen = []
    assert session_close.SessionClose('XNYS', tmp_path).poll(
        datetime(2026, 11, 28, 5, tzinfo=timezone.utc), lambda s: seen.append(s) or True)
    session, = seen
    assert session.late and session.day.isoformat() == '2026-11-27'
    assert session.close_at == utc(18) and session.next_open_at == datetime(2026, 11, 30, 14, 30, tzinfo=timezone.utc)
    assert not session_close.SessionClose('XNYS', tmp_path).poll(
        datetime(2026, 11, 28, 6, tzinfo=timezone.utc), lambda _: pytest.fail('recorded twice'))


def test_no_late_sample_once_the_next_session_has_opened(tmp_path):
    calendar = session_close.SessionClose('XNYS', tmp_path)
    assert not calendar.poll(datetime(2026, 11, 30, 14, 30, tzinfo=timezone.utc), lambda _: pytest.fail('after open'))
    # Thanksgiving is not a session: the unrecorded 11-25 close stays eligible until 11-27 opens.
    seen = []
    assert calendar.poll(datetime(2026, 11, 26, 21, tzinfo=timezone.utc), lambda s: seen.append(s) or True)
    assert seen[0].day.isoformat() == '2026-11-25' and seen[0].late


def test_on_time_sample_is_not_marked_late(tmp_path):
    seen = []
    assert session_close.SessionClose('XNYS', tmp_path).poll(utc(18, 1), lambda s: seen.append(s) or True)
    assert not seen[0].late
    assert not (tmp_path / 'close-XNYS-2026-11-27.recorded').read_text().strip().endswith('late')


def test_payload_is_self_contained_and_late_samples_carry_no_pnl(tmp_path):
    seen = []
    session_close.SessionClose('XNYS', tmp_path).poll(utc(18, 1), lambda s: seen.append(s) or True)
    on_time = session_close.session_close_payload(
        seen[0], account={'equity': '1', 'ccy': 'USD'}, pnl={'amount': '0', 'currency': 'USD'}, snapshot_seq=9)
    assert on_time['trade_date'] == '2026-11-27' and on_time['account']['ccy'] == 'USD' and on_time['pnl']
    assert on_time['snapshot_seq'] == 9 and 'late_sample' not in on_time
    late = session_close.session_close_payload(
        session_close.CloseSession(**dict(vars(seen[0]), late=True)), account={'equity': '1', 'ccy': 'USD'},
        pnl={'amount': '0'})
    assert late['late_sample'] is True and 'pnl' not in late
    with pytest.raises(ValueError, match='ccy'):
        session_close.session_close_payload(seen[0], account={'equity': '1'})
