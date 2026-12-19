from datetime import datetime, timezone

from leafquant_monitor.log.session_close_observer import SessionCloseObserver


def utc(hour, minute=0, second=0):
    return datetime(2026, 11, 27, hour, minute, second, tzinfo=timezone.utc)  # early close day: 18:00 UTC


def _observer(tmp_path, *, account_ts, benchmark=None, declared=False, now=None):
    out, requested = [], []
    clock = {'now': now or utc(18, 1)}
    obs = SessionCloseObserver(
        'XNYS', tmp_path, emit=lambda kind, payload, **kw: out.append((kind, payload, kw)),
        account_scalars=lambda: (dict(equity='100', ccy='USD'), account_ts(clock['now'])),
        benchmark_close=(lambda day: benchmark) if declared else None,
        request_benchmark=requested.append if declared else None, clock=lambda: clock['now'])
    return obs, out, requested, clock


def ns(moment):
    return int(moment.timestamp() * 1e9)


def test_close_is_written_once_after_the_close_with_a_fresh_account_state(tmp_path):
    obs, out, _, clock = _observer(tmp_path, account_ts=lambda now: ns(now))
    clock['now'] = utc(17, 59)
    assert obs.poll(utc(17, 59)) is False and out == []
    clock['now'] = utc(18, 1)
    assert obs.poll(utc(18, 1)) is True
    kind, payload, kw = out[0]
    assert kind == 'session_close' and payload['trade_date'] == '2026-11-27' and payload['account']['ccy'] == 'USD'
    assert 'late_sample' not in payload and kw['ts'] == ns(utc(18, 1))
    clock['now'] = utc(18, 2)
    assert obs.poll(utc(18, 2)) is False and len(out) == 1  # receipt: never twice


def test_stale_account_state_waits_instead_of_claiming_the_close(tmp_path):
    obs, out, _, _ = _observer(tmp_path, account_ts=lambda now: ns(utc(17, 59)))
    assert obs.poll(utc(18, 1)) is False and out == []


def test_on_time_close_waits_for_the_declared_benchmark_late_close_does_not(tmp_path):
    obs, out, requested, clock = _observer(tmp_path, account_ts=lambda now: ns(now), declared=True)
    assert obs.poll(utc(18, 1)) is False and requested == ['2026-11-27'] and out == []
    clock['now'] = utc(18, 16)  # window over: the late sample may omit the unobtainable benchmark
    assert obs.poll(utc(18, 16)) is True
    assert out[0][1]['late_sample'] is True and 'benchmark' not in out[0][1]


def test_benchmark_is_recorded_when_it_has_arrived(tmp_path):
    bench = dict(instrument_id='SPY.XNAS', close='500.1', source='request_bars')
    obs, out, requested, _ = _observer(tmp_path, account_ts=lambda now: ns(now), benchmark=bench, declared=True)
    assert obs.poll(utc(18, 1)) is True and requested == [] and out[0][1]['benchmark'] == bench
