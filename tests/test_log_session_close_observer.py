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


def test_a_late_benchmark_and_its_final_revision_are_written_as_higher_revs(tmp_path):
    out, requested = [], []
    clock = {"now": utc(18, 16)}
    bench = {"value": None}
    obs = SessionCloseObserver(
        "XNYS", tmp_path, emit=lambda kind, payload, **kw: out.append((kind, payload)),
        account_scalars=lambda: (dict(equity="100", ccy="USD"), ns(clock["now"])),
        benchmark_close=lambda day: bench["value"], request_benchmark=requested.append, clock=lambda: clock["now"])
    assert obs.poll(clock["now"]) is True                       # late close without its benchmark: rev 0
    assert out[0][1]["late_sample"] is True and "benchmark" not in out[0][1] and "rev" not in out[0][1]
    clock["now"] = utc(18, 40)
    bench["value"] = dict(instrument_id="SPX.CBOE", close="7302.84", source="request_bars")   # an early value
    obs.poll(clock["now"])
    bench["value"] = dict(instrument_id="SPX.CBOE", close="7301.33", source="request_bars")   # the final daily bar
    clock["now"] = utc(19, 20)
    obs.poll(clock["now"])
    revs = [(p.get("rev", 0), p.get("benchmark", {}).get("close")) for _, p in out]
    assert revs == [(0, None), (1, "7302.84"), (2, "7301.33")]  # readers take the greatest rev
    assert requested and all(day == "2026-11-27" for day in requested)  # re-requested while the day may still change
    clock["now"] = utc(19, 21)
    obs.poll(clock["now"])
    assert len(out) == 3                                        # unchanged value: nothing more is written


def _observer_in(tmp_path, out, clock, bench):
    return SessionCloseObserver(
        "XNYS", tmp_path, emit=lambda kind, payload, **kw: out.append(payload),
        account_scalars=lambda: (dict(equity="100", ccy="USD"), ns(clock["now"])),
        benchmark_close=lambda day: bench["value"], request_benchmark=lambda day: None, clock=lambda: clock["now"])


def test_rev_continues_across_a_restart_and_is_never_outranked_by_an_older_run(tmp_path):
    out, clock, bench = [], {"now": utc(18, 16)}, {"value": None}
    first = _observer_in(tmp_path, out, clock, bench)
    first.poll(clock["now"])                                     # run 1: rev 0 without benchmark
    clock["now"] = utc(18, 40)
    bench["value"] = dict(instrument_id="SPX.CBOE", close="7302.84", source="request_bars")
    first.poll(clock["now"])                                     # run 1: rev 1
    # the process restarts: a new observer on the same state directory
    clock["now"] = utc(19, 0)
    bench["value"] = dict(instrument_id="SPX.CBOE", close="7301.33", source="request_bars")
    second = _observer_in(tmp_path, out, clock, bench)
    second.poll(clock["now"])                                    # run 2 keeps refining: rev 2, not 0 or 1 again
    assert [p.get("rev", 0) for p in out] == [0, 1, 2]
    assert out[-1]["benchmark"]["close"] == "7301.33"


def test_a_close_rewritten_after_a_crash_before_its_receipt_gets_a_higher_rev(tmp_path):
    out, clock, bench = [], {"now": utc(18, 1)}, {"value": dict(instrument_id="SPX.CBOE", close="1", source="request_bars")}
    first = _observer_in(tmp_path, out, clock, bench)
    first.poll(clock["now"])
    (tmp_path / "close-XNYS-2026-11-27.recorded").unlink()      # the receipt was lost with the crash
    again = _observer_in(tmp_path, out, clock, bench)
    again.poll(clock["now"])
    assert [p.get("rev", 0) for p in out][:2] == [0, 1]


def _benchmark_window(day, now):
    """The (start, end) the strategy asks Nautilus for when the clock reads ``now`` (a datetime)."""
    from types import SimpleNamespace
    from leafquant_monitor.strategy import TradeLogStrategy
    asked = []
    fake = SimpleNamespace(monitor_benchmark_instrument='SPX.CBOE', _wall_ns=lambda: int(now.timestamp() * 1e9),
                           request_bars=lambda bar_type, start, end: asked.append((start, end)))
    TradeLogStrategy._request_benchmark(fake, day)
    return asked[0]


def test_benchmark_request_never_ends_in_the_future():
    from datetime import datetime, timedelta, timezone
    now = datetime(2026, 12, 23, 6, 0, 30, 123456, tzinfo=timezone.utc)
    for day in ("2026-12-23", "2026-12-22"):  # close day is today / yesterday: +2 days would be in the future
        start, end = _benchmark_window(day, now)
        assert end <= now and start < end
    assert _benchmark_window("2026-12-23", now)[1] == now
    # an old close day keeps its full +-2 day window
    start, end = _benchmark_window("2026-12-10", now)
    assert (start, end) == (datetime(2026, 12, 8, tzinfo=timezone.utc), datetime(2026, 12, 12, tzinfo=timezone.utc))
