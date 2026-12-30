import pytest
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


def test_on_time_account_close_is_emitted_before_requesting_the_benchmark(tmp_path):
    obs, out, requested, _ = _observer(tmp_path, account_ts=ns, declared=True)
    assert obs.poll(utc(18, 1)) is True and requested == ['2026-11-27']
    assert len(out) == 1 and 'late_sample' not in out[0][1] and 'benchmark' not in out[0][1]
    assert obs.poll(utc(18, 16)) is False and len(out) == 1


def test_benchmark_is_recorded_when_it_has_arrived(tmp_path):
    bench = dict(instrument_id='SPY.XNAS', close='500.1', source='request_bars')
    obs, out, requested, _ = _observer(tmp_path, account_ts=lambda now: ns(now), benchmark=bench, declared=True)
    assert obs.poll(utc(18, 1)) is True and requested == [] and out[0][1]['benchmark'] == bench


def test_a_late_benchmark_and_its_final_revision_are_written_as_higher_revs(tmp_path):
    out, requested = [], []
    clock = {"now": utc(18, 1)}
    bench = {"value": None}
    obs = SessionCloseObserver(
        "XNYS", tmp_path, emit=lambda kind, payload, **kw: out.append((kind, payload)),
        account_scalars=lambda: (dict(equity="100", ccy="USD"), ns(clock["now"])),
        benchmark_close=lambda day: bench["value"], request_benchmark=requested.append, clock=lambda: clock["now"])
    assert obs.poll(clock["now"]) is True
    assert "late_sample" not in out[0][1] and "benchmark" not in out[0][1] and "rev" not in out[0][1]
    clock["now"] = utc(18, 40)
    bench["value"] = dict(instrument_id="SPX.CBOE", close="7302.84", source="request_bars")   # an early value
    obs.poll(clock["now"])
    bench["value"] = dict(instrument_id="SPX.CBOE", close="7301.33", source="request_bars")   # the final daily bar
    clock["now"] = utc(19, 20)
    obs.poll(clock["now"])
    revs = [(p.get("rev", 0), p.get("benchmark", {}).get("close")) for _, p in out]
    assert revs == [(0, None), (1, "7302.84"), (2, "7301.33")]  # readers take the greatest rev
    assert requested and all(day == "2026-11-27" for day in requested)
    assert all(p["account"] == out[0][1]["account"] and "late_sample" not in p for _, p in out)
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


def test_benchmark_request_has_no_end_when_the_window_reaches_now():
    # IB 2026-12-30 SPY: an explicit end of 12-30 21:36Z returned 12-28 and 12-29 only (no 12-30 bar); end omitted
    # returned the 12-30 bar (ts_event 12-30T23:59:59.999999999Z, close 729.61)
    from datetime import datetime, timedelta, timezone
    from leafquant_monitor.log.session_close_observer import benchmark_window
    now = datetime(2026, 12, 30, 21, 36, 57, 123456, tzinfo=timezone.utc)
    for day in ("2026-12-30", "2026-12-29"):
        start, end = benchmark_window(day, now)
        assert end is None and start == datetime.fromisoformat(day).replace(tzinfo=timezone.utc) - timedelta(days=2)
    # an old close day keeps its full +-2 day window
    assert benchmark_window("2026-12-10", now) == (
        datetime(2026, 12, 8, tzinfo=timezone.utc), datetime(2026, 12, 12, tzinfo=timezone.utc))


def test_a_missing_benchmark_is_asked_for_again_within_minutes_and_a_restart_asks_at_once(tmp_path):
    from datetime import timedelta
    out, requested = [], []
    clock = {"now": utc(18, 1)}
    bench = {"value": None}
    def make():
        return SessionCloseObserver(
            "XNYS", tmp_path, emit=lambda kind, payload, **kw: out.append(payload),
            account_scalars=lambda: (dict(equity="100", ccy="USD"), ns(clock["now"])),
            benchmark_close=lambda day: bench["value"], request_benchmark=requested.append, clock=lambda: clock["now"])
    obs = make()
    assert obs.poll(clock["now"]) is True and len(requested) == 1                  # rev 0 without the benchmark, asked at once
    for seconds, expected in ((10, 1), (31, 2), (70, 3), (130, 4), (310, 5), (610, 6)):   # 30 s, 60 s, 120 s, 300 s, 600 s later
        clock["now"] = clock["now"] + timedelta(seconds=seconds)
        obs.poll(clock["now"])
        assert len(requested) == expected, (seconds, len(requested))
    # the process stops before the bar ever came; the next start continues the same day and asks immediately
    clock["now"] = clock["now"] + timedelta(hours=2)
    bench["value"] = dict(instrument_id="SPY.ARCA", close="689.12", source="request_bars")
    again = make()
    again.poll(clock["now"])
    assert [(p.get("rev", 0), p.get("benchmark", {}).get("close")) for p in out] == [(0, None), (1, "689.12")]


def test_an_empty_first_answer_right_after_the_close_is_filled_by_the_early_retries(tmp_path):
    """12-30: the venue had no daily bar yet when it was first asked; the next try came 30 minutes later (after the stop)."""
    from datetime import timedelta
    out, asked = [], []
    clock = {"now": utc(18, 1)}
    published_after = utc(18, 3)                           # the day's bar appears two minutes after the first request
    bench = dict(instrument_id="SPY.ARCA", close="689.12", source="request_bars")
    obs = SessionCloseObserver(
        "XNYS", tmp_path, emit=lambda kind, payload, **kw: out.append(payload),
        account_scalars=lambda: (dict(equity="100", ccy="USD"), ns(clock["now"])),
        benchmark_close=lambda day: bench if asked and clock["now"] >= published_after else None,
        request_benchmark=asked.append, clock=lambda: clock["now"])
    assert obs.poll(clock["now"]) is True and [p.get("rev", 0) for p in out] == [0]
    for _ in range(40):                                    # 10 s monitor ticks for the four minutes the process lived
        clock["now"] = clock["now"] + timedelta(seconds=10)
        obs.poll(clock["now"])
    assert [(p.get("rev", 0), "benchmark" in p) for p in out] == [(0, False), (1, True)]
    assert len(asked) >= 2                                 # more than the single request the old schedule made


def test_spy_probe_bars_map_to_their_session_days_and_12_30_is_729_61():
    # the IB answers of 2026-12-31 06:37 JST (SPYDIAG): ts_event is the IB date's 23:59:59.999999999Z
    from types import SimpleNamespace
    pytest.importorskip("nautilus_trader")     # the strategy module imports it; the CI matrix runs without the native stack
    from leafquant_monitor.strategy import TradeLogStrategy
    me = SimpleNamespace(
        monitor_benchmark_instrument="SPY=STK.SMART",
        _monitor_close_observer=SimpleNamespace(timezone="America/New_York"),
        _monitor_benchmark_closes={}, _wall_ns=lambda: 1)
    for ts, close in ((1798502399999999999, "738.58"), (1798588799999999999, "736.27"), (1798675199999999999, "729.61")):
        bar = SimpleNamespace(bar_type=SimpleNamespace(instrument_id="SPY=STK.SMART"), ts_event=ts, close=close)
        TradeLogStrategy._capture_benchmark(me, bar)
    assert {d: v["close"] for d, v in me._monitor_benchmark_closes.items()} == {
        "2026-12-28": "738.58", "2026-12-29": "736.27", "2026-12-30": "729.61"}
