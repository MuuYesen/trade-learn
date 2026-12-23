"""backtest_summary.write: one file per run, run_start + <=366 daily session_close + lifecycle closed, nothing else."""
import json

import pytest

from leafquant_monitor import backtest_summary
from leafquant_monitor.log import Decoder
from leafquant_monitor.log.decode import InvalidRecord

DAY_NS = 86_400 * 10**9
FIRST_CLOSE = 1_767_200_000_000_000_000  # a native UTC close time in 2026


class FakeRecorder:
    """The recorder contract the writer relies on: status() -> run_id, append(line) -> bool, close() -> status JSON."""

    def __init__(self):
        self.lines, self.closed, self.refuse = [], False, False

    def status(self):
        return json.dumps({"run_id": "run-summary-1"})

    def append(self, line):
        if self.refuse:
            return False
        self.lines.append(line)
        return True

    def close(self):
        self.closed = True
        return json.dumps({"ok": True})


def _rows(count, start_day=1):
    return [dict(trade_date=f"2026-01-{start_day + i:02d}", close_ts_ns=FIRST_CLOSE + i * DAY_NS,
                 net_pnl=f"{i}.5", equity=f"{100000 + i}") for i in range(count)]


def _xnys(history_start, history_end):
    """One row per real XNYS session of the range, with the calendar's own close time."""
    exchange_calendars = pytest.importorskip("exchange_calendars")
    calendar = exchange_calendars.get_calendar("XNYS")
    return [dict(trade_date=day.strftime("%Y-%m-%d"), close_ts_ns=calendar.session_close(day).value,
                 net_pnl=f"{i}.5", equity=f"{100000 + i}")
            for i, day in enumerate(calendar.sessions_in_range(history_start, history_end))]


def _write(rows, recorder, **override):
    args = dict(calendar="XNYS", ccy="USD", history_start="2026-01-01", history_end="2026-01-31", bar_interval_ns=60 * 10**9,
                source="BACKTEST", strategy_id="s1", account_id="a1", recorder=recorder)
    args.update(override)
    return backtest_summary.write(rows, "/unused", **args)


def test_the_summary_is_run_start_then_daily_closes_then_closed_and_decodes():
    recorder = FakeRecorder()
    receipt = _write(_xnys("2026-01-01", "2026-01-09"), recorder, history_end="2026-01-09")
    decoder = Decoder()
    records = [decoder.feed(line) for line in recorder.lines]
    assert [r.kind for r in records] == ["run_start"] + ["session_close"] * 6 + ["lifecycle"]
    start = records[0].payload
    assert (start["run_type"], start["history_start"], start["history_end"], start["bar_interval_ns"]) == (
        "backtest", "2026-01-01", "2026-01-09", 60 * 10**9)
    first = records[1].payload
    assert first["calendar"] == "XNYS" and first["trade_date"] == "2026-01-02"
    assert first["account"] == {"equity": "100000", "ccy": "USD"} and first["pnl"] == {"net_pnl": "0.5"}
    assert records[-1].payload == {"phase": "closed", "reason": "completed"}  # no state
    assert recorder.closed and receipt["days"] == 6 and receipt["records"] == 8


def test_there_is_no_timed_run_start_rewrite_even_for_a_year_of_days():
    recorder = FakeRecorder()
    _write(_xnys("2026-01-01", "2026-01-31"), recorder)
    kinds = [json.loads(line)["kind"] for line in recorder.lines]
    assert kinds.count("run_start") == 1 and kinds[0] == "run_start"


@pytest.mark.parametrize("bad", [
    dict(history_end="2027-01-02"),                       # 367 days: more than 366
    dict(history_start="2026-02-01", history_end="2026-01-31"),
    dict(bar_interval_ns=0), dict(bar_interval_ns=True), dict(history_start="2026-1-1"),
    dict(calendar=""), dict(ccy=""),
])
def test_out_of_contract_input_is_refused_before_a_byte_is_written(bad):
    recorder = FakeRecorder()
    with pytest.raises((ValueError, InvalidRecord)):
        _write(_rows(3), recorder, **bad)
    assert recorder.lines == [] and not recorder.closed


@pytest.mark.parametrize("rows", [
    [], _rows(1) + _rows(1),                                         # empty / repeated day
    [dict(_rows(1)[0], trade_date="2025-12-31")],                    # outside the history
    [dict(_rows(1)[0], net_pnl="abc")],                              # not a decimal
    [dict(_rows(1)[0], close_ts_ns=5)],                              # not native ns
    [dict(_rows(1)[0]), dict(_rows(2)[1], close_ts_ns=FIRST_CLOSE)],  # closes not increasing
])
def test_bad_rows_are_refused(rows):
    recorder = FakeRecorder()
    with pytest.raises(ValueError):
        _write(rows, recorder)
    assert recorder.lines == []


def test_a_full_year_fits_one_chunk_and_an_oversized_summary_is_refused(monkeypatch):
    recorder = FakeRecorder()
    year = _xnys("2026-01-01", "2026-12-31")
    receipt = _write(year, recorder, history_end="2026-12-31")
    assert receipt["bytes"] < backtest_summary.MAX_FILE_BYTES
    monkeypatch.setattr(backtest_summary, "MAX_FILE_BYTES", 500)
    with pytest.raises(ValueError, match="single-chunk limit"):
        _write(year, FakeRecorder(), history_end="2026-12-31")


def test_a_recorder_that_refuses_a_line_is_an_error_not_a_silent_partial_file():
    recorder = FakeRecorder()
    recorder.refuse = True
    with pytest.raises(RuntimeError, match="not accepted"):
        _write(_xnys("2026-01-01", "2026-01-06"), recorder, history_end="2026-01-06")


def _file(rows=None, **override):
    rows = rows if rows is not None else _xnys("2026-01-01", "2026-01-09")
    recorder = FakeRecorder()
    _write(rows, recorder, **dict(dict(history_end="2026-01-09"), **override)) if rows else None
    return ("\n".join(recorder.lines) + "\n").encode()


def test_read_summary_accepts_the_written_file_and_returns_the_declared_identity():
    facts = backtest_summary.read_summary(_file())
    assert facts["source"] == "BACKTEST" and facts["strategy_id"] == "s1" and facts["account_id"] == "a1"
    assert sorted(facts["days"]) == ["20260102", "20260105", "20260106", "20260107", "20260108", "20260109"]
    assert facts["history_start"] == "2026-01-01" and facts["calendar"] == "XNYS" and facts["currency"] == "USD"


@pytest.mark.parametrize("mutate,reason", [
    (lambda lines: lines[:3] + lines[4:], "backtest_invalid_record"),                     # seq gap
    (lambda lines: lines[:-1], "backtest_not_completed"),                                 # no closed record
])
def test_read_summary_rejects_a_damaged_file(mutate, reason):
    lines = _file().decode().splitlines()
    with pytest.raises(backtest_summary.InvalidBacktestSummary, match=reason):
        backtest_summary.read_summary(("\n".join(mutate(lines)) + "\n").encode())


def test_read_summary_rejects_a_missing_trading_day_a_wrong_close_and_an_oversized_file():
    full = _xnys("2026-01-01", "2026-01-09")
    reader = backtest_summary.read_summary
    # a recorder-written file cannot miss a day (write validates), so damage the declared window instead
    lines = _file(full).decode().splitlines()
    start = json.loads(lines[0])
    start["p"]["history_end"] = "2026-01-12"  # one more trading day than the file has
    with pytest.raises(backtest_summary.InvalidBacktestSummary, match="backtest_incomplete_or_invalid_session_closes"):
        reader(("\n".join([json.dumps(start)] + lines[1:]) + "\n").encode())
    bad = json.loads(lines[1])
    bad["p"]["close_ts_ns"] += 1
    with pytest.raises(backtest_summary.InvalidBacktestSummary, match="backtest_incomplete_or_invalid_session_closes"):
        reader(("\n".join([lines[0], json.dumps(bad)] + lines[2:]) + "\n").encode())
    with pytest.raises(backtest_summary.InvalidBacktestSummary, match="backtest_invalid_file_size_or_end"):
        reader(b"x" * (backtest_summary.MAX_FILE_BYTES + 1))
    with pytest.raises(backtest_summary.InvalidBacktestSummary, match="backtest_invalid_file_size_or_end"):
        reader(_file()[:-1])  # no trailing newline


def test_the_writer_refuses_a_file_that_misses_a_trading_day_before_a_byte_is_written():
    rows = _xnys("2026-01-01", "2026-01-09")
    recorder = FakeRecorder()
    with pytest.raises(backtest_summary.InvalidBacktestSummary, match="backtest_incomplete_or_invalid_session_closes"):
        _write(rows[:-1], recorder, history_end="2026-01-09")
    assert recorder.lines == [] and not recorder.closed


def test_the_real_native_recorder_seals_one_backtest_summary_file(tmp_path):
    pytest.importorskip("tradelearn._rust")
    from tests.windows_private_directory import make_private_test_directory
    make_private_test_directory(tmp_path)
    receipt = backtest_summary.write(_xnys("2026-01-01", "2026-01-09"), tmp_path, calendar="XNYS", ccy="USD",
                                     history_start="2026-01-01", history_end="2026-01-09", bar_interval_ns=60 * 10**9, source="BACKTEST",
                                     strategy_id="s1", account_id="a1")
    segments = tmp_path / "segments"
    logs = sorted(segments.glob("*.log"))
    assert len(logs) == 1 and receipt["records"] == 8
    sidecar = json.loads(next(segments.glob("*.source.json")).read_text())
    assert sidecar["sealed"] is True and sidecar["native_time_anchor"]["source_schema"] == "backtest-summary.v1"
    anchor = json.loads(next(segments.glob("*.native-time.json")).read_text())
    assert anchor["source_schema"] == "backtest-summary.v1"
