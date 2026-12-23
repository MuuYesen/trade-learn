import json

import pytest

from leafquant_monitor.log import Decoder
from leafquant_monitor.log.writer import LogWriter

IDENT = dict(source="TESTSRC", strategy_id="s", account_id="a", trade_learn="0.5.2", nautilus="2.0.0rc7",
             clock_domain="POSIX_MONOTONIC")
T0 = 1797670100000000000


def _writer(lines, **kw):
    return LogWriter("r1", IDENT, lambda line: lines.append(line) or True, **kw)


def test_run_start_precedes_the_first_record_and_every_line_decodes():
    lines = []
    writer = _writer(lines)
    writer.emit("heartbeat", {}, obs=T0)
    writer.emit("bar", {"i": "X.Y", "o": "1", "h": "2", "l": "0.5", "c": "1.5", "v": "0"}, obs=T0 + 1, ts=T0)
    decoder = Decoder()
    kinds = [decoder.feed(line).kind for line in lines]
    assert kinds == ["run_start", "heartbeat", "bar"]
    assert [json.loads(l)["seq"] for l in lines] == [1, 2, 3]


def test_run_start_is_rewritten_hourly_and_every_n_records_without_changing_identity():
    lines = []
    writer = _writer(lines, rewrite_seconds=3600, rewrite_records=3)
    for i in range(7):
        writer.emit("heartbeat", {}, obs=T0 + i)
    starts = [json.loads(l) for l in lines if json.loads(l)["kind"] == "run_start"]
    assert len(starts) == 3 and [s["p"].get("segment") for s in starts] == [None, 2, 3]
    writer.emit("heartbeat", {}, obs=T0 + 4000 * 10**9)  # an hour later
    assert json.loads(lines[-2])["kind"] == "run_start"
    decoder = Decoder()
    for line in lines:
        decoder.feed(line)


def test_identity_update_is_written_with_the_next_run_start():
    lines = []
    writer = _writer(lines)
    writer.emit("heartbeat", {}, obs=T0)
    writer.update_identity(instruments=[{"id": "X.Y", "multiplier": "1", "is_inverse": False}])
    writer.emit("heartbeat", {}, obs=T0 + 1)
    start = json.loads(lines[2])
    assert start["kind"] == "run_start" and start["p"]["instruments"][0]["id"] == "X.Y"


def test_refused_append_raises_and_nulls_are_never_written():
    writer = LogWriter("r1", IDENT, lambda line: False)
    with pytest.raises(RuntimeError):
        writer.emit("heartbeat", {}, obs=T0)
    lines = []
    _writer(lines).emit("signal", {"trace_id": "t", "x": None}, obs=T0)
    assert "null" not in lines[-1]
