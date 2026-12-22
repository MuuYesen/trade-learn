"""run_start carries the timing declaration of the strategy (origin, cutover_ns) so the platform can derive it."""
import json
from types import SimpleNamespace

import pytest

from leafquant_monitor.log import Decoder
from leafquant_monitor.log.writer import LogWriter


def _writer(lines):
    return LogWriter("run-1", dict(source="MT5", strategy_id="s", account_id="a", trade_learn="0.5.3",
                                   nautilus="2.0.0rc7", clock_domain="POSIX_MONOTONIC"),
                     lambda line: lines.append(line) or True)


def test_declared_timing_profile_is_written_into_run_start_and_decodes():
    lines = []
    writer = _writer(lines)
    writer.update_identity(timing_profile=dict(origin="tl_callback_entry", cutover_ns=1797000000000000000))
    writer.emit("lifecycle", dict(phase="started"), obs=1797670154000000000)
    decoder = Decoder()
    records = [decoder.feed(line if isinstance(line, str) else line.decode()) for line in lines]
    start = next(r for r in records if r.kind == "run_start")
    assert start.payload["timing_profile"] == {"origin": "tl_callback_entry", "cutover_ns": 1797000000000000000}


def test_nothing_declared_writes_no_timing_profile():
    lines = []
    writer = _writer(lines)
    writer.emit("lifecycle", dict(phase="started"), obs=1797670154000000000)
    assert "timing_profile" not in json.loads(lines[0])["p"]


@pytest.mark.parametrize("origin,cutover", [("x", 1), ("tl_callback_entry", None), (None, 5), ("sdk_submit_call", -1),
                                            ("sdk_submit_call", True), ("sdk_submit_call", 2**63)])
def test_incomplete_or_invalid_declaration_is_refused(origin, cutover):
    from leafquant_monitor.strategy import TradeLogStrategy
    fake = SimpleNamespace(monitor_timing_origin=origin, monitor_timing_cutover_ns=cutover, logger=None)
    with pytest.raises(ValueError, match="timing declaration"):
        TradeLogStrategy._declare_timing_profile(fake)


def test_a_complete_declaration_reaches_the_writer_identity():
    from leafquant_monitor.strategy import TradeLogStrategy
    seen = {}
    writer = SimpleNamespace(update_identity=lambda **kw: seen.update(kw))
    fake = SimpleNamespace(monitor_timing_origin="sdk_submit_call", monitor_timing_cutover_ns=1797000000000000000,
                           logger=SimpleNamespace(writer=writer))
    TradeLogStrategy._declare_timing_profile(fake)
    assert seen == {"timing_profile": {"origin": "sdk_submit_call", "cutover_ns": 1797000000000000000}}
    TradeLogStrategy._declare_timing_profile(SimpleNamespace(monitor_timing_origin=None, monitor_timing_cutover_ns=None))
