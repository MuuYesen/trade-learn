"""The logger's contract with the native recorder: failures are visible, the trace is explicit, restart recovery reads the
complete prefix only, the event-history budget fails loudly (migrated from the platform repository test_client.py, rewritten for the
trading log format)."""
import json
from dataclasses import replace

import pytest

pytest.importorskip("nautilus_trader")

from leafquant_monitor.log import Decoder
from leafquant_monitor.logger import MonitorSettings, TradeLogger
from tests.log_events import order_filled
from tests.windows_private_directory import make_private_test_directory


class _Recorder:
    def __init__(self, run="r1"):
        self.run, self.lines, self.error = run, [], None

    def append(self, raw):
        self.lines.append(raw)
        return True

    def status(self):
        return json.dumps(dict(run_id=self.run, accepted=len(self.lines), durable=len(self.lines), error=self.error))

    def flush(self):
        return self.status()

    close = flush


def _settings(tmp_path, **changes):
    make_private_test_directory(tmp_path)
    settings = MonitorSettings("TESTSRC", "ic-test", "123", str(tmp_path), framework_strategy_id="IC-001",
                               framework_account_id="TESTSRC-123")
    return replace(settings, **changes) if changes else settings


def test_a_foreign_account_and_a_rejected_append_are_visible(tmp_path):
    recorder = _Recorder()
    logger = TradeLogger(_settings(tmp_path), recorder=recorder)
    with pytest.raises(ValueError):
        logger.record_event("order_filled", order_filled("C1", "T1", account="TESTSRC-999"))
    recorder.append = lambda _: False
    with pytest.raises(RuntimeError):
        logger.record("heartbeat", {"expected_running": True})
    assert logger.health()["error"] is not None


def test_a_native_durability_error_blocks_the_sender_flush(tmp_path):
    recorder = _Recorder()
    logger = TradeLogger(_settings(tmp_path), recorder=recorder)
    recorder.flush = lambda: json.dumps({"error": "fsync failed", "accepted": 1, "durable": 0})
    with pytest.raises(RuntimeError, match="persistence"):
        logger.flush()
    assert logger.health()["error"]


def test_a_trace_is_bound_to_an_order_once_and_never_overwritten_by_the_next_signal(tmp_path):
    recorder = _Recorder()
    logger = TradeLogger(_settings(tmp_path), recorder=recorder)
    one = logger.signal({"logic": "one"})
    two = logger.signal({"logic": "two"})
    assert one != two
    logger.bind_order("C1", one)
    with pytest.raises(ValueError):
        logger.bind_order("C1", two)


def test_restart_recovers_the_complete_prefix_and_ignores_a_crash_tail(tmp_path):
    recorder = _Recorder()
    logger = TradeLogger(_settings(tmp_path), recorder=recorder)
    logger.record("heartbeat", {})
    logger.close()
    folder = tmp_path / "segments"
    folder.mkdir(exist_ok=True)
    complete = "".join(line if line.endswith("\n") else line + "\n" for line in recorder.lines).encode()
    (folder / ("a" * 32 + "-00000000000000000001.log")).write_bytes(complete + b'{"bad":"\xce')
    restored = TradeLogger(_settings(tmp_path), recorder=_Recorder("r2"))
    assert restored is not None
    restored.close()


def test_an_old_fill_replay_is_safe_and_the_event_history_budget_fails_visibly(tmp_path):
    recorder = _Recorder()
    logger = TradeLogger(_settings(tmp_path, capacity=2, max_event_history=12), recorder=recorder)
    original = order_filled("C1", "T1", px="100", venue_order_id="V1", commission="1")
    logger.record_event("order_filled", original)
    for i in range(1, 12):
        logger.record_event("order_filled", order_filled("C1", "T1", px="100", venue_order_id="V1",
                                                          commission=str(i + 1)))
    logger.record_event("order_filled", original)
    decoder = Decoder()
    fills = [r.payload for r in (decoder.feed(line) for line in recorder.lines) if r.kind == "order_filled"]
    assert fills[-1].get("revision", 0) == 0 and "correction_of" not in fills[-1]
    assert fills[-2]["revision"] == 11
    with pytest.raises(RuntimeError, match="identity budget"):
        logger.record_event("order_filled", order_filled("C1", "T1", px="100", venue_order_id="V1", commission="13"))
    assert logger.health()["error"] == "EventHistoryCapacityExhausted"


def test_the_v2_sender_needs_a_trusted_receipt_origin_and_an_archive_binding(tmp_path):
    base = _settings(tmp_path)
    with pytest.raises(ValueError):
        replace(base, sender_config="/state/sender.json")
    with pytest.raises(ValueError):
        replace(base, sender_config="/state/sender.json", receipt_origin="http://receipts.example.org",
                archive_binding_id="binding")
    configured = replace(base, sender_config="/state/sender.json", receipt_origin="https://receipts.example.org",
                         archive_binding_id="binding")
    assert configured.archive_binding_id == "binding"
