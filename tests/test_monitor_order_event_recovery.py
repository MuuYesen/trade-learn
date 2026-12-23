import json
from pathlib import Path

import pytest

from leafquant_monitor.logger import MonitorSettings, TradeLogger
from tests.windows_private_directory import make_private_test_directory


class _NoopRecorder:
    def append(self, _raw):
        return True

    def flush(self):
        return None

    def status(self):
        return json.dumps({"ok": True, "run_id": "run-synthetic-test"})

    def close(self):
        return json.dumps({"ok": True})


class _NoopSender:
    def start(self):
        return None

    def wake(self):
        return None

    def close(self):
        return json.dumps({"ok": True})

    def health(self):
        return {"sent": 0, "checked_at": 0, "running": True}


def _write_segment(state_dir: Path, *, account_id: str, framework_strategy_id="SYNTH-001",
                   framework_account_id="TESTSRC-99000001") -> None:
    segments = state_dir / "segments"
    segments.mkdir(parents=True, exist_ok=True)
    start = {"run": "run-synthetic-1", "seq": 1, "kind": "run_start", "obs": 1796700000000000000,
             "p": {"source": "TESTSRC", "strategy_id": "synthetic-1s-99000001", "account_id": account_id,
                   "trade_learn": "0.5.2", "nautilus": "2.0.0rc7", "clock_domain": "POSIX_MONOTONIC",
                   "framework_strategy_id": framework_strategy_id, "framework_account_id": framework_account_id}}
    accepted = {"run": "run-synthetic-1", "seq": 2, "kind": "order_accepted", "obs": 1796700000000000000,
                "mono": 1000000, "p": {"type": "OrderAccepted", "instrument_id": "BTCUSD.TESTVENUE",
                                       "client_order_id": "M179670000000000000001", "venue_order_id": "100000001",
                                       "event_id": "e1", "ts_event": 1796700000000000000, "ts_init": 1796700000000000000}}
    (segments / ("a" * 32 + "-00000000000000000001.log")).write_text(
        json.dumps(start) + "\n" + json.dumps(accepted) + "\n")


def _settings(state_dir: Path) -> MonitorSettings:
    return MonitorSettings(
        source="TESTSRC",
        strategy_id="synthetic-1s-99000001",
        account_id="99000001",
        framework_strategy_id="SYNTH-001",
        framework_account_id="TESTSRC-99000001",
        state_dir=str(state_dir),
    )


def test_restore_accepts_a_segment_of_the_same_binding(tmp_path):
    make_private_test_directory(tmp_path)
    _write_segment(tmp_path, account_id="99000001")
    logger = TradeLogger(_settings(tmp_path), recorder=_NoopRecorder())
    logger.close()


def test_restore_rejects_a_segment_run_start_of_a_foreign_account(tmp_path):
    make_private_test_directory(tmp_path)
    _write_segment(tmp_path, account_id="99000002")
    with pytest.raises(ValueError, match="identity differs"):
        TradeLogger(_settings(tmp_path), recorder=_NoopRecorder())


@pytest.mark.parametrize("changed", [
    {"framework_account_id": "TESTSRC-99000002"},   # the native account behind the same broker account changed
    {"framework_strategy_id": "MT5SYNTH-002"},  # the native strategy/actor of the same run lineage changed
])
def test_restore_rejects_a_changed_framework_binding(tmp_path, changed):
    make_private_test_directory(tmp_path)
    _write_segment(tmp_path, account_id="99000001", **changed)
    with pytest.raises(ValueError, match="identity differs"):
        TradeLogger(_settings(tmp_path), recorder=_NoopRecorder())
