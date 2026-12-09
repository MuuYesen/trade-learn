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


def _write_order_event_segment(state_dir: Path, *, field_account_id: str) -> None:
    segments = state_dir / "segments"
    segments.mkdir(parents=True, exist_ok=True)
    record = {
        "schema_version": 1,
        "source": "MT5",
        "strategy_id": "synthetic-mt5-1s-99000001",
        "account_id": "99000001",
        "run_id": "run-synthetic-1",
        "record_id": "rec-order-event-1",
        "kind": "order_event",
        "source_ts_ns": 1796700000000000000,
        "observed_ts_ns": 1796700000000000000,
        "observed_mono_ns": 1000000,
        "fields": {
            "account_id": field_account_id,
            "client_order_id": "M179670000000000000001",
            "clock_domain": "POSIX_MONOTONIC",
            "instrument": "BTCUSD.MT5",
            "kind": "accepted",
            "recorded_ns": 1796700000000000000,
            "response_ns": 1796700000005000000,
            "side": "BUY",
            "source_ts_ns": 1796700000000000000,
            "venue_order_id": "100000001",
        },
    }
    (segments / ("a" * 32 + "-00000000000000000001.log")).write_text(json.dumps(record) + "\n")


def _settings(state_dir: Path) -> MonitorSettings:
    return MonitorSettings(
        source="MT5",
        strategy_id="synthetic-mt5-1s-99000001",
        account_id="99000001",
        framework_strategy_id="MT5SYNTH-001",
        framework_account_id="MT5-99000001",
        state_dir=str(state_dir),
    )


def test_restore_fill_revisions_accepts_connector_account_on_order_event(tmp_path):
    make_private_test_directory(tmp_path)
    _write_order_event_segment(tmp_path, field_account_id="99000001")
    logger = TradeLogger(_settings(tmp_path), recorder=_NoopRecorder())
    logger.close()


def test_restore_fill_revisions_rejects_foreign_account_on_order_event(tmp_path):
    make_private_test_directory(tmp_path)
    _write_order_event_segment(tmp_path, field_account_id="99000002")
    with pytest.raises(ValueError, match="generic order account differs"):
        TradeLogger(_settings(tmp_path), recorder=_NoopRecorder())
