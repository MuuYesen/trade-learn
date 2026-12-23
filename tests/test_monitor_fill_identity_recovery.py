"""A fill's execution identity and revision survive raw-segment GC (the recovery index) and a late revision after restart."""
import json
from dataclasses import replace

import pytest

pytest.importorskip("nautilus_trader")

from leafquant_monitor.log import Decoder
from leafquant_monitor.logger import MonitorSettings, TradeLogger
from leafquant_monitor.recovery import RecoveryIndex
from tests.log_events import order_filled
from tests.windows_private_directory import make_private_test_directory


class _Recorder:
    """The native recorder assigns a fresh run id on every process start."""

    def __init__(self, run="r1"):
        self.run, self.lines = run, []

    def append(self, raw):
        self.lines.append(raw)
        return True

    def status(self):
        return json.dumps(dict(run_id=self.run, accepted=len(self.lines), durable=len(self.lines), error=None))

    flush = close = status


def _settings(state_dir):
    return MonitorSettings("TESTSRC", "ic-test", "123", str(state_dir), framework_strategy_id="IC-001",
                           framework_account_id="TESTSRC-123")


def _fills(recorder):
    decoder = Decoder()
    records = [decoder.feed(line) for line in recorder.lines]
    return [r for r in records if r.kind == "order_filled"]


def _preserve_and_gc(settings, name, recorder, folder):
    """Keep the recorder's lines in the recovery index, then delete the raw segment (proven garbage collection)."""
    segment = folder / name
    segment.write_text("".join(line if line.endswith("\n") else line + "\n" for line in recorder.lines))
    RecoveryIndex(settings).preserve(segment)
    segment.unlink()


def test_fill_identity_survives_segment_gc_and_a_late_revision_after_restart(tmp_path):
    make_private_test_directory(tmp_path)
    settings = _settings(tmp_path)
    folder = tmp_path / "segments"
    folder.mkdir(exist_ok=True)

    first_recorder = _Recorder()
    first = TradeLogger(settings, recorder=first_recorder)
    first.record_event("order_filled", order_filled("C1", "T1", px="100.25", venue_order_id="V1"))
    original = _fills(first_recorder)[0]
    assert original.payload.get("revision", 0) == 0
    _preserve_and_gc(settings, "a" * 32 + "-00000000000000000001.log", first_recorder, folder)
    first.close()

    restored_recorder = _Recorder("r2")
    restored = TradeLogger(settings, recorder=restored_recorder)
    identity = lambda fills: {key: (row["event_id"], row["revision"]) for key, row in fills.items()}
    assert identity(dict(restored._fills.items())) == identity(dict(first._fills.items()))
    assert set(restored._fill_events) == set(first._fill_events)
    # The same execution reported again after the raw segment is gone, with a restated price, is revision 1 of it.
    restored.record_event("order_filled", order_filled("C1", "T1", px="100.50", venue_order_id="V1"))
    revised = _fills(restored_recorder)[0]
    assert revised.payload["revision"] == 1 and revised.payload["correction_of"] == original.payload["event_id"]
    _preserve_and_gc(settings, "b" * 32 + "-00000000000000000001.log", restored_recorder, folder)
    restored.close()

    # Replaying the old fact as a remaining raw segment cannot regress the recovered revision.
    (folder / ("a" * 32 + "-00000000000000000002.log")).write_text("".join(
        line if line.endswith("\n") else line + "\n" for line in first_recorder.lines))
    again = TradeLogger(settings, recorder=_Recorder("r3"))
    assert next(iter(again._fills.values()))["revision"] == 1
    again.close()


def _fill_line(tmp_path):
    recorder = _Recorder()
    logger = TradeLogger(_settings(tmp_path), recorder=recorder)
    logger.record_event("order_filled", order_filled("C1", "T1", venue_order_id="V1"))
    logger.close()
    return [line for line in recorder.lines if json.loads(line)["kind"] == "order_filled"][0].rstrip("\n")


def test_a_conflicting_recovery_fact_for_the_same_record_fails_closed(tmp_path):
    make_private_test_directory(tmp_path)
    settings = _settings(tmp_path)
    index = RecoveryIndex(settings)
    fact = json.loads(_fill_line(tmp_path))
    segment = tmp_path / "one.log"
    segment.write_text(json.dumps(fact) + "\n")
    index.preserve(segment)
    fact["p"]["last_px"] = "999.99"
    segment.write_text(json.dumps(fact) + "\n")
    with pytest.raises(ValueError, match="conflict"):
        index.preserve(segment)


def test_the_checkpoint_byte_budget_rolls_the_preserve_back(tmp_path):
    make_private_test_directory(tmp_path)
    settings = replace(_settings(tmp_path), max_disk_bytes=32)
    index = RecoveryIndex(settings)
    segment = tmp_path / "raw.log"
    segment.write_text(_fill_line(tmp_path) + "\n")
    with pytest.raises(BufferError):
        index.preserve(segment)
    assert segment.exists() and list(index.records()) == []
