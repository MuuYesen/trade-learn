import json
import logging
import os
import time

from leafquant_monitor.local_retention import prune_oldest_sealed, sealed_stems, usage
from leafquant_monitor.logger import BUDGET_CHECK_EVERY, MonitorSettings, TradeLogger
from tests.windows_private_directory import make_private_test_directory


def _segment(directory, stem, size, *, open_=False, age=0):
    log = directory / f"{stem}.log"
    log.write_bytes(b"x" * size)
    (directory / f"{stem}.native-time.json").write_bytes(b"{}")
    if open_:
        (directory / f"{stem}.window").write_bytes(b"")
    old = time.time() - age
    os.utime(log, (old, old))


def test_oldest_sealed_segments_go_first_and_open_ones_stay(tmp_path):
    for n, age in enumerate((300, 200, 100)):
        _segment(tmp_path, f"run-{n:020d}", 1000, age=age)
    _segment(tmp_path, "run-00000000000000000009", 1000, open_=True, age=999)  # open window: never deleted
    assert prune_oldest_sealed(tmp_path, 100_000) == (0, 0)  # far below the budget: nothing happens
    removed, freed = prune_oldest_sealed(tmp_path, 4_600)  # 4 files of ~1 KB: over 85%
    assert removed >= 1 and freed >= 1000
    assert not (tmp_path / "run-00000000000000000000.log").exists()  # the oldest sealed one
    assert not (tmp_path / "run-00000000000000000000.native-time.json").exists()  # its sidecar too
    assert (tmp_path / "run-00000000000000000009.log").exists()
    assert "run-00000000000000000009" not in sealed_stems(tmp_path)


def test_a_full_local_directory_rolls_instead_of_stopping_the_strategy(tmp_path, caplog):
    class Recorder:
        def append(self, raw):
            return True

        def status(self):
            return json.dumps(dict(run_id="r1", accepted=0, durable=0, error=None))

        flush = close = status

    make_private_test_directory(tmp_path)
    segments = tmp_path / "segments"
    segments.mkdir()
    for n in range(6):
        _segment(segments, f"r0-{n:020d}", 4000, age=600 - n)
    settings = MonitorSettings("TESTSRC", "s", "a", str(tmp_path), max_disk_bytes=25_000)
    logger = TradeLogger(settings, recorder=Recorder())
    before = usage(segments)
    with caplog.at_level(logging.WARNING):
        for _ in range(BUDGET_CHECK_EVERY + 1):
            logger.record("heartbeat", {"role": "strategy"})
    assert usage(segments) < before                      # rolled
    warnings = [r for r in caplog.records if "near its" in r.getMessage()]
    assert len(warnings) == 1 and "removed" in warnings[0].getMessage()  # one WARNING, never an error
    logger.close()


def test_with_a_sender_nothing_unconfirmed_is_deleted_only_warned(tmp_path, caplog):
    class Recorder:
        def append(self, raw):
            return True

        def status(self):
            return json.dumps(dict(run_id="r1", accepted=0, durable=0, error=None))

        flush = close = status

    make_private_test_directory(tmp_path)
    segments = tmp_path / "segments"
    segments.mkdir()
    for n in range(6):
        _segment(segments, f"r0-{n:020d}", 4000, age=600 - n)
    settings = MonitorSettings("TESTSRC", "s", "a", str(tmp_path), max_disk_bytes=25_000)
    logger = TradeLogger(settings, recorder=Recorder())
    logger.sender = object()  # a configured sender: its receipts decide deletion
    before = usage(segments)
    with caplog.at_level(logging.WARNING):
        for _ in range(BUDGET_CHECK_EVERY + 1):
            logger.record("heartbeat", {"role": "strategy"})
    assert usage(segments) == before
    assert any("unconfirmed segments are kept" in r.getMessage() for r in caplog.records)
    logger.sender = None
    logger.close()


def _segments(directory, count, size):
    directory.mkdir(parents=True, exist_ok=True)
    for index in range(count):
        path = directory / f"seg{index:03d}.log"
        path.write_bytes(b"x" * size)
        os.utime(path, (1_000_000 + index, 1_000_000 + index))


def _pending_logger(tmp_path, budget):
    import pytest
    pytest.importorskip("nautilus_trader")  # the logger helper lives in a nautilus-only test module
    from dataclasses import replace
    from tests.test_log_format_logger import _logger
    logger, recorder = _logger(tmp_path)
    logger.settings = replace(logger.settings, max_disk_bytes=budget)
    return logger, recorder


def test_pending_binding_keeps_segments_between_85_and_95_percent_then_rolls_with_a_diagnostic(tmp_path, capsys):
    import json
    logger, recorder = _pending_logger(tmp_path, 100_000)
    segments = tmp_path / "segments"
    logger._sender_pending = True
    _segments(segments, 10, 9_000)  # 90% of the budget: normally rolls, now deferred
    logger._enforce_local_budget()
    assert len(list(segments.glob("*.log"))) == 10 and "discarded" not in capsys.readouterr().err
    _segments(segments, 11, 9_000)  # 99%: the hard limit
    logger._enforce_local_budget()
    kept = list(segments.glob("*.log"))
    assert usage(segments) <= 0.70 * 100_000 and len(kept) < 11
    assert not (segments / "seg000.log").exists()  # the oldest went first
    notice = capsys.readouterr().err
    assert "discarded" in notice
    records = [json.loads(line) for line in recorder.lines]
    assert any(r["kind"] == "exception" and r["p"].get("exception_type") == "UNSENT_DATA_DISCARDED" for r in records)
    _segments(segments, 12, 9_000)
    logger._enforce_local_budget()
    assert "discarded" not in capsys.readouterr().err  # announced once


def test_without_a_pending_binding_the_normal_85_70_roll_applies(tmp_path, capsys):
    logger, _ = _pending_logger(tmp_path, 100_000)
    segments = tmp_path / "segments"
    _segments(segments, 10, 9_000)
    logger._enforce_local_budget()
    assert usage(segments) <= 0.70 * 100_000
    assert "discarded" not in capsys.readouterr().err  # local-only data was never going to be sent
