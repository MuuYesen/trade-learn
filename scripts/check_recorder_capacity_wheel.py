"""Exercise capacity recovery using the installed Recorder and SDK."""

import json
import tempfile
from importlib.metadata import version
from pathlib import Path

import tradelearn
from leafquant_monitor.logger import MonitorSettings, TradeLogger
from tradelearn import _rust


def line(number):
    return json.dumps({"n": number, "body": "x" * 80}, separators=(",", ":"))


def check_recovery(folder):
    recorder = _rust.Recorder(str(folder), 8, 128, 300)
    settings = MonitorSettings(
        source="SYNTHETIC",
        strategy_id="test",
        account_id="test",
        state_dir=str(folder),
        capacity=8,
    )
    logger = TradeLogger(settings, recorder=recorder)
    logger._monotonic_ns = lambda: 1

    assert recorder.append(line(1))
    assert logger.flush()["durable"] == 1
    assert recorder.append(line(2))
    try:
        logger.flush()
    except RuntimeError:
        pass
    else:
        raise AssertionError("expected flush to report the disk budget")
    status = json.loads(recorder.status())
    assert status["accepted"] == 2 and status["durable"] == 1
    logger.run_id = status["run_id"]
    try:
        logger.record("heartbeat", {})
    except RuntimeError:
        pass
    else:
        raise AssertionError("expected append to report the disk budget")
    assert logger._error == "storage: recorder disk limit exceeded"

    sealed, = folder.glob("*.log")
    assert sealed.read_text() == line(1) + "\n"
    sealed.unlink()
    sealed.with_suffix(".native-time.json").unlink()
    result = logger.flush()
    assert result["accepted"] == result["durable"] == 2 and result["error"] is None
    assert logger.health()["error"] is None
    assert logger.health_summary()["recorder_code"] == "OK"

    logger._error = "OSError"
    logger.flush()
    assert logger.health()["error"] == "OSError"
    recorder.close()
    sealed, = folder.glob("*.log")
    assert sealed.read_text() == line(2) + "\n"


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    assert not Path(tradelearn.__file__).resolve().is_relative_to(root), "installed wheel required"
    assert version("trade-learn") == tradelearn.__version__
    with tempfile.TemporaryDirectory(prefix="recorder-capacity-wheel-") as directory:
        check_recovery(Path(directory))
