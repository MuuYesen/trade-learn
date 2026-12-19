import json

from leafquant_monitor.logger import MonitorSettings, TradeLogger, _without_nulls


class _Recorder:
    def __init__(self):
        self.lines = []

    def append(self, raw):
        self.lines.append(json.loads(raw))
        return True

    def flush(self):
        return None

    def status(self):
        return json.dumps({"ok": True, "run_id": "run-synthetic-test"})

    def close(self):
        return json.dumps({"ok": True})


def _logger(tmp_path):
    from tests.windows_private_directory import make_private_test_directory
    make_private_test_directory(tmp_path)
    recorder = _Recorder()
    settings = MonitorSettings(source="MT5", strategy_id="synthetic-mt5-1s-99000001", account_id="99000001",
                               state_dir=str(tmp_path))
    return TradeLogger(settings, recorder=recorder), recorder


def test_without_nulls_is_recursive_and_keeps_falsy_values():
    assert _without_nulls({"a": None, "b": 0, "c": "", "d": False, "e": {"x": None, "y": [{"z": None, "w": 1}]}}) == {
        "b": 0, "c": "", "d": False, "e": {"y": [{"w": 1}]}}


def test_native_kinds_omit_null_keys_and_contextual_kinds_keep_them(tmp_path):
    logger, recorder = _logger(tmp_path)
    logger.record("bar_observation", {"open": "1", "close_ts_ns": None, "instrument_metadata": None})
    logger.record("order_context", {"context_type": "tradelearn_timing", "native_evidence": None})
    logger.close()
    bar, context = (line["fields"] for line in recorder.lines)
    assert bar == {"open": "1"}
    assert context == {"context_type": "tradelearn_timing", "native_evidence": None}
