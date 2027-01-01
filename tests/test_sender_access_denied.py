"""SendMessage refused by IAM is a clear, non-spamming verdict with slow retries; it never stops the strategy."""
import logging
import threading
import time

import leafquant_monitor.sender as module
from leafquant_monitor.sender import BackgroundSender


class Denied(Exception):
    response = {"Error": {"Code": "AccessDenied", "Message": "explicit deny"}}


def _sender(monkeypatch, tmp_path):
    class Boom:
        def __init__(self, *a, **k):
            pass
        def send_once(self, deadline=None, stop=None):
            raise Denied("denied")
        def maintenance_error(self):
            return None
        def close(self):
            pass
    monkeypatch.setattr(module, "SegmentSender", Boom)
    waits = []
    sender = BackgroundSender(type("S", (), {"state_dir": str(tmp_path)})(), client_factory=lambda: object(),
                              queue_url="https://queue/q.fifo", interval=0.01)
    real_wait = sender.stop.wait
    def wait(timeout):
        waits.append(timeout)
        if len(waits) >= 4:
            sender.stop.set()
        return real_wait(0)
    sender.stop = type("E", (), {"is_set": sender.stop.is_set, "set": sender.stop.set, "wait": staticmethod(wait)})()
    return sender, waits


def test_access_denied_is_one_clear_log_and_slow_backoff(monkeypatch, tmp_path, caplog):
    sender, waits = _sender(monkeypatch, tmp_path)
    with caplog.at_level(logging.ERROR, logger=module.__name__):
        sender._run()
    assert waits[:4] == [60, 120, 240, 480]
    errors = [r.getMessage() for r in caplog.records if "monitor_sender_failed" in r.getMessage()]
    assert len(errors) == 1 and "发送被拒：凭据无效或已停用" in errors[0]
    assert sender.health()["error"] == "send_denied"
