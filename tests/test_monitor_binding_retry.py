"""A failed registration handshake is retried in the background; the run keeps its local log and the sender
attaches once the binding is verified."""
import threading
import time
from types import SimpleNamespace as NS

import pytest

from leafquant_monitor.bootstrap import BindingRetry, MonitorBindingUnavailable


def test_retry_goes_on_after_timeouts_and_attaches_exactly_once():
    calls, attached = [], []

    class Connection:
        def bind(self, settings):
            calls.append(settings)
            if len(calls) < 3:
                raise MonitorBindingUnavailable("timeout")
            return "bound-settings", "factory"

    retry = BindingRetry(Connection(), "settings", lambda s, f: attached.append((s, f)), delays=(0, 0, 0)).start()
    assert retry.bound.wait(5)
    retry.stop()
    assert attached == [("bound-settings", "factory")] and retry.attempts == 3


def test_retry_stops_on_stop_and_on_permanent_errors():
    class Closed:
        def bind(self, settings):
            raise RuntimeError("monitor connection closed")

    retry = BindingRetry(Closed(), "s", lambda *a: pytest.fail("must not attach"), delays=(0,)).start()
    retry.thread.join(5)
    assert not retry.thread.is_alive() and not retry.bound.is_set()

    class Never:
        def bind(self, settings):
            raise MonitorBindingUnavailable("down")

    waiting = BindingRetry(Never(), "s", lambda *a: pytest.fail("must not attach"), delays=(60,)).start()
    started = time.monotonic()
    waiting.stop()
    assert time.monotonic() - started < 5 and not waiting.thread.is_alive()


def test_delays_back_off_to_a_cap():
    retry = BindingRetry(NS(), "s", lambda *a: None)
    assert retry.DELAYS[:4] == (1, 2, 4, 8) and retry.DELAYS[-1] == 300


def test_logger_attaches_a_sender_after_the_fact_and_keeps_segments_until_then(tmp_path):
    pytest.importorskip("nautilus_trader")
    from dataclasses import replace
    from tests.test_log_format_logger import _logger
    logger, _ = _logger(tmp_path)
    logger._sender_pending = True
    started = []
    sender = NS(start=lambda: started.append(True), stop=threading.Event(), close=lambda timeout=None: None,
                health=lambda: {})
    bound = replace(logger.settings, sender_config="https://sqs.example/queue", receipt_origin="https://r.example",
                    archive_binding_id="b1")
    logger.attach_sender(bound, lambda settings, flush: sender)
    assert logger.sender is sender and started == [True] and logger.settings is bound
    assert logger._sender_pending is False
    with pytest.raises(ValueError):
        logger.sender = None
        logger.attach_sender(logger.settings.__class__(**{**bound.__dict__, "sender_config": None}), lambda *a, **k: sender)


def test_store_run_retries_the_handshake_then_sends_from_the_local_log(tmp_path, monkeypatch):
    pytest.importorskip("nautilus_trader")
    import leafquant_monitor._monitor_binding as binding
    import leafquant_monitor.bootstrap as bootstrap
    from tests.unit.engine.test_nautilus_store import FakeNode, engine_for, store
    value = store(tmp_path)
    engine = engine_for(value)
    attempts, senders = [], []

    def resolve(credentials, strategy_id):
        attempts.append(None)
        if len(attempts) == 1:
            raise MonitorBindingUnavailable("handshake timed out")  # first handshake: timeout
        return {"queue_url": "https://sqs.ap-southeast-1.amazonaws.com/123456789012/customer.fifo",
                "receipt_origin": "https://sentinel.example", "archive_binding_id": "bind-1"}

    class FakeSender:
        def __init__(self, settings, client_factory=None, queue_url=None, flush=None):
            self.settings, self.stop = settings, threading.Event()
            senders.append(self)

        def start(self):
            self.started = True

        def close(self, timeout=None):
            pass

        def health(self):
            return {}

    monkeypatch.setattr(binding, "resolve", resolve)
    monkeypatch.setattr(bootstrap, "require_sqs_dependencies", lambda: None)
    monkeypatch.setattr(bootstrap, "BackgroundSender", FakeSender)
    monkeypatch.setattr(bootstrap.BindingRetry, "DELAYS", (0.01,))

    class WaitingNode(FakeNode):
        async def run_async(self):
            import asyncio
            for _ in range(500):  # the run is still going while the background retry succeeds
                if senders:
                    break
                await asyncio.sleep(0.01)

    monkeypatch.setattr(value, "_build_node", lambda: WaitingNode([]))
    with pytest.warns(RuntimeWarning, match="retried in the background"):
        engine.run(monitor={
            "timezone": "Asia/Tokyo",
            "credentials": {"access_key_id": "AKIAABCDEFGHIJKLMNOP", "secret_access_key": "synthetic-secret"},
        })
    assert len(attempts) == 2 and len(senders) == 1 and senders[0].started
    assert senders[0].settings.archive_binding_id == "bind-1"
    logs = list((value.state_path / "logs" / "segments").glob("*.log"))
    assert logs  # the local log was written before and during the retry
