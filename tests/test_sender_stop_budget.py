"""Stop ships the sealed tail with one bounded client; unconfirmed rows stay for the next start."""
import inspect
import json
import os
from pathlib import Path
import threading
import time

import leafquant_monitor.sender as module
from leafquant_monitor.sender import BackgroundSender, client_from_config, sqs_send
from tests.test_segment_sender_factory import settings
from tests.windows_private_directory import make_private_test_directory


def _private_config(tmp_path):
    make_private_test_directory(tmp_path)
    keys = tmp_path / "keys.json"
    keys.write_text(json.dumps({
        "access_key_id": "AKIAABCDEFGHIJKLMNOP",
        "secret_access_key": "synthetic-secret",
    }))
    os.chmod(keys, 0o600)
    config = tmp_path / "sender.json"
    config.write_text(json.dumps({
        "region": "ap-southeast-1",
        "queue_url": "https://sqs.ap-southeast-1.amazonaws.com/123456789012/customer.fifo",
        "credentials_file": str(keys),
    }))
    os.chmod(config, 0o600)
    return config


def test_regular_client_caps_read_timeout_at_10_and_disables_retries(monkeypatch, tmp_path):
    captured = []

    class FakeBoto:
        def client(self, *args, config=None, **kwargs):
            captured.append(config)
            return object()

    from botocore.config import Config
    monkeypatch.setattr(module, "require_sqs_dependencies", lambda: (FakeBoto(), Config))
    client_from_config(_private_config(tmp_path))
    config = captured[0]
    assert config.read_timeout <= 10
    assert config.connect_timeout <= 10
    retries = config.retries or {}
    assert retries.get("total_max_attempts") == 1


def test_drain_client_uses_3s_timeouts_and_disables_retries(monkeypatch, tmp_path):
    captured = []

    class FakeBoto:
        def client(self, *args, config=None, **kwargs):
            captured.append(config)
            return object()

    from botocore.config import Config
    monkeypatch.setattr(module, "require_sqs_dependencies", lambda: (FakeBoto(), Config))
    client_from_config(_private_config(tmp_path), drain=True)
    config = captured[0]
    assert config.connect_timeout <= 3
    assert config.read_timeout <= 3
    retries = config.retries or {}
    assert retries.get("total_max_attempts") == 1


def test_one_request_calls_send_message_once_without_timeout_retry():
    class Client:
        def __init__(self):
            self.calls = []

        def send_message(self, **payload):
            self.calls.append(payload)
            if "timeout" in payload:
                raise TypeError("timeout is not an SQS argument")
            return {"MessageId": "1"}

    client = Client()
    sqs_send(client, {"QueueUrl": "q", "MessageBody": "{}"}, deadline=time.monotonic() + 5)
    assert len(client.calls) == 1
    assert "timeout" not in client.calls[0]


def test_stop_waits_for_the_inflight_regular_send_and_starts_no_new_regular_request(
        monkeypatch, tmp_path):
    entered, release = threading.Event(), threading.Event()
    calls = []

    class Segment:
        pending = ["a", "b", "c", "d"]
        sent = []
        closed = False

        def send_once(self, deadline=None, stop=None):
            if not self.pending:
                return 0
            calls.append(("regular", self.pending[0], threading.current_thread().name))
            if len(calls) == 1:
                entered.set()
                assert release.wait(2)
            item = self.pending.pop(0)
            self.sent.append(item)
            return 1

        def maintenance_error(self):
            return None

        def close(self):
            self.closed = True

        def drain(self, deadline=None):
            while self.pending:
                calls.append(("drain", self.pending[0], threading.current_thread().name))
                self.sent.append(self.pending.pop(0))
            return len(self.sent)

    segment = Segment()
    monkeypatch.setattr(module, "SegmentSender", lambda *a: segment)
    sender = BackgroundSender(
        settings(tmp_path), client_factory=object, queue_url="fixed", interval=60)
    sender.start()
    assert entered.wait(2)
    started = time.monotonic()
    sender.stop.set()
    time.sleep(0.05)
    regular_during_wait = [item for item in calls if item[0] == "regular"]
    assert regular_during_wait == [("regular", "a", "leafquant-sqs-sender")]
    release.set()
    sender.close(timeout=10)
    elapsed = time.monotonic() - started
    assert elapsed < 3
    assert [item[0] for item in calls].count("regular") == 1
    assert segment.sent == ["a", "b", "c", "d"] and segment.closed


def test_drain_checks_remaining_budget_before_each_segment(monkeypatch, tmp_path):
    seen = []

    class Segment:
        pending = ["one", "two", "three"]
        sent = []
        closed = False

        def send_once(self, deadline=None, stop=None):
            return 0

        def drain(self, deadline=None):
            for _name in list(self.pending):
                remaining = None if deadline is None else deadline - time.monotonic()
                seen.append(remaining)
                if remaining is not None and remaining <= 0:
                    break
                time.sleep(0.15)
                self.sent.append(self.pending.pop(0))
            return len(self.sent)

        def maintenance_error(self):
            return None

        def close(self):
            self.closed = True

    segment = Segment()
    monkeypatch.setattr(module, "SegmentSender", lambda *a: segment)
    sender = BackgroundSender(
        settings(tmp_path), client_factory=object, queue_url="fixed", interval=60)
    sender.drain_seconds = 0.1
    sender.stop.set()
    sender.start()
    started = time.monotonic()
    sender.close(timeout=10)
    elapsed = time.monotonic() - started
    assert seen and seen[0] is not None
    assert segment.sent == ["one"]
    assert segment.pending == ["two", "three"]
    assert elapsed < 0.1 + 0.15 + 0.25


def test_unconfirmed_stop_send_is_not_retried_immediately(monkeypatch, tmp_path):
    attempts = []

    class Segment:
        pending = ["tail"]
        closed = False

        def send_once(self, deadline=None, stop=None):
            return 0

        def drain(self, deadline=None):
            attempts.append(time.monotonic())
            raise TimeoutError("drain send unconfirmed")

        def maintenance_error(self):
            return None

        def close(self):
            self.closed = True

    segment = Segment()
    monkeypatch.setattr(module, "SegmentSender", lambda *a: segment)
    sender = BackgroundSender(
        settings(tmp_path), client_factory=object, queue_url="fixed", interval=60)
    sender.drain_seconds = 0.4
    sender.stop.set()
    sender.start()
    sender.close(timeout=10)
    assert len(attempts) == 1
    assert segment.pending == ["tail"] and segment.closed


def test_stuck_drain_send_exit_is_bounded_by_one_request_timeout(monkeypatch, tmp_path):
    class Segment:
        pending = ["tail"]
        closed = False

        def send_once(self, deadline=None, stop=None):
            return 0

        def drain(self, deadline=None):
            time.sleep(0.25)
            raise TimeoutError("client read timeout")

        def maintenance_error(self):
            return None

        def close(self):
            self.closed = True

    segment = Segment()
    monkeypatch.setattr(module, "SegmentSender", lambda *a: segment)
    sender = BackgroundSender(
        settings(tmp_path), client_factory=object, queue_url="fixed", interval=60)
    sender.drain_seconds = 0.05
    sender.stop.set()
    sender.start()
    started = time.monotonic()
    sender.close(timeout=10)
    elapsed = time.monotonic() - started
    assert 0.2 <= elapsed < 0.05 + 0.25 + 0.2
    assert segment.pending == ["tail"] and segment.closed


def test_start_then_stop_sigterm_and_normal_exit_share_finish_delivery():
    from leafquant_monitor.logger import TradeLogger
    import tradelearn_runtime

    source = inspect.getsource(TradeLogger.finish_delivery)
    assert "self.close()" in source and "self.sender.close" in source
    # The default CI matrix does not install nautilus, so read Store source without importing it.
    store_source = Path(tradelearn_runtime.__file__).with_name("store.py").read_text(encoding="utf-8")
    assert store_source.count("finish_delivery") >= 1
    logger_source = inspect.getsource(TradeLogger)
    assert "atexit.register" in logger_source and "finish_delivery" in logger_source
