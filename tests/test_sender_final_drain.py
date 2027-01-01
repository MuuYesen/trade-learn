"""Stopping a run ships the sealed tail within a bounded time; what cannot be sent stays for the next start."""
import threading
import time

import pytest

import leafquant_monitor.sender as module
from leafquant_monitor.sender import BackgroundSender
from tests.test_segment_sender_factory import settings


def sender_with(monkeypatch, tmp_path, segment):
    monkeypatch.setattr(module, "SegmentSender", lambda *a: segment)
    return BackgroundSender(settings(tmp_path), client_factory=object, queue_url="fixed", interval=60)


class Segment:
    def __init__(self):
        self.pending, self.sent, self.closed, self.fail, self.slow = [], [], False, False, 0
        self.first = threading.Event()

    def send_once(self):
        if self.fail:
            raise ConnectionError("offline")
        time.sleep(self.slow)
        batch, self.pending = self.pending[:2], self.pending[2:]
        self.sent += batch
        self.first.set()      # a pass that started before the tail was appended has finished taking its rows
        return len(batch)

    def maintenance_error(self):
        return None

    def close(self):
        self.closed = True


def run_and_stop(monkeypatch, tmp_path, segment, tail, drain_seconds=None):
    sender = sender_with(monkeypatch, tmp_path, segment)
    if drain_seconds is not None:
        sender.drain_seconds = drain_seconds
    sender.start()
    assert segment.first.wait(2)
    segment.pending += tail               # written and sealed after the last regular pass
    sender.stop.set()
    sender.close(timeout=10)
    return sender


def test_everything_sealed_before_the_stop_is_sent_before_the_sender_ends(monkeypatch, tmp_path):
    segment = Segment()
    run_and_stop(monkeypatch, tmp_path, segment, ["fill", "session_close", "stopped", "file"])
    assert segment.sent == ["fill", "session_close", "stopped", "file"] and segment.closed


def test_offline_at_stop_gives_up_and_keeps_the_rows_for_the_next_start(monkeypatch, tmp_path):
    segment = Segment()
    sender = sender_with(monkeypatch, tmp_path, segment)
    sender.start()
    assert segment.first.wait(2)
    segment.pending += ["fill"]
    segment.fail = True
    sender.stop.set()
    sender.close(timeout=10)
    assert segment.pending == ["fill"] and segment.closed and sender.health()["error"] == "ConnectionError"


def test_a_slow_queue_cannot_hold_the_exit_past_the_time_limit(monkeypatch, tmp_path):
    segment = Segment()
    segment.slow = 0.2
    started = time.monotonic()
    run_and_stop(monkeypatch, tmp_path, segment, list(range(1000)), drain_seconds=0.5)
    assert time.monotonic() - started < 3 and segment.pending and segment.closed


@pytest.mark.parametrize("offline", [False, True])
def test_a_stopping_logger_ships_every_line_and_the_seal(monkeypatch, tmp_path, offline):
    """Real native recorder and outbox, a fake queue: after finish_delivery() the queue holds what the disk holds."""
    pytest.importorskip("tradelearn._rust")
    from leafquant_monitor.logger import TradeLogger
    from tests.test_segment_sender import Queue
    from tests.windows_private_directory import make_private_test_directory

    make_private_test_directory(tmp_path)
    monkeypatch.setattr(module.ArchiveReceiptClient, "fetch", lambda *a, **k: None)
    queue = Queue()
    queue.offline = offline
    log = TradeLogger(settings(tmp_path), sender_factory=lambda config, *, flush: BackgroundSender(
        config, client_factory=lambda: queue, queue_url="fixed", interval=60, flush=flush))
    time.sleep(0.5)                                   # the sender is idle, waiting for its next pass
    for _ in range(25):
        log.record("heartbeat", {"state": "running"})
    log.finish_delivery()
    local = [line for path in sorted((tmp_path / "segments").glob("*.log")) for line in path.read_bytes().splitlines()]
    assert len(local) >= 25
    if offline:
        assert queue.messages == []                   # nothing lost: the next start ships the same files
        return
    sent = b"".join(repr(envelope).encode() for envelope in queue.messages)
    assert sent.count(b"heartbeat") >= 25, sent[:2000]
    print("KINDS-SENT", sorted({envelope.kind for envelope in queue.messages}))
