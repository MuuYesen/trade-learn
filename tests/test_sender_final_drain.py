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

    def send_once(self, deadline=None):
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
    assert {envelope.kind for envelope in queue.messages} >= {"source_chunk", "source_seal"}


def _payloads(queue):
    return b"".join(envelope.payload if isinstance(envelope.payload, (bytes, bytearray))
                    else str(envelope.payload).encode() for envelope in queue.messages)


def _bind_fake_queue(monkeypatch, queue):
    """Store sending without the platform handshake or AWS."""
    import leafquant_monitor._monitor_binding as binding
    import leafquant_monitor.bootstrap as bootstrap
    from leafquant_monitor.sender import BackgroundSender

    def resolve(credentials, strategy_id):
        return {"queue_url": "https://sqs.ap-southeast-1.amazonaws.com/123456789012/customer.fifo",
                "receipt_origin": "https://sentinel.example", "archive_binding_id": "bind-1"}

    class SlowIdleSender(BackgroundSender):
        def __init__(self, settings, client_factory=None, queue_url=None, *, interval=1, flush=None,
                     error_log_interval=60.0):
            super().__init__(settings, client_factory=lambda: queue, queue_url="fixed",
                             interval=60, flush=flush, error_log_interval=error_log_interval)

    monkeypatch.setattr(binding, "resolve", resolve)
    monkeypatch.setattr(bootstrap, "require_sqs_dependencies", lambda: None)
    monkeypatch.setattr(bootstrap, "BackgroundSender", SlowIdleSender)
    monkeypatch.setattr(module.ArchiveReceiptClient, "fetch", lambda *a, **k: None)


def _store_replay(tmp_path, monkeypatch, queue, *, bars=3, on_bar=None, hold=False, strategy=None):
    pytest.importorskip("nautilus_trader")
    pytest.importorskip("tradelearn._rust")
    import asyncio
    from types import SimpleNamespace as NS
    from nautilus_trader.backtest import BacktestEngine, BacktestEngineConfig
    from nautilus_trader.execution import FixedFeeModel
    from nautilus_trader.model import AccountType, Bar, BarType, Currency, Money, OmsType
    from nautilus_trader.testkit.providers import TestInstrumentProvider
    from tests.unit.engine.test_nautilus_store import store
    from tests.windows_private_directory import make_private_test_directory
    from tradelearn import engine as bt

    make_private_test_directory(tmp_path)
    _bind_fake_queue(monkeypatch, queue)
    instrument = TestInstrumentProvider.btcusdt_perp_binance()
    native = BacktestEngine(BacktestEngineConfig(bypass_logging=True, run_analysis=False))
    native.add_venue(instrument.id.venue, OmsType.NETTING, AccountType.MARGIN,
                     [Money(1000000, Currency.from_str("USDT"))],
                     fee_model=FixedFeeModel(Money(0, Currency.from_str("USDT"))))
    native.add_instrument(instrument)
    bar_type = BarType.from_str(str(instrument.id) + "-1-SECOND-LAST-EXTERNAL")
    native_bars = [Bar(bar_type, *[instrument.make_price(1000)] * 4, instrument.make_qty(10),
                       (k + 1) * 10**9, (k + 1) * 10**9) for k in range(bars)]
    value = store(tmp_path)
    engine = bt.Cerebro(stdstats=False)
    engine.setbroker(value.getbroker())
    engine.adddata(value.getdata(bar_type))
    engine.addstrategy(strategy or bt.Strategy)
    started = threading.Event()

    class ReplayNode:
        def add_exec_algorithm(self, algorithm):
            native.add_exec_algorithm(algorithm)

        def add_strategy(self, actor):
            self.actor = actor
            native.add_strategy(actor)

        def handle(self):
            def stop():
                ReplayNode.stopped = True
            return NS(stop=stop)

        async def run_async(self):
            ReplayNode.stopped = False
            for index, bar in enumerate(native_bars):
                native.clear_data()
                native.add_data([bar])
                native.run(streaming=True)
                while self.actor._tasks:
                    await asyncio.gather(*tuple(self.actor._tasks))
                started.set()
                if on_bar is not None:
                    on_bar(value, engine, index)
            if hold:
                while not getattr(ReplayNode, "stopped", False) and not getattr(value, "_stop_requested", False):
                    await asyncio.sleep(0.01)
            native.end()

        def dispose(self):
            nonlocal native
            try:
                native.dispose()
            finally:
                self.actor = None
                native = None

    monkeypatch.setattr(value, "_build_node", ReplayNode)
    return value, engine, started


_MONITOR = {"credentials": {"access_key_id": "AKIAABCDEFGHIJKLMNOP", "secret_access_key": "synthetic-secret"},
            "timezone": "UTC"}


def test_a_fill_that_arrives_as_the_store_stops_is_in_the_shipped_tail(tmp_path, monkeypatch):
    """A fill that lands as the Store stops is sealed locally and must leave with the tail."""
    from tests.test_segment_sender import Queue
    from tradelearn import engine as bt

    queue = Queue()
    bought = []

    class BuyOnce(bt.Strategy):
        def next(self):
            if not bought:
                bought.append(True)
                self.buy(size=0.125)

        def notify_order(self, order):
            if order.status == order.Completed:
                value.stop()

    value, engine, _ = _store_replay(tmp_path, monkeypatch, queue, bars=4, strategy=BuyOnce, hold=True)
    engine.run(monitor=_MONITOR)
    local = b"".join(path.read_bytes() for path in sorted((value.state_path / "logs" / "segments").glob("*.log")))
    assert b"order_filled" in local
    sent = _payloads(queue)
    assert b"order_filled" in sent, sent[:2000]
    assert {envelope.kind for envelope in queue.messages} >= {"source_chunk", "source_seal"}


def test_a_normal_store_exit_ships_the_sealed_tail(tmp_path, monkeypatch):
    from tests.test_segment_sender import Queue

    queue = Queue()
    value, engine, _ = _store_replay(tmp_path, monkeypatch, queue, bars=2)
    engine.run(monitor=_MONITOR)
    local = [line for path in sorted((value.state_path / "logs" / "segments").glob("*.log"))
             for line in path.read_bytes().splitlines()]
    assert local
    sent = _payloads(queue)
    assert sent, "normal Store exit left the sealed tail unsent"
    assert {envelope.kind for envelope in queue.messages} >= {"source_chunk", "source_seal"}


def test_sigterm_through_nautilus_store_ships_the_sealed_tail(tmp_path, monkeypatch):
    import os
    import signal
    import threading

    from tests.test_segment_sender import Queue

    queue = Queue()
    value, engine, started = _store_replay(tmp_path, monkeypatch, queue, bars=2, hold=True)
    received = []

    def handler(number, frame):
        received.append(number)
        value.stop()

    previous = signal.signal(signal.SIGTERM, handler)
    try:
        def fire():
            assert started.wait(5)
            os.kill(os.getpid(), signal.SIGTERM)

        threading.Thread(target=fire, daemon=True).start()
        engine.run(monitor=_MONITOR)
    finally:
        signal.signal(signal.SIGTERM, previous)
    assert received == [signal.SIGTERM]
    sent = _payloads(queue)
    assert sent, "SIGTERM left the sealed tail unsent"
    assert {envelope.kind for envelope in queue.messages} >= {"source_chunk", "source_seal"}


def test_direct_tradelogstrategy_process_exit_ships_the_sealed_tail(tmp_path):
    """Direct TradeLogStrategy never calls finish_delivery; process exit must still ship the tail."""
    pytest.importorskip("nautilus_trader")
    pytest.importorskip("tradelearn._rust")
    import os
    import subprocess
    import sys
    from tests.windows_private_directory import make_private_test_directory

    make_private_test_directory(tmp_path)
    out = tmp_path / "sent-kinds.txt"
    script = tmp_path / "direct_exit.py"
    script.write_text(
        "import sys, time\n"
        "from pathlib import Path\n"
        "from nautilus_trader.config import StrategyConfig\n"
        "from nautilus_trader.model import StrategyId\n"
        "from leafquant_monitor.logger import MonitorSettings\n"
        "from leafquant_monitor.sender import BackgroundSender\n"
        "from leafquant_monitor.strategy import TradeLogStrategy\n"
        "import leafquant_monitor.sender as module\n"
        "state, out = Path(sys.argv[1]), Path(sys.argv[2])\n"
        "module.ArchiveReceiptClient.fetch = lambda *a, **k: None\n"
        "class Queue:\n"
        "    def send_message(self, **kw):\n"
        "        time.sleep(0.05)\n"
        "        kind = 'source_seal' if 'source_seal' in kw['MessageBody'] else 'source_chunk'\n"
        "        out.write_text((out.read_text() if out.exists() else '') + kind + '\\n')\n"
        "queue = Queue()\n"
        "settings = MonitorSettings('TESTSRC', 'direct-001', '123456', str(state),\n"
        "    account_source='framework', sender_config='/state/sender.json',\n"
        "    receipt_origin='https://receipts.example.org', archive_binding_id='internal-test',\n"
        "    framework_strategy_id='direct-001')\n"
        "actor = TradeLogStrategy(StrategyConfig(strategy_id=StrategyId('direct-001')),\n"
        "    monitor=settings, sender_factory=lambda config, *, flush: BackgroundSender(\n"
        "        config, client_factory=lambda: queue, queue_url='fixed', interval=60, flush=flush))\n"
        "time.sleep(0.3)\n"
        "for _ in range(20):\n"
        "    actor.logger.record('heartbeat', {'state': 'running'})\n"
        "actor.logger.flush()\n"
        "actor.on_dispose()\n"
        "sys.exit(0)\n"
    )
    result = subprocess.run([sys.executable, str(script), str(tmp_path / "state"), str(out)],
                            capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, result.stderr
    kinds = out.read_text().split() if out.exists() else []
    assert "source_seal" in kinds, (kinds, result.stderr[-2000:])


def test_a_drain_timeout_leaves_the_tail_for_the_next_start_without_duplicates(monkeypatch, tmp_path):
    """Drain timeout leaves sealed lines local; the next start ships each of them once."""
    pytest.importorskip("tradelearn._rust")
    from leafquant_monitor.logger import TradeLogger
    from tests.test_segment_sender import Queue
    from tests.windows_private_directory import make_private_test_directory

    make_private_test_directory(tmp_path)
    monkeypatch.setattr(module.ArchiveReceiptClient, "fetch", lambda *a, **k: None)
    queue = Queue()
    original = queue.send_message

    def slow(**kw):
        timeout = kw.get("timeout")
        started_send = time.monotonic()
        limit = started_send + (timeout if timeout is not None else 0.2)
        while time.monotonic() < min(limit, started_send + 0.2):
            time.sleep(0.005)
        if timeout is not None and timeout < 0.2:
            raise TimeoutError("send budget exhausted")
        original(**kw)

    queue.send_message = slow
    log = TradeLogger(settings(tmp_path), sender_factory=lambda config, *, flush: BackgroundSender(
        config, client_factory=lambda: queue, queue_url="fixed", interval=60, flush=flush))
    log.sender.drain_seconds = 0.3
    time.sleep(0.5)
    for index in range(40):
        log.record("heartbeat", {"state": "running", "n": index})
    log.finish_delivery()
    local = [line for path in sorted((tmp_path / "segments").glob("*.log")) for line in path.read_bytes().splitlines()]
    first_ids = [envelope.event_id for envelope in queue.messages]
    assert local
    assert first_ids
    assert len(queue.messages) < len(local) or not any(envelope.kind == "source_seal" for envelope in queue.messages)

    queue.send_message = original
    resumed = TradeLogger(settings(tmp_path), sender_factory=lambda config, *, flush: BackgroundSender(
        config, client_factory=lambda: queue, queue_url="fixed", interval=60, flush=flush))
    deadline = time.monotonic() + 8
    while time.monotonic() < deadline:
        kinds = {envelope.kind for envelope in queue.messages}
        if "source_seal" in kinds and len({envelope.event_id for envelope in queue.messages}) >= len(local):
            break
        time.sleep(0.05)
    resumed.finish_delivery()
    ids = [envelope.event_id for envelope in queue.messages]
    assert "source_seal" in {envelope.kind for envelope in queue.messages}
    sent = b"".join(envelope.payload if isinstance(envelope.payload, (bytes, bytearray))
                    else str(envelope.payload).encode() for envelope in queue.messages)
    assert sent.count(b"heartbeat") >= 40
    assert len(ids) == len(set(ids))


def test_stop_during_factory_init_still_ships_the_tail(monkeypatch, tmp_path):
    entered, release = threading.Event(), threading.Event()
    segment = Segment()
    segment.pending = ["fill", "session_close"]

    def factory():
        entered.set()
        assert release.wait(5)
        return object()

    monkeypatch.setattr(module, "SegmentSender", lambda *a: segment)
    sender = BackgroundSender(settings(tmp_path), client_factory=factory, queue_url="fixed", interval=60)
    sender.start()
    assert entered.wait(2)
    sender.stop.set()
    release.set()
    sender.close(timeout=10)
    assert segment.sent == ["fill", "session_close"] and segment.closed


def test_stop_before_the_first_sender_pass_still_ships_the_tail(monkeypatch, tmp_path):
    segment = Segment()
    segment.pending = ["stopped", "file"]
    sender = sender_with(monkeypatch, tmp_path, segment)
    sender.stop.set()
    sender.start()
    sender.close(timeout=10)
    assert segment.sent == ["stopped", "file"] and segment.closed


def test_a_stuck_factory_after_stop_cannot_overrun_the_drain_budget(monkeypatch, tmp_path):
    entered = threading.Event()
    segment = Segment()
    segment.pending = ["fill"]

    def factory():
        entered.set()
        time.sleep(1)
        return object()

    monkeypatch.setattr(module, "SegmentSender", lambda *a: segment)
    sender = BackgroundSender(settings(tmp_path), client_factory=factory, queue_url="fixed", interval=60)
    sender.drain_seconds = 0.05
    sender.start()
    assert entered.wait(2)
    started = time.monotonic()
    sender.stop.set()
    sender.close(timeout=10)
    assert time.monotonic() - started < 0.3
    assert segment.pending == ["fill"]


def test_a_blocking_send_cannot_overrun_the_drain_budget(monkeypatch, tmp_path):
    pytest.importorskip("tradelearn._rust")
    from leafquant_monitor.logger import TradeLogger
    from tests.test_segment_sender import Queue
    from tests.windows_private_directory import make_private_test_directory

    make_private_test_directory(tmp_path)
    monkeypatch.setattr(module.ArchiveReceiptClient, "fetch", lambda *a, **k: None)
    queue = Queue()
    original = queue.send_message

    entered = threading.Event()
    log_holder = {}

    def blocked(**kw):
        entered.set()
        timeout = kw.get("timeout")
        started_send = time.monotonic()
        while True:
            now = time.monotonic()
            sender = log_holder.get("sender")
            stop_deadline = None if sender is None else sender._stop_deadline
            if stop_deadline is not None and now >= stop_deadline:
                raise TimeoutError("send budget exhausted")
            if timeout is not None and now >= started_send + timeout:
                raise TimeoutError("send budget exhausted")
            if now >= started_send + 0.25:
                break
            time.sleep(0.005)
        original(**kw)

    queue.send_message = blocked
    log = TradeLogger(settings(tmp_path), sender_factory=lambda config, *, flush: BackgroundSender(
        config, client_factory=lambda: queue, queue_url="fixed", interval=60, flush=flush))
    log_holder["sender"] = log.sender
    log.sender.drain_seconds = 0.05
    for index in range(8):
        log.record("heartbeat", {"state": "running", "n": index})
    assert entered.wait(2)
    started = time.monotonic()
    log.finish_delivery()
    elapsed = time.monotonic() - started
    local = [line for path in sorted((tmp_path / "segments").glob("*.log")) for line in path.read_bytes().splitlines()]
    assert local
    assert elapsed < 0.2, elapsed
    assert len(queue.messages) < len(local) or not any(
        getattr(envelope, "kind", None) == "source_seal" for envelope in queue.messages)
