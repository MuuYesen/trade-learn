"""Quick successive runs against ONE state directory: no run's records may be left behind.

Real native recorder, one OS process per run (so a run can be SIGKILLed mid-window), real sender with a mock queue.
Mirrors the 2026-12-20 MT5 incident: run A stops cleanly, run B runs and is killed, run C exits seconds after start,
run D runs on. Every run's records must reach the queue as source chunks, and no segment may be deleted before its
archive receipt."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(os.name == "nt", reason="POSIX signals")

CHILD = r'''
import os, signal, sys, time
from leafquant_monitor.logger import MonitorSettings, TradeLogger
state, tag, n, how = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
lg = TradeLogger(MonitorSettings("MT5", "s", "a", state))
for i in range(n):
    lg.record("ext", dict(name="marker", fields=dict(tag=tag, i=i)), source_ts_ns=time.time_ns())
lg.recorder.flush()
if how == "kill":
    os.kill(os.getpid(), signal.SIGKILL)
elif how == "close":
    lg.close()
elif how == "exit":
    os._exit(0)
'''


class Queue:
    def __init__(self):
        self.messages = []

    def send_message(self, **kw):
        from leafquant_monitor.sqs_transport import Envelope
        self.messages.append(Envelope.from_json(kw["MessageBody"]))
        return {"MessageId": "local"}


class NoReceipts:
    def fetch(self, **kw):
        return None


def _run(state, tag, how, n=3):
    script = Path(state).parent / "child.py"
    script.write_text(CHILD)
    return subprocess.run([sys.executable, str(script), str(state), tag, str(n), how],
                          capture_output=True, timeout=60, env=dict(os.environ))


def _delivered_tags(queue):
    tags = set()
    for message in queue.messages:
        if message.kind == "source_chunk":
            for tag in "ABCD":
                if f'"tag":"{tag}"'.encode() in message.payload or f'"tag": "{tag}"'.encode() in message.payload:
                    tags.add(tag)
    return tags


def test_every_run_left_behind_by_kill_or_fast_exit_is_delivered_before_any_segment_is_deleted(tmp_path):
    from leafquant_monitor.logger import MonitorSettings
    from leafquant_monitor.sender import SegmentSender

    state = tmp_path / "state"
    state.mkdir(mode=0o700)
    settings = MonitorSettings("MT5", "s", "a", str(state), receipt_origin="https://receipts.example.org",
                               archive_binding_id="internal-test")
    queue = Queue()
    for tag, how in (("A", "close"), ("B", "kill"), ("C", "exit"), ("D", "close")):
        result = _run(state, tag, how)
        assert result.returncode in (0, -9), result.stderr.decode()
        if tag in "BC":  # a sender that lives only as long as its short run
            early = SegmentSender(settings, queue, "queue", receipt_client=NoReceipts())
            try:
                early.send_once()
            finally:
                early.close()
    sender = SegmentSender(settings, queue, "queue", receipt_client=NoReceipts())
    try:
        for _ in range(3):
            sender.send_once()
        assert _delivered_tags(queue) == {"A", "B", "C", "D"}
        # No archive receipt was ever returned: every sealed segment must still be on disk.
        assert sorted((state / "segments").glob("*.log"))
    finally:
        sender.close()
