"""One bad sealed segment must not hold back the segments behind it (head-of-line blocking)."""
import logging
from types import SimpleNamespace

from leafquant_monitor.sender import SegmentSender


def _sender(tmp_path, fail_on=None):
    segments = tmp_path / "segments"
    segments.mkdir()
    names = [f"{c * 32}-{i:020d}.log" for i, c in enumerate("abc", start=1)]
    for name in names:
        (segments / name).write_bytes(b"{}\n")
    captured = []

    def capture(path):
        if path.name == fail_on:
            raise ValueError("source publication is corrupt")
        captured.append(path.name)

    outbox = SimpleNamespace(send_once=lambda deadline=None, stop=None: 1, poll_receipts=lambda *a, **k: None, retry_error=lambda: None)
    sender = object.__new__(SegmentSender)
    sender.root = tmp_path
    sender.outbox = outbox
    sender.receipts = None
    sender.recovery = SimpleNamespace(preserve=lambda *a, **k: None)
    sender._sidecar_error = False
    sender._bad_segments = {}
    sender._retire_source_metadata = lambda: None
    sender._capture_path = capture
    return sender, names, captured


def test_a_bad_middle_segment_does_not_block_the_segments_after_it(tmp_path, caplog):
    sender, names, captured = _sender(tmp_path)
    bad = names[1]

    def capture(path):
        if path.name == bad:
            raise ValueError("source publication is corrupt")
        captured.append(path.name)

    sender._capture_path = capture
    with caplog.at_level(logging.ERROR, logger="leafquant_monitor.sender"):
        sent = sender.send_once()
    assert captured == [names[0], names[2]]  # the segment behind the bad one was still captured
    assert sent == 2
    assert sender.maintenance_error() == "segment_capture_failed"  # explicit, never silent
    assert sender._bad_segments == {bad: "ValueError"}
    assert any(bad in record.getMessage() for record in caplog.records)
    assert (tmp_path / "segments" / bad).exists()  # kept in place, never deleted
    # the alert is logged once per segment, and clears when the segment is fixed
    caplog.clear()
    sender.send_once()
    assert not caplog.records and sender.maintenance_error() == "segment_capture_failed"
    sender._capture_path = lambda path: captured.append(path.name)
    sender.send_once()
    assert sender.maintenance_error() is None


def test_an_unexpected_segment_identity_is_also_isolated_not_fatal(tmp_path):
    sender, names, captured = _sender(tmp_path)
    (tmp_path / "segments" / "not-a-segment.log").write_bytes(b"x")
    sender.send_once()
    assert captured == names and sender.maintenance_error() == "segment_capture_failed"
    assert (tmp_path / "segments" / "not-a-segment.log").exists()
