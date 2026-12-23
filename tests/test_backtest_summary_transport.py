"""The backtest summary travels through the existing sealed-file chain, every chunk archive_only."""
import json

import pytest

from leafquant_monitor.sender import SegmentSender
from leafquant_monitor.source_file_contract import validate_native_time_anchor

from tests.test_segment_sender import Queue, Receipts, settings, source
from tests.windows_private_directory import make_private_test_directory


def _chunks(tmp_path, schema):
    make_private_test_directory(tmp_path)
    path = source(tmp_path)
    anchor = path.with_suffix(".native-time.json")
    anchor.write_text(json.dumps(dict(schema_version=1, start_ts_ns=1760000000000000000, end_ts_ns=None,
                                      source_schema=schema)))
    queue = Queue()
    sender = SegmentSender(settings(tmp_path), queue, "queue", receipt_client=Receipts(queue))
    sender.send_once()
    sender.close()
    return [m for m in queue.messages if m.kind == "source_chunk"], queue


def test_backtest_summary_chunks_are_archive_only_and_the_file_still_seals(tmp_path):
    chunks, queue = _chunks(tmp_path, "backtest-summary.v1")
    assert chunks and {m.source_file["purpose"] for m in chunks} == {"archive_only"}
    assert queue.messages[-1].kind == "source_seal"


def test_a_native_log_file_keeps_its_business_chunks(tmp_path):
    chunks, _ = _chunks(tmp_path, "native-log-file.v1")
    assert {m.source_file["purpose"] for m in chunks} == {"business"}


def test_the_anchor_enum_knows_the_backtest_summary_and_nothing_invented():
    anchor = dict(schema_version=1, start_ts_ns=1760000000000000000, end_ts_ns=None, source_schema="backtest-summary.v1")
    assert validate_native_time_anchor(anchor)["source_schema"] == "backtest-summary.v1"
    with pytest.raises(ValueError):
        validate_native_time_anchor({**anchor, "source_schema": "backtest-summary.v2"})
