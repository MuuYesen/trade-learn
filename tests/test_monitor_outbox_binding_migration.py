"""Tests for 4-tuple -> 5-tuple outbox binding migration and BackgroundSender error observability."""
from __future__ import annotations

import json
import logging
import os
import sqlite3
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from leafquant_monitor.sender import BackgroundSender, SegmentSender
from leafquant_monitor.source_file_sender import canonical
from leafquant_monitor.source_retry import RetryingSourceFileSender
from tests.windows_private_directory import make_private_test_directory


class _FakeSQS:
    def __init__(self):
        self.messages = []

    def send_message(self, QueueUrl, MessageBody, MessageGroupId=None, MessageDeduplicationId=None):
        self.messages.append((QueueUrl, MessageBody, MessageGroupId, MessageDeduplicationId))
        return {'MessageId': f'msg-{len(self.messages)}'}


def _settings(state_dir: Path, **overrides):
    data = dict(
        state_dir=str(state_dir),
        source='TESTSRC',
        strategy_id='strat-demo-1s-100001',
        account_id='100001',
        framework_strategy_id='STRAT-001',
        framework_account_id='TESTSRC-100001',
        receipt_origin='https://receipt.example.com',
        archive_binding_id='archive-binding-v1',
        max_disk_bytes=1024 * 1024 * 64,
        history_retention_seconds=3 * 24 * 3600,
    )
    data.update(overrides)
    return SimpleNamespace(**data)


def _seed_legacy_4tuple_db(db_path: Path, binding_4tuple: list[str]):
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.executescript(
        '''
        CREATE TABLE IF NOT EXISTS file_sender_meta(key TEXT PRIMARY KEY, value TEXT NOT NULL);
        INSERT OR REPLACE INTO file_sender_meta VALUES('binding', ?);
        '''
    )
    # Wait - executescript can't bind parameters, do it with execute:
    conn.close()


def _create_4tuple_outbox(db_path: Path, binding_4tuple: list[str], extra_sql: str = ''):
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.execute('CREATE TABLE IF NOT EXISTS file_sender_meta(key TEXT PRIMARY KEY, value TEXT NOT NULL)')
    conn.execute("INSERT OR REPLACE INTO file_sender_meta VALUES('binding', ?)", (canonical(binding_4tuple),))
    if extra_sql:
        conn.executescript(extra_sql)
    conn.commit()
    conn.close()


def test_migrates_matching_4tuple_binding_to_5tuple_atomically(tmp_path):
    make_private_test_directory(tmp_path)
    db_path = tmp_path / 'sender' / 'outbox.sqlite'
    queue_url = 'https://sqs.example.com/123/queue.fifo'
    _create_4tuple_outbox(db_path, ['TESTSRC', 'strat-demo-1s-100001', '100001', queue_url])

    sender = RetryingSourceFileSender(
        db_path,
        _FakeSQS(),
        queue_url,
        'TESTSRC',
        'strat-demo-1s-100001',
        '100001',
        'public-jsonl-v1',
        archive_binding_id='archive-binding-v1',
        mode='log',
        anchor_reader=lambda _p: {},
    )
    try:
        stored = sender.db.execute("SELECT value FROM file_sender_meta WHERE key='binding'").fetchone()[0]
        assert json.loads(stored) == ['TESTSRC', 'strat-demo-1s-100001', '100001', queue_url, 'archive-binding-v1']
    finally:
        sender.close()


@pytest.mark.parametrize(
    'legacy_tuple',
    [
        ['OTHERSRC', 'strat-demo-1s-100001', '100001', 'https://sqs.example.com/123/queue.fifo'],
        ['TESTSRC', 'other-strategy', '100001', 'https://sqs.example.com/123/queue.fifo'],
        ['TESTSRC', 'strat-demo-1s-100001', '999999', 'https://sqs.example.com/123/queue.fifo'],
        ['TESTSRC', 'strat-demo-1s-100001', '100001', 'https://sqs.example.com/123/other.fifo'],
        ['TESTSRC', 'strat-demo-1s-100001', '100001', 'https://sqs.example.com/123/queue.fifo', 'other-archive'],
    ],
)
def test_rejects_mismatched_4tuple_or_5tuple_binding(tmp_path, legacy_tuple):
    make_private_test_directory(tmp_path)
    db_path = tmp_path / 'sender' / 'outbox.sqlite'
    queue_url = 'https://sqs.example.com/123/queue.fifo'
    _create_4tuple_outbox(db_path, legacy_tuple)

    with pytest.raises(ValueError, match='source sender binding changed'):
        RetryingSourceFileSender(
            db_path,
            _FakeSQS(),
            queue_url,
            'TESTSRC',
            'strat-demo-1s-100001',
            '100001',
            'public-jsonl-v1',
            archive_binding_id='archive-binding-v1',
            mode='log',
            anchor_reader=lambda _p: {},
        )

    conn = sqlite3.connect(db_path)
    stored = conn.execute("SELECT value FROM file_sender_meta WHERE key='binding'").fetchone()[0]
    conn.close()
    assert json.loads(stored) == legacy_tuple


def test_backlogged_segments_drain_in_order_without_duplicates_after_migration(tmp_path):
    make_private_test_directory(tmp_path)
    state_dir = tmp_path / 'state'
    seg_dir = state_dir / 'segments'
    seg_dir.mkdir(parents=True)
    queue_url = 'https://sqs.example.com/123/queue.fifo'

    # Create two sealed segments; seg1 was already partially/completely recorded in source_files/source_chunks,
    # seg2 is new backlog created while sender was stalled.
    seg1_id = 'a' * 32 + '-00000000000000000000'
    seg2_id = 'a' * 32 + '-00000000000000000001'
    anchor = {
        'schema_version': 1,
        'start_ts_ns': 1700000000_000000000,
        'end_ts_ns': 1700000001_000000000,
        'source_schema': 'native-log-file.v1',
    }
    line1 = json.dumps({'kind': 'equity', 'seq': 1}) + '\n'
    line2 = json.dumps({'kind': 'equity', 'seq': 2}) + '\n'
    # First run with seg1 only; then downgrade binding to 4-tuple, add seg2, re-open SegmentSender.
    sqs = _FakeSQS()
    settings = _settings(state_dir)
    for sid, body in ((seg1_id, line1),):
        log_path = seg_dir / f'{sid}.log'
        log_path.write_text(body)
        meta_path = seg_dir / f'{sid}.native-time.json'
        meta_path.write_text(json.dumps(anchor))
        os.chmod(meta_path, 0o600)

    receipts = SimpleNamespace(fetch=lambda **kwargs: None)
    s1 = SegmentSender(settings, sqs, queue_url, receipt_client=receipts)
    sent_first = s1.send_once()
    assert sent_first >= 1
    first_msg_count = len(sqs.messages)
    s1.close()

    # Simulate legacy 4-tuple state as if produced by 0.4.0-7icdisk
    db_path = state_dir / 'sender' / 'outbox.sqlite'
    conn = sqlite3.connect(db_path)
    conn.execute("UPDATE file_sender_meta SET value=? WHERE key='binding'", (canonical(['TESTSRC', 'strat-demo-1s-100001', '100001', queue_url]),))
    conn.commit()
    conn.close()

    # Add seg2 (backlog accumulated while stalled) and a third ordered segment seg3
    seg3_id = 'a' * 32 + '-00000000000000000002'
    line3 = json.dumps({'kind': 'equity', 'seq': 3}) + '\n'
    for sid, body in ((seg2_id, line2), (seg3_id, line3)):
        log_path = seg_dir / f'{sid}.log'
        log_path.write_text(body)
        meta_path = seg_dir / f'{sid}.native-time.json'
        meta_path.write_text(json.dumps(anchor))
        os.chmod(meta_path, 0o600)

    s2 = SegmentSender(settings, sqs, queue_url, receipt_client=receipts)
    try:
        stored = s2.outbox.db.execute("SELECT value FROM file_sender_meta WHERE key='binding'").fetchone()[0]
        assert len(json.loads(stored)) == 5
        sent_second = s2.send_once()
        assert sent_second >= 2
        # Only seg2 and seg3 data should be sent (in order), seg1 must not duplicate
        new_msgs = sqs.messages[first_msg_count:]
        import re
        ordered_file_ids = list(
            dict.fromkeys(
                m.group(0)
                for _, body, _, _ in new_msgs
                for m in [re.search(r'a{32}-\d{20}', body)]
                if m is not None
            )
        )
        assert ordered_file_ids == [seg2_id, seg3_id]
        assert not any(seg1_id in body for _, body, _, _ in new_msgs)
    finally:
        s2.close()


def test_background_sender_logs_errors_and_writes_health_file(tmp_path, caplog, monkeypatch):
    make_private_test_directory(tmp_path)
    state_dir = tmp_path / 'state'
    state_dir.mkdir()
    settings = _settings(state_dir)

    class _FailingSegmentSender:
        calls = 0

        def __init__(self, *args, **kwargs):
            _FailingSegmentSender.calls += 1
            raise ValueError('source sender binding changed for https://sqs.example.com/secret?token=abc')

    monkeypatch.setattr('leafquant_monitor.sender.SegmentSender', _FailingSegmentSender)

    bg = BackgroundSender(settings, client_factory=lambda: _FakeSQS(), queue_url='https://sqs.example.com/q', interval=0.05, error_log_interval=60.0)
    with caplog.at_level(logging.ERROR, logger='leafquant_monitor.sender'):
        bg.start()
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and bg.health()['consecutive_errors'] < 3:
            time.sleep(0.02)
        bg.close(timeout=2.0)

    error_records = [r for r in caplog.records if r.levelno == logging.ERROR and 'monitor_sender_failed' in r.message]
    # Throttled: 3+ consecutive identical failures produce exactly 1 ERROR log within 60s window
    assert len(error_records) == 1
    assert 'ValueError' in error_records[0].message
    assert 'token=abc' not in error_records[0].message

    health = bg.health()
    assert health['error'] == 'ValueError'
    assert health['stalled'] is True
    assert health['consecutive_errors'] >= 3
    assert health['running'] is False

    health_file = state_dir / 'sender' / 'health.json'
    assert health_file.exists()
    persisted = json.loads(health_file.read_text())
    assert persisted['error'] == 'ValueError'
    assert persisted['stalled'] is True
    assert persisted['consecutive_errors'] >= 3
    assert 'token=abc' not in persisted['error_reason']
