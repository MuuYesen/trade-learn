"""The recovery index is a retention window: it expires old facts instead of filling up for good."""
import json
import time
from types import SimpleNamespace

import pytest

from leafquant_monitor.recovery import MAX_BYTES, RETENTION_SECONDS, RecoveryIndex
from tests.windows_private_directory import make_private_test_directory


def settings(tmp_path, **changes):
    values = dict(source='s', strategy_id='st', account_id='ac', framework_strategy_id=None,
                  framework_account_id=None, state_dir=str(tmp_path), max_disk_bytes=1 << 30,
                  max_event_history=100_000)
    return SimpleNamespace(**(values | changes))


def source(path, rows):
    path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    return path


def fill(index, observed_ns, note='x'):
    return dict(source='s', strategy_id='st', account_id='ac', kind='order_filled', record_id=f'run:{index}',
                observed_ts_ns=observed_ns, fields=dict(note=note))


def test_standard_index_uses_the_thirty_day_window_and_full_budget(tmp_path):
    index = RecoveryIndex.standard(settings(tmp_path))
    assert index.retention_seconds == RETENTION_SECONDS == 30 * 24 * 3600
    assert index.max_bytes == MAX_BYTES > 64 * 1024 * 1024


def test_facts_older_than_the_window_are_dropped_not_counted_against_the_budget(tmp_path):
    make_private_test_directory(tmp_path)
    now = time.time_ns()
    old = now - (RETENTION_SECONDS + 3600) * 1_000_000_000
    index = RecoveryIndex(settings(tmp_path), retention_seconds=RETENTION_SECONDS, max_bytes=4096)
    index.preserve(source(tmp_path / 'a.log', [fill(i, now, 'n' * 100) for i in range(5)]))
    # The first batch uses most of the tiny budget; a new batch only fits once the aged facts are expired.
    aged = RecoveryIndex(settings(tmp_path), retention_seconds=RETENTION_SECONDS, max_bytes=4096)
    with pytest.raises(BufferError):
        aged.preserve(source(tmp_path / 'b.log', [fill(100 + i, now, 'n' * 100) for i in range(40)]))
    import sqlite3
    with sqlite3.connect(index.path) as db:
        db.execute("UPDATE facts SET body=json_set(body,'$.observed_ts_ns',?)", (old,))
    index.preserve(source(tmp_path / 'c.log', [fill(200 + i, now, 'n' * 100) for i in range(5)]))
    kept = [json.loads(line)['record_id'] for line in index.records()]
    assert kept == [f'run:{200 + i}' for i in range(5)]
