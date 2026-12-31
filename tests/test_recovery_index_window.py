"""The recovery index is a retention window: it expires old facts instead of filling up for good."""
import json
import time
from types import SimpleNamespace

import pytest

from leafquant_monitor.recovery import BOOKS_FILE, OPEN_ORDERS_FILE, RecoveryIndex
from tests.windows_private_directory import make_private_test_directory


RETENTION_SECONDS = 3 * 24 * 3600


def settings(tmp_path, **changes):
    values = dict(source='s', strategy_id='st', account_id='ac', framework_strategy_id=None,
                  framework_account_id=None, state_dir=str(tmp_path), max_disk_bytes=1 << 30,
                  history_retention_seconds=RETENTION_SECONDS)
    return SimpleNamespace(**(values | changes))


def source(path, rows):
    path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    return path


def fill(index, observed_ns, note='x'):
    return dict(run='run', seq=index, kind='order_filled', obs=observed_ns, p=dict(note=note))


def open_orders(tmp_path, *ids):
    (tmp_path / OPEN_ORDERS_FILE).write_text(json.dumps(list(ids)))
    (tmp_path / BOOKS_FILE).write_text(json.dumps(dict(booked_ns=time.time_ns(), counted={'run': 10**9}, positions={}, holdings={})))


def kept(index):
    return [json.loads(line)['seq'] for line in index.records()]


def test_standard_index_uses_the_window_of_the_settings(tmp_path):
    assert RecoveryIndex.standard(settings(tmp_path)).retention_seconds == 3 * 24 * 3600


def test_facts_age_out_except_those_of_open_orders_and_volume_never_fails(tmp_path):
    make_private_test_directory(tmp_path)
    old = time.time_ns() - (RETENTION_SECONDS + 3600) * 1_000_000_000
    rows = [dict(run='run', seq=i, kind='order_filled', obs=old, p=dict(client_order_id=f'C{i}')) for i in range(2)]
    index = RecoveryIndex.standard(settings(tmp_path, max_disk_bytes=64))
    index.preserve(source(tmp_path / 'a.log', rows))
    assert kept(index) == [0, 1]  # nothing ages out before a run has reported its open orders
    open_orders(tmp_path, 'C1')
    assert kept(index) == [1]
    index.preserve(source(tmp_path / 'b.log', [dict(rows[0], seq=5), dict(rows[1], seq=6)]))
    assert kept(index) == [1, 6]


