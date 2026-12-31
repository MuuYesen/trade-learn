"""Local state databases are sliding windows: expired rows go and the file gives the pages back."""
import json
import os
import sqlite3
import time

import pytest

from leafquant_monitor.history_index import BoundedPackedHistory
from leafquant_monitor.logger import MonitorSettings
from leafquant_monitor.recovery import BOOKS_FILE, OPEN_ORDERS_FILE, RecoveryIndex
from tests.windows_private_directory import make_private_test_directory
from tradelearn_runtime.durable_history import DurableHistory
from tradelearn_runtime.sqlite_space import reclaim

DAY_NS = 86_400 * 1_000_000_000

RETENTION_SECONDS = 3 * 24 * 3600


def test_reclaim_converts_once_then_releases_incrementally(tmp_path):
    db = sqlite3.connect(tmp_path / "a.sqlite", isolation_level=None)
    db.execute("CREATE TABLE t(id INTEGER PRIMARY KEY, v TEXT)")
    db.execute("BEGIN")
    db.executemany("INSERT INTO t(v) VALUES(?)", [("x" * 2000,)] * 20000)
    db.execute("COMMIT")
    big = os.path.getsize(tmp_path / "a.sqlite")
    assert db.execute("PRAGMA auto_vacuum").fetchone()[0] == 0
    db.execute("DELETE FROM t WHERE id<=15000")
    assert reclaim(db) > 0
    assert db.execute("PRAGMA auto_vacuum").fetchone()[0] == 2
    assert os.path.getsize(tmp_path / "a.sqlite") < big * 0.4
    db.execute("DELETE FROM t")
    assert reclaim(db) > 0
    assert os.path.getsize(tmp_path / "a.sqlite") < big * 0.1
    assert db.execute("SELECT count(*) FROM t").fetchone()[0] == 0


def test_reclaim_ignores_small_free_space_and_open_transactions(tmp_path):
    db = sqlite3.connect(tmp_path / "b.sqlite", isolation_level=None)
    db.execute("CREATE TABLE t(v TEXT)")
    db.execute("INSERT INTO t VALUES('x')")
    assert reclaim(db) == 0
    db.execute("BEGIN")
    assert reclaim(db, min_free_bytes=0, min_free_ratio=0) == 0


def test_durable_history_expires_by_write_time_and_keeps_aliases_consistent(tmp_path):
    store = DurableHistory(tmp_path / "h.sqlite", identity="x")
    store.put_many([("ns", "old", {"v": 1}, (("al", "a-old"),)), ("ns", "keep", {"v": 2}, (("al", "a-keep"),))])
    with store._tx():
        store._db.execute("UPDATE records SET ts=? WHERE key='old'", (time.time_ns() - 40 * DAY_NS,))
    assert store.expire("ns", time.time_ns() - 30 * DAY_NS, alias_namespaces=("al",)) == ["old"]
    assert store.count("ns") == 1 and store.contains("ns", "keep")
    assert store.resolve("al", "a-old") is None
    store.close()


def test_durable_history_legacy_file_gets_a_fresh_window(tmp_path):
    path = tmp_path / "legacy.sqlite"
    db = sqlite3.connect(path)
    db.executescript(
        "CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT NOT NULL);"
        "INSERT INTO metadata VALUES('identity','x');"
        "CREATE TABLE records(ns TEXT NOT NULL,key TEXT NOT NULL,seq INTEGER NOT NULL,value TEXT NOT NULL,PRIMARY KEY(ns,key));"
        "CREATE TABLE aliases(ns TEXT NOT NULL,alias TEXT NOT NULL,key TEXT NOT NULL,PRIMARY KEY(ns,alias));"
        "INSERT INTO records VALUES('ns','k',1,'{\"v\":1}');")
    db.commit()
    db.close()
    store = DurableHistory(path, identity="x")
    assert store.expire("ns", time.time_ns() - DAY_NS) == []
    assert store.get("ns", "k") == {"v": 1}
    store.close()


def _history(tmp_path, retention):
    state = MonitorSettings("S", "st", "ac", str(tmp_path), history_hot_limit=2, history_spill_batch=1,
                            history_retention_seconds=retention)
    return BoundedPackedHistory(state, namespace="fill_event", hot_limit=2, batch=1, max_bytes=64 * 1024 * 1024)


def test_history_index_expires_cold_identities_and_keeps_counts(tmp_path):
    make_private_test_directory(tmp_path)
    history = _history(tmp_path, 30 * 86400)
    for i in range(6):
        history[f"E{i}"] = {"event_id": f"E{i}"}
        history.acknowledge(f"E{i}", f"r:{i}")
        history.maybe_spill()
    assert len(history) == 6
    store = history._open_store()
    with store._tx():
        store._db.execute("UPDATE records SET ts=? WHERE key IN ('E0','E1')", (time.time_ns() - 40 * DAY_NS,))
    assert history.expire() == 2
    assert len(history) == 4
    assert "E0" not in history and "E2" in history
    history.close()


def test_history_index_without_retention_never_expires(tmp_path):
    make_private_test_directory(tmp_path)
    history = _history(tmp_path, 0)
    assert history.expire() == 0


def test_recovery_index_shrinks_after_window_expiry(tmp_path):
    make_private_test_directory(tmp_path)
    st = type("S", (), dict(source="s", strategy_id="st", account_id="ac", framework_strategy_id=None,
                            framework_account_id=None, state_dir=str(tmp_path), max_disk_bytes=1 << 30,
                            history_retention_seconds=RETENTION_SECONDS))()
    (tmp_path / OPEN_ORDERS_FILE).write_text('[]')
    (tmp_path / BOOKS_FILE).write_text(json.dumps(dict(booked_ns=time.time_ns(), counted={'run': 10**9}, positions={}, holdings={})))
    index = RecoveryIndex.standard(st)
    now = time.time_ns()
    old = now - (RETENTION_SECONDS + 3600) * 1_000_000_000
    rows = [dict(run="run", seq=i, kind="order_filled", obs=now, p=dict(note=os.urandom(900).hex()))
            for i in range(6000)]
    src = tmp_path / "a.log"
    src.write_text("".join(json.dumps(r) + "\n" for r in rows))
    index.preserve(src)
    full = os.path.getsize(index.path)
    assert full > 8 * 1024 * 1024
    with sqlite3.connect(index.path) as db:
        db.execute("UPDATE facts SET body=json_set(body,'$.obs',?) WHERE ordinal<=5000", (old,))
    assert len(list(index.records())) == 1000
    assert os.path.getsize(index.path) < full * 0.4


def _outbox(tmp_path, retention=7 * 86400):
    from leafquant_monitor.source_retry import RetryingSourceFileSender

    make_private_test_directory(tmp_path)
    return RetryingSourceFileSender(
        tmp_path / "outbox.sqlite", object(), "https://q/1.fifo", "TESTSRC", "st", "ac", "public-jsonl-v1",
        archive_binding_id="b1", mode="log", anchor_reader=lambda p: {}, retired_retention_seconds=retention)


def _add_segment(sender, file_id, *, start_ns, verified, path, pending=False):
    p = sender.producer_id
    db = sender.db
    db.execute("INSERT INTO source_files(producer,file_id,path,inode,business_start,offset,prefix_sha,manifest,verified,receipt)"
               " VALUES(?,?,?,?,?,?,?,?,?,?)", (p, file_id, str(path), 1, 0, 0, "x", "m" * 30000, verified, "r"))
    db.execute("INSERT INTO source_time_anchors VALUES(?,?,?)", (p, file_id, json.dumps({"start_ts_ns": start_ns})))
    db.execute("INSERT INTO source_publications VALUES(?,?,?)", (p, file_id, "{}"))
    db.execute("INSERT INTO source_chunks VALUES(?,?,?,?,?,?)", (p, file_id, 0, 1, "s", "r"))
    db.execute("INSERT INTO file_sender_meta VALUES(?,?)", (f"sqs-handoff-proof:{p}:{file_id}", "x"))
    if pending:
        db.execute("INSERT INTO source_pending(event_id,producer,file_id,body) VALUES(?,?,?,?)", (f"e-{file_id}", p, file_id, "{}"))


def test_outbox_forgets_only_proven_gone_expired_segments(tmp_path):
    sender = _outbox(tmp_path)
    now = time.time_ns()
    old, fresh = now - 10 * DAY_NS, now - 2 * DAY_NS
    live = tmp_path / "still-on-disk.log"
    live.write_text("x")
    _add_segment(sender, "gone-old", start_ns=old, verified=2, path=tmp_path / "nope.log")
    _add_segment(sender, "gone-fresh", start_ns=fresh, verified=2, path=tmp_path / "nope2.log")
    _add_segment(sender, "unproven-old", start_ns=old, verified=0, path=tmp_path / "nope3.log")
    _add_segment(sender, "ondisk-old", start_ns=old, verified=2, path=live)
    _add_segment(sender, "pending-old", start_ns=old, verified=2, path=tmp_path / "nope4.log", pending=True)
    assert sender.prune_retired_sources(force=True) == 1
    left = {r[0] for r in sender.db.execute("SELECT file_id FROM source_files")}
    assert left == {"gone-fresh", "unproven-old", "ondisk-old", "pending-old"}
    for table in ("source_time_anchors", "source_publications", "source_chunks"):
        assert sender.db.execute(f"SELECT count(*) FROM {table} WHERE file_id='gone-old'").fetchone()[0] == 0
    assert sender.db.execute("SELECT count(*) FROM file_sender_meta WHERE key LIKE '%gone-old'").fetchone()[0] == 0
    sender.close()


def test_outbox_file_shrinks_when_old_segments_are_forgotten(tmp_path):
    sender = _outbox(tmp_path)
    old = time.time_ns() - 10 * DAY_NS
    sender.db.execute("BEGIN")
    for i in range(600):
        _add_segment(sender, f"seg-{i:04d}", start_ns=old, verified=2, path=tmp_path / f"gone-{i}.log")
    sender.db.commit()
    sender.db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    full = os.path.getsize(tmp_path / "outbox.sqlite")
    assert sender.prune_retired_sources(force=True) == 600
    sender.db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    assert os.path.getsize(tmp_path / "outbox.sqlite") < full * 0.2
    sender.close()


def test_outbox_default_keeps_everything(tmp_path):
    sender = _outbox(tmp_path, retention=None)
    _add_segment(sender, "gone-old", start_ns=time.time_ns() - 90 * DAY_NS, verified=2, path=tmp_path / "x.log")
    assert sender.prune_retired_sources(force=True) == 0
    sender.close()


def test_broker_history_expires_old_terminal_orders_but_not_pending_ones(tmp_path):
    from tradelearn_runtime.broker_history import ORDERS, RECOVERY_PENDING, HistorySpill

    spill = HistorySpill(tmp_path / "broker.sqlite", identity="b")
    payload = dict(seq=1, value_codec=1, order="o", seen="s", owner_symbol="x")
    spill.store.put_many([(ORDERS, "done", payload, ()), (ORDERS, "alive", payload, ()), (ORDERS, "new", payload, ()),
                          (RECOVERY_PENDING, "alive", {"v": 1}, ())])
    with spill.store._tx():
        spill.store._db.execute("UPDATE records SET ts=? WHERE key IN ('done','alive')", (time.time_ns() - 40 * DAY_NS,))
    assert spill.expire(force=True) == 1
    assert spill.store.contains(ORDERS, "alive") and spill.store.contains(ORDERS, "new")
    assert not spill.store.contains(ORDERS, "done")
    spill.store.close()


def test_legacy_index_rows_retire_within_a_week_of_the_upgrade(tmp_path):
    path = tmp_path / "monitor-index-fill_event.sqlite"
    db = sqlite3.connect(path)
    db.executescript(
        "CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT NOT NULL);"
        "INSERT INTO metadata VALUES('identity','monitor-index:S:st:ac:fill_event');"
        "CREATE TABLE records(ns TEXT NOT NULL,key TEXT NOT NULL,seq INTEGER NOT NULL,value TEXT NOT NULL,PRIMARY KEY(ns,key));"
        "CREATE TABLE aliases(ns TEXT NOT NULL,alias TEXT NOT NULL,key TEXT NOT NULL,PRIMARY KEY(ns,alias));"
        "INSERT INTO records VALUES('fill_event','E1',1,'{\"fields\":{},\"record_id\":\"r:1\"}');")
    db.commit()
    db.close()
    make_private_test_directory(tmp_path)
    history = _history(tmp_path, 30 * 86400)
    assert len(history) == 1
    assert history.expire(now_ns=time.time_ns() + 6 * DAY_NS) == 0
    assert history.expire(now_ns=time.time_ns() + 8 * DAY_NS) == 1
    assert len(history) == 0
    history.close()

