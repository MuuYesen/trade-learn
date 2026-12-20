"""Bounded monitor indexes: opt-in, bounded reads, fail-closed missing cold entries."""
import marshal
import tempfile
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import pytest

from leafquant_monitor.history_index import BoundedPackedHistory, IndexEntryMissing, make_packed_history
from leafquant_monitor.logger import MonitorSettings, TradeLogger, _PackedHistory
from leafquant_monitor.recovery import RecoveryIndex
from tests.windows_private_directory import make_private_test_directory


def settings(directory, *, hot=0, max_history=100_000, batch=2):
    return MonitorSettings(
        "CTRADER", "ic-test", "123", directory, max_event_history=max_history,
        history_hot_limit=hot, history_spill_batch=batch,
        framework_strategy_id="IC-001", framework_account_id="CTRADER-123",
    )


def test_default_settings_use_packed_history_without_index_files():
    with tempfile.TemporaryDirectory() as directory:
        state = settings(directory, hot=0)
        assert state.history_hot_limit == 0
        make_private_test_directory(directory)
        logger = TradeLogger(state, recorder=_Recorder(directory))
        assert isinstance(logger._fill_events, _PackedHistory)
        assert isinstance(logger._order_references, _PackedHistory)
        assert not list(Path(directory).glob("monitor-index-*.sqlite"))
        logger.close()


def test_unknown_ids_do_not_create_index_store():
    with tempfile.TemporaryDirectory() as directory:
        state = settings(directory, hot=4, batch=1)
        history = make_packed_history(state, "fill_event")
        assert "E-new" not in history
        assert history.get("E-new") is None
        assert not Path(directory, "monitor-index-fill_event.sqlite").exists()
        history["E1"] = {"event_id": "E1", "trade_id": "T1"}
        assert not Path(directory, "monitor-index-fill_event.sqlite").exists()


def test_len_and_contains_bounded_without_per_insert_store_open():
    with tempfile.TemporaryDirectory() as directory:
        state = settings(directory, hot=2, batch=1)
        history = BoundedPackedHistory(state, namespace="fill_event", hot_limit=2, batch=1,
                                       max_bytes=state.history_index_max_bytes)
        opened = []
        real_open = history._open_store

        def track_open():
            opened.append(1)
            return real_open()

        with closing(history), patch.object(history, "_open_store", side_effect=track_open):
            for n in range(5):
                history[f"E{n}"] = {"event_id": f"E{n}"}
                history.acknowledge(f"E{n}", f"run:{n}")
                history.maybe_spill()
            assert len(history) == 5
            after_spill_opens = len(opened)
            assert len(history) == 5
            assert len(opened) == after_spill_opens


def test_reopen_hydrates_cold_keys_once():
    with tempfile.TemporaryDirectory() as directory:
        state = settings(directory, hot=1, batch=1)
        first = BoundedPackedHistory(state, namespace="fill_event", hot_limit=1, batch=1,
                                     max_bytes=state.history_index_max_bytes)
        for key, qty in (("A", 1), ("B", 2), ("C", 3)):
            first[key] = {"event_id": key, "qty": qty}
            first.acknowledge(key, f"run:{key}")
        first.maybe_spill()
        first.close()
        second = BoundedPackedHistory(state, namespace="fill_event", hot_limit=1, batch=1,
                                      max_bytes=state.history_index_max_bytes)
        assert len(second) == 2
        assert second["A"]["qty"] == 1 and second["B"]["qty"] == 2
        assert "C" not in second
        second.close()


def test_cold_snapshot_missing_fail_closed():
    with tempfile.TemporaryDirectory() as directory:
        state = settings(directory, hot=1, batch=1)
        history = BoundedPackedHistory(state, namespace="fill_event", hot_limit=1, batch=1,
                                       max_bytes=state.history_index_max_bytes)
        history._open_store().put("fill_event", "ghost", {"record_id": "run:0"})
        with closing(history), pytest.raises(IndexEntryMissing):
            history["ghost"]


def test_setitem_does_not_drop_cold_pointer_before_acknowledgement():
    with tempfile.TemporaryDirectory() as directory:
        state = settings(directory, hot=1, batch=1)
        history = BoundedPackedHistory(state, namespace="fill_event", hot_limit=1, batch=1,
                                       max_bytes=state.history_index_max_bytes)
        history["K"] = {"event_id": "K", "v": 1}
        history["L"] = {"event_id": "L", "v": 0}
        history.acknowledge("K", "run:1")
        history.acknowledge("L", "run:2")
        history.maybe_spill()
        assert "K" not in history._hot and "K" in history
        history["K"] = {"event_id": "K", "v": 2}
        assert history._store.get("fill_event", "K")["record_id"] == "run:1"
        history.acknowledge("K", "run:3")
        assert "K" in history._hot
        history.close()
        reopened = BoundedPackedHistory(state, namespace="fill_event", hot_limit=1, batch=1,
                                        max_bytes=state.history_index_max_bytes)
        assert reopened["K"] == {"event_id": "K", "v": 1}
        reopened.close()


def test_low_max_event_history_without_spill_opt_in_still_valid():
    with tempfile.TemporaryDirectory() as directory:
        MonitorSettings("CTRADER", "s", "a", directory, max_event_history=1024, history_hot_limit=0)


def test_recovery_compact_keeps_fill_and_reference_exact_fields():
    fill = dict(run="r", seq=2, kind="order_filled", obs=1, p=dict(event_id="E1", trade_id="T1", last_qty="1", last_px="2"))
    intent = dict(run="r", seq=1, kind="order_intent", obs=1, p=dict(client_order_id="C1", reference_id="ref"))
    assert RecoveryIndex._compact(fill) == fill
    assert RecoveryIndex._compact(intent) == intent
    assert RecoveryIndex._compact(dict(run="r", seq=3, kind="order_intent", obs=1, p=dict(client_order_id="C2"))) is None
    assert RecoveryIndex._compact(dict(run="r", seq=4, kind="bar", obs=1, p={})) is None


def test_logger_close_releases_index_store():
    with tempfile.TemporaryDirectory() as directory:
        state = settings(directory, hot=1, batch=1)
        history = make_packed_history(state, "fill_event")
        history["X"] = {"event_id": "X"}
        history.acknowledge("X", "run:1")
        history.maybe_spill()
        history.close()
        assert history._store is None


class _Recorder:
    def __init__(self, directory):
        self.directory = directory
        self.rows = []

    def append(self, raw):
        self.rows.append(raw)
        return True

    def status(self):
        return '{"run_id":"test-run","accepted":0,"durable":0,"error":null}'

    def close(self):
        return self.status()

    flush = status


def test_logger_spills_only_after_native_recorder_confirms_durability(tmp_path):
    pytest.importorskip("nautilus_trader")  # real Nautilus events
    from types import SimpleNamespace

    class QueuedRecorder(_Recorder):
        durable = 0

        def status(self):
            return f'{{"run_id":"test-run","accepted":{len(self.rows)},"durable":{self.durable},"error":null}}'

        flush = status

    make_private_test_directory(tmp_path)
    recorder = QueuedRecorder(tmp_path)
    logger = TradeLogger(settings(str(tmp_path), hot=1, batch=1), recorder=recorder)

    from tests.log_events import order_filled
    ids = {}

    def record_fill(n):
        event = order_filled(f"C{n}", f"T{n}", ts_event=1_797_000_000_000_000_000 + n)
        ids[n] = str(event.event_id)
        logger.record_event("order_filled", event)

    for n in range(3):
        record_fill(n)
    assert len(logger._fill_events._hot) == 3
    assert logger._fill_events._store is None
    recorder.durable = 3  # run_start + the first two fills are durable
    record_fill(3)
    assert len(logger._fill_events._hot) == 2
    assert logger._fill_events._store.count("fill_event") == 2
    assert {ids[2], ids[3]} == logger._fill_events._hot.keys()
    assert logger._fill_events[ids[0]]["trade_id"] == "T0"
    logger.close()


@pytest.mark.parametrize("namespace", ["fill_event", "order_reference"])
def test_sqlite_budget_warns_once_per_index_and_preserves_snapshots(tmp_path, caplog, namespace):
    state = settings(str(tmp_path), hot=1, batch=1)
    history = BoundedPackedHistory(state, namespace=namespace, hot_limit=1, batch=1, max_bytes=64 * 1024)
    snapshots = {f"E{i}": {"event_id": f"E{i}", "fixture": "x" * 800} for i in range(120)}
    try:
        for key, value in snapshots.items():
            history[key] = value
            history.acknowledge(key, f"run:{key}")
            history.maybe_spill()
        assert history._store.size_bytes() <= 64 * 1024
        assert 0 < len(history._hot) < len(snapshots)
        assert dict(history) == snapshots
        warnings = [r for r in caplog.records if "HISTORY_INDEX_SPILL_DEGRADED" in r.getMessage()]
        assert len(warnings) == 1
        assert f"index={namespace}" in warnings[0].getMessage()
    finally:
        history.close()


def _spilled(state, count, namespace="fill_event"):
    history = BoundedPackedHistory(state, namespace=namespace, hot_limit=2, batch=1,
                                   max_bytes=state.history_index_max_bytes)
    for n in range(count):
        history[f"E{n}"] = {"event_id": f"E{n}", "n": n}
        history.acknowledge(f"E{n}", f"run:{n}")
        history.maybe_spill()
    return history


def test_cold_index_is_counted_not_listed_and_len_tracks_shadowed_keys():
    with tempfile.TemporaryDirectory() as directory:
        state = settings(directory, hot=2, batch=1)
        history = _spilled(state, 20)
        with closing(history):
            assert not hasattr(history, "_cold_keys")
            assert len(history) == 20 and len(history._hot) == 2
            # Replacing a cold key keeps one logical entry until the new write commits.
            history["E0"] = {"event_id": "E0", "n": -1}
            assert len(history) == 20 and history["E0"]["n"] == -1
            history.acknowledge("E0", "run:new")
            history.maybe_spill()
            assert len(history) == 20 and history["E0"]["n"] == -1
            del history["E5"]
            del history["E19"]
            assert len(history) == 18 and "E5" not in history and "E19" not in history
            with pytest.raises(KeyError):
                del history["E5"]
            assert len(list(history)) == 18


def test_reopen_counts_cold_rows_without_loading_keys():
    with tempfile.TemporaryDirectory() as directory:
        state = settings(directory, hot=2, batch=1)
        _spilled(state, 12).close()
        again = BoundedPackedHistory(state, namespace="fill_event", hot_limit=2, batch=1,
                                     max_bytes=state.history_index_max_bytes)
        with closing(again):
            assert len(again) == 10 and "E3" in again and again["E3"]["n"] == 3
            assert "unknown" not in again


def test_cold_index_memory_does_not_grow_with_spilled_keys():
    import gc
    import tracemalloc

    with tempfile.TemporaryDirectory() as directory:
        state = settings(directory, hot=2, batch=16)
        history = BoundedPackedHistory(state, namespace="fill_event", hot_limit=2, batch=16,
                                       max_bytes=state.history_index_max_bytes)
        tracemalloc.start()
        try:
            marks = {}
            for n in range(6001):
                history[f"E{n}"] = {"event_id": f"E{n}", "n": n}
                history.acknowledge(f"E{n}", f"run:{n}")
                history.maybe_spill()
                if n in (2000, 6000):
                    gc.collect()
                    marks[n] = tracemalloc.get_traced_memory()[0]
            per_key = (marks[6000] - marks[2000]) / 4000
        finally:
            tracemalloc.stop()
            history.close()
        assert len(history._hot) <= 2 + 16
        assert per_key < 64, per_key


def test_logger_identity_maps_stay_flat_per_order_with_spill(tmp_path):
    pytest.importorskip("nautilus_trader")  # real Nautilus events
    import gc
    import json
    import tracemalloc
    from types import SimpleNamespace

    class Durable:
        accepted = 0

        def append(self, raw):
            self.accepted += 1
            return True

        def status(self):
            return json.dumps(dict(run_id="r", accepted=self.accepted, durable=self.accepted, error=None))

        flush = close = status

    from tests.log_events import order_filled

    def slope(hot):
        make_private_test_directory(tmp_path)
        directory = tmp_path / ("spill" if hot else "plain")
        directory.mkdir(mode=0o700)
        make_private_test_directory(directory)
        logger = TradeLogger(settings(str(directory), hot=hot, batch=32), recorder=Durable())
        marks = {}
        tracemalloc.start()
        try:
            # `_fills` is a fixed-size recent-execution cache; start measuring after it filled.
            for n in range(1, 7001):
                cid = f"C{n}"
                logger.bind_order(cid, f"trace{n}")
                for leg in range(2):
                    logger.record_event("order_filled", order_filled(cid, f"T{n}-{leg}",
                                                                      ts_event=1_797_000_000_000_000_000 + n))
                if n in (3500, 7000):
                    gc.collect()
                    marks[n] = tracemalloc.get_traced_memory()[0]
        finally:
            tracemalloc.stop()
            logger.close()
        return (marks[7000] - marks[3500]) / 3500 / 1024

    plain, spilled = slope(0), slope(256)
    print(f"LOGGER_KIB_PER_ORDER plain={plain:.3f} spill={spilled:.3f}")
    assert plain > 1.0
    assert spilled < 0.25, spilled


def test_crash_after_commit_before_hot_drop_reopens_with_the_committed_snapshot(tmp_path):
    state = settings(str(tmp_path), hot=1, batch=1)
    first = BoundedPackedHistory(state, namespace="fill_event", hot_limit=1, batch=1,
                                 max_bytes=state.history_index_max_bytes)
    for key in ("A", "B", "C"):
        first[key] = {"event_id": key, "v": 1}
        first.acknowledge(key, f"run:{key}")
    # The process dies after the commit but before the hot copy is dropped.
    first._open_store().put_many([("fill_event", "C", dict(record_id="run:C", fields={"event_id": "C", "v": 1}), ())])
    first.close()
    second = BoundedPackedHistory(state, namespace="fill_event", hot_limit=1, batch=1,
                                  max_bytes=state.history_index_max_bytes)
    with closing(second):
        assert second["C"] == {"event_id": "C", "v": 1}
        assert "A" not in second and len(second) == 1


def test_budget_exhausted_reads_stay_exact_degrade_is_visible_and_recovers(tmp_path, caplog):
    state = settings(str(tmp_path), hot=1, batch=1)
    history = BoundedPackedHistory(state, namespace="fill_event", hot_limit=1, batch=1, max_bytes=64 * 1024)
    value = {"fixture": "x" * 800}
    with closing(history):
        for n in range(150):
            history[f"E{n}"] = dict(value, event_id=f"E{n}")
            history.acknowledge(f"E{n}", f"run:{n}")
            history.maybe_spill()
        assert history.error is not None
        assert len(history) == 150 and all(history[f"E{n}"]["event_id"] == f"E{n}" for n in range(150))
        assert len([r for r in caplog.records if "SPILL_DEGRADED" in r.getMessage()]) == 1
        for n in range(40):  # freed pages count as free again, so writes resume
            del history[f"E{n}"]
        history.maybe_spill()
        assert history.error is None and len(history) == 110
        assert all(history[f"E{n}"]["event_id"] == f"E{n}" for n in range(40, 150))


def test_logger_health_reports_degraded_history_index(tmp_path):
    make_private_test_directory(tmp_path)
    logger = TradeLogger(settings(str(tmp_path), hot=1, batch=1), recorder=_Recorder(str(tmp_path)))
    try:
        assert logger.health_summary()["history_index"] == dict(enabled=True, degraded=[])
        logger._fill_events.error = "DurabilityUnavailable"
        assert logger.health_summary()["history_index"]["degraded"] == ["fill_event"]
    finally:
        logger._fill_events.error = None
        logger.close()


def test_corrupt_or_foreign_index_file_fails_closed_at_startup(tmp_path):
    import sqlite3

    state = settings(str(tmp_path), hot=1, batch=1)
    path = Path(state.state_dir, "monitor-index-fill_event.sqlite")
    path.write_bytes(b"not a database" * 100)
    history = BoundedPackedHistory(state, namespace="fill_event", hot_limit=1, batch=1,
                                   max_bytes=state.history_index_max_bytes)
    with pytest.raises(sqlite3.DatabaseError):
        len(history)
    path.unlink()
    db = sqlite3.connect(path)
    db.execute("CREATE TABLE records(ns TEXT, key TEXT, payload BLOB)")
    db.commit()
    db.close()
    with pytest.raises(ValueError, match="schema mismatch"):
        len(BoundedPackedHistory(state, namespace="fill_event", hot_limit=1, batch=1,
                                 max_bytes=state.history_index_max_bytes))
    other = settings(str(tmp_path), hot=1, batch=1)
    path.unlink()
    good = BoundedPackedHistory(other, namespace="fill_event", hot_limit=1, batch=1,
                                max_bytes=other.history_index_max_bytes)
    good["A"] = {"event_id": "A"}
    good.acknowledge("A", "run:A")
    good["B"] = {"event_id": "B"}
    good.acknowledge("B", "run:B")
    good.maybe_spill()
    good.close()
    foreign = MonitorSettings("CTRADER", "other-strategy", "123", str(tmp_path), history_hot_limit=1, history_spill_batch=1)
    with pytest.raises(ValueError, match="identity mismatch"):
        len(BoundedPackedHistory(foreign, namespace="fill_event", hot_limit=1, batch=1,
                                 max_bytes=foreign.history_index_max_bytes))


def test_cross_thread_use_is_serialized(tmp_path):
    import threading

    state = settings(str(tmp_path), hot=1, batch=1)
    history = BoundedPackedHistory(state, namespace="fill_event", hot_limit=1, batch=1,
                                   max_bytes=state.history_index_max_bytes)
    for n in range(10):
        history[f"E{n}"] = {"event_id": f"E{n}"}
        history.acknowledge(f"E{n}", f"run:{n}")
        history.maybe_spill()
    failures = []

    def read():
        try:
            for n in range(9):
                assert history[f"E{n}"]["event_id"] == f"E{n}" and f"E{n}" in history
        except BaseException as error:
            failures.append(error)

    threads = [threading.Thread(target=read) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    history.close()
    assert not failures
