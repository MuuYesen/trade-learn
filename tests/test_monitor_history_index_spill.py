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
    fill = dict(kind="order_filled", fields=dict(event_id="E1", trade_id="T1", quantity="1", price="2"))
    ctx = dict(kind="order_context", fields=dict(context_type="submit_reference", client_order_id="C1",
                                                  reference=dict(price="1", side="BUY")))
    assert RecoveryIndex._compact(fill) == fill
    assert RecoveryIndex._compact(ctx) == ctx
    assert RecoveryIndex._compact(dict(kind="order_context", fields=dict(context_type="other"))) is None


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
    from types import SimpleNamespace

    class QueuedRecorder(_Recorder):
        durable = 0

        def status(self):
            return f'{{"run_id":"test-run","accepted":{len(self.rows)},"durable":{self.durable},"error":null}}'

        flush = status

    make_private_test_directory(tmp_path)
    recorder = QueuedRecorder(tmp_path)
    logger = TradeLogger(settings(str(tmp_path), hot=1, batch=1), recorder=recorder)

    def record_fill(n):
        event = SimpleNamespace(strategy_id="ic-test", account_id="123", client_order_id=f"C{n}",
                                instrument_id="BTCUSD.CTRADER", order_side="BUY", last_qty="0.01",
                                last_px="100.25", trade_id=f"T{n}", id=f"E{n}", ts_event=1_000+n)
        logger.record_event("order_filled", event)

    for n in range(3):
        record_fill(n)
    assert len(logger._fill_events._hot) == 3
    assert logger._fill_events._store is None
    recorder.durable = 2
    record_fill(3)
    assert len(logger._fill_events._hot) == 2
    assert logger._fill_events._store.count("fill_event") == 2
    assert {"E2", "E3"} == logger._fill_events._hot.keys()
    assert logger._fill_events["E0"]["trade_id"] == "T0"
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
        warnings = [r for r in caplog.records if "Monitor history index spill unavailable" in r.getMessage()]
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
                    logger.record_event("order_filled", SimpleNamespace(
                        strategy_id="ic-test", account_id="123", client_order_id=cid,
                        instrument_id="BTCUSD.CTRADER", order_side="BUY", last_qty="0.01",
                        last_px="100.25", trade_id=f"T{n}-{leg}", id=f"E{n}-{leg}", ts_event=1_000 + n))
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
