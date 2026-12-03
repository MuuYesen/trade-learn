"""Frontend history spill: acknowledged eviction keeps history, replay and dedupe identical."""
import gc
import tempfile
from contextlib import closing, contextmanager

import pandas as pd
import pytest

from tradelearn.backtest.event_runtime import StrategyRuntime
from tradelearn.backtest.models import Position
from tradelearn.lite import Strategy
from tradelearn_runtime.broker import NautilusBroker
from tradelearn_runtime.durable_history import DurabilityUnavailable, DurableHistory


class Gateway:
    def __init__(self):
        self.requests = []

    def lookup_order(self, oid):
        return None

    def submit(self, request, **kw):
        self.requests.append(request)

    def cancel(self, oid):
        pass

    def position(self, symbol):
        return Position()

    def account(self):
        return dict(cash=1000, equity=1000)


def runtime(directory=None, **bounds):
    broker = NautilusBroker(Gateway())
    if directory is not None:
        broker.enable_history_spill(f"{directory}/history.sqlite", identity="test:history",
                                    **{"hot_terminal": 4, "batch": 2, **bounds})
    r = StrategyRuntime(Strategy, feeds={"A": "bar"}, broker=broker, capacity=4)
    r.start()
    r.step_market("A", dict(ts=pd.Timestamp("2026-01-01", tz="UTC"), open=10, high=11, low=9, close=10, volume=100))
    return r, broker


@contextmanager
def opened_spill():
    with tempfile.TemporaryDirectory() as directory:
        runtime_, broker = runtime(directory)
        with closing(broker._history_spill.store):
            yield runtime_, broker


def trade(r, broker, n, *, keep=None):
    s = r.strategy
    for i in range(n):
        order = s.buy(size=1)
        oid = order.info["client_oid"]
        broker.apply(oid, status="ACCEPTED", filled_qty=0, event_id=f"{oid}:A")
        broker.apply(oid, status="FILLED", filled_qty=1, avg_price=10 + i, event_id=f"{oid}:F",
                     native_evidence={"trade_ids": [f"T{i}"]})
        if keep is not None:
            keep.append(order)


def state(broker):
    return [(o.info["client_oid"], o.status, o.executed.size, o.executed.price, o.info.get("native_evidence"),
             o.info.get("submission_state")) for o in broker.get_orders_history()]


def test_spill_bounds_hot_history_and_keeps_queries_equal():
    with opened_spill() as (r1, spilled):
        r2, plain = runtime()
        trade(r1, spilled, 40)
        trade(r2, plain, 40)
        assert len(spilled._orders.hot) <= 6 and len(plain._orders) == 40
        assert [x[1:] for x in state(spilled)] == [x[1:] for x in state(plain)]
        assert len(spilled._orders) == 40
        first = state(spilled)[0][0]
        assert spilled.lookup_order(first).executed.price == 10


def test_duplicate_conflict_and_late_replay_match_memory_history():
    with opened_spill() as (r1, spilled):
        r2, plain = runtime()
        trade(r1, spilled, 30)
        trade(r2, plain, 30)
        for broker in (spilled, plain):
            oid = state(broker)[0][0]
            assert oid not in getattr(broker._orders, "hot", {}) or broker is plain
            assert broker.apply(oid, status="FILLED", filled_qty=1, avg_price=10, event_id=f"{oid}:F") is False
            with pytest.raises(ValueError, match="conflicting native event replay"):
                broker.apply(oid, status="FILLED", filled_qty=1, avg_price=11, event_id=f"{oid}:F")
            with pytest.raises(ValueError, match="conflicting terminal replay"):
                broker.apply(oid, status="CANCELED", filled_qty=1, avg_price=10, event_id=f"{oid}:X")
            if broker is spilled:
                assert oid not in broker._orders.hot
        assert [x[1:] for x in state(spilled)] == [x[1:] for x in state(plain)]


def test_referenced_orders_keep_identity_and_unreferenced_restore_state():
    with opened_spill() as (r, broker):
        held = []
        trade(r, broker, 30, keep=held)
        oid = held[0].info["client_oid"]
        assert oid not in broker._orders.hot
        snapshot = (held[1].status, held[1].executed.price, dict(held[1].info))
        oid1 = held[1].info["client_oid"]
        held.clear()
        gc.collect()
        restored = broker._orders[oid1]
        assert (restored.status, restored.executed.price, dict(restored.info)) == snapshot
        assert restored.data is r.feeds["A"] and broker._owners[oid1] is r.strategy


def test_active_unresolved_and_failed_ack_are_never_evicted():
    with opened_spill() as (r, broker):
        s = r.strategy
        live = s.buy(size=1)
        trade(r, broker, 20)
        assert live.info["client_oid"] in broker._orders.hot
    with opened_spill() as (r, broker):

        def refuse(records):
            raise DurabilityUnavailable("disk full")

        broker._history_spill.store.put_many = refuse
        trade(r, broker, 20)
        assert len(broker._orders.hot) == 20 and broker._history_spill.error


def test_reopen_store_preserves_acknowledged_history():
    with tempfile.TemporaryDirectory() as directory:
        path = f"{directory}/history.sqlite"
        r1, broker1 = runtime(directory)
        with closing(broker1._history_spill.store):
            trade(r1, broker1, 25)
            baseline = state(broker1)
            from tradelearn_runtime.broker_history import flush_terminal
            flush_terminal(broker1)
        broker2 = NautilusBroker(Gateway())
        broker2.enable_history_spill(path, identity="test:history", hot_terminal=4, batch=2)
        with closing(broker2._history_spill.store):
            broker2.bind_runtime(r1)
            assert len(broker2._orders) == 25
            oid = baseline[0][0]
            assert broker2.lookup_order(oid).executed.price == 10
            assert broker2.apply(oid, status="FILLED", filled_qty=1, avg_price=10, event_id=f"{oid}:F") is False


def test_invalid_duplicate_replay_on_spilled_order_stays_off_hot():
    with opened_spill() as (r, broker):
        trade(r, broker, 20)
        oid = state(broker)[5][0]
        assert oid not in broker._orders.hot
        assert broker.apply(oid, status="FILLED", filled_qty=1, avg_price=15, event_id=f"{oid}:F") is False
        assert oid not in broker._orders.hot


def test_enable_requires_empty_history():
    with tempfile.TemporaryDirectory() as directory:
        r, broker = runtime()
        trade(r, broker, 1)
        with pytest.raises(ValueError, match="before the first order"):
            broker.enable_history_spill(f"{directory}/h.sqlite", identity="x")


def test_spill_cannot_be_enabled_twice_on_an_empty_broker():
    with opened_spill() as (_, broker):
        original = broker._history_spill
        with pytest.raises(ValueError, match="already enabled"):
            broker.enable_history_spill(original.store.path.with_name("other.sqlite"), identity="x")
        assert broker._history_spill is original


def test_flush_spills_terminal_orders_with_active_orders_remaining(tmp_path):
    from tradelearn_runtime.broker_history import flush_terminal

    r, broker = runtime(tmp_path)
    live = r.strategy.buy(size=1)
    trade(r, broker, 1)
    orders = broker.get_orders_history()
    terminal_oid = orders[-1].info["client_oid"]
    flush_terminal(broker)
    assert live.info["client_oid"] in broker._orders.hot
    assert terminal_oid not in broker._orders.hot
    assert broker.lookup_order(terminal_oid).executed.size == 1


def test_cold_replay_without_event_id_preserves_nested_payload(tmp_path):
    from decimal import Decimal
    from tradelearn_runtime.broker_history import flush_terminal

    r, broker = runtime(tmp_path)
    order = r.strategy.buy(size=1)
    oid = order.info["client_oid"]
    price = Decimal("10.00000000000000001")
    marker = {"kind": "decimal", "value": "metadata"}
    order.info["test_metadata"] = (price, marker)
    event = {"fields": ("price", price)}
    args = dict(status="FILLED", filled_qty=1, avg_price=price, native_event=event)
    assert broker.apply(oid, **args)
    flush_terminal(broker)
    assert oid not in broker._orders.hot
    del order
    gc.collect()
    assert broker.lookup_order(oid).info["test_metadata"] == (price, marker)
    assert not broker.apply(oid, **args)


def test_cold_projection_keeps_original_creation_and_execution_clocks(tmp_path):
    from tradelearn_runtime.broker_history import flush_terminal

    r, broker = runtime(tmp_path)
    order = r.strategy.buy(size=1)
    oid = order.info["client_oid"]
    broker.apply(oid, status="FILLED", filled_qty=1, avg_price=10,
                 native_ts_ns=1767225600000000001, event_id="F1")
    clocks = order.created_ts, order.created.dt, order.executed.dt
    r.step_market("A", dict(ts=pd.Timestamp("2026-01-02", tz="UTC"), open=100, high=110,
                            low=90, close=100, volume=100))
    flush_terminal(broker)
    del order
    gc.collect()
    restored = broker.lookup_order(oid)
    assert (restored.created_ts, restored.created.dt, restored.executed.dt) == clocks
    assert restored.created.pclose == 10


def test_sqlite_budget_warns_once_and_preserves_order_history(tmp_path, caplog):
    runtime_, broker = runtime(tmp_path, max_bytes=64 * 1024)
    trade(runtime_, broker, 120)
    spill = broker._history_spill
    assert spill.store.size_bytes() <= 64 * 1024
    assert 0 < len(broker._orders.hot) < 120
    assert [row[4]["trade_ids"] for row in state(broker)] == [[f"T{i}"] for i in range(120)]
    warnings = [r for r in caplog.records if "BROKER_HISTORY_SPILL_DEGRADED" in r.getMessage()]
    assert len(warnings) == 1
    assert "retained in memory" in warnings[0].getMessage() and warnings[0].levelname == "ERROR"
    assert broker.history_spill_health()["state"] == "degraded"
    assert NautilusBroker(Gateway()).history_spill_health() == dict(state="disabled")


def test_large_alias_rolls_back_entire_batch_at_sqlite_page_limit(tmp_path):
    cap = 256 * 1024
    store = DurableHistory(tmp_path / "alias-budget.sqlite", identity="test:alias-budget", max_bytes=cap)
    try:
        store.put("orders", "old", {"v": 1}, aliases=(("client", "old"),))
        with pytest.raises(DurabilityUnavailable, match="SQLITE_FULL"):
            store.put_many([
                ("orders", "new", {"v": 2}, (("client", "new"),)),
                ("orders", "oversize", {"v": 3}, (("client", "x" * cap),)),
            ])
        assert store.size_bytes() <= cap
        assert store.count("orders") == 1
        assert store.resolve("client", "old") == "old"
        assert store.resolve("client", "new") is None
        store.put("orders", "retry", {"v": 2})
    finally:
        store.close()


def test_len_is_a_sql_count_and_iteration_streams_in_sequence_order():
    with opened_spill() as (r1, spilled):
        r2, plain = runtime()
        trade(r1, spilled, 40)
        trade(r2, plain, 40)
        first = state(spilled)[0][0]
        spilled.lookup_order(first)  # promoted: both hot and stored
        store = spilled._history_spill.store
        calls = []
        real = store.seq_keys
        store.seq_keys = lambda *a, **k: (calls.append(1), real(*a, **k))[1]
        assert len(spilled._orders) == len(plain._orders) == 40
        assert not calls, "__len__ must not walk the keys"
        keys = list(spilled._orders)
        assert calls and len(keys) == len(set(keys)) == 40
        assert [x[1:] for x in state(spilled)] == [x[1:] for x in state(plain)]
        assert keys[0] == first
        store.seq_keys = real
