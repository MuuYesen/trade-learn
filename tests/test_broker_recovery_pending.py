"""Broker recovery pending markers: atomicity, hydration guards, and write budget."""
import gc

import pytest

from tradelearn_runtime.broker import NautilusBroker
from tradelearn_runtime.broker_history import ORDERS, RECOVERY_PENDING, flush_terminal
from tradelearn_runtime.durable_history import DurabilityUnavailable

from tests.test_broker_history_spill import Gateway, runtime, trade, state


def test_non_spill_fill_performs_no_sqlite_writes():
    r, broker = runtime(directory=None)
    assert broker._history_spill is None
    trade(r, broker, 3)


def test_hot_terminal_fill_before_ack_spill_writes_nothing(tmp_path):
    r, broker = runtime(tmp_path, hot_terminal=256, batch=32)
    calls = []
    original = broker._history_spill.store.put_many

    def track(records, *, delete=()):
        calls.append((list(records), tuple(delete)))
        return original(records, delete=delete)

    broker._history_spill.store.put_many = track
    trade(r, broker, 1)
    assert calls == []


def test_terminal_fill_without_prior_pending_issues_no_delete(tmp_path):
    r, broker = runtime(tmp_path, hot_terminal=256, batch=32)
    deletes = []
    original = broker._history_spill.store.put_many

    def track(records, *, delete=()):
        if delete:
            deletes.extend(delete)
        return original(records, delete=delete)

    broker._history_spill.store.put_many = track
    trade(r, broker, 1)
    assert deletes == []


def test_void_acknowledge_atomic_pending_and_orders(tmp_path):
    """ORDER snapshot and pending marker commit in one transaction; rerun after injected failure."""
    pytest.importorskip("nautilus_trader")
    from tests.test_native_fill_void_projection import filled_order, void_event
    from tradelearn.core.broker_contracts import OrderRequest
    from tradelearn_runtime.broker_history import _acknowledge_hot_order

    ins, native = filled_order()
    path = tmp_path / "history.sqlite"
    owner = type("O", (), {"_pending_size": {}})()
    data = type("Data", (), {"_name": str(ins.id)})()
    request = OrderRequest(str(ins.id), "buy", .125, client_oid=str(native.client_order_id))
    oid = request.client_oid
    broker = NautilusBroker(Gateway())
    broker.bind(owner)
    broker.enable_history_spill(path, identity="atomic-void")
    broker.bind_runtime(type("R", (), {"strategy": owner, "feeds": {str(ins.id): data},
                                       "step_broker": lambda *a, **k: None})())
    broker.restore(request, data, native)
    store = broker._history_spill.store
    flush_terminal(broker)
    assert store.contains(ORDERS, oid)
    frozen_row = store.get(ORDERS, oid)
    event = void_event(ins, native)
    native.apply(event)
    proof = dict(type="OrderFillVoided", event_id=str(event.event_id), reason=None, ts_event=int(event.ts_event))
    original = store.put_many
    attempts = []

    def fail_once(records, *, delete=()):
        attempts.append((list(records), tuple(delete)))
        if len(attempts) == 1:
            raise DurabilityUnavailable("injected")
        return original(records, delete=delete)

    store.put_many = fail_once
    assert broker.apply(
        oid, status=native.status.name, filled_qty=0.0, avg_price=None, event_id=str(event.event_id),
        commission=0.0, native_ts_ns=int(event.ts_event), native_event=proof, native_correction=(native, event),
    )
    assert not store.contains(RECOVERY_PENDING, oid)
    assert store.get(ORDERS, oid) == frozen_row
    assert oid in broker._recovery_blocks
    assert len(attempts) == 1
    assert any(rec[0] == RECOVERY_PENDING for rec in attempts[0][0])
    assert any(rec[0] == ORDERS for rec in attempts[0][0])
    store.put_many = original
    broker._history_spill.error = None
    assert _acknowledge_hot_order(broker, oid)
    assert store.contains(RECOVERY_PENDING, oid)
    assert store.get(ORDERS, oid) != frozen_row


def test_unreadable_pending_marker_fails_spill_enable(tmp_path):
    path = tmp_path / "history.sqlite"
    broker1 = NautilusBroker(Gateway())
    broker1.enable_history_spill(path, identity="marker-guard")
    broker1._history_spill.store.put(RECOVERY_PENDING, "CID-1", {"v": 2})
    broker1._history_spill.store.close()
    broker2 = NautilusBroker(Gateway())
    with pytest.raises(ValueError, match="unreadable broker recovery pending"):
        broker2.enable_history_spill(path, identity="marker-guard")


def test_terminal_refill_ack_failure_keeps_cold_pending_and_blocks_submit(tmp_path):
    """Terminal apply must not clear pending before atomic ORDERS+delete; failed refill stays guarded."""
    pytest.importorskip("nautilus_trader")
    from nautilus_trader.core import UUID4
    from nautilus_trader import model as m
    from tests.test_native_fill_void_projection import filled_order, void_event
    from tradelearn.backtest.models import Order
    from tradelearn.core.broker_contracts import OrderRequest

    path = tmp_path / "history.sqlite"
    ins, native = filled_order()
    owner = type("O", (), {"_pending_size": {}})()
    data = type("Data", (), {"_name": str(ins.id)})()
    request = OrderRequest(str(ins.id), "buy", .125, client_oid=str(native.client_order_id))
    oid = request.client_oid
    broker = NautilusBroker(Gateway())
    broker.bind(owner)
    broker.enable_history_spill(path, identity="terminal-refill-fail")
    broker.bind_runtime(type("R", (), {"strategy": owner, "feeds": {str(ins.id): data},
                                       "step_broker": lambda *a, **k: None})())
    broker.restore(request, data, native)
    flush_terminal(broker)
    store = broker._history_spill.store
    event = void_event(ins, native)
    native.apply(event)
    proof = dict(type="OrderFillVoided", event_id=str(event.event_id), reason=None, ts_event=int(event.ts_event))
    assert broker.apply(
        oid, status=native.status.name, filled_qty=0.0, avg_price=None, event_id=str(event.event_id),
        commission=0.0, native_ts_ns=int(event.ts_event), native_event=proof, native_correction=(native, event),
    )
    accepted_row = store.get(ORDERS, oid)
    assert store.contains(RECOVERY_PENDING, oid)
    fill = m.OrderFilled(
        native.trader_id, native.strategy_id, ins.id, native.client_order_id, native.venue_order_id,
        native.account_id, m.TradeId("T-002"), m.OrderSide.BUY, m.OrderType.MARKET, ins.make_qty(.125),
        ins.make_price(1100), m.Currency.from_str("USDT"), m.LiquiditySide.TAKER, UUID4(), 6, 6, False,
        position_id=m.PositionId("P-001"), commission=m.Money(1, m.Currency.from_str("USDT")),
    )
    native.apply(fill)
    original = store.put_many

    def reject_terminal(records, *, delete=()):
        if any(rec[0] == ORDERS for rec in records):
            raise DurabilityUnavailable("injected terminal")
        return original(records, delete=delete)

    store.put_many = reject_terminal
    broker._history_spill.error = None
    assert broker.apply(oid, status="FILLED", filled_qty=.125, avg_price=1100.0, event_id=str(fill.event_id),
                        commission=1.0, native_ts_ns=6)
    assert store.contains(RECOVERY_PENDING, oid)
    assert store.get(ORDERS, oid) == accepted_row
    assert oid in broker._recovery_blocks
    with pytest.raises(RuntimeError, match="unresolved submission blocks"):
        broker._submit(owner, data, Order.Buy, .1)
    store.put_many = original
    broker._history_spill.error = None
    from tradelearn_runtime.broker_history import _acknowledge_hot_order
    assert _acknowledge_hot_order(broker, oid)
    assert not store.contains(RECOVERY_PENDING, oid)
    assert store.get(ORDERS, oid) != accepted_row


def test_failed_alive_refresh_keeps_submit_guard(tmp_path):
    pytest.importorskip("nautilus_trader")
    from tests.test_native_fill_void_projection import filled_order, void_event
    from tradelearn.backtest.models import Order
    from tradelearn.core.broker_contracts import OrderRequest
    from tradelearn_runtime.broker_history import _acknowledge_hot_order

    ins, native = filled_order()
    path = tmp_path / "history.sqlite"
    owner = type("O", (), {"_pending_size": {}})()
    data = type("Data", (), {"_name": str(ins.id)})()
    oid = str(native.client_order_id)
    broker = NautilusBroker(Gateway())
    broker.bind(owner)
    broker.enable_history_spill(path, identity="alive-refresh-fail")
    broker.bind_runtime(type("R", (), {"strategy": owner, "feeds": {str(ins.id): data},
                                       "step_broker": lambda *a, **k: None})())
    request = OrderRequest(str(ins.id), "buy", .125, client_oid=oid)
    broker.restore(request, data, native)
    flush_terminal(broker)
    event = void_event(ins, native)
    native.apply(event)
    proof = dict(type="OrderFillVoided", event_id=str(event.event_id), reason=None, ts_event=int(event.ts_event))
    broker.apply(oid, status=native.status.name, filled_qty=0.0, avg_price=None, event_id=str(event.event_id),
                 commission=0.0, native_ts_ns=int(event.ts_event), native_event=proof,
                 native_correction=(native, event))
    store = broker._history_spill.store
    original = store.put_many
    store.put_many = lambda *a, **k: (_ for _ in ()).throw(DurabilityUnavailable("injected"))
    broker._history_spill.error = None
    assert not _acknowledge_hot_order(broker, oid)
    assert oid in broker._recovery_blocks
    assert store.contains(RECOVERY_PENDING, oid)
    with pytest.raises(RuntimeError, match="unresolved submission blocks"):
        broker._submit(owner, data, Order.Buy, .1)
    store.put_many = original
    broker._history_spill.error = None


def test_pending_and_order_stay_absent_when_spill_put_many_rejects(tmp_path):
    from tradelearn_runtime.broker_history import spill_terminal

    r, broker = runtime(tmp_path, hot_terminal=256, batch=32)
    trade(r, broker, 10)
    store = broker._history_spill.store
    assert store.count(ORDERS) == 0
    broker._history_spill.hot_terminal = 4
    broker._history_spill.batch = 2
    original = store.put_many

    def reject(records, *, delete=()):
        raise DurabilityUnavailable("injected")

    store.put_many = reject
    spill_terminal(broker)
    assert store.count(ORDERS) == 0
    assert store.count(RECOVERY_PENDING) == 0
    store.put_many = original
    broker._history_spill.error = None
    spill_terminal(broker)
    assert store.count(ORDERS) > 0
    assert store.count(RECOVERY_PENDING) == 0