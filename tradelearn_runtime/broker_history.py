"""Acknowledged spill of terminal frontend order history.

Terminal orders leave the hot maps only after durable acknowledgement. Records use
a JSON order projection and replay identities, not pickle. Reopening the same store
preserves acknowledged facts for readback and deduplication within the process.
"""

import math
import time
from collections.abc import MutableMapping
from datetime import date, datetime
from decimal import Decimal
from types import SimpleNamespace
from weakref import WeakValueDictionary

import pandas as pd

from tradelearn.backtest.models import Order
from tradelearn.core.retention import ORDER_RETENTION_SECONDS

from .durable_history import DurabilityUnavailable, DurableHistory

ORDERS = "broker_order"
RECOVERY_PENDING = "broker_recovery_pending"


def _pack_value(value):
    if value is pd.NaT:
        return {"kind": "nat", "value": None}
    if isinstance(value, pd.Timestamp):
        return {"kind": "timestamp", "value": [value.isoformat(), str(value.tz) if value.tz else None]}
    if isinstance(value, datetime):
        return {"kind": "datetime", "value": value.isoformat()}
    if isinstance(value, date):
        return {"kind": "date", "value": value.isoformat()}
    if isinstance(value, Decimal):
        return {"kind": "decimal", "value": str(value)}
    if isinstance(value, float) and not math.isfinite(value):
        return {"kind": "float", "value": str(value)}
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {"kind": "mapping", "value": [[_pack_value(k), _pack_value(v)] for k, v in value.items()]}
    if isinstance(value, tuple):
        return {"kind": "tuple", "value": [_pack_value(item) for item in value]}
    if isinstance(value, list):
        return [_pack_value(item) for item in value]
    raise TypeError(f"projection cannot serialize {type(value).__name__}")


def _unpack_value(value):
    if isinstance(value, list):
        return [_unpack_value(item) for item in value]
    if not isinstance(value, dict):
        return value
    kind, payload = value["kind"], value["value"]
    if kind == "nat":
        return pd.NaT
    if kind == "timestamp":
        timestamp = pd.Timestamp(payload[0])
        return timestamp.tz_convert(payload[1]) if payload[1] else timestamp
    if kind == "datetime":
        return datetime.fromisoformat(payload)
    if kind == "date":
        return date.fromisoformat(payload)
    if kind == "decimal":
        return Decimal(payload)
    if kind == "float":
        return float(payload)
    if kind == "mapping":
        return {_unpack_value(k): _unpack_value(v) for k, v in payload}
    if kind == "tuple":
        return tuple(_unpack_value(item) for item in payload)
    raise ValueError(f"unknown history value kind {kind!r}")


def _restore_key(key):
    return tuple(key) if isinstance(key, list) else key


def _restore_payload(payload):
    if not isinstance(payload, list):
        return payload
    if all(isinstance(part, list) for part in payload):
        return tuple(tuple(part) if isinstance(part, list) else part for part in payload)
    return tuple(payload)


def snapshot_order(order):
    data = order.data
    symbol = getattr(data, "_name", None) or getattr(data, "_symbol", None) or order.info.get("symbol")
    executed = order.executed
    return dict(
        ref=order.ref,
        status=order.status,
        ordtype=order.ordtype,
        size=order.size,
        price=order.price,
        pricelimit=order.pricelimit,
        exectype=order.exectype,
        time_in_force=order.time_in_force,
        activation_bar=order.activation_bar,
        transmit=order.transmit,
        trailamount=order.trailamount,
        trailpercent=order.trailpercent,
        info=dict(order.info),
        executed=dict(
            size=executed.size,
            price=executed.price,
            value=executed.value,
            comm=executed.comm,
            remsize=executed.remsize,
            dt=executed.dt,
        ),
        symbol=symbol,
        valid=order.valid,
        created_ts=order.created_ts,
        created=vars(order.created).copy(),
        bt_dates=order._bt_dates,
        executed_dt_raw=getattr(order, "_executed_dt_raw", None),
        limit_offset=getattr(order, "_limitoffset", None),
    )


def restore_order(snapshot, *, data, owner):
    order = Order(
        ref=snapshot["ref"],
        data=data,
        ordtype=snapshot["ordtype"],
        size=snapshot["size"],
        price=snapshot["price"],
        pricelimit=snapshot["pricelimit"],
        exectype=snapshot["exectype"],
        time_in_force=snapshot["time_in_force"],
        status=snapshot["status"],
        activation_bar=snapshot["activation_bar"],
        transmit=snapshot["transmit"],
        trailamount=snapshot["trailamount"],
        trailpercent=snapshot["trailpercent"],
        info=dict(snapshot["info"]),
        valid=snapshot["valid"],
        created_ts=snapshot["created_ts"],
    )
    if "created" in snapshot:
        order.created = SimpleNamespace(**snapshot["created"])
        order._bt_dates = snapshot["bt_dates"]
        if snapshot["limit_offset"] is not None:
            order._limitoffset = snapshot["limit_offset"]
        if snapshot["executed_dt_raw"] is not None:
            order._executed_dt_raw = snapshot["executed_dt_raw"]
    else:
        order._initialize_clock(owner, submitted_at=snapshot["created_ts"])
    executed = snapshot["executed"]
    order.executed.size = executed["size"]
    order.executed.price = executed["price"] if executed["price"] is not None else math.nan
    order.executed.value = executed["value"]
    order.executed.comm = executed["comm"] if executed["comm"] is not None else math.nan
    order.executed.remsize = executed["remsize"]
    order.executed.dt = executed.get("dt")
    order.status = snapshot["status"]
    return order


def restore_seen(rows):
    return {_restore_key(row[0]): _restore_payload(row[1]) for row in rows}


RETENTION_SECONDS = ORDER_RETENTION_SECONDS
SWEEP_INTERVAL_S = 600.0


class HistorySpill:
    def __init__(self, path, *, identity, hot_terminal=256, batch=32, max_bytes=64 * 1024 * 1024,
                 retention_seconds=RETENTION_SECONDS):
        if retention_seconds is not None and (type(retention_seconds) is not int or retention_seconds <= 0):
            raise ValueError("positive broker history retention required")
        self.retention_seconds = retention_seconds
        self._next_sweep = 0.0
        if type(hot_terminal) is not int or hot_terminal < 1 or type(batch) is not int or batch < 1:
            raise ValueError("positive hot terminal window and spill batch required")
        legacy = None
        if retention_seconds is not None:
            legacy = time.time_ns() - max(retention_seconds - 7 * 86_400, 0) * 1_000_000_000
        self.store = DurableHistory(path, identity=identity, max_bytes=max_bytes, legacy_written_ns=legacy)
        self.hot_terminal, self.batch = hot_terminal, batch
        self.error = None
        self._broker = None
        self._key = self._value = None

    def bind_broker(self, broker):
        self._broker = broker

    def expire(self, now_ns=None, *, force=False):
        """Drop spilled orders older than the retention window, never one still pending recovery."""
        if self.retention_seconds is None:
            return 0
        tick = time.monotonic()
        if not force and tick < self._next_sweep:
            return 0
        self._next_sweep = tick + SWEEP_INTERVAL_S
        cutoff = (time.time_ns() if now_ns is None else now_ns) - self.retention_seconds * 1_000_000_000
        removed = 0
        while True:
            keys = self.store.expire(ORDERS, cutoff, limit=500, except_in=RECOVERY_PENDING)
            removed += len(keys)
            if len(keys) < 500:
                break
        if removed:
            self.forget()
            self.store.reclaim()
        return removed

    def _data_for(self, symbol):
        broker = self._broker
        if broker is None:
            raise RuntimeError("history spill broker binding required")
        runtime = getattr(broker, "runtime", None)
        if runtime is not None:
            feeds = getattr(runtime, "feeds", None)
            if feeds and symbol in feeds:
                return feeds[symbol]
            strategy = getattr(runtime, "strategy", None)
            if strategy is not None and getattr(strategy, "data", None) is not None:
                return strategy.data
        raise KeyError(symbol)

    def _owner_for(self, oid):
        broker = self._broker
        owner = broker._owners.hot.get(oid)
        if owner is not None:
            return owner
        runtime = getattr(broker, "runtime", None)
        if runtime is not None and getattr(runtime, "strategy", None) is not None:
            return runtime.strategy
        raise KeyError(oid)

    def record(self, oid):
        if self._key == oid:
            return self._value
        text = self.store.get(ORDERS, oid)
        if text is None:
            self._key, self._value = oid, None
            return None
        codec = text.get("value_codec")
        if codec is None:
            order, seen = text["order"], restore_seen(text["seen"])
        elif codec == 1:
            order, seen = _unpack_value(text["order"]), _unpack_value(text["seen"])
        else:
            raise ValueError(f"unknown broker history codec {codec!r}")
        self._value = dict(
            order=order,
            seen=seen,
            seq=text["seq"],
            owner_symbol=text["owner_symbol"],
        )
        self._key = oid
        return self._value

    def forget(self):
        self._key = self._value = None

    def materialize(self, oid):
        record = self.record(oid)
        if record is None:
            raise KeyError(oid)
        data = self._data_for(record["owner_symbol"])
        owner = self._owner_for(oid)
        return restore_order(record["order"], data=data, owner=owner), owner, record["seen"]

    def hydrate_orders(self, orders):
        next_seq = max(orders.hot_seq.values(), default=0)
        for _, seq in self.store.seq_keys(ORDERS):
            next_seq = max(next_seq, int(seq))
        orders._next = next_seq


class SpillOrders(MutableMapping):
    """History keeps creation order across hot, spilled and promoted orders."""

    def __init__(self, spill=None):
        self.hot = {}
        self.hot_seq = {}
        self._references = WeakValueDictionary()
        self._next = 0
        self.spill = spill
        if spill is not None:
            spill.hydrate_orders(self)

    def _load(self, oid):
        if self.spill is None:
            raise KeyError(oid)
        order = self._references.get(oid)
        if order is None:
            order, _owner, _seen = self.spill.materialize(oid)
            self._references[oid] = order
            broker = self.spill._broker
            if broker is not None and order.alive():
                broker._recovery_blocks.add(oid)
        return order

    def __getitem__(self, oid):
        if oid in self.hot:
            return self.hot[oid]
        return self._load(oid)

    def get(self, oid, default=None):
        try:
            return self[oid]
        except KeyError:
            return default

    def __contains__(self, oid):
        return oid in self.hot or (self.spill is not None and self.spill.store.contains(ORDERS, oid))

    def __setitem__(self, oid, order):
        if oid not in self.hot_seq:
            self._next += 1
            self.hot_seq[oid] = self._next
        self.hot[oid] = order

    def __delitem__(self, oid):
        del self.hot[oid]
        self.hot_seq.pop(oid, None)

    def promote(self, oid):
        if oid not in self.hot:
            record = self.spill.record(oid)
            if record is None:
                self.hot[oid] = self[oid]
                self.hot_seq[oid] = self._next + 1
                self._next += 1
            else:
                self.hot[oid] = self._load(oid)
                self.hot_seq[oid] = record["seq"]

    def _spilled(self):
        """Spilled (seq, key) pairs in sequence order, one page at a time."""
        if self.spill is None:
            return iter(())
        return ((seq, key) for key, seq in self.spill.store.seq_keys(ORDERS) if key not in self.hot)

    def __iter__(self):
        from heapq import merge

        hot = sorted((self.hot_seq[key], key) for key in list(self.hot))
        for _, key in merge(self._spilled(), hot):
            yield key

    def __len__(self):
        hot = len(self.hot)
        if self.spill is None:
            return hot
        store = self.spill.store
        # Promoted orders are both hot and stored; count each key once.
        shadowed = sum(1 for key in list(self.hot) if store.contains(ORDERS, key))
        return store.count(ORDERS) + hot - shadowed


class SpillOwners(MutableMapping):
    def __init__(self, spill=None):
        self.hot = {}
        self.spill = spill

    def __getitem__(self, oid):
        if oid in self.hot:
            return self.hot[oid]
        if self.spill is None:
            raise KeyError(oid)
        return self.spill._owner_for(oid)

    def __contains__(self, oid):
        return oid in self.hot or (self.spill is not None and self.spill.store.contains(ORDERS, oid))

    def __setitem__(self, oid, owner):
        self.hot[oid] = owner

    def __delitem__(self, oid):
        del self.hot[oid]

    def promote(self, oid):
        if oid not in self.hot:
            self.hot[oid] = self[oid]

    def __iter__(self):
        return iter(list(self.hot))

    def __len__(self):
        return len(self.hot)


class SpillSeen(MutableMapping):
    """Replay identities keyed (client_oid, event identity or payload)."""

    def __init__(self, spill=None):
        self.hot = {}
        self.spill = spill

    def _spilled(self, key):
        if self.spill is None or not isinstance(key, tuple) or not key:
            return None
        record = self.spill.record(key[0])
        return None if record is None else record["seen"]

    def __getitem__(self, key):
        if key in self.hot:
            return self.hot[key]
        seen = self._spilled(key)
        if seen is None or key not in seen:
            raise KeyError(key)
        return seen[key]

    def __contains__(self, key):
        if key in self.hot:
            return True
        seen = self._spilled(key)
        return seen is not None and key in seen

    def __setitem__(self, key, value):
        self.hot[key] = value

    def __delitem__(self, key):
        del self.hot[key]

    def __iter__(self):
        return iter(list(self.hot))

    def __len__(self):
        return len(self.hot)


def _validate_recovery_marker(value, *, client_oid):
    if not isinstance(value, dict) or value.get("v") != 1:
        raise ValueError(f"unreadable broker recovery pending marker for {client_oid!r}")


def hydrate_recovery_blocks(broker):
    spill = broker._history_spill
    if spill is None or spill.error is not None:
        return
    for key, value in spill.store.items(RECOVERY_PENDING):
        _validate_recovery_marker(value, client_oid=key)
        broker._recovery_blocks.add(key)


def note_recovery_pending(broker, client_oid, *, durable=False):
    """Record in-memory recovery guard; durable marker only when explicitly requested."""
    broker._recovery_blocks.add(client_oid)
    spill = broker._history_spill
    if not durable or spill is None or spill.error is not None:
        return
    spill.store.put(RECOVERY_PENDING, client_oid, {"v": 1})


def clear_recovery_pending(broker, client_oid):
    broker._recovery_blocks.discard(client_oid)
    spill = broker._history_spill
    if spill is None or spill.error is not None:
        return
    if not spill.store.contains(RECOVERY_PENDING, client_oid):
        return
    spill.store.put_many([], delete=[(RECOVERY_PENDING, client_oid)])


def flush_terminal(broker):
    """Spill every eligible terminal order before shutdown or handoff."""
    spill = broker._history_spill
    if spill is None or spill.error is not None:
        return
    original = spill.hot_terminal, spill.batch
    spill.hot_terminal, spill.batch = 0, 1
    try:
        spill_terminal(broker)
    finally:
        spill.hot_terminal, spill.batch = original


def _acknowledge_hot_order(broker, client_oid, *, seen_updates=None, create=False):
    """Write the current hot projection to durable storage without evicting hot state."""
    spill = broker._history_spill
    if spill is None or spill.error is not None:
        return False
    exists = spill.store.contains(ORDERS, client_oid)
    if not exists and not create:
        return False
    orders = broker._orders
    order = orders.hot.get(client_oid)
    if order is None:
        return False
    previous = spill.record(client_oid) if exists else None
    seen = dict(previous["seen"]) if previous is not None else {}
    if seen_updates is not None:
        seen.update(seen_updates)
    else:
        for key, value in broker._seen.hot.items():
            if isinstance(key, tuple) and key and key[0] == client_oid:
                seen[key] = value
    symbol = getattr(order.data, "_name", None) or getattr(order.data, "_symbol", None) or order.info.get("symbol")
    seq = orders.hot_seq.get(client_oid)
    if seq is None and previous is not None:
        seq = previous["seq"]
    if seq is None:
        return False
    try:
        payload = dict(
            seq=seq,
            value_codec=1,
            order=_pack_value(snapshot_order(order)),
            seen=_pack_value(seen),
            owner_symbol=str(symbol or "data0"),
        )
        records = [(ORDERS, client_oid, payload, ())]
        delete = ()
        if order.alive():
            records.append((RECOVERY_PENDING, client_oid, {"v": 1}, ()))
        elif spill.store.contains(RECOVERY_PENDING, client_oid):
            delete = ((RECOVERY_PENDING, client_oid),)
        spill.store.put_many(records, delete=delete)
    except (DurabilityUnavailable, TypeError, ValueError, AttributeError) as error:
        first = spill.error is None
        spill.error = type(error).__name__ + ": " + str(error)
        if first:
            import logging

            logging.getLogger(__name__).error(
                "BROKER_HISTORY_SPILL_DEGRADED reason=%s; terminal history is retained in memory "
                "and memory is no longer bounded", spill.error)
        return False
    spill.forget()
    if order.alive():
        broker._recovery_blocks.add(client_oid)
    else:
        broker._recovery_blocks.discard(client_oid)
    return True


def refresh_acknowledged(broker, client_oid, *, seen_updates=None):
    """Replace a cold acknowledged snapshot without evicting hot state."""
    _acknowledge_hot_order(broker, client_oid, seen_updates=seen_updates)


def spill_terminal(broker):
    """Spill eligible terminal orders in batches; evict only acknowledged ones."""
    spill = broker._history_spill
    if spill is None or spill.error is not None:
        return
    spill.expire()
    orders = broker._orders
    kept = broker._kept()  # spilled orders age out of the store: what must stay is never spilled
    eligible = [oid for oid, order in orders.hot.items()
                if oid not in kept and not order.alive() and oid not in broker._unresolved and oid not in broker._recovery_blocks
                and oid not in broker._active_orders and not getattr(order, "_pending_transmit", False)
                and getattr(order, "parent", None) is None and getattr(order, "oco", None) is None]
    excess = len(eligible) - spill.hot_terminal
    if excess < spill.batch:
        return
    chosen = eligible[:excess]
    by_oid = {oid: {} for oid in chosen}
    for key, value in broker._seen.hot.items():
        if isinstance(key, tuple) and key and key[0] in by_oid:
            by_oid[key[0]][key] = value
    for oid in chosen:
        if not _acknowledge_hot_order(broker, oid, seen_updates=by_oid[oid], create=True):
            return
    for oid in chosen:
        orders._references[oid] = orders.hot.pop(oid)
        orders.hot_seq.pop(oid, None)
        broker._owners.hot.pop(oid, None)
        for key in by_oid[oid]:
            broker._seen.hot.pop(key, None)


def enable(broker, path, *, identity, hot_terminal=256, batch=32, max_bytes=64 * 1024 * 1024,
           retention_seconds=RETENTION_SECONDS):
    if broker._orders or broker._seen or broker._owners:
        raise ValueError("history spill must be enabled before the first order")
    spill = HistorySpill(path, identity=identity, hot_terminal=hot_terminal, batch=batch, max_bytes=max_bytes,
                         retention_seconds=retention_seconds)
    spill.bind_broker(broker)
    broker._history_spill = spill
    broker._orders = SpillOrders(spill)
    broker._owners = SpillOwners(spill)
    broker._seen = SpillSeen(spill)
    hydrate_recovery_blocks(broker)
    return spill