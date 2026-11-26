"""Acknowledged spill of terminal frontend order history.

Terminal orders leave the hot maps only after durable acknowledgement. Records use
a JSON order projection and replay identities, not pickle. Reopening the same store
preserves acknowledged facts for readback and deduplication within the process.
"""

import math
from collections.abc import MutableMapping

from tradelearn.backtest.models import Order

from .durable_history import DurabilityUnavailable, DurableHistory

ORDERS = "broker_order"


def _json_ready(value):
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(k): _json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    raise TypeError(f"projection cannot serialize {type(value).__name__}")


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
        info=_json_ready(dict(order.info)),
        executed=dict(
            size=executed.size,
            price=executed.price,
            value=executed.value,
            comm=executed.comm if math.isfinite(float(executed.comm)) else None,
            remsize=executed.remsize,
        ),
        symbol=symbol,
        valid=None if order.valid is None else str(order.valid),
        created_ts=None if order.created_ts is None else str(order.created_ts),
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
    order._initialize_clock(owner, submitted_at=snapshot["created_ts"])
    executed = snapshot["executed"]
    order.executed.size = executed["size"]
    order.executed.price = executed["price"] if executed["price"] is not None else math.nan
    order.executed.value = executed["value"]
    order.executed.comm = executed["comm"] if executed["comm"] is not None else math.nan
    order.executed.remsize = executed["remsize"]
    order.status = snapshot["status"]
    return order


def snapshot_seen(seen):
    return [[_json_ready(list(k) if isinstance(k, tuple) else k), _json_ready(list(p) if isinstance(p, tuple) else p)]
            for k, p in seen.items()]


def restore_seen(rows):
    return {_restore_key(row[0]): _restore_payload(row[1]) for row in rows}


class HistorySpill:
    def __init__(self, path, *, identity, hot_terminal=256, batch=32, max_bytes=64 * 1024 * 1024):
        if type(hot_terminal) is not int or hot_terminal < 1 or type(batch) is not int or batch < 1:
            raise ValueError("positive hot terminal window and spill batch required")
        self.store = DurableHistory(path, identity=identity, max_bytes=max_bytes)
        self.hot_terminal, self.batch = hot_terminal, batch
        self.error = None
        self._broker = None
        self._key = self._value = None

    def bind_broker(self, broker):
        self._broker = broker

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
        self._value = dict(
            order=text["order"],
            seen=restore_seen(text["seen"]),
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
        self._next = 0
        self.spill = spill
        if spill is not None:
            spill.hydrate_orders(self)

    def _load(self, oid):
        if self.spill is None:
            raise KeyError(oid)
        order, owner, _seen = self.spill.materialize(oid)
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
        if self.spill is None:
            return []
        return [(seq, key) for key, seq in self.spill.store.seq_keys(ORDERS) if key not in self.hot]

    def __iter__(self):
        merged = self._spilled() + [(self.hot_seq[key], key) for key in list(self.hot)]
        for _, key in sorted(merged):
            yield key

    def __len__(self):
        hot = len(self.hot)
        if self.spill is None:
            return hot
        spilled = sum(1 for key, _ in self.spill.store.seq_keys(ORDERS) if key not in self.hot)
        return hot + spilled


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


def flush_terminal(broker):
    """Spill every eligible terminal order before shutdown or handoff."""
    spill = broker._history_spill
    if spill is None or spill.error is not None:
        return
    original = spill.hot_terminal, spill.batch
    spill.hot_terminal, spill.batch = 0, max(1, len(broker._orders.hot))
    try:
        while broker._orders.hot:
            before = len(broker._orders.hot)
            spill_terminal(broker)
            if len(broker._orders.hot) == before:
                break
    finally:
        spill.hot_terminal, spill.batch = original


def spill_terminal(broker):
    """Spill eligible terminal orders in batches; evict only acknowledged ones."""
    spill = broker._history_spill
    if spill is None or spill.error is not None:
        return
    orders = broker._orders
    eligible = [oid for oid, order in orders.hot.items()
                if not order.alive() and oid not in broker._unresolved and oid not in broker._recovery_blocks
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
    records = []
    try:
        for oid in chosen:
            order = orders.hot[oid]
            owner = broker._owners[oid]
            previous = spill.record(oid)
            seen = dict(previous["seen"]) if previous is not None else {}
            seen.update(by_oid[oid])
            symbol = getattr(order.data, "_name", None) or getattr(order.data, "_symbol", None) or order.info.get("symbol")
            payload = dict(
                seq=orders.hot_seq[oid],
                order=snapshot_order(order),
                seen=snapshot_seen(seen),
                owner_symbol=str(symbol or "data0"),
            )
            for part in (payload["order"], payload["seen"]):
                _json_ready(part)
            records.append((ORDERS, oid, payload, ()))
        spill.store.put_many(records)
    except (DurabilityUnavailable, TypeError, ValueError, AttributeError) as error:
        spill.error = type(error).__name__ + ": " + str(error)
        import logging

        logging.getLogger(__name__).warning("Frontend history spill unavailable (%s); retaining in memory",
                                            spill.error)
        return
    spill.forget()
    for oid in chosen:
        orders.hot.pop(oid, None)
        orders.hot_seq.pop(oid, None)
        broker._owners.hot.pop(oid, None)
        for key in by_oid[oid]:
            broker._seen.hot.pop(key, None)


def enable(broker, path, *, identity, hot_terminal=256, batch=32, max_bytes=64 * 1024 * 1024):
    if broker._orders or broker._seen or broker._owners:
        raise ValueError("history spill must be enabled before the first order")
    spill = HistorySpill(path, identity=identity, hot_terminal=hot_terminal, batch=batch, max_bytes=max_bytes)
    spill.bind_broker(broker)
    broker._history_spill = spill
    broker._orders = SpillOrders(spill)
    broker._owners = SpillOwners(spill)
    broker._seen = SpillSeen(spill)
    return spill