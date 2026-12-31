"""Which orders the log still keeps facts about. One rule for everything keyed by an order (reference, trace, fills and
their identities): dropped once the order has seen nothing for the retention window and is not open any more; an open
order is never dropped, however old. No count limit: a busy day costs memory for three days, never an error."""
from __future__ import annotations


class Order:
    __slots__ = ('seen_ns', 'written_ns', 'venue_id', 'executions', 'event_ids')

    def __init__(self, seen_ns):
        self.seen_ns, self.written_ns, self.venue_id, self.executions, self.event_ids = seen_ns, seen_ns, None, (), ()


class OrderWindow:
    def __init__(self):
        self._orders = {}   # client order id -> Order
        self._venues = {}   # venue order id -> client order id
        self._trades = {}   # (instrument id, trade id) -> client order id
        self._own = set()   # client order ids of orders the strategy sent (not of broker-made fills)

    def __len__(self):
        return len(self._orders)

    def touch(self, client_order_id, seen_ns, *, venue_order_id=None, execution=None, event_id=None, own=False):
        cid = str(client_order_id)
        order = self._orders.get(cid)
        if order is None:
            order = self._orders[cid] = Order(seen_ns)
        order.seen_ns = max(order.seen_ns, seen_ns)
        if own:
            self._own.add(cid)
        if venue_order_id:
            order.venue_id = str(venue_order_id)
            self._venues[order.venue_id] = cid
        if execution is not None and execution not in order.executions:
            order.executions += (execution,)
            self._trades[(execution[0], execution[2])] = cid
        if event_id and event_id not in order.event_ids:
            order.event_ids += (event_id,)

    def owns(self, client_order_id, venue_order_id):
        """Whether the strategy sent this order: by its client order id or the venue's id of it."""
        return str(client_order_id) in self._own or self._venues.get(str(venue_order_id)) in self._own

    def has_trade(self, instrument_id, trade_id):
        return (str(instrument_id), str(trade_id)) in self._trades

    def due_rewrite(self, open_ids, now_ns, every_ns):
        """``[(client order id, Order)]`` of the open orders not written for ``every_ns``; marks them written."""
        due = [(cid, self._orders[cid]) for cid in open_ids
               if cid in self._orders and now_ns - self._orders[cid].written_ns >= every_ns]
        for _, order in due:
            order.written_ns = now_ns
        return due

    def expire(self, cutoff_ns, open_ids):
        """``[(client order id, Order)]`` dropped: idle since before ``cutoff_ns`` and not open."""
        dropped = []
        for cid, order in [(c, o) for c, o in self._orders.items() if o.seen_ns < cutoff_ns and c not in open_ids]:
            del self._orders[cid]
            self._own.discard(cid)
            if order.venue_id and self._venues.get(order.venue_id) == cid:
                del self._venues[order.venue_id]
            for instrument, _, trade in order.executions:
                if self._trades.get((instrument, trade)) == cid:
                    del self._trades[(instrument, trade)]
            dropped.append((cid, order))
        return dropped
