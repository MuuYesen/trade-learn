"""Helper views, bar-vector packing, fill-to-trade projections and TWAP slice release for RustBroker."""

from __future__ import annotations

from copy import copy
from decimal import Decimal
from typing import Any

from tradelearn.core.execution_algo import QuantitySpec, plan_twap

from tradelearn.backtest.models import Order, Trade

OrderPayload = tuple[int, str, str, str, float, float | None, float | None]
_EMPTY_ORDER_BUFFER: tuple[()] = ()
CompactFillBatch = tuple[
    list[int], list[float], list[float], list[float], list[float], list[float]
]
_ORDER_TYPE_TO_RUST = {
    Order.Market: "market",
    Order.Close: "close",
    Order.Limit: "limit",
    Order.Stop: "stop",
    Order.StopLimit: "stop_limit",
    Order.StopTrail: "stop_trail",
    Order.StopTrailLimit: "stop_trail_limit",
}


def rust_order_type(exectype: int) -> str:
    """Native order-type name for a BT exectype; unsupported types fail loudly."""
    try:
        return _ORDER_TYPE_TO_RUST[exectype]
    except (KeyError, TypeError):
        known = Order.ExecTypes
        name = known[exectype] if isinstance(exectype, int) and 0 <= exectype < len(known) else repr(exectype)
        raise NotImplementedError(
            f"order exectype {name} is not supported by the OHLCV backend"
        ) from None


class _CommissionInfoView:
    """Facade-only fallback for Backtrader-style commission info."""

    def __init__(self, ratio: float):
        self.p = self.params = type("Params", (), {"commission": ratio})()

    def getcommission(self, size: float, price: float) -> float:
        return abs(size) * price * self.p.commission

    def getsize(self, price, cash):
        return int(cash // price)


def current_bar_vectors(
    datas: list[Any], *, unit: str = "s"
) -> tuple[
    list[str],
    list[int],
    list[float],
    list[float],
    list[float],
    list[float],
    list[float],
]:
    """Pack active feed bars at each feed's current cursor for Rust multi-bar stepping."""
    from tradelearn.backtest.clock import native_timestamps
    from tradelearn.backtest.data import native_data_symbols

    symbols: list[str] = []
    timestamps: list[int] = []
    opens: list[float] = []
    highs: list[float] = []
    lows: list[float] = []
    closes: list[float] = []
    volumes: list[float] = []
    execution_symbols = native_data_symbols(datas)
    for index, data in enumerate(datas):
        cursor = getattr(data, "_cursor", -1)
        if cursor < 0:
            continue
        symbols.append(execution_symbols[index])
        timestamps.append(int(native_timestamps(data, unit)[cursor]))
        opens.append(float(data._open[cursor]))
        highs.append(float(data._high[cursor]))
        lows.append(float(data._low[cursor]))
        closes.append(float(data._close[cursor]))
        volumes.append(float(data._volume[cursor]))
    return symbols, timestamps, opens, highs, lows, closes, volumes


def event_bar_vectors(
    datas: list[Any], *, clock_unit: str, event_clock_timestamp: int | None
) -> tuple[
    list[str],
    list[int],
    list[float],
    list[float],
    list[float],
    list[float],
    list[float],
]:
    """Build current bar vectors with the active event clock feed ordered first."""
    vectors = (
        current_bar_vectors(datas)
        if clock_unit == "s"
        else current_bar_vectors(datas, unit=clock_unit)
    )
    if event_clock_timestamp is None or not vectors[1] or vectors[1][0] == event_clock_timestamp:
        return vectors
    if event_clock_timestamp not in vectors[1]:
        return vectors  # Replay's BT view is distinct from original quote timestamps.
    active = vectors[1].index(event_clock_timestamp)
    order = [active, *range(active), *range(active + 1, len(vectors[1]))]
    return tuple([[column[i] for i in order] for column in vectors])  # type: ignore[return-value]


def is_compact_fill_batch(fills: Any) -> bool:
    """Return whether ``fills`` is a 6-tuple columnar compact fill batch."""
    return isinstance(fills, tuple) and len(fills) == 6


def fill_batch_len(fills: Any) -> int:
    """Return the number of fill records in a compact or row-based batch."""
    if fills is None:
        return 0
    if is_compact_fill_batch(fills):
        return len(fills[0])
    return len(fills)


def iter_rust_fills(fills: Any, resolve_ref: Any):
    """Yield ``(public_ref, signed_size, price, commission, pnl, slippage)`` tuples."""
    if is_compact_fill_batch(fills):
        order_ids, sizes, prices, comms, slippages, pnls = fills
        return (
            (resolve_ref(ref), size, price, comm, pnl, slip)
            for ref, size, price, comm, pnl, slip in zip(
                order_ids, sizes, prices, comms, pnls, slippages, strict=True
            )
        )
    return (
        (resolve_ref(fill[0]), fill[2], fill[3], fill[4], fill[6], fill[5])
        for fill in fills
    )


def project_fill_trade(
    broker: Any,
    owner: Any,
    order: Order,
    old_size: float,
    old_price: float,
    signed_size: float,
    price: float,
    commission: float,
    pnl: float,
    notify: bool,
) -> None:
    """Accumulate views of authoritative fills without mutating account cash.

    A reversal closes the previous Trade and opens a separate Trade. Fees
    from its one native fill are apportioned by the actual closed/open qty.
    """
    data = order.data
    trade = broker._trade_states.get(data)
    total = abs(signed_size)
    closing = min(abs(old_size), total) if old_size * signed_size < 0 else 0.0
    opening = total - closing
    direction = 1 if signed_size > 0 else -1
    bar = len(data) if hasattr(data, "__len__") else 0
    info = broker.getcommissioninfo(data)
    value = getattr(info, "getvaluesize", lambda size, cost: size * cost)
    close_fee = commission * closing / total if closing else 0.0
    if closing:
        if trade is None:
            raise RuntimeError("native fill closes a position without its trade projection")
        trade.justopened = False
        trade.size = old_size + direction * closing
        trade.commission += close_fee
        trade.pnl += pnl
        trade.pnlcomm = trade.pnl - trade.commission
        trade.value = value(trade.size, trade.price)
        trade.barlen = bar - trade.baropen
        trade.isopen = bool(trade.size)
        trade.isclosed = not trade.isopen
        if trade.isclosed:
            trade.status = Trade.Closed
            trade.dtclose = order.executed.dt
            trade.barclose = bar
            broker._trade_states.pop(data)
            if notify:
                broker._notify_trade_event(owner, copy(trade))
            trade = None
    if opening:
        justopened = trade is None
        if justopened:
            trade = Trade(
                ref=broker._next_trade_ref,
                data=data,
                status=Trade.Open,
                isopen=True,
                dtopen=order.executed.dt,
                long=direction > 0,
                baropen=bar,
            )
            broker._next_trade_ref += 1
            broker._trade_states[data] = trade
        old_trade_size = trade.size
        trade.size += direction * opening
        trade.price = (old_trade_size * trade.price + direction * opening * price) / trade.size
        trade.value = value(trade.size, trade.price)
        trade.commission += commission - close_fee
        trade.pnlcomm = trade.pnl - trade.commission
        trade.justopened = justopened
        trade.barlen = bar - trade.baropen
        if justopened and notify:
            broker._notify_trade_event(owner, copy(trade))


# --- TWAP slice release (the plan is core.execution_algo.plan_twap; this maps it onto the OHLCV kernel) ---

_SLICE_REF_BASE = 1 << 40
_SHORT_HORIZON_NOTE = "时长短于 K 线周期，未体现拆单"
_FAILURE_STATUS = {
    "expired": Order.Expired,
    "canceled": Order.Canceled,
    "margin": Order.Margin,
    "submission_margin": Order.Margin,
    "rejected": Order.Rejected,
}


def _decimal(value: float) -> Decimal:
    return Decimal(repr(float(value)))


class TwapSliceMixin:
    """State and helpers for slice release; mixed into ``RustBroker``."""

    def _init_twap_state(self) -> None:
        self._slice_gate_updates: dict[int, int] = {}
        self._slice_resize_updates: dict[int, float] = {}
        self._native_slice_events: list[tuple[Order, str]] = []
        self._slice_counter = 0
        self._mapped_slice: Order | None = None
        self._execution_notes: list[str] = []

    # --- planning -------------------------------------------------------------------------------

    def _quantity_spec(self, data: Any) -> QuantitySpec:
        facts = self._instrument_facts(data)
        missing = [name for name in ("size_precision", "size_increment") if facts.get(name) is None]
        if missing:
            raise ValueError(
                "TWAP slicing needs instrument_metadata " + " and ".join(missing)
                + " (set it in the data frame attrs); no default is guessed"
            )
        minimum = facts.get("min_quantity")
        return QuantitySpec(
            size_precision=facts["size_precision"],
            size_increment=_decimal(facts["size_increment"]),
            min_quantity=None if minimum is None else _decimal(minimum),
        )

    def _feed_period_ns(self, data: Any) -> int | None:
        from .clock import native_timestamps

        stamps = native_timestamps(data, "ns")
        if len(stamps) < 2:
            return None
        steps = [int(b) - int(a) for a, b in zip(stamps[:-1], stamps[1:], strict=True) if b > a]
        return min(steps) if steps else None

    def _twap_plan_for(self, data: Any, size: float, execution: Any):
        """``(plan, note)``: ``plan`` is ``None`` when the parent degrades to a whole-quantity order."""
        spec = self._quantity_spec(data)
        plan = plan_twap(_decimal(abs(size)), execution.horizon_secs, execution.interval_secs, spec)
        if len(plan.slices) == 1:
            return None, None
        period = self._feed_period_ns(data)
        if period is not None and execution.horizon_secs * 1_000_000_000 < period:
            self._execution_notes.append(_SHORT_HORIZON_NOTE)
            return None, _SHORT_HORIZON_NOTE
        return plan, None

    # --- due-time conversion (one value per clock domain) -------------------------------------------

    def _slice_gate(self, order: Order, offset_ns: int) -> int:
        """Clock value the kernel compares with each bar: a bar strictly greater may fill the slice.

        BT ordinal dates use the same conversion as the Market eligibility of the parent (``created.dt``
        advanced by the offset), either the IEEE rank (delivery views) or the upper raw tick. Orders without
        BT dates use the clock unit of the feed directly. Under ``trade_on_close`` the bar at the due time
        itself may fill (close of the first bar not earlier than due), so the gate moves one step earlier.
        """
        coc = bool(self._trade_on_close)
        unit = self._clock_unit
        if getattr(order, "_bt_dates", False) and order.created.dt is not None:
            from .clock import bt_date_rank, bt_date_upper_tick

            due = float(order.created.dt) + offset_ns / 86_400_000_000_000
            if getattr(order.data, "_native_delivery_views", False):
                rank = bt_date_rank(due)
                return rank - 1 if coc else rank
            upper = bt_date_upper_tick(due, unit)
            if not coc:
                return upper
            return (upper - 999 if unit == "ns" else upper) - 1
        created_ns = self._stamp_to_ns(order.created_ts)
        due_ns = created_ns + offset_ns
        if unit == "ns":
            return due_ns - 1 if coc else due_ns
        seconds, remainder = divmod(due_ns, 1_000_000_000)
        if coc:
            return seconds + (1 if remainder else 0) - 1
        return seconds

    # --- routing --------------------------------------------------------------------------------

    def _route_twap_slices(self, parent: Order, is_buy: bool) -> None:
        plan = parent._twap_plan
        owner = self._order_owners.get(id(parent))
        parent._twap_slices = []
        parent._twap_filled = 0.0
        parent._twap_failure = None
        for seq, planned in enumerate(plan.slices):
            self._slice_counter += 1
            ref = _SLICE_REF_BASE + self._slice_counter
            piece = Order(ref=ref, data=parent.data, ordtype=parent.ordtype, size=float(planned.qty),
                          exectype=Order.Market, time_in_force=parent.time_in_force)
            piece.created_ts = parent.created_ts
            piece._bt_dates = getattr(parent, "_bt_dates", False)
            piece.created = copy(parent.created)
            piece.created.size = piece.size
            piece.executed.remsize = piece.size
            piece._twap_parent = parent
            piece._twap_seq = seq
            piece._twap_offset_ns = planned.offset_ns
            piece._twap_seen = False
            piece.status = Order.Accepted
            parent._twap_slices.append(piece)
            self._orders_by_ref[ref] = piece
            if owner is not None:
                self._order_owners[id(piece)] = owner
            payload = self._rust_order_payload(piece, "buy" if is_buy else "sell", abs(piece.size), None)
            if self._buffer_order_submissions:
                self._trail_params_by_ref[ref] = (None, None)
                self._order_submit_buffer.append((ref, *payload))
            else:
                self._submit_to_rust_engine(piece, *payload, None, None)

    def _bind_slice(self, piece: Order, rust_ref: int) -> None:
        """Called from ``bind_rust_order_ref``: the first slice follows the ordinary Market path."""
        if piece._twap_seq > 0:
            self._slice_gate_updates[rust_ref] = self._slice_gate(piece, piece._twap_offset_ns)

    def drain_slice_gates(self) -> list[tuple[int, int]]:
        updates, self._slice_gate_updates = self._slice_gate_updates, {}
        return list(updates.items())

    def drain_slice_resizes(self) -> list[tuple[int, float]]:
        updates, self._slice_resize_updates = self._slice_resize_updates, {}
        return list(updates.items())

    # --- native events and fills ----------------------------------------------------------------

    def _slice_of_native(self, native_ref: int) -> Order | None:
        piece = self._orders_by_native_ref.get(int(native_ref))
        return piece if piece is not None and hasattr(piece, "_twap_parent") else None

    def _public_order_ref(self, native_ref):
        order = self._orders_by_native_ref.get(int(native_ref))
        if order is None:
            self._mapped_slice = None
            return int(native_ref)
        parent = getattr(order, "_twap_parent", None)
        self._mapped_slice = order if parent is not None else None
        if parent is not None:
            order._twap_seen = True
            return parent.ref
        return order.ref

    def receive_order_events(self, events: list[tuple[int, str]]) -> None:
        for ref, status in events:
            piece = self._slice_of_native(ref)
            if piece is not None:
                piece._twap_seen = True
                self._native_slice_events.append((piece, status))
            else:
                self._native_order_events.append((self._public_order_ref(ref), status))

    def _process_slice_events(self, strategy: Any) -> None:
        events, self._native_slice_events = self._native_slice_events, []
        for piece, status in events:
            parent = piece._twap_parent
            if not parent.alive() or not piece.alive():
                continue
            piece.status = _FAILURE_STATUS[status]
            if parent._twap_failure is None:
                parent._twap_failure = status
            self._refill_last_slice(parent, piece)
            self._settle_parent_without_slices(parent, strategy)

    def _refill_last_slice(self, parent: Order, failed: Order) -> None:
        """Native rule: unfilled quantity of a failed slice goes to the last slice while it is unreleased."""
        last = parent._twap_slices[-1]
        if last is failed or not last.alive() or last._twap_seen or not hasattr(last, "_native_ref"):
            return
        remaining = abs(failed.size) - abs(failed.executed.size)
        if remaining <= 0:
            return
        new_size = abs(last.size) + remaining
        last.size = new_size if last.isbuy() else -new_size
        self._slice_resize_updates[last._native_ref] = new_size

    def _twap_on_fill(self, parent: Order, piece: Order | None, signed_size: float) -> None:
        parent._twap_filled += signed_size
        if piece is None:
            return
        piece.executed.size += signed_size
        if abs(abs(piece.executed.size) - abs(piece.size)) <= 1e-9 * max(1.0, abs(piece.size)):
            piece.status = Order.Completed

    def _settle_parent_without_slices(self, parent: Order, strategy: Any) -> None:
        """End the parent when nothing can fill any more but the target quantity was not reached."""
        if not parent.alive() or any(p.alive() for p in parent._twap_slices):
            return
        filled = parent._twap_filled
        if abs(abs(parent.size) - abs(filled)) <= 1e-9 * max(1.0, abs(parent.size)):
            return
        if filled:
            strategy._pending_size[parent.data] = strategy._pending_size.get(parent.data, 0.0) + filled
        status = _FAILURE_STATUS.get(parent._twap_failure or "canceled", Order.Canceled)
        self._finish_order(parent, status, strategy)

    def _cancel_twap_slices(self, parent: Order) -> None:
        for piece in getattr(parent, "_twap_slices", ()):
            if not piece.alive():
                continue
            piece.status = Order.Canceled
            if id(piece) in self._bound_orders:
                self._cancel_buffer.append(piece.ref)

    @staticmethod
    def _twap_leftover(order: Order, total_size: float) -> float:
        leftover = float(order.size) - total_size
        return 0.0 if abs(leftover) <= 1e-9 * max(1.0, abs(float(order.size))) else leftover

    @staticmethod
    def _is_twap_parent(order: Order) -> bool:
        return getattr(order, "_twap_plan", None) is not None
