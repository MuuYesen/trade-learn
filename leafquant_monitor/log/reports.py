"""Nautilus standard reports built from the live cache objects (positions, open orders).

``account_snapshot`` carries ``PositionStatusReport.to_dict`` / ``OrderStatusReport.to_dict`` (the official
serialisation), not a hand-written dict: the cache's own objects are mapped onto the report constructors here, once.
Import of ``nautilus_trader`` is deferred so the decoder/renderer stay usable without it.
"""
from __future__ import annotations

from .emit import without_nulls


def _enum(value):
    return value if value is not None else None


def position_report(position, *, account_id, ts_init):
    """``PositionStatusReport.to_dict`` of one open cache position (nulls removed)."""
    from nautilus_trader.model import PositionStatusReport
    report = PositionStatusReport(
        account_id=account_id, instrument_id=position.instrument_id, position_side=position.side,
        quantity=position.quantity, ts_last=position.ts_last, ts_init=ts_init,
        venue_position_id=getattr(position, 'id', None), avg_px_open=getattr(position, 'avg_px_open', None))
    return without_nulls(PositionStatusReport.to_dict(report))


def order_report(order, *, account_id, ts_init):
    """``OrderStatusReport.to_dict`` of one open cache order (nulls removed)."""
    from nautilus_trader.model import OrderStatusReport
    report = OrderStatusReport(
        account_id=account_id, instrument_id=order.instrument_id, venue_order_id=order.venue_order_id,
        order_side=order.side, order_type=order.order_type, time_in_force=order.time_in_force,
        order_status=order.status, quantity=order.quantity, filled_qty=order.filled_qty,
        ts_accepted=getattr(order, 'ts_accepted', None) or order.ts_init, ts_last=order.ts_last, ts_init=ts_init,
        client_order_id=order.client_order_id, price=getattr(order, 'price', None),
        trigger_price=getattr(order, 'trigger_price', None), avg_px=getattr(order, 'avg_px', None))
    return without_nulls(OrderStatusReport.to_dict(report))


def account_state_dict(account_state):
    """``AccountState.to_dict`` of the account's last event (nulls removed)."""
    from nautilus_trader.model import AccountState
    return without_nulls(AccountState.to_dict(account_state))
