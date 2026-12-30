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
    """``AccountState.to_dict`` of the account's last event (nulls removed), without ``info``: that field is the
    adapter's private channel (raw funds, execution evidence) and is never part of the log, for any adapter."""
    from nautilus_trader.model import AccountState
    state = without_nulls(AccountState.to_dict(account_state))
    state.pop('info', None)
    # A multi-currency account has no base currency: Nautilus renders the absent currency as the string 'None'. It is a null, not a
    # currency code; it must never reach the log (the session close takes its currency from here).
    if state.get('base_currency') == 'None':
        del state['base_currency']
    return state


def open_price_valuation(cache, positions, *, observed_ns):
    """``ext`` (gross exposure + per-position valuation, ``method=open_price``) from the node cache, the same for every
    adapter: each open position's notional at its average open price (quantity x avg_px_open x multiplier, the
    instrument's own ``notional_value``). Returns None when any position lacks an instrument or an open price, or the
    notionals are in different currencies: a missing value is never replaced by a guess."""
    from decimal import Decimal
    valuations, total, ccy = {}, Decimal(0), None
    for position in positions:
        instrument = cache.instrument(position.instrument_id)
        avg = getattr(position, 'avg_px_open', None)
        if instrument is None or avg is None:
            return None
        notional = instrument.notional_value(position.quantity, instrument.make_price(avg))
        code = notional.currency.code
        if ccy not in (None, code):
            return None
        ccy = code
        value = notional.as_decimal()
        total += value
        valuations[str(position.instrument_id)] = {
            'market_value': format(value, 'f'), 'valuation': {'method': 'open_price', 'ccy': code, 'ts': observed_ns},
            'avg_price': str(avg), 'position_id': str(getattr(position, 'id', '') or '') or None}
    return without_nulls({'gross_exposure': {'value': format(total, 'f'), 'method': 'open_price', 'ccy': ccy,
                                             'ts': observed_ns},
                          'positions': valuations or None})


def unrealized_from_marks(cache, positions, currency):
    """Sum of the positions' unrealized PnL at the cache's mark (mid, else last) as a ``Decimal`` in ``currency``;
    ``None`` when any position has no mark or another PnL currency (never a guess); ``0`` without positions."""
    from decimal import Decimal
    from nautilus_trader.model import PriceType
    total = Decimal(0)
    for position in positions:
        price = cache.price(position.instrument_id, PriceType.MID) or cache.price(position.instrument_id, PriceType.LAST)
        if price is None:
            return None
        pnl = position.unrealized_pnl(price)
        if pnl.currency.code != currency:
            return None
        total += pnl.as_decimal()
    return total


def account_scalars(state, unrealized=None):
    """``ext.account`` of the standard ``AccountState`` dict (base-currency balance): equity=total, margin_used=locked,
    available_margin=free; with ``unrealized`` (marks, see ``unrealized_from_marks``) also unrealized_pnl and the cash
    ``balance`` = equity - unrealized. ``None`` when the state has no balance. What the standard state and marks do
    not give is absent, never guessed."""
    balances = state.get('balances') or []
    base = next((b for b in balances if b.get('currency') == state.get('base_currency')), None) or (balances[0] if balances else None)
    if base is None:
        return None
    scalars = dict(equity=base['total'], margin_used=base['locked'], available_margin=base['free'])
    if unrealized is not None:
        from decimal import Decimal
        scalars['unrealized_pnl'] = format(unrealized, 'f')
        scalars['balance'] = format(Decimal(base['total']) - unrealized, 'f')
    return scalars
