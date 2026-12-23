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


FACTS_KEY = 'account_facts'


def split_account_facts(state_dict):
    """Take the adapter's structured account facts out of an ``AccountState.to_dict`` (they travel in ``info`` under
    ``account_facts``, never as part of the official body). Returns ``(state_without_facts, facts_or_None)``."""
    info = state_dict.get('info')
    if not isinstance(info, dict) or FACTS_KEY not in info:
        return state_dict, None
    facts = info[FACTS_KEY]
    rest = {k: v for k, v in info.items() if k != FACTS_KEY}
    out = {k: v for k, v in state_dict.items() if k != 'info'}
    if rest:
        out['info'] = rest
    return out, facts


def facts_snapshot(facts, *, account_id, ts_init):
    """``(positions, ext)`` of one ``account_snapshot`` from the adapter's account facts: position reports built from
    the broker's account-wide positions (the official report class), plus the closed ``ext`` keys."""
    from decimal import Decimal
    from nautilus_trader.model import InstrumentId, PositionId, PositionSide, PositionStatusReport, Quantity
    account = facts.get('account') or {}
    ccy = account.get('currency')
    ext = {'account': {k: account.get(k) for k in ('equity', 'balance', 'available_margin', 'margin_used',
                                                  'unrealized_pnl', 'margin_position_initial')}}
    complete = bool(facts.get('positions_complete'))
    reports, valuations, total = [], {}, Decimal(0)
    for item in facts.get('positions', []) if complete else []:
        side = {'BUY': PositionSide.LONG, 'LONG': PositionSide.LONG, 'SELL': PositionSide.SHORT,
                'SHORT': PositionSide.SHORT}[item['side']]
        report = PositionStatusReport(
            account_id=account_id, instrument_id=InstrumentId.from_str(item['instrument']), position_side=side,
            quantity=Quantity.from_str(item['qty']), ts_last=facts.get('positions_ts_ns') or ts_init, ts_init=ts_init,
            venue_position_id=PositionId(item['position_id']) if item.get('position_id') else None,
            avg_px_open=Decimal(item['avg_price']) if item.get('avg_price') else None)
        reports.append(without_nulls(PositionStatusReport.to_dict(report)))
        valuations[item['instrument']] = {k: item.get(k) for k in (
            'market_value', 'valuation', 'mark_price', 'avg_price', 'qty_unit', 'unrealized_pnl', 'position_id')}
        total += Decimal(item['market_value'])
    if complete:
        ext['gross_exposure'] = {'value': account.get('gross_exposure') or format(total, 'f'),
                                 'method': facts.get('positions_method'), 'ccy': ccy,
                                 'ts': facts.get('positions_ts_ns')}
        ext['positions'] = valuations or None
    return {'complete': complete, 'reports': reports}, without_nulls(ext)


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


def account_scalars(state):
    """``ext.account`` of the standard ``AccountState`` dict (base-currency balance): equity=total, margin_used=locked,
    available_margin=free. ``None`` when the state has no balance. Facts the standard state does not have (cash balance,
    unrealized) are simply absent."""
    balances = state.get('balances') or []
    base = next((b for b in balances if b.get('currency') == state.get('base_currency')), None) or (balances[0] if balances else None)
    if base is None:
        return None
    return dict(equity=base['total'], margin_used=base['locked'], available_margin=base['free'])
