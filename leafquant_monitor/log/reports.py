"""Nautilus standard reports built from the live cache objects (positions, open orders).

``account_snapshot`` carries ``PositionStatusReport.to_dict`` / ``OrderStatusReport.to_dict`` (the official
serialisation), not a hand-written dict: the cache's own objects are mapped onto the report constructors here, once.
Import of ``nautilus_trader`` is deferred so the decoder/renderer stay usable without it.
"""
from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation

from ..snapshots import public_value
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
    return public_value(without_nulls(PositionStatusReport.to_dict(report)))  # JSON-safe: to_dict may carry Decimal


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
    # to_dict returns a Decimal ``avg_px`` once an open order is partly filled; a Decimal is not JSON: it is written as text
    # like every other price of the report. Without this the whole snapshot of that moment was dropped.
    return public_value(without_nulls(OrderStatusReport.to_dict(report)))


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


# Venue facts the typed balances do not carry, read from ``AccountState.info`` under the key the adapter's descriptor
# names in ``account_info``: interest accrued but not yet booked, and the cash balance as the venue states it.
ACCOUNT_INFO_FACTS = ('accrued_interest', 'cash_balance')


def account_info_keys(source, *, account_id=None):
    """Read venue fact keys and the native account's equity requirement once at logger startup."""
    from .. import adapters
    descriptors = adapters.registry().values()
    sources = [d for d in descriptors if d['source'] == source]
    keys = dict(sources[0].get('account_info', {})) if len(sources) == 1 else {}
    if account_id is not None:
        matches = [d for d in descriptors if adapters.matches_account_id(d, account_id)]
        if len(matches) == 1:
            evidence = matches[0].get('account_info', {}).get('equity_total')
            if evidence is not None:
                keys['equity_total'] = evidence
    return keys


def equity_total_verified(event, evidence_key, total):
    """Validate reported equity against the adapter's raw tag, which has no currency of its own."""
    if evidence_key is None:
        return True
    # Nautilus's IB tag map is flat. A value cannot be assigned to one of several balance currencies.
    if not event.is_reported or len({row.total.currency.code for row in event.balances}) != 1:
        return False
    raw = (event.info or {}).get(evidence_key)
    if raw is None:
        return False
    try:
        value = Decimal(str(raw))
        native_total = Decimal(total)
        return value.is_finite() and value.quantize(native_total) == native_total
    except InvalidOperation:
        return False


def account_info_facts(account_state, keys, currencies):
    """``({name: exact decimal string}, multi-currency?)`` of the facts the venue reports. A fact without a finite value
    is absent (never zero). ``info`` keeps one value per key, so with more than one currency in the account
    (``currencies``: of its balances and positions) it would be whichever came last: nothing is written then."""
    from decimal import Decimal, InvalidOperation

    info = getattr(account_state, 'info', None) or {}
    facts = {}
    for name in ACCOUNT_INFO_FACTS:
        raw = info.get(keys[name]) if name in keys else None
        try:
            value = Decimal(str(raw)) if raw is not None else None
        except InvalidOperation:
            continue
        if value is not None and value.is_finite():
            facts[name] = format(value, 'f')
    mixed = len({str(c) for c in currencies if c}) > 1
    return ({}, bool(facts)) if mixed else (facts, False)


def used_margin(account, state):
    """已用保证金 (the one rule; the log viewer and the Monitor both call it). Only an account block that records both broker facts
    (``accrued_interest`` and ``cash_balance``) is read this way: the initial margin of the state's entries in the account
    currency (an entry without a currency covers it too). The logged ``margin_used`` is equity less free funds and also holds
    accruals, so it is not a substitute: without a margin entry (a ``session_close`` has none) the figure is unknown and the
    day's snapshots give it. Older records keep ``margin_used``. Returns a Decimal or None."""
    used = account.get("margin_used")
    if used is None:
        return None
    if account.get("accrued_interest") is None or account.get("cash_balance") is None:
        return Decimal(str(used))
    state = state or {}
    currency = account.get("currency") or ((state.get("balances") or [{}])[0]).get("currency")
    entries = [m for m in state.get("margins") or () if m.get("initial") is not None and m.get("currency") in (None, currency)]
    return sum((Decimal(str(m["initial"])) for m in entries), Decimal(0)) if entries else None


def account_balance(state):
    """Select one native balance: the stated base currency, or an unambiguous sole balance."""
    base = state.get('base_currency')
    balances = state.get('balances') or ()
    matches = balances if base in (None, 'None') else [
        balance for balance in balances if isinstance(balance, dict) and balance.get('currency') == base]
    if matches and isinstance(matches[0], dict) and all(balance == matches[0] for balance in matches):
        currency = matches[0].get('currency')
        if isinstance(currency, str) and re.fullmatch(r'[A-Z]{3,8}', currency):
            return matches[0]
    return None


def _mark(cache, instrument_id, prefer_last):
    """The cache's mark of an instrument: mid, else last; outside the trading session (``prefer_last``) the last trade first,
    because the quote is stale and wide after the close and its mid is no price."""
    from nautilus_trader.model import PriceType
    order = (PriceType.LAST, PriceType.MID) if prefer_last else (PriceType.MID, PriceType.LAST)
    return cache.price(instrument_id, order[0]) or cache.price(instrument_id, order[1])


def open_price_valuation(cache, positions, *, observed_ns, prefer_last=False):
    """Retain available per-position values. An incomplete or mixed-currency book has no gross exposure."""
    from decimal import Decimal

    valuations, total, currencies = {}, Decimal(0), set()
    for position in positions:
        instrument = cache.instrument(position.instrument_id)
        avg = getattr(position, 'avg_px_open', None)
        if instrument is None or avg is None:
            continue
        notional = instrument.notional_value(position.quantity, instrument.make_price(avg))
        code, value = notional.currency.code, notional.as_decimal()
        currencies.add(code)
        total += value
        mark = _mark(cache, position.instrument_id, prefer_last)
        pnl = None if mark is None else position.unrealized_pnl(mark)
        valuations[str(position.instrument_id)] = {
            'market_value': format(value, 'f'), 'valuation': {'method': 'open_price', 'ccy': code, 'ts': observed_ns},
            'avg_price': str(avg), 'position_id': str(getattr(position, 'id', '') or '') or None,
            'mark_price': None if mark is None else str(mark),
            # the same mark as mark_price; only in the currency the position is valued in
            'unrealized_pnl': format(pnl.as_decimal(), 'f') if pnl is not None and pnl.currency.code == code else None}
    out = dict(positions=valuations) if valuations else {}
    if len(valuations) == len(positions) and len(currencies) <= 1:
        out['gross_exposure'] = dict(value=format(total, 'f'), method='open_price', ts=observed_ns,
                                     ccy=next(iter(currencies), None))
    return without_nulls(out) or None


def unrealized_from_marks(cache, positions, currency, prefer_last=False):
    """Sum of the positions' unrealized PnL at the cache's mark (mid, else last) as a ``Decimal`` in ``currency``;
    ``None`` when any position has no mark or another PnL currency (never a guess); ``0`` without positions."""
    from decimal import Decimal
    from nautilus_trader.model import PriceType
    total = Decimal(0)
    for position in positions:
        price = _mark(cache, position.instrument_id, prefer_last)
        if price is None:
            return None
        pnl = position.unrealized_pnl(price)
        if pnl.currency.code != currency:
            return None
        total += pnl.as_decimal()
    return total


def account_scalars(balance, unrealized=None, *, equity_verified=True):
    """Account amounts from the selected native balance; wallet balance needs unrealized PnL."""
    scalars = dict(equity=balance['total']) if equity_verified else {}
    scalars.update(margin_used=balance['locked'], available_margin=balance['free'])
    if unrealized is not None:
        scalars['unrealized_pnl'] = format(unrealized, 'f')
        if equity_verified:
            scalars['balance'] = format(Decimal(balance['total']) - unrealized, 'f')
    return scalars
