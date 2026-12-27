"""Private dispatch context shared by the TradeLearn strategy and its brokers."""

from contextlib import contextmanager
from contextvars import ContextVar
from decimal import Decimal, InvalidOperation

from tradelearn.backtest.models import Order


_submission = ContextVar('tradelearn_submission_observation', default=None)


@contextmanager
def submission_observation(owner, details):
    token = _submission.set((owner, details))
    try:
        yield
    finally:
        _submission.reset(token)


def current_submission(owner):
    value = _submission.get()
    return value[1] if value is not None and value[0] is owner else None


def signal_fields(details, order, *, client_order_id, instrument_id=None):
    data = order.data
    target = details.get('target')
    before = details.get('pre_position')
    if target is not None and target['type'] == 'size':
        position = Decimal(str(target['value']))
    elif before is not None:
        position = Decimal(str(before)) + Decimal(str(order.size))
        if target is not None and target['type'] in {'value', 'percent', 'weight'}:
            position += Decimal(str(details.get('target_pending_size', 0)))
    else:
        position = None
    return {
        'client_order_id': str(client_order_id),
        'instrument_id': instrument_id or getattr(data, '_symbol', None) or data._name,
        'side': 'BUY' if order.ordtype == Order.Buy else 'SELL',
        'target_position': position,
        'origin': 'tradelearn_order',
    }


def quote_mid(quote):
    if quote is None:
        return None
    try:
        bid, ask = (Decimal(str(quote[field])) for field in ('bid', 'ask'))
    except (KeyError, InvalidOperation):
        return None
    if not bid.is_finite() or not ask.is_finite() or bid <= 0 or ask < bid:
        return None
    return (bid + ask) / 2
