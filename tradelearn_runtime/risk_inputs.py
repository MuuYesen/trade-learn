"""Capture native facts on the execution owner and project them into the local check."""

from decimal import Decimal

from tradelearn.core.local_risk import Exposure, decimal_fact
from tradelearn.backtest.order_observation import quote_mid


def native_risk_quote(cache, instrument_id):
    quote = cache.quote(instrument_id)
    instrument = cache.instrument(instrument_id)
    if quote is None or instrument is None:
        return None
    return dict(
        bid=quote.bid_price.as_decimal(), ask=quote.ask_price.as_decimal(),
        ts_event=int(quote.ts_event), ts_init=int(quote.ts_init),
        tick=instrument.price_increment.as_decimal(), currency=str(instrument.quote_currency),
    )


def native_risk_exposures(cache, account_id, instruments, currency):
    exposures = {}
    for symbol, iid in instruments.items():
        positions = cache.positions_open(instrument_id=iid)
        quantities = [
            decimal_fact(position.signed_qty)
            for position in positions if str(position.account_id) == str(account_id)
        ]
        if any(quantity is None for quantity in quantities):
            continue
        position = sum(quantities, Decimal(0))
        instrument = cache.instrument(iid)
        mid = quote_mid(native_risk_quote(cache, iid))
        mark = None
        if instrument is not None and mid is not None and not instrument.is_inverse:
            if currency == str(instrument.quote_currency):
                mark = mid * instrument.multiplier.as_decimal()
        # Opposite hedged legs are independent; represent each as outstanding
        # inventory when a request cannot prove a single net position.
        hedge = sum(map(abs, quantities), Decimal(0)) - abs(position)
        exposures[symbol] = Exposure(position, hedge / 2, hedge / 2, mark)
    known = set(instruments.values())
    for position in cache.positions_open():
        if str(position.account_id) == str(account_id) and position.instrument_id not in known:
            size = decimal_fact(position.signed_qty)
            if size is not None and size != 0:
                exposures[position.id] = Exposure(size)
    return exposures
