"""Real Nautilus events for logger tests (the trading log format records the official serialisation)."""
import itertools

from nautilus_trader.core import UUID4
from nautilus_trader.model import (AccountId, ClientOrderId, Currency, InstrumentId, LiquiditySide, Money, OrderAccepted, OrderFilled,
                                   OrderSide, OrderType, PositionId, Price, Quantity, StrategyId, TradeId, TraderId,
                                   VenueOrderId)

_ids = itertools.count(1)


def order_filled(client_order_id, trade_id, *, strategy="IC-001", account="TESTSRC-123", instrument="BTCUSD.TESTVENUE",
                 qty="0.01", px="100.25", ts_event=1_797_000_000_000_000_000, event_uuid=None, venue_order_id=None, commission="0"):
    usd = Currency.from_str("USD")
    return OrderFilled(TraderId("T-001"), StrategyId(strategy), InstrumentId.from_str(instrument),
                       ClientOrderId(client_order_id), VenueOrderId(venue_order_id or f"V{next(_ids)}"), AccountId(account),
                       TradeId(trade_id), OrderSide.BUY, OrderType.MARKET, Quantity.from_str(qty), Price.from_str(px),
                       usd, LiquiditySide.TAKER, event_uuid or UUID4(), ts_event, ts_event + 1, False,
                       PositionId("P1"), Money.from_str(f"{commission} USD"))


def order_accepted(client_order_id, *, strategy="IC-001", account="TESTSRC-123", instrument="BTCUSD.TESTVENUE",
                   ts_event=1_797_000_000_000_000_000, venue_order_id=None):
    return OrderAccepted(TraderId("T-001"), StrategyId(strategy), InstrumentId.from_str(instrument),
                         ClientOrderId(client_order_id), VenueOrderId(venue_order_id or f"V{next(_ids)}"),
                         AccountId(account), UUID4(), ts_event, ts_event + 1, False)
