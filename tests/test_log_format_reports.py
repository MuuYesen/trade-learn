from types import SimpleNamespace as NS

import pytest

pytest.importorskip("nautilus_trader")

from nautilus_trader.model import (AccountId, ClientOrderId, InstrumentId, OrderSide, OrderStatus, OrderType, PositionId,
                                   PositionSide, Price, Quantity, TimeInForce, VenueOrderId)

from leafquant_monitor.log.reports import order_report, position_report

ACCOUNT = AccountId("TESTSRC-99000001")


def test_position_report_is_the_official_serialisation_without_nulls():
    position = NS(instrument_id=InstrumentId.from_str("BTCUSD.TESTVENUE"), side=PositionSide.LONG,
                  quantity=Quantity.from_str("0.01"), ts_last=1797670154344000000, id=PositionId("9000000209"),
                  avg_px_open=47110.44)
    report = position_report(position, account_id=ACCOUNT, ts_init=1797670155000000000)
    assert report["type"] == "PositionStatusReport" and report["position_side"] == "LONG"
    assert report["venue_position_id"] == "9000000209" and report["quantity"] == "0.01"
    assert None not in report.values()


def test_order_report_carries_client_order_id_price_and_status():
    order = NS(instrument_id=InstrumentId.from_str("BTCUSD.TESTVENUE"), venue_order_id=VenueOrderId("9000000209"),
               side=OrderSide.BUY, order_type=OrderType.LIMIT, time_in_force=TimeInForce.GTC,
               status=OrderStatus.ACCEPTED, quantity=Quantity.from_str("0.01"), filled_qty=Quantity.from_str("0"),
               ts_init=1, ts_last=2, client_order_id=ClientOrderId("C1"), price=Price.from_str("47000.00"))
    report = order_report(order, account_id=ACCOUNT, ts_init=3)
    assert report["type"] == "OrderStatusReport" and report["client_order_id"] == "C1"
    assert report["order_side"] == "BUY" and report["order_status"] == "ACCEPTED" and report["price"] == "47000.00"


def _multi_currency_state():
    from nautilus_trader.core import UUID4
    from nautilus_trader.model import AccountBalance, AccountState, AccountType, Currency, Money
    usd = Currency.from_str("USD")
    balance = AccountBalance(Money(1006710.02, usd), Money(2249.94, usd), Money(1004460.08, usd))
    return AccountState(ACCOUNT, AccountType.MARGIN, [balance], [], True, UUID4(), 1, 1, None)  # no base currency


def test_account_state_without_a_base_currency_never_carries_the_string_None():
    from nautilus_trader.model import AccountState
    from leafquant_monitor.log.reports import account_state_dict

    event = _multi_currency_state()
    assert AccountState.to_dict(event)["base_currency"] == "None"  # what Nautilus renders for the absent currency
    state = account_state_dict(event)
    assert "base_currency" not in state and state["balances"][0]["currency"] == "USD"


def test_the_session_close_currency_is_the_real_balance_currency_not_the_string_None():
    from leafquant_monitor.strategy import _close_scalars_of

    scalars, clock = _close_scalars_of(_multi_currency_state())
    assert scalars["ccy"] == "USD" and scalars["equity"] == "1006710.02" and clock == 1
