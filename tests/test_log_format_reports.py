from types import SimpleNamespace as NS

import pytest

pytest.importorskip("nautilus_trader")

from nautilus_trader.model import (AccountId, ClientOrderId, InstrumentId, OrderSide, OrderStatus, OrderType, PositionId,
                                   PositionSide, Price, Quantity, TimeInForce, VenueOrderId)

from leafquant_monitor.log import reports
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


def _close_scalars_of(event, tmp_path):
    from leafquant_monitor.strategy import TradeLogStrategy
    from tests.test_log_format_logger import _cache, _logger

    logger, _ = _logger(tmp_path, source="IBKR", account_id=str(ACCOUNT))
    try:
        return TradeLogStrategy._close_account_scalars(NS(logger=logger, _monitor_cache=_cache(event)))
    finally:
        logger.close()


def test_the_session_close_currency_is_the_real_balance_currency_not_the_string_None(tmp_path):
    scalars, clock = _close_scalars_of(_multi_currency_state(), tmp_path)
    assert scalars["ccy"] == "USD" and scalars["equity"] == "1006710.02" and clock == 1


def test_close_uses_the_base_amount_and_currency_from_the_same_native_row(tmp_path):
    from nautilus_trader.core import UUID4
    from nautilus_trader.model import AccountBalance, AccountState, AccountType, Currency, Money

    eur, usd = Currency.from_str("EUR"), Currency.from_str("USD")
    balances = [AccountBalance(Money(200, eur), Money(50, eur), Money(150, eur)),
                AccountBalance(Money(1000, usd), Money(100, usd), Money(900, usd))]
    event = AccountState(ACCOUNT, AccountType.MARGIN, balances, [], True, UUID4(), 1, 1, usd)
    assert _close_scalars_of(event, tmp_path) == (dict(equity="1000.00", margin_used="100.00", available_margin="900.00", ccy="USD"), 1)
    event = AccountState(ACCOUNT, AccountType.MARGIN, balances, [], True, UUID4(), 1, 1, None)
    assert _close_scalars_of(event, tmp_path) is None


def test_one_unvalued_position_does_not_erase_the_individually_valued_position():
    from decimal import Decimal
    from leafquant_monitor.log.reports import open_price_valuation

    value = NS(currency=NS(code="USD"), as_decimal=lambda: Decimal("200"))
    instrument = NS(make_price=lambda price: price, notional_value=lambda qty, price: value)
    cache = NS(instrument=lambda name: instrument if name == "AAPL.NASDAQ" else None, price=lambda name, kind: None)
    positions = [NS(instrument_id=name, quantity=2, avg_px_open=100, id=key)
                 for name, key in [("AAPL.NASDAQ", "p1"), ("MSFT.NASDAQ", "p2")]]
    result = open_price_valuation(cache, positions, observed_ns=7)
    assert "gross_exposure" not in result
    assert result["positions"] == {"AAPL.NASDAQ": dict(
        market_value="200", valuation=dict(method="open_price", ccy="USD", ts=7), avg_price="100", position_id="p1")}


def _partly_filled_order(avg_px):
    from types import SimpleNamespace as NS
    from nautilus_trader.model import ClientOrderId, InstrumentId, OrderSide, OrderStatus, OrderType, Price, Quantity, TimeInForce, VenueOrderId
    return NS(instrument_id=InstrumentId.from_str("BXP.SMART"), venue_order_id=VenueOrderId("V1"), side=OrderSide.BUY,
              order_type=OrderType.LIMIT, time_in_force=TimeInForce.DAY, status=OrderStatus.PARTIALLY_FILLED,
              quantity=Quantity.from_str("245"), filled_qty=Quantity.from_str("100"), ts_accepted=1, ts_init=1, ts_last=2,
              client_order_id=ClientOrderId("O-1"), price=Price.from_str("63.98"), trigger_price=None, avg_px=avg_px)


@pytest.mark.parametrize("avg_px", [63.98, 63.97])
def test_order_report_of_a_partly_filled_open_order_is_json_serialisable(avg_px):
    import json

    report = order_report(_partly_filled_order(avg_px), account_id=ACCOUNT, ts_init=3)
    json.dumps(report, allow_nan=False)  # a Decimal avg_px used to drop the whole account_snapshot of that moment
    assert report["avg_px"] == str(avg_px) and report["price"] == "63.98"


def test_each_position_carries_the_cache_mark_price_mid_else_last_and_none_when_unknown():
    from decimal import Decimal
    from nautilus_trader.model import PriceType
    from leafquant_monitor.log.reports import open_price_valuation

    value = NS(currency=NS(code="USD"), as_decimal=lambda: Decimal("200"))
    instrument = NS(make_price=lambda price: price, notional_value=lambda qty, price: value)
    marks = {("A.X", PriceType.MID): "101.5", ("B.X", PriceType.LAST): "55.25"}
    cache = NS(instrument=lambda name: instrument, price=lambda name, kind: marks.get((name, kind)))
    pnl = lambda price: NS(currency=NS(code="USD"), as_decimal=lambda: (Decimal(price) - 100) * 2)
    positions = [NS(instrument_id=name, quantity=2, avg_px_open=100, id=name, unrealized_pnl=pnl) for name in ("A.X", "B.X", "C.X")]
    got = open_price_valuation(cache, positions, observed_ns=7)["positions"]
    assert got["A.X"]["unrealized_pnl"] == "3.0" and got["B.X"]["unrealized_pnl"] == "-89.50" and "unrealized_pnl" not in got["C.X"]
    assert got["A.X"]["mark_price"] == "101.5" and got["B.X"]["mark_price"] == "55.25"
    assert "mark_price" not in got["C.X"]  # no mark: nothing written, never guessed


def test_start_up_seeds_the_fill_baseline_from_the_cache_realized_pnl_of_every_open_position():
    from decimal import Decimal
    from leafquant_monitor.strategy import TradeLogStrategy
    from leafquant_monitor.fill_detail import FillDetailDeriver
    money = NS(as_decimal=lambda: Decimal("12.5"), currency="USD")
    positions = [NS(id="P-1", realized_pnl=money), NS(id="P-2", realized_pnl=None)]
    host = NS(_monitor_cache=NS(positions_open=lambda: positions), _fill_details=None)
    host._fill_deriver = lambda: TradeLogStrategy._fill_deriver(host)
    TradeLogStrategy._seed_fill_baselines(host)
    assert host._fill_details._realized == {"P-1": (Decimal("12.5"), "USD")}   # no realized value: nothing seeded, nothing guessed


def test_outside_the_session_the_last_trade_is_the_mark_not_the_wide_mid():
    from decimal import Decimal
    from nautilus_trader.model import PriceType
    from leafquant_monitor.log.reports import open_price_valuation

    value = NS(currency=NS(code="USD"), as_decimal=lambda: Decimal("200"))
    instrument = NS(make_price=lambda price: price, notional_value=lambda qty, price: value)
    marks = {("A.X", PriceType.MID): "101.5", ("A.X", PriceType.LAST): "98.0", ("B.X", PriceType.MID): "50.0"}
    cache = NS(instrument=lambda name: instrument, price=lambda name, kind: marks.get((name, kind)))
    pnl = lambda price: NS(currency=NS(code="USD"), as_decimal=lambda: Decimal("0"))
    positions = [NS(instrument_id=name, quantity=2, avg_px_open=100, id=name, unrealized_pnl=pnl) for name in ("A.X", "B.X")]
    open_now = open_price_valuation(cache, positions, observed_ns=7)["positions"]
    closed = open_price_valuation(cache, positions, observed_ns=7, prefer_last=True)["positions"]
    assert open_now["A.X"]["mark_price"] == "101.5" and closed["A.X"]["mark_price"] == "98.0"
    assert closed["B.X"]["mark_price"] == "50.0"                                  # no last trade: the mid is still better than nothing


def test_session_is_open_follows_the_declared_exchange_calendar():
    from datetime import datetime, timezone
    from types import SimpleNamespace as NS
    from leafquant_monitor.strategy import TradeLogStrategy

    def open_at(moment):
        host = NS(_declared=lambda key: "XNYS")
        return TradeLogStrategy._session_is_open(host, int(moment.timestamp() * 1e9))
    assert open_at(datetime(2026, 12, 30, 15, 0, tzinfo=timezone.utc)) is True        # 10:00 ET, a trading Wednesday
    assert open_at(datetime(2026, 12, 30, 22, 0, tzinfo=timezone.utc)) is False       # 17:00 ET: closed
    assert TradeLogStrategy._session_is_open(NS(_declared=lambda key: None), 0) is True    # no calendar: mids stay


@pytest.mark.parametrize("calendar,morning,lunch,afternoon", [
    ("XTKS", (1, 0), (3, 0), (4, 0)),       # Tokyo lunch 11:30-12:30 JST = 02:30-03:30 UTC
    ("XHKG", (2, 0), (4, 30), (6, 0)),      # Hong Kong lunch 12:00-13:00 HKT = 04:00-05:00 UTC
])
def test_the_lunch_break_is_not_an_open_session(calendar, morning, lunch, afternoon):
    from datetime import datetime, timezone
    from types import SimpleNamespace as NS
    from leafquant_monitor.strategy import TradeLogStrategy

    def open_at(hour, minute):
        moment = datetime(2026, 12, 10, hour, minute, tzinfo=timezone.utc)
        return TradeLogStrategy._session_is_open(NS(_declared=lambda key: calendar), int(moment.timestamp() * 1e9))
    assert open_at(*morning) is True and open_at(*afternoon) is True
    assert open_at(*lunch) is False  # no continuous matching: the last trade marks, as after the close


IBKR = reports.account_info_keys("IBKR")


def test_venue_account_facts_are_read_only_where_the_adapter_names_them():
    state = NS(info={"AccruedCash": "100.55", "TotalCashValue": "52450.46"})
    facts = {"accrued_interest": "100.55", "cash_balance": "52450.46"}
    assert reports.account_info_facts(state, IBKR, ["USD", "USD"]) == (facts, False)
    assert reports.account_info_facts(NS(info={}), IBKR, ["USD"]) == ({}, False)
    assert reports.account_info_facts(NS(info={"AccruedCash": "n/a", "TotalCashValue": "NaN"}), IBKR, ["USD"]) == ({}, False)
    assert reports.account_info_facts(state, reports.account_info_keys("BYBIT"), ["USD"]) == ({}, False)
    assert reports.account_info_facts(state, reports.account_info_keys("UNKNOWN"), ["USD"]) == ({}, False)


def test_an_account_with_more_than_one_currency_gets_no_value_rather_than_the_last_one():
    state = NS(info={"AccruedCash": "7", "TotalCashValue": "9"})
    assert reports.account_info_facts(state, IBKR, ["USD", "HKD"]) == ({}, True)
    assert reports.account_info_facts(NS(info={}), IBKR, ["USD", "HKD"]) == ({}, False)  # nothing to withhold
