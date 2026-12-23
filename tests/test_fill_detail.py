from decimal import Decimal

import pytest

from leafquant_monitor.fill_detail import FillDetailDeriver

D = Decimal
KW = dict(trade_id="t", client_order_id="c", instrument_id="AAA.XNAS", position_id="P-1")


def fill(deriver, trade, side, commission, *, reconciliation=False):
    return deriver.on_fill(**{**KW, "trade_id": trade, "client_order_id": "c" + trade}, side=side,
                           commission=commission, reconciliation=reconciliation)


def position(deriver, kind, side, realized):
    return deriver.on_position(kind, position_id="P-1", position_side=side, realized=realized)


def test_open_reduce_close_follow_the_cumulative_net_realized_pnl_of_the_position():
    """Numbers from a real rc7 ``Position``: open -1.00, reduce 38.50, close 68.00 (commission already netted)."""
    d = FillDetailDeriver()
    assert fill(d, "t1", "BUY", (D("1.00"), "USD")) is None
    opened = position(d, "opened", "LONG", (D("-1.00"), "USD"))
    assert opened["trade_id"] == "t1" and opened["realized"] == dict(
        status="not_applicable", position_effect="OPEN", fee_gross_paid="1.00", fee_gross_rebate="0")
    fill(d, "t2", "SELL", (D("0.50"), "USD"))
    reduced = position(d, "changed", "LONG", (D("38.50"), "USD"))["realized"]
    assert reduced == dict(status="complete", position_effect="CLOSE", amount="39.50", ccy="USD",
                           gross_realized_pnl="40.00", fee_gross_paid="0.50", fee_gross_rebate="0")
    fill(d, "t3", "SELL", (D("0.50"), "USD"))
    closed = position(d, "closed", "FLAT", (D("68.00"), "USD"))["realized"]
    assert closed["amount"] == "29.50" and closed["gross_realized_pnl"] == "30.00" and closed["position_effect"] == "CLOSE"


def test_adding_to_a_position_is_open_and_either_event_order_gives_the_same_detail():
    d = FillDetailDeriver()
    fill(d, "t1", "BUY", None)
    position(d, "opened", "LONG", (D("0"), "USD"))
    assert position(d, "changed", "LONG", (D("0"), "USD")) is None  # the position event came first
    early = fill(d, "t2", "BUY", None)
    assert early["realized"]["position_effect"] == "OPEN" and early["realized"]["status"] == "not_applicable"
    assert "fee_gross_paid" not in early["realized"]


def test_unknown_history_and_reconciled_fills_are_not_guessed():
    d = FillDetailDeriver()  # started mid-position: no baseline
    fill(d, "t1", "SELL", (D("0.5"), "USD"))
    assert position(d, "closed", "FLAT", (D("10"), "USD"))["realized"]["status"] == "unknown"
    d = FillDetailDeriver()
    fill(d, "t2", "BUY", None)
    position(d, "opened", "LONG", (D("0"), "USD"))
    fill(d, "t3", "SELL", None, reconciliation=True)
    assert position(d, "closed", "FLAT", (D("5"), "USD"))["realized"]["status"] == "unknown"


def test_commission_in_another_currency_gives_no_gross_and_a_rebate_is_split_out():
    d = FillDetailDeriver()
    fill(d, "t1", "BUY", None)
    position(d, "opened", "LONG", (D("0"), "USD"))
    fill(d, "t2", "SELL", (D("-0.2"), "EUR"))
    realized = position(d, "closed", "FLAT", (D("3"), "USD"))["realized"]
    assert realized["amount"] == "3" and "gross_realized_pnl" not in realized
    assert realized["fee_gross_paid"] == "0" and realized["fee_gross_rebate"] == "0.2"


def test_a_fill_that_never_gets_its_position_event_is_reported_unknown_not_dropped():
    d = FillDetailDeriver()
    fill(d, "t1", "BUY", None)
    lost = fill(d, "t2", "BUY", None)
    assert lost["trade_id"] == "t1" and lost["realized"]["status"] == "unknown"


def test_matches_a_real_rc7_position():
    nautilus = pytest.importorskip("nautilus_trader.model")
    from nautilus_trader.core import UUID4
    m = nautilus
    usd = m.Currency.from_str("USD")
    iid = m.InstrumentId.from_str("AAA.XNAS")
    inst = m.Equity(iid, m.Symbol("AAA"), usd, 2, m.Price.from_str("0.01"), 0, 0)

    def native(side, qty, px, comm, tid, ts):
        return m.OrderFilled(m.TraderId("T-1"), m.StrategyId("S-1"), iid, m.ClientOrderId("C" + tid), m.VenueOrderId("V"),
                             m.AccountId("A-1"), m.TradeId(tid), side, m.OrderType.MARKET, m.Quantity.from_str(qty),
                             m.Price.from_str(px), usd, m.LiquiditySide.TAKER, UUID4(), ts, ts, False,
                             m.PositionId("P-1"), m.Money(float(comm), usd))
    position_ = m.Position(inst, native(m.OrderSide.BUY, "10", "100.00", "1.00", "t1", 1))
    d = FillDetailDeriver()
    pair = lambda v: (D(str(v.as_decimal())), str(v.currency))
    fill(d, "t1", "BUY", (D("1.00"), "USD"))
    position(d, "opened", "LONG", pair(position_.realized_pnl))
    for tid, qty, px, comm, kind in (("t2", "4", "110.00", "0.50", "changed"), ("t3", "6", "105.00", "0.50", "closed")):
        position_.apply(native(m.OrderSide.SELL, qty, px, comm, tid, 2))
        fill(d, tid, "SELL", (D(comm), "USD"))
        detail = position(d, kind, "LONG", pair(position_.realized_pnl))
        assert detail["realized"]["gross_realized_pnl"] == {"t2": "40.00", "t3": "30.00"}[tid]
