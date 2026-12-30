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


def test_missing_position_realized_pnl_or_currency_mismatch_is_unknown_not_crash():
    d = FillDetailDeriver()
    assert fill(d, "t1", "BUY", (D("1.25"), "USD")) is None
    opened = position(d, "opened", "LONG", None)
    assert opened["realized"] == dict(
        status="not_applicable", position_effect="OPEN", fee_gross_paid="1.25", fee_gross_rebate="0"
    )
    assert fill(d, "t2", "SELL", (D("-0.25"), "USD")) is None
    closed = position(d, "closed", "FLAT", None)
    assert closed["realized"] == dict(
        status="unknown", position_effect="CLOSE", fee_gross_paid="0", fee_gross_rebate="0.25"
    )
    d2 = FillDetailDeriver()
    fill(d2, "t3", "BUY", None)
    position(d2, "opened", "LONG", (D("0"), "USD"))
    fill(d2, "t4", "SELL", (D("0.50"), "EUR"))
    mismatch = position(d2, "closed", "FLAT", (D("10.00"), "EUR"))
    assert mismatch["realized"] == dict(
        status="unknown", position_effect="CLOSE", fee_gross_paid="0.50", fee_gross_rebate="0"
    )


def test_trade_log_strategy_emits_commission_and_fill_detail_without_swap_on_standard_nautilus_events(tmp_path):
    import json

    nautilus = pytest.importorskip("nautilus_trader.model")
    from nautilus_trader.backtest import BacktestEngine, BacktestEngineConfig
    from nautilus_trader.execution import FixedFeeModel
    from nautilus_trader.testkit.providers import TestInstrumentProvider
    from nautilus_trader.trading import StrategyConfig

    from leafquant_monitor.log import Decoder
    from leafquant_monitor.logger import MonitorSettings
    from leafquant_monitor.strategy import TradeLogStrategy
    from tests.log_recorder import Recorder
    from tests.windows_private_directory import make_private_test_directory

    make_private_test_directory(tmp_path)
    instrument = TestInstrumentProvider.btcusdt_binance()
    currency = instrument.quote_currency
    bars = nautilus.BarType.from_str(f"{instrument.id}-1-MINUTE-LAST-EXTERNAL")
    engine = BacktestEngine(BacktestEngineConfig(bypass_logging=True, run_analysis=False))
    engine.add_venue(
        instrument.id.venue, nautilus.OmsType.HEDGING, nautilus.AccountType.MARGIN,
        [nautilus.Money(100_000, currency)], fee_model=FixedFeeModel(nautilus.Money(1.5, currency)),
    )
    engine.add_instrument(instrument)
    base_ts = 1_792_886_400_000_000_000
    engine.add_data([
        nautilus.Bar(
            bars, instrument.make_price(px), instrument.make_price(px), instrument.make_price(px),
            instrument.make_price(px), instrument.make_qty(10), base_ts + i * 60_000_000_000,
            base_ts + i * 60_000_000_000,
        )
        for i, px in enumerate((10000, 10200, 10200))
    ])

    class RoundTripStrategy(TradeLogStrategy):
        def on_strategy_start(self):
            self.subscribe_bars(bars)
            self._step = 0

        def on_strategy_bar(self, bar):
            self._step += 1
            if self._step == 1:
                self.submit_order(self.order_factory.market(
                    instrument.id, nautilus.OrderSide.BUY, instrument.make_qty(0.1),
                ))
            elif self._step == 2:
                self.submit_order(self.order_factory.market(
                    instrument.id, nautilus.OrderSide.SELL, instrument.make_qty(0.1), reduce_only=True,
                ))

    recorder = Recorder()
    strategy = RoundTripStrategy(
        StrategyConfig(strategy_id=nautilus.StrategyId("S-1")),
        monitor=MonitorSettings(
            "BINANCE", "ic-mt5-test", "53177800", str(tmp_path),
            framework_strategy_id="S-1", framework_account_id="BINANCE-001",
        ),
        recorder=recorder,
    )
    try:
        engine.add_strategy(strategy)
        engine.run()
    finally:
        engine.dispose()

    decoder = Decoder()
    assert all("schema_version" not in row and "version" not in row for row in recorder.records)
    records = [decoder.feed(json.dumps(row)) for row in recorder.records]
    fills = [r for r in records if r.kind == "order_filled"]
    details = [r for r in records if r.kind == "fill_detail"]
    assert len(fills) == 2 and len(details) == 2
    assert [f.payload["commission"] for f in fills] == ["1.50000000 USDT", "1.50000000 USDT"]
    by_trade = {d.payload["trade_id"]: d.payload["realized"] for d in details}
    opened = by_trade[fills[0].payload["trade_id"]]
    closed = by_trade[fills[1].payload["trade_id"]]
    assert opened == {
        "status": "not_applicable", "position_effect": "OPEN",
        "fee_gross_paid": "1.50000000", "fee_gross_rebate": "0",
    }
    assert closed["status"] == "complete" and closed["position_effect"] == "CLOSE"
    assert D(closed["fee_gross_paid"]) == D("1.5") and D(closed["fee_gross_rebate"]) == D("0")
    assert D(closed["gross_realized_pnl"]) == D("20") and D(closed["amount"]) == D("18.5")
    assert closed["ccy"] == "USDT"
    # Known gap: Nautilus v2.0.0rc7 standard events have no swap field.
    assert "swap" not in opened and "swap" not in closed


def test_a_position_that_existed_at_start_gets_its_baseline_from_the_seed_so_the_first_sell_after_a_restart_is_known():
    d = FillDetailDeriver()
    d.seed("P-1", (D("12.00"), "USD"))                    # the cache's realized_pnl of the rebuilt position at start-up
    fill(d, "t1", "SELL", (D("0.50"), "USD"))
    sold = position(d, "changed", "LONG", (D("52.00"), "USD"))["realized"]
    assert sold["status"] == "complete" and sold["amount"] == "40.00" and sold["position_effect"] == "CLOSE"
    without = FillDetailDeriver()
    fill(without, "t1", "SELL", (D("0.50"), "USD"))
    assert position(without, "changed", "LONG", (D("52.00"), "USD"))["realized"]["status"] == "unknown"   # the old gap


def test_a_live_position_event_beats_the_seed():
    d = FillDetailDeriver()
    fill(d, "t1", "BUY", (D("1.00"), "USD"))
    position(d, "opened", "LONG", (D("-1.00"), "USD"))
    d.seed("P-1", (D("999.00"), "USD"))                   # a late seed never overwrites what events established
    fill(d, "t2", "SELL", (D("0.50"), "USD"))
    assert position(d, "changed", "LONG", (D("38.50"), "USD"))["realized"]["amount"] == "39.50"
