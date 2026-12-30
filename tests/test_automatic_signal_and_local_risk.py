"""End-to-end acceptance tests for automatic signals (A) and account local risk (B)."""
from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
import json
from pathlib import Path
from types import SimpleNamespace as NS

import pandas as pd
import pytest

from leafquant_monitor.log import Decoder, render_record
from leafquant_monitor.log.conformance import check
from tradelearn import engine as bt
from tradelearn.backtest.models import Order
from tradelearn.core.config import load_config
from tradelearn.core.errors import ConfigurationError
from tradelearn.core.local_risk import Exposure, OrderRisk, RiskLimits
from tradelearn.lite import Backtest, Strategy as LiteStrategy


def _ns(iso_utc: str) -> int:
    dt = datetime.fromisoformat(iso_utc.replace("Z", "+00:00"))
    return int(dt.timestamp() * 1_000_000_000)


class _QuotePandasData(bt.feeds.PandasData):
    lines = ("bid", "ask", "price_increment")


def _ohlcv_with_quotes(periods: int = 8, start: str = "2026-12-26T14:55:00Z") -> pd.DataFrame:
    idx = pd.date_range(start, periods=periods, freq="1h", tz="UTC")
    closes = [100.0 + i for i in range(periods)]
    return pd.DataFrame(
        {
            "open": closes,
            "high": [c + 1.0 for c in closes],
            "low": [c - 1.0 for c in closes],
            "close": closes,
            "volume": [10.0] * periods,
            "bid": [c - 0.05 for c in closes],
            "ask": [c + 0.05 for c in closes],
            "price_increment": [0.01] * periods,
        },
        index=idx,
    )


def _read_backtest_records(log_root: Path) -> list:
    files = sorted(log_root.glob("**/segments/*.log"))
    assert files, f"no log segments under {log_root}"
    lines = []
    for path in files:
        lines.extend(line for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
    failures = check(lines, require_account=False, require_delays=False)
    assert failures == [], failures
    decoder = Decoder()
    return [decoder.feed(line) for line in lines]


def test_config_and_setrisk_single_layer_merge_and_validation(tmp_path):
    cfg_dir = tmp_path / ".tradelearn"
    cfg_dir.mkdir()
    (cfg_dir / "config.yaml").write_text(
        "risk:\n"
        "  max_position: 3\n"
        "  max_daily_loss: 200\n"
        "  max_order_rate: '5/s'\n",
        encoding="utf-8",
    )
    loaded = load_config(project_dir=tmp_path, include_user=False)
    assert loaded.risk == RiskLimits(
        max_position=Decimal("3"),
        max_daily_loss=Decimal("200"),
        max_order_rate="5/s",
    )

    cerebro = bt.Cerebro()
    cerebro.broker.setrisk(max_position=5, max_daily_loss=None, max_notional_per_order=5000)
    cerebro.broker._load_risk_limits(tmp_path)
    assert cerebro.broker._risk_limits == RiskLimits(
        max_position=Decimal("5"),
        max_daily_loss=None,
        max_order_rate="5/s",
        max_notional_per_order=Decimal("5000"),
    )
    assert cerebro.broker._risk_limits.native_options(["BTCUSD.MT5"]) == {
        "max_order_submit_rate": "5/00:00:01",
        "max_notional_per_order": {"BTCUSD.MT5": "5000"},
    }

    for bad in (
        {"max_position": {"BTCUSD": 1}},
        {"max_position": True},
        {"max_position": -1},
        {"max_orders_per_day": 1.5},
        {"max_order_rate": "0/s"},
        {"max_order_rate": "5/m"},
        {"max_notional_per_order": 0},
    ):
        with pytest.raises((ValueError, TypeError)):
            RiskLimits(**bad)

    (cfg_dir / "config.yaml").write_text("risk:\n  native: {}\n", encoding="utf-8")
    with pytest.raises(ConfigurationError, match="Invalid risk"):
        load_config(project_dir=tmp_path, include_user=False)


def test_order_risk_reducing_mode_tokyo_midnight_recovery_and_oversized_reduction():
    risk = OrderRisk(RiskLimits(max_position=2, max_daily_loss=100, max_orders_per_day=5))
    day1 = _ns("2026-12-26T14:00:00Z")  # 23:00 JST on 2026-12-26
    day1_later = _ns("2026-12-26T14:30:00Z")  # 23:30 JST on 2026-12-26
    day2 = _ns("2026-12-26T15:05:00Z")  # 00:05 JST on 2026-12-27

    # 1. Normal opening passes with configured limits in reason (no unconfigured "不限" noise).
    res1 = risk.check(
        now_ns=day1, instrument="BTCUSD.MT5", delta=Decimal("1"),
        exposures={"BTCUSD.MT5": Exposure(Decimal("0"))}, equity=Decimal("1000"),
        quote_age_ms=None, spread_ticks=None,
    )
    assert res1.passed is True and res1.transition is None
    assert "持仓 1 / 2" in res1.reason and "日内亏损 0 / 100" in res1.reason
    assert "不限" not in res1.reason
    risk.reserve_order()

    # 2. Loss hits 100 -> enters reducing mode, emits ('engaged', '只减仓'), blocks new buy.
    res2 = risk.check(
        now_ns=day1_later, instrument="BTCUSD.MT5", delta=Decimal("1"),
        exposures={"BTCUSD.MT5": Exposure(Decimal("1"))}, equity=Decimal("900"),
        quote_age_ms=None, spread_ticks=None,
    )
    assert res2.passed is False and res2.blocked == "日内亏损"
    assert res2.transition == ("engaged", "只减仓")
    assert "日内亏损 100 / 100" in res2.reason

    # 3. Same-day equity recovery does NOT unlock reducing mode; opening still blocked.
    res3 = risk.check(
        now_ns=day1_later + 1_000_000_000, instrument="BTCUSD.MT5", delta=Decimal("1"),
        exposures={"BTCUSD.MT5": Exposure(Decimal("1"))}, equity=Decimal("1050"),
        quote_age_ms=None, spread_ticks=None,
    )
    assert res3.passed is False and res3.blocked == "日内亏损" and res3.transition is None

    # 4. Reduction order IS allowed even when reducing AND even if held position exceeds max_position!
    res4 = risk.check(
        now_ns=day1_later + 2_000_000_000, instrument="BTCUSD.MT5", delta=Decimal("-1"),
        exposures={"BTCUSD.MT5": Exposure(Decimal("5"))}, equity=Decimal("900"),
        quote_age_ms=None, spread_ticks=None,
    )
    assert res4.passed is True

    # 5. Next Tokyo day (>= 00:00 JST) unlocks reducing mode and emits ('released', '正常').
    res5 = risk.check(
        now_ns=day2, instrument="BTCUSD.MT5", delta=Decimal("1"),
        exposures={"BTCUSD.MT5": Exposure(Decimal("0"))}, equity=Decimal("900"),
        quote_age_ms=None, spread_ticks=None,
    )
    assert res5.passed is True and res5.transition == ("released", "正常")


def test_engine_all_entry_methods_bracket_and_backtest_risk_logs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    df = _ohlcv_with_quotes(periods=10, start="2026-12-26T12:00:00Z")

    class AllEntries(bt.Strategy):
        def next(self):
            i = len(self)
            if i == 1:
                self.buy(size=1)
                self.sell(size=0.5)  # two orders in one callback
            elif i == 2:
                self.order_target_size(target=2)
            elif i == 3:
                self.order_target_size(target=2)  # no-op: no signal
            elif i == 4:
                self.order_target_percent(target=0.04)
            elif i == 5:
                self.close()
            elif i == 6:
                self.buy_bracket(
                    size=1, price=self.data.close[0], exectype=bt.Order.Limit,
                    stopprice=self.data.close[0] - 5, limitprice=self.data.close[0] + 5,
                )

    cerebro = bt.Cerebro()
    cerebro.broker.setcash(10_000)
    cerebro.broker.setrisk(max_position=5, quote_max_age_ms=500, max_spread_ticks=20)
    cerebro.adddata(_QuotePandasData(dataname=df, name="BTCUSD.MT5"))
    cerebro.addstrategy(AllEntries)
    cerebro.run()

    records = _read_backtest_records(tmp_path / ".tradelearn" / "logs" / "backtest")
    signals = [r for r in records if r.kind == "signal"]
    risk_checks = [r for r in records if r.kind == "risk_check"]
    intents = [r for r in records if r.kind == "order_intent"]

    # 2 (bar 1) + 1 (bar 2) + 0 (bar 3 no-op) + 1 (bar 4) + 1 (bar 5 close) + 1 (bar 6 bracket main only) = 6 signals!
    assert len(signals) == 6
    # Bracket has 3 orders (main + stop + limit), so 5 + 3 = 8 intents and 8 passed risk_checks.
    assert len(intents) == 8
    assert len(risk_checks) == 8 and all(rc.payload["passed"] for rc in risk_checks)
    # Two orders in bar 1 share distinct trace_ids; bracket child legs share main's trace_id.
    assert signals[0].payload["trace_id"] != signals[1].payload["trace_id"]
    bracket_intents = intents[-3:]
    assert len({i.payload["trace_id"] for i in bracket_intents}) == 1
    # Rendered lines must omit internal trace_id / calculation_id / client_order_id on signal & risk_check.
    for sig in signals:
        rendered = render_record(sig)
        assert sig.payload["trace_id"] not in rendered.text
        assert sig.payload["client_order_id"] not in rendered.text
        assert "中间价" in rendered.text
    for rc in risk_checks:
        rendered = render_record(rc)
        assert rc.payload["risk_check_id"] not in rendered.text
        assert (rc.payload.get("trace_id") or "") not in rendered.text or not rc.payload.get("trace_id")
        assert "通过" in rendered.text and "持仓" in rendered.text


def test_backtest_signal_registers_and_applies_instrument_precisions(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    frame = _ohlcv_with_quotes()
    frame["bid"] -= 0.001
    frame["ask"] -= 0.001
    frame.attrs["instrument_metadata"] = {"price_precision": 2, "size_precision": 3}

    class SubmitOnce(bt.Strategy):
        def next(self):
            if len(self) == 1:
                self.buy(size=0.12345)

    cerebro = bt.Cerebro()
    cerebro.adddata(_QuotePandasData(dataname=frame, name="BTCUSD.MT5"))
    cerebro.addstrategy(SubmitOnce)
    cerebro.run()

    records = _read_backtest_records(tmp_path / ".tradelearn" / "logs" / "backtest")
    start = next(record for record in records if record.kind == "run_start")
    signal = next(record for record in records if record.kind == "signal")
    assert start.payload["instruments"] == [
        {"id": signal.payload["instrument_id"], "price_precision": 2, "size_precision": 3},
    ]
    assert signal.payload["mid_price"] == "100.00"
    assert signal.payload["target_position"] == "0.123"


def test_backtest_local_denial_and_native_order_denied_logs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    df = _ohlcv_with_quotes(periods=6, start="2026-12-26T12:00:00Z")

    class DeniedStrategy(bt.Strategy):
        def next(self):
            i = len(self)
            if i == 1:
                self.buy(size=1)   # notional ~100 <= 150 -> passes
            elif i == 2:
                self.buy(size=2)   # notional ~202 > 150 -> Nautilus-mapped OrderDenied
            elif i == 3:
                self.buy(size=10)  # size > max_position=4 -> TradeLearn local rejection

    cerebro = bt.Cerebro()
    cerebro.broker.setcash(10_000)
    cerebro.broker.setrisk(max_position=4, max_notional_per_order=150)
    cerebro.adddata(bt.feeds.PandasData(dataname=df, name="BTCUSD.MT5"))
    cerebro.addstrategy(DeniedStrategy)
    cerebro.run()

    records = _read_backtest_records(tmp_path / ".tradelearn" / "logs" / "backtest")
    signals = [r for r in records if r.kind == "signal"]
    risk_checks = [r for r in records if r.kind == "risk_check"]
    intents = [r for r in records if r.kind == "order_intent"]
    denied = [r for r in records if r.kind == "order_denied"]

    assert len(signals) == 2
    assert len(intents) == 2  # locally rejected order 3 writes NO order_intent!
    assert len(risk_checks) == 3
    assert [rc.payload["passed"] for rc in risk_checks] == [True, True, False]
    assert "持仓" in risk_checks[2].payload["reason"]
    assert len(denied) == 1
    assert render_record(denied[0]).stage == "订单拒绝(本地)"


def test_lite_target_weights_and_close_all_signals(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    df = _ohlcv_with_quotes(periods=5, start="2026-12-26T12:00:00Z")

    class LiteTarget(LiteStrategy):
        def next(self):
            i = len(self)
            if i == 1:
                self.target_weights({"Asset": 0.5})
            elif i == 2:
                self.close_all()

    Backtest(df, LiteTarget, cash=10_000).run()
    records = _read_backtest_records(tmp_path / ".tradelearn" / "logs" / "backtest")
    signals = [r for r in records if r.kind == "signal"]
    assert len(signals) == 2
    assert signals[0].payload["side"] == "BUY"
    assert signals[1].payload["side"] == "SELL"
    assert Decimal(signals[1].payload["target_position"]) == Decimal("0")


def test_ohlcv_only_rejects_when_quote_limits_configured(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    df = _ohlcv_with_quotes(periods=4, start="2026-12-26T12:00:00Z")[["open", "high", "low", "close", "volume"]]

    class BuyOnce(bt.Strategy):
        def next(self):
            if len(self) == 1:
                self.buy(size=1)

    cerebro = bt.Cerebro()
    cerebro.broker.setcash(10_000)
    cerebro.broker.setrisk(quote_max_age_ms=500)
    cerebro.adddata(bt.feeds.PandasData(dataname=df, name="BTCUSD.MT5"))
    cerebro.addstrategy(BuyOnce)
    cerebro.run()

    records = _read_backtest_records(tmp_path / ".tradelearn" / "logs" / "backtest")
    assert [r.kind for r in records if r.kind in ("signal", "risk_check", "order_intent")] == ["risk_check"]
    rc = next(r for r in records if r.kind == "risk_check")
    assert rc.payload["passed"] is False and "报价毫秒" in rc.payload["reason"]


def test_nautilus_live_replay_parity_risk_check_order_denied_and_reducing(tmp_path):
    pytest.importorskip("nautilus_trader")
    pytest.importorskip("tradelearn._rust")
    import asyncio
    from nautilus_trader.backtest import BacktestEngine, BacktestEngineConfig
    from nautilus_trader.config import RiskEngineConfig
    from nautilus_trader.execution import FixedFeeModel
    from nautilus_trader.model import (
        AccountType, Bar, BarType, Currency, Money, OmsType, QuoteTick,
    )
    from nautilus_trader.testkit.providers import TestInstrumentProvider
    from tests.unit.engine.test_nautilus_store import store

    instrument = TestInstrumentProvider.btcusdt_binance()
    bar_type = BarType.from_str("BTCUSDT.BINANCE-1-MINUTE-LAST-EXTERNAL")
    t1 = _ns("2026-12-26T14:58:00Z")  # 23:58 JST
    t2 = _ns("2026-12-26T14:59:00Z")  # 23:59 JST
    t3 = _ns("2026-12-26T15:01:00Z")  # 00:01 JST next Tokyo day

    native = BacktestEngine(BacktestEngineConfig(
        bypass_logging=True,
        run_analysis=False,
        risk_engine=RiskEngineConfig(
            max_order_submit_rate="100/00:00:01",
            max_notional_per_order={str(instrument.id): "35"},
        ),
    ))
    native.add_venue(
        instrument.id.venue, OmsType.NETTING, AccountType.MARGIN,
        [Money(10000, Currency.from_str("USDT"))],
        base_currency=Currency.from_str("USDT"),
        fee_model=FixedFeeModel(Money(0, Currency.from_str("USDT"))),
        use_market_order_acks=True,
    )
    native.add_instrument(instrument)
    steps = [
        [
            QuoteTick(instrument.id, instrument.make_price(10.0), instrument.make_price(10.02),
                      instrument.make_qty(1), instrument.make_qty(1), t1, t1),
            Bar(bar_type, *[instrument.make_price(10.0)] * 4, instrument.make_qty(10), t1, t1),
        ],
        [
            QuoteTick(instrument.id, instrument.make_price(10.0), instrument.make_price(10.02),
                      instrument.make_qty(1), instrument.make_qty(1), t2, t2),
            Bar(bar_type, *[instrument.make_price(10.0)] * 4, instrument.make_qty(10), t2, t2),
        ],
        [
            QuoteTick(instrument.id, instrument.make_price(10.0), instrument.make_price(10.02),
                      instrument.make_qty(1), instrument.make_qty(1), t3, t3),
            Bar(bar_type, *[instrument.make_price(10.0)] * 4, instrument.make_qty(10), t3, t3),
        ],
    ]

    class LiveParityStrategy(bt.Strategy):
        def next(self):
            i = len(self)
            if i == 1:
                self.buy(size=1.0)   # notional ~10 <= 35 -> fills
            elif i == 2:
                self.buy(size=6.0)   # local max_position=5 rejects before Nautilus (1+6=7 > 5)
                self.buy(size=4.0)   # local passes (1+4=5 <= 5), Nautilus max_notional=35 denies -> OrderDenied!
            elif i == 3:
                self.close()

    a = store(tmp_path)
    engine = bt.Cerebro(stdstats=False)
    engine.setbroker(a.getbroker())
    engine.broker.setrisk(max_position=5, quote_max_age_ms=1000, max_spread_ticks=5)
    engine.adddata(a.getdata(bar_type))
    engine.addstrategy(LiveParityStrategy)

    class ReplayNode:
        def add_exec_algorithm(self, algorithm):
            native.add_exec_algorithm(algorithm)

        def add_strategy(self, actor):
            self.actor = actor
            native.add_strategy(actor)

        def handle(self):
            return NS(stop=lambda: None)

        async def run_async(self):
            for chunk in steps:
                native.clear_data()
                native.add_data(chunk)
                native.run(streaming=True)
                while self.actor._tasks:
                    await asyncio.gather(*tuple(self.actor._tasks))
            native.end()

        def dispose(self):
            nonlocal native
            self.actor = None
            native.dispose()
            native = None

    a._build_node = ReplayNode
    engine.run(monitor={"strategy_id": "LiveParityStrategy-1"})

    records = _read_backtest_records(a.state_path / "logs")
    risk_checks = [r for r in records if r.kind == "risk_check"]
    signals = [r for r in records if r.kind == "signal"]
    intents = [r for r in records if r.kind == "order_intent"]
    denied = [r for r in records if r.kind == "order_denied"]
    calcs = [r for r in records if r.kind == "calculation"]

    # 4 submitted orders total: bar1 buy(1), bar2 buy(6) [local reject], bar2 buy(4) [native deny], bar3 close
    assert [rc.payload["passed"] for rc in risk_checks] == [True, False, True, True]
    assert "持仓" in risk_checks[1].payload["reason"]
    assert len(signals) == 3
    assert len(intents) == 3  # bar2 buy(6) rejected locally wrote NO order_intent!
    assert len(denied) == 1
    assert render_record(denied[0]).stage == "订单拒绝(本地)"
    assert any(len(c.payload.get("trace_ids", [])) >= 1 for c in calcs)


def test_backtest_and_nautilus_daily_loss_reducing_and_tokyo_reset_parity(tmp_path):
    pytest.importorskip("nautilus_trader")
    pytest.importorskip("tradelearn._rust")
    import asyncio
    import os
    from nautilus_trader.backtest import BacktestEngine, BacktestEngineConfig
    from nautilus_trader.execution import FixedFeeModel
    from nautilus_trader.model import (
        AccountType, Bar, BarType, Currency, Money, OmsType, QuoteTick,
    )
    from nautilus_trader.testkit.providers import TestInstrumentProvider
    from tests.unit.engine.test_nautilus_store import store

    t1 = _ns("2026-12-26T14:57:00Z")  # 23:57 JST day 1: buy 1 @ 100
    t2 = _ns("2026-12-26T14:58:00Z")  # 23:58 JST day 1: price drops to 80 (loss=20 >= 15 -> reducing!)
    t3 = _ns("2026-12-26T14:59:00Z")  # 23:59 JST day 1: try buy (rejected), then close (allowed!)
    t4 = _ns("2026-12-27T00:01:00+09:00")  # 00:01 JST day 2: recovery -> buy allowed!
    t5 = _ns("2026-12-27T00:02:00+09:00")  # tail bar so bar 4 is not suppressed as terminal

    instrument = TestInstrumentProvider.btcusdt_binance()
    bar_type = BarType.from_str("BTCUSDT.BINANCE-1-MINUTE-LAST-EXTERNAL")
    native = BacktestEngine(BacktestEngineConfig(bypass_logging=True, run_analysis=False))
    native.add_venue(
        instrument.id.venue, OmsType.NETTING, AccountType.MARGIN,
        [Money(1000, Currency.from_str("USDT"))],
        base_currency=Currency.from_str("USDT"),
        fee_model=FixedFeeModel(Money(0, Currency.from_str("USDT"))),
        use_market_order_acks=True,
    )
    native.add_instrument(instrument)
    prices = [(t1, 100.0), (t2, 80.0), (t3, 80.0), (t4, 80.0), (t5, 80.0)]
    steps = [
        [
            QuoteTick(instrument.id, instrument.make_price(px), instrument.make_price(px + 0.02),
                      instrument.make_qty(10), instrument.make_qty(10), ts, ts),
            Bar(bar_type, *[instrument.make_price(px)] * 4, instrument.make_qty(10), ts, ts),
        ]
        for ts, px in prices
    ]

    class DailyLossStrategy(bt.Strategy):
        def next(self):
            i = len(self)
            if i == 1:
                self.buy(size=2.0)   # 23:57 JST day 1: open 2 @ 100
            elif i == 2:
                self.sell(size=1.0)  # 23:58 JST day 1: close 1 @ 80 -> realized loss = 20 >= 15
            elif i == 3:
                self.buy(size=1.0)   # 23:59 JST day 1: reducing mode -> open rejected!
                self.close()         # 23:59 JST day 1: reducing mode -> close 1 allowed!
            elif i == 4:
                self.buy(size=1.0)   # 00:01 JST day 2: Tokyo midnight reset -> allowed!

    s = store(tmp_path / "na", account_provider="native")
    na_engine = bt.Cerebro(stdstats=False)
    na_engine.setbroker(s.getbroker())
    na_engine.broker.setrisk(max_daily_loss=15)
    na_engine.adddata(s.getdata(bar_type))
    na_engine.addstrategy(DailyLossStrategy)

    class ReplayNode:
        def add_exec_algorithm(self, algorithm):
            native.add_exec_algorithm(algorithm)

        def add_strategy(self, actor):
            self.actor = actor
            native.add_strategy(actor)

        def handle(self):
            return NS(stop=lambda: None)

        async def run_async(self):
            for chunk in steps:
                native.clear_data()
                native.add_data(chunk)
                native.run(streaming=True)
                while self.actor._tasks:
                    await asyncio.gather(*tuple(self.actor._tasks))
            native.end()

        def dispose(self):
            nonlocal native
            self.actor = None
            native.dispose()
            native = None

    s._build_node = ReplayNode
    na_engine.run(monitor={"strategy_id": "DailyLossParity-1"})
    na_records = _read_backtest_records(s.state_path / "logs")

    sim_dir = tmp_path / "sim"
    sim_dir.mkdir()
    df = pd.DataFrame(
        {
            "open": [px for _, px in prices],
            "high": [px for _, px in prices],
            "low": [px for _, px in prices],
            "close": [px for _, px in prices],
            "volume": [10.0] * len(prices),
        },
        index=pd.to_datetime([ts for ts, _ in prices], unit="ns", utc=True),
    )
    sim_engine = bt.Cerebro()
    sim_engine.broker.setcash(1000.0)
    sim_engine.broker.set_coc(True)
    sim_engine.broker.setrisk(max_daily_loss=15)
    sim_engine.adddata(bt.feeds.PandasData(dataname=df, name="BTCUSDT.BINANCE"))
    sim_engine.addstrategy(DailyLossStrategy)
    orig_cwd = Path.cwd()
    os.chdir(sim_dir)
    try:
        sim_engine.run()
    finally:
        os.chdir(orig_cwd)
    sim_records = _read_backtest_records(sim_dir / ".tradelearn" / "logs" / "backtest")

    for recs in (na_records, sim_records):
        checks = [r for r in recs if r.kind == "risk_check"]
        assert [c.payload["passed"] for c in checks] == [True, True, False, True, True]
        risk_lc = [r for r in recs if r.kind == "lifecycle" and r.payload.get("phase") == "risk_state"]
        assert [(r.payload.get("state"), r.payload.get("reason")) for r in risk_lc] == [
            ("engaged", "只减仓"),
            ("released", "正常"),
        ]


def test_store_rejects_setrisk_with_monitor_false_or_conflicting_native_risk(tmp_path):
    pytest.importorskip("nautilus_trader")
    from nautilus_trader.adapters.binance import (
        BinanceDataClientConfig, BinanceDataClientFactory, BinanceEnvironment,
        BinanceExecutionClientConfig, BinanceExecutionClientFactory,
    )
    from nautilus_trader.common import Environment, LoggerConfig
    from nautilus_trader.live import LiveNodeConfig, LiveRiskEngineConfig
    from nautilus_trader.model import AccountId, TraderId
    from tradelearn.engine.stores import NautilusStore

    config = LiveNodeConfig(
        trader_id=TraderId("TL-001"), environment=Environment.SANDBOX,
        logging=LoggerConfig(bypass_logging=True),
        risk_engine=LiveRiskEngineConfig(max_order_submit_rate="20/00:00:01"),
        data_clients={"BINANCE": BinanceDataClientConfig(environment=BinanceEnvironment.TESTNET)},
        exec_clients={"BINANCE": BinanceExecutionClientConfig(
            account_id=AccountId("BINANCE-001"), environment=BinanceEnvironment.TESTNET)},
    )
    s = NautilusStore(
        config,
        data_factories={"BINANCE": BinanceDataClientFactory()},
        exec_factories={"BINANCE": BinanceExecutionClientFactory()},
        state_dir=tmp_path,
    )
    engine = bt.Cerebro()
    engine.setbroker(s.getbroker())
    engine.broker.setrisk(max_order_rate="5/s")
    engine.adddata(s.getdata("BTCUSDT.BINANCE-1-MINUTE-LAST-EXTERNAL"))
    engine.addstrategy(bt.Strategy)
    with pytest.raises(ValueError, match="monitor=False|local order log"):
        engine.run(monitor=False)

    s2 = NautilusStore(
        config,
        data_factories={"BINANCE": BinanceDataClientFactory()},
        exec_factories={"BINANCE": BinanceExecutionClientFactory()},
        state_dir=tmp_path / "s2",
    )
    engine2 = bt.Cerebro()
    engine2.setbroker(s2.getbroker())
    engine2.broker.setrisk(max_order_rate="5/s")
    engine2.adddata(s2.getdata("BTCUSDT.BINANCE-1-MINUTE-LAST-EXTERNAL"))
    engine2.addstrategy(bt.Strategy)
    s2._engine = engine2
    with pytest.raises(ValueError, match="conflicts"):
        s2._node_builder("TradeLearn")


@pytest.mark.parametrize("limits_configured", [False, True])
def test_live_requires_risk_gateway_and_logger_at_startup(limits_configured):
    from tradelearn.backtest.event_runtime import StrategyRuntime
    from tradelearn_runtime.broker import NautilusBroker
    from tradelearn_runtime.risk_inputs import REQUIRED_RISK_GATEWAY_METHODS, RiskGateway

    class IncompleteGateway:
        def lookup_order(self, oid):
            return None

    broker = NautilusBroker(IncompleteGateway())
    if limits_configured:
        broker.setrisk(max_position=2)
    broker._monitoring = True
    owner = bt.Strategy()
    owner.monitor_logger = object()
    with pytest.raises(RuntimeError) as exc:
        broker._validate_risk_startup(owner)
    for required_method in REQUIRED_RISK_GATEWAY_METHODS:
        assert required_method in str(exc.value)

    class CompleteGateway(RiskGateway):
        def native_now_ns(self) -> int:
            return 1

        def _risk_quote(self, symbol):
            return None

        def _risk_account(self) -> dict:
            return {}

        def _risk_exposures(self, currency) -> dict:
            return {}

        def _risk_preflight(self, request):
            return None

        def _risk_rejected(self) -> None:
            return None

    broker2 = NautilusBroker(CompleteGateway())
    if limits_configured:
        broker2.setrisk(max_position=2)
    broker2._monitoring = True
    runtime = StrategyRuntime(bt.Strategy, feeds={"BTC": "bar"}, broker=broker2)
    with pytest.raises(RuntimeError, match="monitor_logger"):
        runtime.start()


def test_risk_check_record_carries_the_instrument_of_the_order():
    from types import SimpleNamespace as NS
    from tradelearn.core.local_risk import record_risk
    seen = []
    logger = NS(log_lifecycle=lambda *a, **k: None, risk_check=lambda **k: seen.append(k))
    result = NS(transition=None, passed=False, reason="max_order_notional", blocked="max_notional_per_order", checks=[])
    record_risk(logger, result, "C1", instrument_id="ALLE=STK.SMART", trace_id="t", now_ns=1)
    record_risk(logger, result, "C2", trace_id="t", now_ns=2)          # callers without an instrument stay valid
    assert seen[0]["fields"]["instrument_id"] == "ALLE=STK.SMART" and seen[0]["fields"]["client_order_id"] == "C1"
    assert "instrument_id" not in seen[1]["fields"]
