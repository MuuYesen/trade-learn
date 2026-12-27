"""Total-drawdown circuit breaker (`max_drawdown`) shares OrderRisk with daily loss."""
from __future__ import annotations

from datetime import datetime
from decimal import Decimal

import pytest

from tradelearn.core.config import load_config
from tradelearn.core.errors import ConfigurationError
from tradelearn.core.local_risk import Exposure, OrderRisk, RiskLimits


def _ns(iso_utc: str) -> int:
    return int(datetime.fromisoformat(iso_utc.replace("Z", "+00:00")).timestamp() * 1_000_000_000)


T0 = _ns("2026-12-26T01:00:00Z")
SEC = 1_000_000_000
D = Decimal


def _check(risk, equity, delta=1, position=0, now_ns=T0):
    return risk.check(
        now_ns=now_ns, instrument="X", delta=D(delta), exposures={"X": Exposure(D(position))},
        equity=None if equity is None else D(equity), quote_age_ms=None, spread_ticks=None,
    )


class MemoryStore:
    def __init__(self):
        self.state = None

    def read_risk_state(self):
        return self.state

    def write_risk_state(self, state):
        self.state = state


@pytest.mark.parametrize("value", [0, 1, 1.5, -0.1, "x", True])
def test_max_drawdown_must_be_a_fraction_between_zero_and_one(value):
    with pytest.raises(ValueError, match="max_drawdown"):
        RiskLimits(max_drawdown=value)


def test_max_drawdown_loads_from_project_config_and_setrisk(tmp_path):
    (tmp_path / ".tradelearn").mkdir()
    cfg = tmp_path / ".tradelearn" / "config.yaml"
    cfg.write_text("risk:\n  max_drawdown: 0.1\n", encoding="utf-8")
    assert load_config(project_dir=tmp_path, include_user=False).risk.max_drawdown == D("0.1")
    cfg.write_text("risk:\n  max_drawdown: 2\n", encoding="utf-8")
    with pytest.raises(ConfigurationError, match="Invalid risk"):
        load_config(project_dir=tmp_path, include_user=False)
    from tradelearn.backtest.broker import RustBroker
    broker = RustBroker.__new__(RustBroker)
    broker._risk_limits = RiskLimits()
    broker._risk_started = False
    broker.setrisk(max_drawdown=0.2)
    assert broker._risk_limits.max_drawdown == D("0.2")


def test_drawdown_from_peak_engages_reduce_only_and_reports_actual_and_limit():
    risk = OrderRisk(RiskLimits(max_drawdown=D("0.10")))
    assert _check(risk, 1000).passed
    result = _check(risk, 1200, now_ns=T0 + SEC)
    assert result.passed and result.transition is None
    assert ("总回撤", D(0), D("0.10")) in result.checks
    result = _check(risk, 1100, now_ns=T0 + 2 * SEC)  # 8.33% below the 1200 peak
    assert result.passed
    result = _check(risk, 1080, now_ns=T0 + 3 * SEC)  # exactly 10%
    assert not result.passed and result.blocked == "总回撤"
    assert result.transition == ("engaged", "总回撤熔断")
    assert "总回撤 0.1 / 0.1" in result.reason
    reduce = _check(risk, 1080, delta=-1, position=1, now_ns=T0 + 4 * SEC)
    assert reduce.passed and reduce.transition is None
    recovered = _check(risk, 1300, now_ns=T0 + 5 * SEC)  # equity recovery does not release
    assert not recovered.passed and recovered.blocked == "总回撤" and recovered.transition is None


def test_drawdown_breaker_survives_tokyo_midnight_and_daily_release_is_not_logged():
    risk = OrderRisk(RiskLimits(max_drawdown=D("0.10"), max_daily_loss=D("50")))
    _check(risk, 1000)
    first = _check(risk, 880, now_ns=T0 + SEC)
    assert first.transition == ("engaged", "总回撤熔断")
    next_day = _check(risk, 880, now_ns=T0 + 86400 * SEC)
    assert not next_day.passed and next_day.blocked == "总回撤" and next_day.transition is None


def test_daily_loss_engaged_first_then_drawdown_still_reports_its_own_transition():
    risk = OrderRisk(RiskLimits(max_drawdown=D("0.10"), max_daily_loss=D("50")))
    _check(risk, 1000)
    assert _check(risk, 940, now_ns=T0 + SEC).transition == ("engaged", "只减仓")
    assert _check(risk, 890, now_ns=T0 + 2 * SEC).transition == ("engaged", "总回撤熔断")
    released = _check(risk, 890, now_ns=T0 + 86400 * SEC)
    assert released.transition is None and not released.passed


def test_missing_equity_fails_closed_for_openings_and_keeps_peak():
    risk = OrderRisk(RiskLimits(max_drawdown=D("0.10")))
    _check(risk, 1000)
    assert _check(risk, None, now_ns=T0 + SEC).blocked == "总回撤"
    assert _check(risk, None, delta=-1, position=1, now_ns=T0 + 2 * SEC).passed
    assert risk.peak == D("1000")


def test_cash_flow_moves_the_peak_so_deposits_and_withdrawals_are_not_drawdown():
    risk = OrderRisk(RiskLimits(max_drawdown=D("0.10")))
    _check(risk, 1000)
    risk.add_cash_flow(D(-500))  # withdrawal: equity 1000 -> 500
    assert _check(risk, 500, now_ns=T0 + SEC).passed
    risk.add_cash_flow(D(500))  # deposit back
    assert _check(risk, 1000, now_ns=T0 + 2 * SEC).passed
    assert _check(risk, 899, now_ns=T0 + 3 * SEC).blocked == "总回撤"
    risk.add_cash_flow(D(-10_000))
    assert risk.peak == D(0)


def test_state_persists_peak_and_engaged_across_restart_and_reset_releases():
    store = MemoryStore()
    risk = OrderRisk(RiskLimits(max_drawdown=D("0.10")))
    risk.bind(store)
    _check(risk, 1000)
    assert _check(risk, 850, now_ns=T0 + 2 * SEC).transition == ("engaged", "总回撤熔断")
    restarted = OrderRisk(RiskLimits(max_drawdown=D("0.10")))
    restarted.bind(store)
    assert restarted.peak == D("1000") and restarted.dd_engaged
    blocked = _check(restarted, 900, now_ns=T0 + 3 * SEC)
    assert blocked.blocked == "总回撤" and blocked.transition is None
    assert restarted.reset_drawdown(D("900")) == ("released", "人工重置")
    assert restarted.peak == D("900") and not restarted.dd_engaged
    again = OrderRisk(RiskLimits(max_drawdown=D("0.10")))
    again.bind(store)
    assert again.peak == D("900") and not again.dd_engaged
    assert _check(again, 900, now_ns=T0 + 4 * SEC).passed


def test_peak_persistence_is_throttled_but_new_peak_survives_a_clean_second():
    store = MemoryStore()
    risk = OrderRisk(RiskLimits(max_drawdown=D("0.10")))
    risk.bind(store)
    _check(risk, 1000)
    writes = []
    original = store.write_risk_state
    store.write_risk_state = lambda state: (writes.append(state), original(state))
    for i in range(1, 50):
        _check(risk, 1000 + i, now_ns=T0 + i * SEC // 100)
    assert len(writes) <= 1
    _check(risk, 1100, now_ns=T0 + 2 * SEC)
    assert store.state[5] == "1100"


def test_reset_without_configured_limit_or_with_missing_equity_is_rejected():
    risk = OrderRisk(RiskLimits(max_drawdown=D("0.10")))
    with pytest.raises(ValueError, match="equity"):
        risk.reset_drawdown(None)
    with pytest.raises(ValueError, match="max_drawdown"):
        OrderRisk(RiskLimits()).reset_drawdown(D(1))


def _ohlcv(closes, start="2026-12-26T01:00:00Z"):
    import pandas as pd
    idx = pd.date_range(start, periods=len(closes), freq="1min", tz="UTC")
    return pd.DataFrame({"open": closes, "high": closes, "low": closes, "close": closes,
                         "volume": [10.0] * len(closes)}, index=idx)


def test_backtest_drawdown_breaker_blocks_openings_allows_reduction_and_resets(
    tmp_path, monkeypatch,
):
    from pathlib import Path

    from tests.test_automatic_signal_and_local_risk import _read_backtest_records
    from tradelearn import engine as bt

    monkeypatch.chdir(tmp_path)
    prices = [100.0, 100.0, 80.0, 80.0, 80.0, 80.0]

    class S(bt.Strategy):
        def next(self):
            i = len(self)
            if i == 1:
                self.buy(size=3.0)           # open 3 @ 100: peak 1000
            elif i == 3:
                self.buy(size=1.0)           # price 80 -> equity 940, 6% below peak >= 5%: blocked
                self.sell(size=1.0)          # reduction allowed
            elif i == 4:
                self.broker.reset_drawdown()
                self.buy(size=1.0)           # allowed again after the explicit reset

    engine = bt.Cerebro()
    engine.broker.setcash(1000.0)
    engine.broker.set_coc(True)
    engine.broker.setrisk(max_drawdown=0.05)
    engine.adddata(bt.feeds.PandasData(dataname=_ohlcv(prices), name="BTCUSDT.BINANCE"))
    engine.addstrategy(S)
    engine.run()
    records = _read_backtest_records(Path(".tradelearn/logs/backtest"))
    checks = [r for r in records if r.kind == "risk_check"]
    assert [c.payload["passed"] for c in checks] == [True, False, True, True]
    first_blocked = checks[1].payload
    assert first_blocked["rule"] == "总回撤"
    entry = next(c for c in first_blocked["checks"] if c["rule"] == "总回撤")
    assert Decimal(str(entry["limit"])) == D("0.05") and Decimal(str(entry["actual"])) >= D("0.05")
    states = [(r.payload.get("state"), r.payload.get("reason")) for r in records
              if r.kind == "lifecycle" and r.payload.get("phase") == "risk_state"]
    assert states == [("engaged", "总回撤熔断"), ("released", "人工重置")]


def _run_nautilus_drawdown_replay(
    tmp_path, prices, strategy_cls, *, strategy_id, max_drawdown=0.05,
):
    import asyncio
    from types import SimpleNamespace as NS

    from nautilus_trader.backtest import BacktestEngine, BacktestEngineConfig
    from nautilus_trader.execution import FixedFeeModel
    from nautilus_trader.model import (
        AccountType,
        Bar,
        BarType,
        Currency,
        Money,
        OmsType,
        QuoteTick,
    )
    from nautilus_trader.testkit.providers import TestInstrumentProvider

    from tests.test_automatic_signal_and_local_risk import _read_backtest_records
    from tests.unit.engine.test_nautilus_store import store
    from tradelearn import engine as bt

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
    steps = [
        [
            QuoteTick(instrument.id, instrument.make_price(px), instrument.make_price(px + 0.02),
                      instrument.make_qty(10), instrument.make_qty(10), ts, ts),
            Bar(bar_type, *[instrument.make_price(px)] * 4, instrument.make_qty(10), ts, ts),
        ]
        for ts, px in prices
    ]

    s = store(tmp_path, account_provider="native")
    na_engine = bt.Cerebro(stdstats=False)
    na_engine.setbroker(s.getbroker())
    na_engine.broker.setrisk(max_drawdown=max_drawdown)
    na_engine.adddata(s.getdata(bar_type))
    na_engine.addstrategy(strategy_cls)

    class ReplayNode:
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
    na_engine.run(monitor={"strategy_id": strategy_id})
    return s, _read_backtest_records(s.state_path / "logs")


def test_backtest_and_nautilus_drawdown_breaker_parity(tmp_path):
    pytest.importorskip("nautilus_trader")
    pytest.importorskip("tradelearn._rust")
    import os
    from pathlib import Path

    import pandas as pd

    from tests.test_automatic_signal_and_local_risk import _read_backtest_records
    from tradelearn import engine as bt

    prices = [
        (_ns("2026-12-26T14:57:00Z"), 100.0),          # 23:57 JST day 1: buy 4 @ 100
        (_ns("2026-12-26T14:58:00Z"), 80.0),           # 23:58 JST day 1: sell 3 -> loss 6%
        (_ns("2026-12-26T14:59:00Z"), 80.0),           # 23:59 JST day 1: buy blocked, close ok
        (_ns("2026-12-27T00:01:00+09:00"), 80.0),      # 00:01 JST day 2: stays engaged
        (_ns("2026-12-27T00:02:00+09:00"), 80.0),      # tail bar so bar 4 is not terminal
    ]

    class DrawdownParityStrategy(bt.Strategy):
        def next(self):
            i = len(self)
            if i == 1:
                self.buy(size=4.0)
            elif i == 2:
                self.sell(size=3.0)
            elif i == 3:
                self.buy(size=1.0)
                self.close()
            elif i == 4:
                self.buy(size=1.0)

    _, na_records = _run_nautilus_drawdown_replay(
        tmp_path / "na", prices, DrawdownParityStrategy, strategy_id="DrawdownParity-1",
    )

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
    sim_engine.broker.setrisk(max_drawdown=0.05)
    sim_engine.adddata(bt.feeds.PandasData(dataname=df, name="BTCUSDT.BINANCE"))
    sim_engine.addstrategy(DrawdownParityStrategy)
    orig_cwd = Path.cwd()
    os.chdir(sim_dir)
    try:
        sim_engine.run()
    finally:
        os.chdir(orig_cwd)
    sim_records = _read_backtest_records(sim_dir / ".tradelearn" / "logs" / "backtest")

    for recs in (na_records, sim_records):
        checks = [r for r in recs if r.kind == "risk_check"]
        assert [c.payload["passed"] for c in checks] == [True, True, False, True, False]
        risk_lc = [
            r for r in recs
            if r.kind == "lifecycle" and r.payload.get("phase") == "risk_state"
        ]
        assert [(r.payload.get("state"), r.payload.get("reason")) for r in risk_lc] == [
            ("engaged", "总回撤熔断"),
        ]


def test_nautilus_drawdown_reset_and_persisted_restart(tmp_path):
    pytest.importorskip("nautilus_trader")
    pytest.importorskip("tradelearn._rust")
    from tradelearn import engine as bt

    prices = [
        (_ns("2026-12-26T14:57:00Z"), 100.0),
        (_ns("2026-12-26T14:58:00Z"), 80.0),
        (_ns("2026-12-26T14:59:00Z"), 80.0),
        (_ns("2026-12-27T00:01:00+09:00"), 80.0),
        (_ns("2026-12-27T00:02:00+09:00"), 80.0),
    ]

    class ResetStrategy(bt.Strategy):
        def next(self):
            i = len(self)
            if i == 1:
                self.buy(size=4.0)
            elif i == 2:
                self.sell(size=3.0)
            elif i == 3:
                self.buy(size=1.0)
                self.broker.reset_drawdown()
                self.buy(size=1.0)

    s, records = _run_nautilus_drawdown_replay(
        tmp_path / "reset", prices, ResetStrategy, strategy_id="DrawdownReset-1",
    )
    checks = [r for r in records if r.kind == "risk_check"]
    assert [c.payload["passed"] for c in checks] == [True, True, False, True]
    risk_lc = [
        r for r in records
        if r.kind == "lifecycle" and r.payload.get("phase") == "risk_state"
    ]
    assert [(r.payload.get("state"), r.payload.get("reason")) for r in risk_lc] == [
        ("engaged", "总回撤熔断"),
        ("released", "人工重置"),
    ]

    # Verify durable state persisted in IntentJournal across restart before reset.
    class EngagedOnlyStrategy(bt.Strategy):
        def next(self):
            i = len(self)
            if i == 1:
                self.buy(size=4.0)
            elif i == 2:
                self.sell(size=3.0)
            elif i == 3:
                self.buy(size=1.0)

    s_persisted, _ = _run_nautilus_drawdown_replay(
        tmp_path / "persisted", prices, EngagedOnlyStrategy, strategy_id="DrawdownPersist-1",
    )
    from tradelearn.core.local_risk import OrderRisk, RiskLimits
    from tradelearn_runtime.intents import IntentJournal

    journal = IntentJournal(
        s_persisted.state_path / "intents.sqlite",
        identity=s_persisted.intent_identity,
    )
    try:
        restored = OrderRisk(RiskLimits(max_drawdown=D("0.05")))
        restored.bind(journal)
        assert restored.peak == D("1000.0") and restored.dd_engaged is True
    finally:
        journal.close()
