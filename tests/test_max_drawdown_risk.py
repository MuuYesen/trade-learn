"""Account total-drawdown circuit breaker (`max_drawdown`) shares OrderRisk with the daily-loss rule."""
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
    (tmp_path / ".tradelearn" / "config.yaml").write_text("risk:\n  max_drawdown: 0.1\n", encoding="utf-8")
    assert load_config(project_dir=tmp_path, include_user=False).risk.max_drawdown == D("0.1")
    (tmp_path / ".tradelearn" / "config.yaml").write_text("risk:\n  max_drawdown: 2\n", encoding="utf-8")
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


def test_backtest_drawdown_breaker_blocks_openings_allows_reduction_logs_state_and_resets(tmp_path, monkeypatch):
    from pathlib import Path
    from tradelearn import engine as bt
    from tests.test_automatic_signal_and_local_risk import _read_backtest_records

    monkeypatch.chdir(tmp_path)
    prices = [100.0, 100.0, 80.0, 80.0, 80.0, 80.0]
    seen = {}

    class S(bt.Strategy):
        def next(self):
            i = len(self)
            if i == 1:
                self.buy(size=2.0)           # open: peak ~1000
            elif i == 3:
                self.buy(size=1.0)           # price 80 -> ~6% below peak, 5% limit: blocked
                self.sell(size=1.0)          # reduction allowed
            elif i == 4:
                self.broker.reset_drawdown(self)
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
