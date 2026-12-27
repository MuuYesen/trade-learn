"""Three-way TWAP oracle: native rc7 ``TwapAlgorithm`` (A), TL Python algorithm (B), TL plan function (C)."""
import random
from decimal import Decimal as D

import pytest

pytest.importorskip("nautilus_trader")
from nautilus_trader.backtest import BacktestEngine, BacktestEngineConfig
from nautilus_trader.execution import FixedFeeModel
from nautilus_trader.model import AccountType, Currency, ExecAlgorithmId, Money, OmsType, OrderSide, QuoteTick
from nautilus_trader.testkit.providers import TestInstrumentProvider
from nautilus_trader.trading import ExecutionAlgorithmConfig, Strategy

from tradelearn.core.execution_algo import TwapPlanError, parse_twap_params, plan_twap
from tradelearn_runtime.exec_algorithms import create_twap_algorithm, quantity_spec

S = 1_000_000_000
START = 10 * S


def instrument(name):
    return getattr(TestInstrumentProvider, name)()


def run_case(mode, inst, qty, horizon, interval, *, seconds=400, cancel_at=None, sink=None, risk=None, price_at=None):
    """Return ``(rows, denied_reason)``; rows are (suffix, qty, release_offset_ns, status)."""
    config = BacktestEngineConfig(bypass_logging=True, run_analysis=False, **({"risk_engine": risk} if risk else {}))
    engine = BacktestEngine(config)
    currency = inst.quote_currency
    engine.add_venue(
        inst.id.venue, OmsType.NETTING, AccountType.MARGIN, [Money(10_000_000_000, currency)],
        fee_model=FixedFeeModel(Money(0, currency)),
    )
    engine.add_instrument(inst)
    engine.add_data([
        QuoteTick(
            inst.id, inst.make_price((price_at(t) if price_at else 1000.0) - 1), inst.make_price(price_at(t) if price_at else 1000.0),
            inst.make_qty(1000), inst.make_qty(1000), t * S, t * S,
        )
        for t in range(1, seconds)
    ])
    marks = {}

    class Driver(Strategy):
        def on_start(self):
            self.clock.set_time_alert_ns("go", START)
            if cancel_at is not None:
                self.clock.set_time_alert_ns("cancel", START + cancel_at)

        def on_time_event(self, event):
            if event.name == "go":
                order = self.order_factory.market(
                    instrument_id=inst.id, order_side=OrderSide.BUY, quantity=inst.make_qty(float(qty)),
                    exec_algorithm_id=ExecAlgorithmId("TWAP"),
                    exec_algorithm_params={"horizon_secs": repr(horizon), "interval_secs": repr(interval)},
                )
                marks["primary"] = order.client_order_id
                self.submit_order(order)
            else:
                self.cancel_order(marks["primary"] and self.cache.order(marks["primary"]).client_order_id)

    if mode == "native":
        engine.add_native_exec_algorithm("TwapAlgorithm", ExecutionAlgorithmConfig(exec_algorithm_id="TWAP"))
    else:
        engine.add_exec_algorithm(create_twap_algorithm(intent_sink=sink))
    engine.add_strategy(Driver())
    engine.run()
    primary = marks["primary"]
    rows = []
    denied = None
    for order in engine.cache.orders():
        events = order.events() if callable(getattr(order, "events", None)) else order.events
        first = next((e for e in events if type(e).__name__ not in ("OrderInitialized", "OrderUpdated")), None)
        cid = str(order.client_order_id)
        suffix = "P" if order.client_order_id == primary else cid.rsplit("-E", 1)[1]
        offset = None if first is None else first.ts_event - START
        if type(first).__name__ == "OrderDenied" and order.client_order_id == primary and not any(
            str(o.client_order_id) != cid for o in engine.cache.orders()
        ):
            denied = str(first.reason)
        # a primary reduced by spawns keeps its remaining quantity as the last slice
        rows.append((suffix, D(str(order.quantity)), offset, order.status.name))
    rows.sort(key=lambda r: (r[0] == "P", int(r[0]) if r[0] != "P" else 0))
    return rows, denied


def plan_rows(inst, qty, horizon, interval):
    plan = plan_twap(D(str(qty)), horizon, interval, quantity_spec(inst))
    out = []
    for s in plan.slices:
        out.append((str(s.seq + 1) if s.seq < len(plan.slices) - 1 else "P", s.qty, s.offset_ns))
    return plan, out


CASES = [
    ("btcusdt_perp_binance", "10.000", 60, 20),     # remainder slice
    ("btcusdt_perp_binance", "9.000", 60, 20),      # even
    ("btcusdt_perp_binance", "10.000", 65, 20),     # horizon not a multiple of interval
    ("btcusdt_perp_binance", "10.000", 1.5, 0.5),   # fractional seconds
    ("btcusdt_perp_binance", "10.000", 0.3, 0.1),   # f64 division quirk
    ("btcusdt_perp_binance", "10.000", 20, 20),     # single slice -> whole
    ("btcusdt_perp_binance", "0.002", 60, 20),      # per-slice below increment -> whole
    ("btcusdt_perp_binance", "100.000", 100, 7),    # many slices
]


@pytest.mark.parametrize("name,qty,horizon,interval", CASES)
def test_native_and_python_algorithm_agree_and_match_plan(name, qty, horizon, interval):
    inst = instrument(name)
    native, _ = run_case("native", inst, qty, horizon, interval)
    ours, _ = run_case("py", inst, qty, horizon, interval)
    assert ours == native  # A == B: ids, quantities, release times and final states
    plan, expected = plan_rows(inst, qty, horizon, interval)
    # C: the plan function reproduces native child quantities and release offsets
    by_suffix = {r[0]: r for r in native}
    for suffix, planned_qty, offset in expected if len(expected) > 1 else [("P", expected[0][1], 0)]:
        row = by_suffix[suffix]
        assert row[1] == planned_qty, (suffix, row, planned_qty)
        assert row[2] == offset, (suffix, row, offset)


def test_denials_match_native_reason_text():
    inst = instrument("btcusdt_perp_binance")
    for qty, horizon, interval in [("10.000", 10, 20), ("10.000", 0, 5), ("10.000", 60, 0)]:
        native = run_case("native", inst, qty, horizon, interval)
        ours = run_case("py", inst, qty, horizon, interval)
        assert ours == native, (qty, horizon, interval)
        with pytest.raises(TwapPlanError) as info:
            plan_rows(inst, qty, horizon, interval)
        assert info.value.detail in native[1]


def test_randomised_plan_agrees_with_native():
    rng = random.Random(20261227)
    inst = instrument("btcusdt_perp_binance")
    for _ in range(40):
        interval = rng.choice([0.25, 0.5, 1, 2, 3, 5, 7, 10, 0.3, 1.1])
        horizon = interval * rng.choice([1, 1.5, 2, 3, 4, 5, 6.5, 9])
        qty = f"{rng.randint(1, 500000) / 1000:.3f}"
        native, _ = run_case("native", inst, qty, horizon, interval, seconds=int(horizon) + 60)
        ours, _ = run_case("py", inst, qty, horizon, interval, seconds=int(horizon) + 60)
        assert ours == native, (qty, horizon, interval)
        _, expected = plan_rows(inst, qty, horizon, interval)
        by_suffix = {r[0]: r for r in native}
        if len(expected) > 1:
            for suffix, planned_qty, offset in expected:
                assert (by_suffix[suffix][1], by_suffix[suffix][2]) == (planned_qty, offset), (qty, horizon, interval, suffix)


@pytest.mark.parametrize("cancel_at_secs", [0.5, 5, 25, 45, 61])
def test_cancel_parent_matches_native(cancel_at_secs):
    inst = instrument("btcusdt_perp_binance")
    cancel_at = int(cancel_at_secs * S)
    native = run_case("native", inst, "10.000", 60, 20, seconds=150, cancel_at=cancel_at)
    ours = run_case("py", inst, "10.000", 60, 20, seconds=150, cancel_at=cancel_at)
    assert ours == native


def test_refused_children_are_restored_to_the_primary_like_native():
    from nautilus_trader.risk import RiskEngineConfig

    inst = instrument("btcusdt_perp_binance")
    risk = RiskEngineConfig(max_notional_per_order={str(inst.id): 2000})
    cheap_after_35 = lambda t: 1000.0 if t < 35 else 100.0  # noqa: E731
    native = run_case("native", inst, "10.000", 60, 20, seconds=150, risk=risk, price_at=cheap_after_35)
    ours = run_case("py", inst, "10.000", 60, 20, seconds=150, risk=risk, price_at=cheap_after_35)
    assert ours == native
    statuses = {row[0]: row[3] for row in native[0]}
    assert statuses["1"] == "DENIED" and statuses["2"] == "DENIED" and statuses["3"] != "DENIED"
    final = next(row for row in native[0] if row[0] == "P")
    assert final[1] > D("3.334")  # refused slices were added back to what the last release carries
