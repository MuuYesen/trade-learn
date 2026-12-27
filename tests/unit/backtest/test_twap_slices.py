"""TWAP slice release in the simulated broker: timing per clock domain, aggregation, cancel and refill."""

from types import SimpleNamespace

import pandas as pd
import pytest

from tradelearn import engine as bt
from tradelearn.backtest.broker import RustBroker
from tradelearn.backtest.clock import bt_date_rank, bt_date_upper_tick
from tradelearn.backtest.models import Order


def frame(count=20, freq="min", metadata=True):
    index = pd.date_range("2025-01-01 09:00", periods=count, freq=freq)
    prices = [100.0 + i for i in range(count)]
    data = pd.DataFrame(
        {"open": prices, "high": [p + 1 for p in prices], "low": [p - 1 for p in prices],
         "close": prices, "volume": [1000.0] * count}, index=index)
    if metadata:
        data.attrs["instrument_metadata"] = {"size_precision": 3, "size_increment": 0.001}
    return data


def run(data, *, coc=False, at=3, size=10, execution=None, hook=None, order_kwargs=None):
    seen = {"log": [], "orders": []}

    class Script(bt.Strategy):
        def notify_order(self, order):
            seen["log"].append((len(self), order.getstatusname(), order.executed.size, order.executed.price))

        def next(self):
            if len(self) == at:
                seen["orders"].append(self.buy(size=size, **(order_kwargs or {})))
            if hook is not None:
                hook(self, seen)

    cerebro = bt.Cerebro()
    cerebro.adddata(bt.feeds.PandasData(dataname=data))
    cerebro.broker.setcash(1_000_000)
    if coc:
        cerebro.broker.set_coc(True)
    if execution is not None:
        cerebro.broker.setexecution("twap", **execution)
    cerebro.addstrategy(Script)
    result = cerebro.run()
    seen["position"] = result[0].position.size
    seen["broker"] = cerebro.broker
    return seen


TWAP = dict(horizon_secs=300.0, interval_secs=60.0)


def test_slices_fill_one_bar_apart_and_the_parent_completes_once():
    seen = run(frame(), order_kwargs=dict(execution="twap", **TWAP))
    statuses = [status for _, status, *_ in seen["log"]]
    assert statuses == ["Submitted", "Accepted", "Partial", "Partial", "Partial", "Partial", "Completed"]
    assert [bar for bar, status, *_ in seen["log"] if status in ("Partial", "Completed")] == [4, 5, 6, 7, 8]
    assert [size for *_, size, _ in seen["log"] if size] == [2.0, 4.0, 6.0, 8.0, 10.0]
    assert seen["position"] == 10.0
    assert seen["orders"][0].status == Order.Completed


def test_default_from_setexecution_applies_and_none_overrides():
    seen = run(frame(), execution=TWAP)
    assert len([1 for _, status, *_ in seen["log"] if status == "Partial"]) == 4
    seen = run(frame(), execution=TWAP, order_kwargs=dict(execution=None))
    assert [status for _, status, *_ in seen["log"]] == ["Submitted", "Accepted", "Completed"]


def test_trade_on_close_does_not_release_every_slice_on_the_first_bar():
    seen = run(frame(), coc=True, order_kwargs=dict(execution="twap", **TWAP))
    fills = [(bar, size) for bar, status, size, _ in seen["log"] if status in ("Partial", "Completed")]
    assert fills[-1][1] == 10.0
    assert fills[0][0] < fills[-1][0], "slices must spread over several bars under trade_on_close"
    # the slice due at +60s fills at the close of the first bar not earlier than due
    assert [size for _, size in fills][:2] == [2.0, 4.0]


def test_horizon_shorter_than_the_bar_period_is_a_whole_order_with_a_note():
    seen = run(frame(), order_kwargs=dict(execution="twap", horizon_secs=30.0, interval_secs=10.0))
    assert [status for _, status, *_ in seen["log"]] == ["Submitted", "Accepted", "Completed"]
    assert "未体现拆单" in seen["orders"][0].info["execution_note"]


def test_all_slices_due_within_one_bar_fill_on_that_bar():
    seen = run(frame(freq="10min"), order_kwargs=dict(execution="twap", **TWAP))
    fills = [bar for bar, status, *_ in seen["log"] if status in ("Partial", "Completed")]
    assert len(set(fills)) == 1 and seen["position"] == 10.0


def test_missing_size_terms_refuse_slicing():
    with pytest.raises(ValueError, match="size_precision"):
        run(frame(metadata=False), order_kwargs=dict(execution="twap", **TWAP))


def test_cancelling_the_parent_keeps_released_slices_and_drops_the_rest():
    def hook(strategy, seen):
        if len(strategy) == 6:
            strategy.cancel(seen["orders"][0])

    seen = run(frame(), order_kwargs=dict(execution="twap", **TWAP), hook=hook)
    parent = seen["orders"][0]
    assert parent.status == Order.Canceled
    assert 0 < seen["position"] < 10.0
    assert parent.executed.size == seen["position"]
    assert seen["broker"]._pending_orders == []


def test_a_failed_middle_slice_is_refilled_into_the_unreleased_last_slice():
    def hook(strategy, seen):
        if len(strategy) == 4:
            broker = strategy.broker
            piece = seen["orders"][0]._twap_slices[2]
            broker._engine.cancel_order(piece._native_ref)
            broker.receive_order_events([(piece._native_ref, "rejected")])

    seen = run(frame(), order_kwargs=dict(execution="twap", **TWAP), hook=hook)
    assert seen["position"] == 10.0
    assert seen["orders"][0].status == Order.Completed


def test_a_failed_slice_is_not_refilled_once_the_last_slice_was_released():
    def hook(strategy, seen):
        if len(strategy) == 5:
            parent = seen["orders"][0]
            broker = strategy.broker
            piece = parent._twap_slices[3]
            broker._engine.cancel_order(piece._native_ref)
            parent._twap_slices[-1]._twap_seen = True  # the last slice has been released
            broker.receive_order_events([(piece._native_ref, "rejected")])

    seen = run(frame(), order_kwargs=dict(execution="twap", **TWAP), hook=hook)
    parent = seen["orders"][0]
    assert parent.status == Order.Rejected
    assert seen["position"] == 8.0 and parent.executed.size == 8.0


class _Bt:
    """Just the fields ``_slice_gate`` reads."""

    def __init__(self, dt, *, views=False, bt_dates=True, created_ts=None):
        self.created = SimpleNamespace(dt=dt)
        self.created_ts = created_ts
        self._bt_dates = bt_dates
        self.data = SimpleNamespace(_native_delivery_views=views)


def gate_broker(unit, coc):
    broker = RustBroker()
    broker._clock_unit = unit
    broker._trade_on_close = coc
    return broker


DAY = 739000.5


def test_gate_bt_date_seconds_domain_is_the_upper_tick_of_the_due_date():
    order = _Bt(DAY)
    due = DAY + 60 / 86400
    assert gate_broker("s", False)._slice_gate(order, 60_000_000_000) == bt_date_upper_tick(due, "s")
    assert gate_broker("s", True)._slice_gate(order, 60_000_000_000) == bt_date_upper_tick(due, "s") - 1


def test_gate_bt_date_nanosecond_domain_moves_to_the_lower_tick_under_coc():
    order = _Bt(DAY)
    due = DAY + 60 / 86400
    upper = bt_date_upper_tick(due, "ns")
    assert gate_broker("ns", False)._slice_gate(order, 60_000_000_000) == upper
    assert gate_broker("ns", True)._slice_gate(order, 60_000_000_000) == upper - 999 - 1


def test_gate_delivery_views_use_the_ieee_rank_of_the_due_date():
    order = _Bt(DAY, views=True)
    rank = bt_date_rank(DAY + 60 / 86400)
    assert gate_broker("s", False)._slice_gate(order, 60_000_000_000) == rank
    assert gate_broker("s", True)._slice_gate(order, 60_000_000_000) == rank - 1


def test_gate_without_bt_dates_uses_the_feed_clock_unit_directly():
    stamp = pd.Timestamp("2025-01-01 09:00:00.5", tz="UTC")
    order = _Bt(None, bt_dates=False, created_ts=stamp)
    base_ns = stamp.value
    assert gate_broker("ns", False)._slice_gate(order, 60_000_000_000) == base_ns + 60_000_000_000
    assert gate_broker("ns", True)._slice_gate(order, 60_000_000_000) == base_ns + 60_000_000_000 - 1
    seconds = (base_ns + 60_000_000_000) // 1_000_000_000
    assert gate_broker("s", False)._slice_gate(order, 60_000_000_000) == seconds
    assert gate_broker("s", True)._slice_gate(order, 60_000_000_000) == seconds + 1 - 1  # 09:01:00.5 -> ceil-1


@pytest.mark.parametrize("quantity,horizon,interval,precision,increment", [
    (10, 300.0, 60.0, 3, 0.001),      # even split
    (10, 180.0, 60.0, 3, 0.001),      # 3.333 + remainder
    (7, 240.0, 60.0, 0, 1.0),         # integer lots with a remainder slice
    (1.5, 300.0, 100.0, 2, 0.01),     # fractional contract size
])
def test_backtest_slice_quantities_equal_the_shared_plan_the_native_oracle_checks(
        quantity, horizon, interval, precision, increment):
    from decimal import Decimal

    from tradelearn.core.execution_algo import QuantitySpec, plan_twap

    data = frame(40)
    data.attrs["instrument_metadata"] = {"size_precision": precision, "size_increment": increment}
    seen = run(data, size=quantity, order_kwargs=dict(execution="twap", horizon_secs=horizon,
                                                      interval_secs=interval))
    plan = plan_twap(Decimal(repr(float(quantity))), horizon, interval,
                     QuantitySpec(precision, Decimal(repr(increment)), None))
    sizes = [abs(piece.size) for piece in seen["orders"][0]._twap_slices]
    assert sizes == [float(item.qty) for item in plan.slices]
    assert seen["position"] == pytest.approx(quantity)
    assert seen["orders"][0].status == Order.Completed


def _lite_frame():
    data = frame().rename(columns=str.title)
    data.attrs["instrument_metadata"] = {"size_precision": 3, "size_increment": 0.001}
    return data


def test_lite_refuses_execution_algorithms_instead_of_filling_whole():
    from tradelearn.lite import Backtest, Strategy

    class Plain(Strategy):
        def init(self):
            pass

        def next(self):
            pass

    backtest = Backtest(_lite_frame(), Plain, cash=1_000_000)
    with pytest.raises(NotImplementedError, match="Lite does not support execution algorithms"):
        backtest.broker.setexecution("twap", horizon_secs=300.0, interval_secs=60.0)

    class Sliced(Strategy):
        def init(self):
            pass

        def next(self):
            if len(self.data) == 3:
                self.buy(size=10, execution="twap", horizon_secs=300.0, interval_secs=60.0)

    with pytest.raises(TypeError, match="execution"):
        Backtest(_lite_frame(), Sliced, cash=1_000_000).run()
