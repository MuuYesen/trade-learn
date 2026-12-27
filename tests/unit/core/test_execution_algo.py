"""TWAP slice plan: pure-function rules mirrored from Nautilus 2.0.0rc7 ``TwapAlgorithm``."""
from decimal import Decimal as D

import pytest

from tradelearn.core.execution_algo import (
    QuantitySpec,
    TwapPlanError,
    interval_to_ns,
    parse_twap_params,
    plan_twap,
)

BTC = QuantitySpec(size_precision=3, size_increment=D("0.001"), min_quantity=D("0.001"))
UNIT = QuantitySpec(size_precision=0, size_increment=D(1), min_quantity=None)
S = 1_000_000_000


def sizes(plan):
    return [s.qty for s in plan.slices]


def offsets(plan):
    return [s.offset_ns for s in plan.slices]


def test_even_split_has_n_slices_at_interval_multiples():
    plan = plan_twap(D(9), 60, 20, UNIT)
    assert sizes(plan) == [D(3), D(3), D(3)]
    assert offsets(plan) == [0, 20 * S, 40 * S]
    assert plan.whole_reason is None


def test_remainder_is_one_extra_last_slice_at_n_times_interval():
    plan = plan_twap(D(10), 60, 20, UNIT)
    assert sizes(plan) == [D(3), D(3), D(3), D(1)]
    assert offsets(plan) == [0, 20 * S, 40 * S, 60 * S]


def test_non_multiple_horizon_keeps_last_slice_at_n_times_interval_not_horizon():
    plan = plan_twap(D(10), 65, 20, UNIT)
    assert offsets(plan)[-1] == 60 * S


def test_decimal_precision_floor_toward_zero():
    plan = plan_twap(D("10.000"), 60, 20, BTC)
    assert sizes(plan) == [D("3.333")] * 3 + [D("0.001")]


def test_float_division_quirk_floor_h_over_i():
    # 0.3 / 0.1 == 2.9999999999999996 in IEEE doubles -> n == 2, as rc7's f64 division.
    plan = plan_twap(D(10), 0.3, 0.1, UNIT)
    assert len([s for s in plan.slices if s.qty == D(5)]) == 2


def test_whole_when_per_slice_equals_total():
    plan = plan_twap(D(5), 20, 20, UNIT)
    assert len(plan.slices) == 1
    assert plan.whole_reason == "qty_per_interval_eq_total"
    assert plan.slices[0].qty == D(5)


def test_whole_when_per_slice_below_size_increment():
    spec = QuantitySpec(size_precision=0, size_increment=D(1), min_quantity=None)
    plan = plan_twap(D(2), 60, 20, spec)  # 2/3 floors to 0 (a zero value is not an error)
    assert plan.whole_reason == "below_size_increment"
    assert sizes(plan) == [D(2)]


def test_whole_when_per_slice_below_min_quantity():
    spec = QuantitySpec(size_precision=3, size_increment=D("0.001"), min_quantity=D("0.5"))
    plan = plan_twap(D("1.000"), 60, 20, spec)  # 0.333 < 0.5
    assert plan.whole_reason == "below_min_quantity"
    assert sizes(plan) == [D("1.000")]


def test_zero_per_slice_value_is_whole_not_error():
    # Floors to 0.000: zero is accepted, then falls below increment.
    plan = plan_twap(D("0.002"), 60, 20, BTC)
    assert plan.whole_reason == "below_size_increment"


def test_positive_value_rounding_to_zero_at_increment_precision_denied():
    spec = QuantitySpec(size_precision=3, size_increment=D("0.01"), min_quantity=None)
    msg = "invalid qty_per_interval=0.004: value rounded to zero"
    with pytest.raises(TwapPlanError, match=msg):
        # 0.012/3 = 0.004 -> rounds to 0.00 at increment precision.
        plan_twap(D("0.012"), 60, 20, spec)


def test_remainder_rounding_to_zero_denied():
    spec = QuantitySpec(size_precision=3, size_increment=D("0.01"), min_quantity=None)
    with pytest.raises(TwapPlanError, match="invalid qty_remainder=0.001"):
        plan_twap(D("10.000"), 60, 20, spec)


def test_sum_mismatch_denied_when_increment_precision_below_size_precision():
    spec = QuantitySpec(size_precision=3, size_increment=D("0.01"), min_quantity=None)
    msg = "scheduled quantity 1.010 does not equal order quantity 1.009"
    with pytest.raises(TwapPlanError, match=msg):
        plan_twap(D("1.009"), 100, 10, spec)


@pytest.mark.parametrize(
    "horizon,interval,message",
    [
        (0, 20, "horizon_secs=0 must be finite and positive"),
        (-5, 20, "horizon_secs=-5 must be finite and positive"),
        (float("inf"), 20, "horizon_secs=inf must be finite and positive"),
        (60, 0, "interval_secs=0 must be finite and positive"),
        (10, 20, "must be greater than or equal to"),
    ],
)
def test_invalid_horizon_interval_denied(horizon, interval, message):
    with pytest.raises(TwapPlanError, match=message):
        plan_twap(D(10), horizon, interval, UNIT)


def test_interval_ns_rounds_exact_binary_value_half_even():
    # Observed from rc7 native TWAP: Duration::try_from_secs_f64 on the exact float.
    assert interval_to_ns(0.3) == 300_000_000
    assert interval_to_ns(1.0000000005) == 1_000_000_001
    assert interval_to_ns(0.9999999995) == 999_999_999
    assert interval_to_ns(0.123456789) == 123_456_789


def test_zero_duration_rejected_after_whole_size_check():
    with pytest.raises(TwapPlanError, match="rounds to a zero duration"):
        plan_twap(D(100000), 1e-9, 1e-12, UNIT)


def test_clock_headroom_checked_when_now_given():
    with pytest.raises(TwapPlanError, match="exceeds the clock timestamp headroom"):
        plan_twap(D(10), 60, 20, UNIT, now_ns=2**64 - 1)


def test_parse_params_strict_like_rust_f64_parse():
    assert parse_twap_params({"horizon_secs": "60", "interval_secs": "20"}) == (60.0, 20.0)
    assert parse_twap_params({"horizon_secs": "1e2", "interval_secs": ".5"}) == (100.0, 0.5)
    for bad in ("1_0", " 5", "5 ", "", "abc", "0x10"):
        with pytest.raises(TwapPlanError, match="is not a valid number"):
            parse_twap_params({"horizon_secs": bad, "interval_secs": "20"})


def test_parse_params_missing_keys_and_none():
    with pytest.raises(TwapPlanError, match="exec_algorithm_params not found"):
        parse_twap_params(None)
    with pytest.raises(TwapPlanError, match="horizon_secs not found"):
        parse_twap_params({"interval_secs": "1"})
    with pytest.raises(TwapPlanError, match="interval_secs not found"):
        parse_twap_params({"horizon_secs": "1"})


def test_total_must_be_positive():
    with pytest.raises(ValueError):
        plan_twap(D(0), 60, 20, UNIT)


def test_plan_total_always_equals_input():
    for q in (D(1), D(7), D(100), D("12.345")):
        spec = BTC if q != D(7) else UNIT
        plan = plan_twap(q, 60, 20, spec)
        assert sum(sizes(plan)) == q


from tradelearn.core.execution_algo import (  # noqa: E402
    ExecutionBroker,
    ExecutionSpec,
    make_execution_spec,
    resolve_order_execution,
)

DEFAULT = ExecutionSpec("twap", 300.0, 30.0)


def test_default_applies_to_standalone_market_only():
    assert resolve_order_execution(DEFAULT, {}, standalone_market=True) == DEFAULT
    assert resolve_order_execution(DEFAULT, {}, standalone_market=False) is None
    assert resolve_order_execution(None, {}, standalone_market=True) is None


def test_explicit_none_and_twap_are_distinguishable():
    assert resolve_order_execution(DEFAULT, {"execution": None}, standalone_market=True) is None
    controls = {"execution": "twap", "horizon_secs": 60, "interval_secs": 20}
    assert resolve_order_execution(
        None, controls, standalone_market=True
    ) == ExecutionSpec("twap", 60.0, 20.0)
    merged = resolve_order_execution(
        DEFAULT, {"execution": "twap", "horizon_secs": 120}, standalone_market=True
    )
    assert merged == ExecutionSpec("twap", 120.0, 30.0)


def test_resolution_consumes_its_controls():
    controls = {"execution": "twap", "horizon_secs": 60, "interval_secs": 20, "tag": "x"}
    resolve_order_execution(None, controls, standalone_market=True)
    assert controls == {"tag": "x"}


@pytest.mark.parametrize("controls,default,message", [
    ({"execution": "twap"}, None, "requires both"),
    ({"execution": "TWAP", "horizon_secs": 1, "interval_secs": 1}, None, "must be 'twap' or None"),
    ({"execution": "vwap", "horizon_secs": 1, "interval_secs": 1}, None, "must be 'twap' or None"),
    ({"horizon_secs": 5}, None, "require execution='twap'"),
    ({"execution": None, "interval_secs": 5}, None, "cannot be combined with execution=None"),
    ({"execution": "twap", "horizon_secs": 10, "interval_secs": 20}, None, "greater than or equal"),
    (
        {"execution": "twap", "horizon_secs": 60, "interval_secs": 20, "exec_algorithm_id": "X"},
        None,
        "cannot be combined",
    ),
])
def test_invalid_order_execution_rejected(controls, default, message):
    with pytest.raises(ValueError, match=message):
        resolve_order_execution(default, dict(controls), standalone_market=True)


@pytest.mark.parametrize("bad", [True, 0, -1, float("nan"), float("inf")])
def test_seconds_must_be_finite_positive_numbers(bad):
    with pytest.raises((TypeError, ValueError)):
        make_execution_spec("twap", bad, 5)


def test_twap_on_non_market_rejected():
    controls = {"execution": "twap", "horizon_secs": 60, "interval_secs": 20}
    with pytest.raises(ValueError, match="standalone Market"):
        resolve_order_execution(None, controls, standalone_market=False)


def test_native_choice_outranks_broker_default():
    controls = {"exec_algorithm_id": "X"}
    assert resolve_order_execution(DEFAULT, controls, standalone_market=True) is None


def test_setexecution_set_clear_and_started_guard():
    class Broker(ExecutionBroker):
        pass

    broker = Broker()
    broker.setexecution("twap", horizon_secs=300, interval_secs=30)
    assert broker._execution_default == DEFAULT
    broker.setexecution(None)
    assert broker._execution_default is None
    with pytest.raises(ValueError):
        broker.setexecution(None, horizon_secs=3)
    broker._execution_started = True
    with pytest.raises(RuntimeError, match="before the broker starts"):
        broker.setexecution("twap", horizon_secs=60, interval_secs=20)


def test_native_params_are_round_trip_text():
    params = ExecutionSpec("twap", 0.3, 0.1).native_params()
    assert params == {"horizon_secs": "0.3", "interval_secs": "0.1"}


def test_backtest_broker_never_silently_ignores_twap():
    from tradelearn.backtest.broker import RustBroker

    broker = RustBroker()
    broker.setexecution("twap", horizon_secs=60, interval_secs=20)
    # Slicing needs the Rust engine: without one the order is refused, never executed whole.
    with pytest.raises(RuntimeError, match="requires the Rust engine"):
        broker._submit(None, None, 1, 1.0, execution="twap", horizon_secs=60, interval_secs=20)
    with pytest.raises(RuntimeError, match="requires the Rust engine"):
        broker._submit(None, None, 1, 1.0)  # broker default applies to standalone Market order
    assert "execution" in RustBroker._order_control_keys
