"""Execution-algorithm semantics shared by backtest matching and live Nautilus routing.

The TWAP slice plan below is the only implementation of the split rules. It mirrors
the Nautilus 2.0.0rc7 native ``TwapAlgorithm`` (``crates/trading/src/algorithm/twap.rs``)
step for step, so a backtest slice table, the live Python ``ExecutionAlgorithm`` and the
native algorithm agree on child quantities and release offsets.

This module is platform-neutral: it imports neither Nautilus nor backtest/engine/lite.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from decimal import ROUND_FLOOR, ROUND_HALF_EVEN, Decimal, localcontext

__all__ = [
    "TWAP_ALGORITHM_ID",
    "MAX_TWAP_SLICES",
    "QuantitySpec",
    "TwapPlan",
    "TwapPlanError",
    "TwapSlice",
    "interval_to_ns",
    "parse_twap_params",
    "plan_twap",
]

#: Fixed Nautilus execution-algorithm id TL registers (and the oracle uses) for TWAP.
TWAP_ALGORITHM_ID = "TWAP"
#: Native TWAP would allocate ``floor(H/I)`` slices without a bound; the plan refuses absurd counts.
MAX_TWAP_SLICES = 100_000
_U64_MAX = 2**64 - 1
_RUST_F64 = re.compile(
    r"^[+-]?(?:(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?|inf|infinity|nan)$", re.IGNORECASE
)


class TwapPlanError(ValueError):
    """The order would be denied by native TWAP; ``detail`` is the ``VALIDATION_FAILED`` detail."""

    def __init__(self, detail: str) -> None:
        super().__init__(detail)
        self.detail = detail


@dataclass(frozen=True)
class QuantitySpec:
    """Instrument quantity facts the native algorithm reads (size precision, increment, minimum)."""

    size_precision: int
    size_increment: Decimal
    min_quantity: Decimal | None = None

    def __post_init__(self) -> None:
        if type(self.size_precision) is not int or self.size_precision < 0:
            raise ValueError("size_precision must be a non-negative integer")
        if (
            not isinstance(self.size_increment, Decimal)
            or not self.size_increment.is_finite()
            or self.size_increment <= 0
        ):
            raise ValueError("size_increment must be a positive finite Decimal")
        if self.min_quantity is not None and (
            not isinstance(self.min_quantity, Decimal)
            or not self.min_quantity.is_finite()
            or self.min_quantity <= 0
        ):
            raise ValueError("min_quantity must be a positive finite Decimal or None")
        if self.increment_precision > self.size_precision:
            raise ValueError("size_increment has more decimals than size_precision")

    @property
    def increment_precision(self) -> int:
        """Decimal places of ``size_increment`` ignoring trailing zeros."""
        return max(0, -self.size_increment.normalize().as_tuple().exponent)


@dataclass(frozen=True)
class TwapSlice:
    """One release: ``seq`` 0 is immediate; the last slice is the primary order itself."""

    seq: int
    offset_ns: int
    qty: Decimal


@dataclass(frozen=True)
class TwapPlan:
    """TWAP slice schedule for one parent order over ``horizon_secs``."""

    horizon_secs: float
    interval_secs: float
    interval_ns: int
    slices: tuple[TwapSlice, ...]
    whole_reason: str | None = None


def _rust_f64(value: float) -> str:
    """Rust ``Display`` for f64 (``5.0`` -> ``5``, ``inf`` -> ``inf``)."""
    if math.isnan(value):
        return "NaN"
    if math.isinf(value):
        return "inf" if value > 0 else "-inf"
    text = format(Decimal(repr(value)), "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return "0" if text in ("-0", "") else text


def _parse_f64(name: str, text: str) -> float:
    if not isinstance(text, str) or not _RUST_F64.match(text):
        raise TwapPlanError(f"{name}={text} is not a valid number")
    return float(text)


def parse_twap_params(params: Mapping[str, str] | None) -> tuple[float, float]:
    """Read ``horizon_secs`` and ``interval_secs`` as native ``str::parse::<f64>`` does."""
    if params is None:
        raise TwapPlanError("exec_algorithm_params not found")
    if "horizon_secs" not in params:
        raise TwapPlanError("horizon_secs not found in exec_algorithm_params")
    horizon = _parse_f64("horizon_secs", params["horizon_secs"])
    if "interval_secs" not in params:
        raise TwapPlanError("interval_secs not found in exec_algorithm_params")
    interval = _parse_f64("interval_secs", params["interval_secs"])
    return horizon, interval


def interval_to_ns(interval_secs: float) -> int:
    """Nanoseconds as ``Duration::try_from_secs_f64``: exact binary value, ties-to-even."""
    with localcontext() as context:
        context.prec = 60
        exact = Decimal(interval_secs) * 1_000_000_000
        return int(exact.quantize(Decimal(1), rounding=ROUND_HALF_EVEN))


def _make_qty(value: Decimal, spec: QuantitySpec) -> Decimal:
    """``try_make_qty_from_decimal``: ties-to-even at increment precision, zero is an error."""
    rounded = value.quantize(Decimal(1).scaleb(-spec.increment_precision), rounding=ROUND_HALF_EVEN)
    if value > 0 and rounded == 0:
        raise ValueError("value rounded to zero for quantity")
    return rounded.quantize(Decimal(1).scaleb(-spec.size_precision))


def _floor_div(total: Decimal, count: int, places: int) -> Decimal:
    """Exact ``round_dp(total / count, places, ToZero)`` without a 28-digit division context."""
    scale = Decimal(1).scaleb(-places)
    with localcontext() as context:
        context.prec = 200
        floored = (total.scaleb(places) / count).to_integral_value(rounding=ROUND_FLOOR)
        return floored.scaleb(-places).quantize(scale)


def plan_twap(
    total: Decimal,
    horizon_secs: float,
    interval_secs: float,
    spec: QuantitySpec,
    *,
    now_ns: int | None = None,
) -> TwapPlan:
    """Split ``total`` into native TWAP slices; raise :class:`TwapPlanError` where native denies."""
    if not isinstance(total, Decimal) or not total.is_finite() or total <= 0:
        raise ValueError("total quantity must be a positive finite Decimal")
    horizon, interval = float(horizon_secs), float(interval_secs)
    if not math.isfinite(horizon) or horizon <= 0:
        raise TwapPlanError(f"horizon_secs={_rust_f64(horizon)} must be finite and positive")
    if not math.isfinite(interval) or interval <= 0:
        raise TwapPlanError(f"interval_secs={_rust_f64(interval)} must be finite and positive")
    if horizon < interval:
        raise TwapPlanError(
            f"horizon_secs={_rust_f64(horizon)} must be greater than or equal to "
            f"interval_secs={_rust_f64(interval)}"
        )
    count = math.floor(horizon / interval)  # f64 division, exactly as native
    if count == 0:
        raise TwapPlanError("num_intervals is 0")
    if count > MAX_TWAP_SLICES:
        raise TwapPlanError(
            f"num_intervals={count} exceeds the supported maximum {MAX_TWAP_SLICES}"
        )

    floored = _floor_div(total, count, spec.size_precision)
    try:
        per_slice = _make_qty(floored, spec)
    except ValueError as exc:
        raise TwapPlanError(f"invalid qty_per_interval={floored}: {exc}") from None
    remainder = total - floored * count

    whole = None
    if per_slice == total:
        whole = "qty_per_interval_eq_total"
    elif per_slice < spec.size_increment:
        whole = "below_size_increment"
    elif spec.min_quantity is not None and per_slice < spec.min_quantity:
        whole = "below_min_quantity"
    if whole is not None:
        return TwapPlan(horizon, interval, 0, (TwapSlice(0, 0, total),), whole)

    interval_ns = interval_to_ns(interval)
    if interval_ns == 0:
        raise TwapPlanError(f"interval_secs={_rust_f64(interval)} rounds to a zero duration")
    if interval_ns > _U64_MAX:
        raise TwapPlanError(
            f"interval_secs={_rust_f64(interval)} exceeds the clock nanosecond range"
        )
    if now_ns is not None and now_ns + interval_ns > _U64_MAX:
        raise TwapPlanError(
            f"interval_secs={_rust_f64(interval)} exceeds the clock timestamp headroom"
        )

    quantities = [per_slice] * count
    if remainder > 0:
        try:
            quantities.append(_make_qty(remainder, spec))
        except ValueError as exc:
            raise TwapPlanError(f"invalid qty_remainder={remainder}: {exc}") from None
    scheduled = sum(quantities, Decimal(0))
    if scheduled != total:
        raise TwapPlanError(f"scheduled quantity {scheduled} does not equal order quantity {total}")
    if len(quantities) == 1:
        return TwapPlan(horizon, interval, interval_ns, (TwapSlice(0, 0, total),), "single_slice")
    slices = tuple(TwapSlice(i, i * interval_ns, qty) for i, qty in enumerate(quantities))
    return TwapPlan(horizon, interval, interval_ns, slices)


# --- order-level API shared by the simulated and the native broker ----------------------------

_ABSENT = object()
_PARAM_KEYS = ("horizon_secs", "interval_secs")
EXECUTION_CONTROL_KEYS = frozenset({"execution", *_PARAM_KEYS})


@dataclass(frozen=True)
class ExecutionSpec:
    """A validated execution algorithm choice for one order."""

    algorithm: str
    horizon_secs: float
    interval_secs: float

    def native_params(self) -> dict[str, str]:
        """``exec_algorithm_params`` as Nautilus expects them (round-trip exact float text)."""
        return {"horizon_secs": repr(self.horizon_secs), "interval_secs": repr(self.interval_secs)}


def _seconds(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        raise TypeError(f"{name} must be a finite positive number of seconds")
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{name} must be a finite positive number of seconds")
    return number


def make_execution_spec(
    algorithm: object, horizon_secs: object, interval_secs: object,
) -> ExecutionSpec:
    """Validate ``twap`` horizon and interval and return the execution spec."""
    if algorithm != "twap" or type(algorithm) is not str:
        raise ValueError("execution must be 'twap' or None")
    if horizon_secs is None or interval_secs is None:
        raise ValueError("twap requires both horizon_secs and interval_secs")
    horizon = _seconds("horizon_secs", horizon_secs)
    interval = _seconds("interval_secs", interval_secs)
    if horizon < interval:
        raise ValueError("horizon_secs must be greater than or equal to interval_secs")
    return ExecutionSpec("twap", horizon, interval)


def resolve_order_execution(
    default: ExecutionSpec | None, controls: dict, *, standalone_market: bool,
) -> ExecutionSpec | None:
    """Consume ``execution``/``horizon_secs``/``interval_secs`` from the order controls.

    * ``execution`` absent: the broker default applies to standalone Market orders only; per-order
      seconds without ``execution="twap"`` are an error.
    * ``execution=None``: plain order, seconds are an error.
    * ``execution="twap"``: per-order seconds override the default's; both must end up known.
    A TWAP request on anything but a standalone Market order is rejected, never skipped.
    """
    choice = controls.pop("execution", _ABSENT)
    horizon = controls.pop("horizon_secs", None)
    interval = controls.pop("interval_secs", None)
    if choice is not _ABSENT and choice is not None and (
        "exec_algorithm_id" in controls or "exec_algorithm_params" in controls
    ):
        raise ValueError(
            "execution= cannot be combined with native exec_algorithm_id/exec_algorithm_params"
        )
    if choice is _ABSENT:
        if horizon is not None or interval is not None:
            raise ValueError("horizon_secs/interval_secs require execution='twap'")
        if default is None or not standalone_market:
            return None
        if "exec_algorithm_id" in controls:  # an explicit native choice outranks the broker default
            return None
        return default
    if choice is None:
        if horizon is not None or interval is not None:
            raise ValueError("horizon_secs/interval_secs cannot be combined with execution=None")
        return None
    if not standalone_market:
        raise ValueError("execution='twap' supports standalone Market orders only")
    base_h = default.horizon_secs if default is not None else None
    base_i = default.interval_secs if default is not None else None
    return make_execution_spec(choice, horizon if horizon is not None else base_h,
                               interval if interval is not None else base_i)


class ExecutionBroker:
    """``setexecution`` for both built-in brokers (one implementation, like ``setrisk``)."""

    _execution_default: ExecutionSpec | None = None
    _execution_started = False
    # Set by a facade that offers no execution algorithms; ``setexecution`` then refuses.
    execution_unavailable_reason: str | None = None

    def setexecution(
        self,
        algorithm: object = None,
        *,
        horizon_secs: object = None,
        interval_secs: object = None,
    ):
        """Set (``"twap"`` with seconds) or clear (``None``) the default for Market orders."""
        if self.execution_unavailable_reason is not None:
            raise NotImplementedError(self.execution_unavailable_reason)
        if self._execution_started:
            raise RuntimeError("setexecution must be called before the broker starts")
        if algorithm is None:
            if horizon_secs is not None or interval_secs is not None:
                raise ValueError("setexecution(None) takes no parameters")
            self._execution_default = None
            return
        self._execution_default = make_execution_spec(algorithm, horizon_secs, interval_secs)
