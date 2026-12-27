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
from dataclasses import dataclass
from decimal import ROUND_FLOOR, ROUND_HALF_EVEN, Decimal, localcontext
from typing import Mapping

__all__ = [
    "MAX_TWAP_SLICES",
    "QuantitySpec",
    "TwapPlan",
    "TwapPlanError",
    "TwapSlice",
    "interval_to_ns",
    "parse_twap_params",
    "plan_twap",
]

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
        if not isinstance(self.size_increment, Decimal) or not self.size_increment.is_finite() or self.size_increment <= 0:
            raise ValueError("size_increment must be a positive finite Decimal")
        if self.min_quantity is not None and (
            not isinstance(self.min_quantity, Decimal) or not self.min_quantity.is_finite() or self.min_quantity <= 0
        ):
            raise ValueError("min_quantity must be a positive finite Decimal or None")
        if self.increment_precision > self.size_precision:
            raise ValueError("size_increment has more decimals than size_precision")

    @property
    def increment_precision(self) -> int:
        """Decimal places of ``size_increment`` ignoring trailing zeros (rc7 min_size_increment_precision)."""
        return max(0, -self.size_increment.normalize().as_tuple().exponent)


@dataclass(frozen=True)
class TwapSlice:
    """One release: ``seq`` 0 is immediate; the last slice is the primary order itself."""

    seq: int
    offset_ns: int
    qty: Decimal


@dataclass(frozen=True)
class TwapPlan:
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
    """``try_make_qty_from_decimal``: ties-to-even at increment precision, zero from positive is an error."""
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
        raise TwapPlanError(f"num_intervals={count} exceeds the supported maximum {MAX_TWAP_SLICES}")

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
        raise TwapPlanError(f"interval_secs={_rust_f64(interval)} exceeds the clock nanosecond range")
    if now_ns is not None and now_ns + interval_ns > _U64_MAX:
        raise TwapPlanError(f"interval_secs={_rust_f64(interval)} exceeds the clock timestamp headroom")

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
