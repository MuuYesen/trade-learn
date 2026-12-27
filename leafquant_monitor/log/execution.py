"""Execution cost formulas shared by log rendering (console, CLI, Ledger), Monitor, and Batcher.

Single source of truth for per-fill slippage and markout (docs/指标与计算口径.md 执行成本与滑点).
"""
from __future__ import annotations

from decimal import Decimal, InvalidOperation, ROUND_HALF_EVEN, localcontext

_SIDES = {"BUY": 1, "SELL": -1}


def side_sign(side):
    """+1 for BUY, -1 for SELL (any case); anything else is unknown."""
    return _SIDES.get(side.upper()) if isinstance(side, str) else None


def _move_bps(sign, value, base):
    if sign not in (1, -1) or value is None or base is None:
        return None
    try:
        if value <= 0 or base <= 0:
            return None
        return sign * (value - base) / base * 10000
    except (TypeError, ArithmeticError):
        return None


def slippage_bps(side, price, reference):
    """Adverse slippage of one fill in bps against its recorded reference (negative = price improvement)."""
    return _move_bps(side_sign(side), price, reference)


def markout_bps(side, price, future_price):
    """Signed price drift after a fill in bps (positive = favourable to the fill's side)."""
    return _move_bps(side_sign(side), future_price, price)


def format_slippage_bps(raw_bps) -> str:
    """Display slippage using the notification convention: negated (price improvement positive, adverse negative,
    no '+' sign), rounded half-even to 3 decimal places, zero as '0'."""
    if raw_bps is None:
        return "NA"
    try:
        with localcontext() as ctx:
            ctx.prec = 300
            negated = -Decimal(str(raw_bps))
            if not negated.is_finite():
                return "NA"
            if negated == 0:
                return "0"
            unit = Decimal("0.001")
            if abs(negated) < unit:
                return ">-0.001" if negated < 0 else "<0.001"
            return format(negated.quantize(unit, rounding=ROUND_HALF_EVEN), "f")
    except (InvalidOperation, TypeError, ValueError):
        return "NA"
