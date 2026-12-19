"""Commission and slippage models using signed trade directions and quote-currency costs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

BUY_SIDE = 1
SELL_SIDE = 2


@dataclass(frozen=True)
class FixedSlippage:
    """Shift a fill price by a fixed amount against the trading direction."""
    amount: float = 0.0

    def apply(self, price: float, side: int, order: Any = None) -> float:
        """Add the fixed amount for buys and subtract it for sells."""
        adj = float(self.amount)
        return price + adj if side == BUY_SIDE else price - adj


@dataclass(frozen=True)
class PercentSlippage:
    """Apply adverse slippage as a fraction of the unadjusted fill price."""
    ratio: float = 0.0

    def apply(self, price: float, side: int, order: Any = None) -> float:
        """Shift the price by price times ratio, upward for buys and downward for sells."""
        adj = float(price) * float(self.ratio)
        return price + adj if side == BUY_SIDE else price - adj


@dataclass
class BarRangeSlippage:
    """Draw seeded adverse slippage from the current high-low range."""
    ratio: float = 0.0
    seed: int | None = None

    def __post_init__(self) -> None:
        """Create the per-model random generator from the optional seed."""
        self._rng = np.random.default_rng(self.seed)

    def apply(self, price: float, side: int, order: Any = None) -> float:
        """Use a random fraction of the bar range; missing range data gives zero adjustment."""
        data = getattr(order, "data", None)
        high = getattr(data, "high", None)
        low = getattr(data, "low", None)
        try:
            bar_range = float(high[0]) - float(low[0])
        except Exception:
            bar_range = 0.0
        adj = float(self._rng.random()) * bar_range * float(self.ratio)
        slipped = price + adj if side == BUY_SIDE else price - adj
        return round(slipped, 6)


@dataclass(frozen=True)
class FixedCommission:
    """Charge a fixed quote-currency amount per fill, independent of trade size."""
    amount: float = 0.0

    def calculate(self, size: float, price: float, side: int) -> float:
        """Return the configured flat charge for this fill."""
        return float(self.amount)

    def as_config(self) -> float:
        """Expose the flat charge as a scalar broker configuration value."""
        return float(self.amount)


@dataclass(frozen=True)
class PercentCommission:
    """Charge a fraction of absolute traded notional."""
    ratio: float = 0.0

    def calculate(self, size: float, price: float, side: int) -> float:
        """Multiply absolute size by fill price and the commission ratio."""
        return abs(float(size)) * float(price) * float(self.ratio)

    def as_config(self) -> float:
        """Expose the notional commission ratio for broker configuration."""
        return float(self.ratio)


@dataclass(frozen=True)
class TieredCommission:
    """Select a notional commission rate from ascending threshold tiers."""
    tiers: list[tuple[float, float]]

    def calculate(self, size: float, price: float, side: int) -> float:
        """Apply the highest reached threshold rate; notional below all tiers costs zero."""
        notional = abs(float(size)) * float(price)
        ratio = 0.0
        for threshold, tier_ratio in sorted(self.tiers, key=lambda item: item[0]):
            if notional >= threshold:
                ratio = float(tier_ratio)
        return notional * ratio


@dataclass(frozen=True)
class CNAStockCommission:
    """Combine minimum brokerage, transfer fees, and sell-side stamp tax for A shares."""
    commission_rate: float = 0.00025
    min_commission: float = 5.0
    stamp_tax_rate: float = 0.001
    transfer_fee_rate: float = 0.00002

    def calculate(self, size: float, price: float, side: int) -> float:
        """Sum brokerage, transfer fees, and applicable stamp tax, rounded to six decimals."""
        notional = abs(float(size)) * float(price)
        commission = max(notional * self.commission_rate, self.min_commission)
        transfer_fee = notional * self.transfer_fee_rate
        stamp_tax = notional * self.stamp_tax_rate if side == SELL_SIDE else 0.0
        return round(commission + transfer_fee + stamp_tax, 6)


@dataclass(frozen=True)
class MeasuredCosts:
    """Backtest cost parameters measured from live execution, replayable by version.

    ``slippage_ratio`` and ``commission_ratio`` are per-side fractions of the fill price/notional (1 bp = 0.0001).
    ``version`` identifies the measurement (for example its as-of day) so a historical backtest can be replayed with
    exactly the costs that were current then; ``samples`` is the number of fills behind the measurement.
    """
    version: str
    slippage_ratio: float = 0.0
    commission_ratio: float = 0.0
    samples: int = 0

    def __post_init__(self) -> None:
        """Reject non-finite, negative or implausible (>= 100%) ratios and an empty version."""
        if not isinstance(self.version, str) or not self.version:
            raise ValueError("measured costs need a version")
        for name in ("slippage_ratio", "commission_ratio"):
            value = float(getattr(self, name))
            if not np.isfinite(value) or not 0.0 <= value < 1.0:
                raise ValueError(f"{name} must be finite and within [0, 1)")
        if int(self.samples) < 0:
            raise ValueError("samples must not be negative")

    @classmethod
    def from_params(cls, params: dict[str, Any]) -> "MeasuredCosts":
        """Build from a plain mapping with ``version``, ``slippage_bps``, ``commission_bps`` and ``samples``."""
        return cls(
            version=str(params["version"]),
            slippage_ratio=float(params.get("slippage_bps", 0.0)) / 10000.0,
            commission_ratio=float(params.get("commission_bps", 0.0)) / 10000.0,
            samples=int(params.get("samples", 0)),
        )

    @property
    def round_trip_bps(self) -> float:
        """Total cost of one entry plus one exit in basis points (slippage and commission on both sides)."""
        return 2.0 * (self.slippage_ratio + self.commission_ratio) * 10000.0

    def slippage(self) -> PercentSlippage:
        """The per-side slippage model for the engine."""
        return PercentSlippage(self.slippage_ratio)

    def commission(self) -> PercentCommission:
        """The per-side commission model."""
        return PercentCommission(self.commission_ratio)

    def configure(self, broker: Any) -> None:
        """Apply the slippage and commission to a broker before the run starts."""
        broker.configure_matching(slippage=self.slippage())
        broker.setcommission(commission=self.commission_ratio)


SlippageModel = FixedSlippage | PercentSlippage | BarRangeSlippage
CommissionModel = (
    FixedCommission | PercentCommission | TieredCommission | CNAStockCommission
)


__all__ = [
    "BUY_SIDE",
    "SELL_SIDE",
    "BarRangeSlippage",
    "CNAStockCommission",
    "CommissionModel",
    "FixedCommission",
    "FixedSlippage",
    "MeasuredCosts",
    "PercentCommission",
    "PercentSlippage",
    "SlippageModel",
    "TieredCommission",
]
