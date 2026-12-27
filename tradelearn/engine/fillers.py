"""Backtrader ``fillers`` namespace: parameter objects only; the native matcher applies them."""

import math
from types import SimpleNamespace


class FixedBarPerc:
    """Execute at most ``perc`` percent of each bar's volume (shared by all orders of that bar).

    The object only carries the parameter; ``broker.set_filler`` hands it to the native matcher.
    Backtrader applies the cap per order; TL shares one budget per symbol and bar.
    """

    _tl_filler = "FixedBarPerc"

    def __init__(self, perc: float = 100.0):
        if isinstance(perc, bool) or not isinstance(perc, (int, float)) or not math.isfinite(perc):
            raise ValueError("FixedBarPerc perc must be a finite number")
        if not 0.0 <= perc <= 100.0:
            raise ValueError("FixedBarPerc perc must be within 0-100")
        self.p = self.params = SimpleNamespace(perc=float(perc))


__all__ = ["FixedBarPerc"]
