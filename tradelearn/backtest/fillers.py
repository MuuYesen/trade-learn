"""Volume fillers: Backtrader-style parameter objects, executed by the native matcher."""

import math
from types import SimpleNamespace


class FixedBarPerc:
    """Execute at most ``perc`` percent of each bar's volume (shared by all orders of that bar).

    The object only carries the parameter; ``RustBroker.set_filler`` hands it to the native matcher,
    which applies it to every order of the bar. Backtrader applies the same cap per order; TL shares
    one budget per symbol and bar, so two orders cannot together exceed the bar's volume.
    """

    def __init__(self, perc: float = 100.0):
        if isinstance(perc, bool) or not isinstance(perc, (int, float)) or not math.isfinite(perc):
            raise ValueError("FixedBarPerc perc must be a finite number")
        if not 0.0 <= perc <= 100.0:
            raise ValueError("FixedBarPerc perc must be within 0-100")
        self.p = self.params = SimpleNamespace(perc=float(perc))


__all__ = ["FixedBarPerc"]
