"""Backtrader sizing protocol; execution stays in the bound broker."""
from tradelearn.backtest.sizer import RiskSizer as CoreRiskSizer
from tradelearn.backtest.sizer import Sizer as CoreSizer
from tradelearn.engine.base import MetaParams, Params, collect_param_defaults


class Sizer(CoreSizer, metaclass=MetaParams):
    """Base class of Backtrader-style sizers, with params and a bound broker."""

    params = ()

    def _base_init(self, **kwargs):
        """Build the params object from class defaults and keyword overrides."""
        self.params = self.p = Params(collect_param_defaults(type(self))[1], **kwargs)

    def __init__(self):
        super().__init__()

    def getsizing(self, data, isbuy):
        """Return the signed order size for ``data`` from broker cash and commission info."""
        return self._getsizing(
            self.broker.getcommissioninfo(data), self.broker.getcash(), data, isbuy,
        )

    def _getsizing(self, comminfo, cash, data, isbuy):
        """Compute the size; subclasses must implement it."""
        raise NotImplementedError('Sizer subclasses must implement _getsizing')


class FixedSize(Sizer):
    """Return a fixed stake, optionally split into tranches."""

    params = (("stake", 1), ("tranches", 1))

    def _getsizing(self, comminfo, cash, data, isbuy):
        """Return the stake, or one tranche of it when ``tranches > 1``."""
        return abs(int(self.p.stake/self.p.tranches)) if self.p.tranches > 1 else self.p.stake

    def setsizing(self, stake):
        """Replace the stake, or shrink it to one tranche as Backtrader does."""
        self.p.stake = abs(int(self.p.stake/self.p.tranches)) if self.p.tranches > 1 else stake


class PercentSizer(Sizer):
    """Size a flat feed as a percentage of cash; an open feed returns its position."""

    params = (("percents", 20), ("retint", False))

    def _getsizing(self, comminfo, cash, data, isbuy):
        """Return the held size, or the cash percentage converted at the close."""
        position = self.broker.getposition(data)
        size = position.size if position else (cash / data.close[0]) * (self.p.percents / 100)
        return int(size) if self.p.retint else size


class AllInSizer(PercentSizer):
    """Use all available cash by default."""

    params = (("percents", 100),)


class PercentSizerInt(PercentSizer):
    """Percentage sizing with truncation toward zero by default."""

    params = (("retint", True),)


class AllInSizerInt(PercentSizerInt):
    """Use all available cash by default and truncate toward zero."""

    params = (("percents", 100),)


class FixedReverser(Sizer):
    """Return one stake when flat and two stakes when holding the target feed."""

    params = (("stake", 1),)

    def _getsizing(self, comminfo, cash, data, isbuy):
        """Return one stake when flat and two when the target feed is held."""
        return self.p.stake * (1 + bool(self.strategy.getposition(data).size))


class FixedSizeTarget(Sizer):
    """Return a fixed target, optionally built in tranches on the primary feed."""

    params = (("stake", 1), ("tranches", 1))

    def _getsizing(self, comminfo, cash, data, isbuy):
        """Return the stake, or the next tranche toward it from the primary position."""
        if self.p.tranches <= 1:
            return self.p.stake
        tranche = abs(int(self.p.stake / self.p.tranches))
        return min(self.strategy.position.size + tranche, self.p.stake)

    def setsizing(self, stake):
        """Set the stake or advance its existing tranche, as in Backtrader."""
        self.p.stake = self._getsizing(None, None, None, None) if self.p.tranches > 1 else stake


class RiskSizer(CoreRiskSizer, Sizer):
    """Size a position from equity, stop price, and instrument terms."""

    params = (("risk_per_trade", 0.01), ("stop", None))

    def __init__(self):
        """Pass the bound params to the shared risk calculation."""
        super().__init__(risk_per_trade=self.p.risk_per_trade, stop=self.p.stop)


__all__ = [
    "AllInSizer", "AllInSizerInt", "FixedReverser", "FixedSize", "FixedSizeTarget",
    "PercentSizer", "PercentSizerInt", "RiskSizer", "Sizer",
]
