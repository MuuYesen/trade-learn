"""Order-sizing contract shared by the Engine, Lite and native runtimes."""
from __future__ import annotations

import logging
import math
from decimal import Decimal, DecimalException, localcontext
from time import time_ns
from typing import Any

from tradelearn.backtest.models import Order
from tradelearn.core.local_risk import decimal_fact

_LOG = logging.getLogger(__name__)
_NO_PROTECTION_LEG = object()


class Sizer:
    """Minimalist sizer interface."""

    def __init__(self, **kwargs) -> None:
        self.strategy: Any = None
        self.broker: Any = None

    def _set(self, strategy: Any, broker: Any) -> None:
        """Bind the owning strategy and broker."""
        self.strategy = strategy
        self.broker = broker

    def set(self, strategy, broker):
        """Bind the owning strategy and broker."""
        self._set(strategy, broker)

    def getsizing(self, data: Any, isbuy: bool, **kwargs: Any) -> float:
        """Calculate the size for an order."""
        return 1.0


class FixedSize(Sizer):
    """Shared fixed-size sizer used by runtime facades."""

    def __init__(self, stake: float = 1.0, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.stake = stake

    def getsizing(self, data: Any, isbuy: bool, **kwargs: Any) -> float:
        """Return the fixed stake."""
        return float(self.stake)


def _sizing_number(value, field, *, positive=False):
    """Read a finite decimal and reject missing or invalid economic facts."""
    result = decimal_fact(value)
    if result is None or (positive and result <= 0):
        requirement = "positive finite" if positive else "finite"
        raise ValueError(f"RiskSizer requires {requirement} {field}")
    return result


class RiskSizer(Sizer):
    """Size one order against an equity budget at an absolute stop price."""

    def __init__(self, *, risk_per_trade=0.01, stop=None):
        super().__init__()
        risk = _sizing_number(risk_per_trade, "risk_per_trade", positive=True)
        if risk > 1:
            raise ValueError("RiskSizer risk_per_trade must be at most 1")
        if not callable(stop):
            stop = _sizing_number(stop, "stop price", positive=True)
        self._risk_per_trade = risk
        self._stop = stop

    def getsizing(self, data, isbuy):
        """Estimate sizing at the latest delivered close."""
        return self._size_order(data, isbuy, None, None, None)

    def _size_order(
        self, data, isbuy, exectype, price, pricelimit, *, protection=_NO_PROTECTION_LEG,
    ):
        """Size one order, log the decision, and re-raise invalid input with the symbol."""
        symbol = getattr(data, "_name", None)
        facts = {
            "sizer": type(self).__name__,
            "symbol": symbol,
            "side": "buy" if isbuy else "sell",
            "decision_ts_ns": time_ns(),
            "risk_per_trade": self._risk_per_trade,
        }
        try:
            quantity, reason = self._calculate(
                data, isbuy, exectype, price, pricelimit, protection, facts,
            )
        except (ValueError, DecimalException) as error:
            facts.update(outcome="error", reason=str(error))
            _LOG.debug("Sizing decision %s", facts)
            raise ValueError(f"RiskSizer for {symbol}: {error}") from error
        facts.update(final_qty=quantity, outcome="sized" if quantity else "no_order", reason=reason)
        _LOG.log(logging.DEBUG if quantity else logging.WARNING, "Sizing decision %s", facts)
        return quantity

    def _calculate(self, data, isbuy, exectype, price, pricelimit, protection, facts):
        """Return ``(quantity, reason)`` from validated entry, stop, account and instrument."""
        if data is None or (hasattr(data, "__len__") and len(data) == 0):
            raise ValueError("a delivered bar is required")
        if exectype in (None, Order.Market):
            entry_source, price = "bar_close", data.close[0]
        elif exectype == Order.Limit:
            entry_source = "limit"
        elif exectype == Order.Stop:
            entry_source = "trigger"
        elif exectype == Order.StopLimit:
            entry_source, price = "execution_limit", pricelimit
        else:
            raise ValueError("implicit size is unsupported for this order type")
        entry = _sizing_number(price, "entry price", positive=True)
        stop = self._stop(self.strategy, data, isbuy) if callable(self._stop) else self._stop
        stop = _sizing_number(stop, "stop price", positive=True)
        facts.update(entry_source=entry_source, entry=entry, stop=stop)
        if (isbuy and stop >= entry) or (not isbuy and stop <= entry):
            direction = "below" if isbuy else "above"
            raise ValueError(f"stop price must be {direction} the entry price")
        if protection is not _NO_PROTECTION_LEG and decimal_fact(protection) != stop:
            raise ValueError("bracket Stop price must match the sizing stop")

        getaccount = getattr(self.broker, "getaccount", None)
        getinstrument = getattr(self.broker, "getinstrument", None)
        if not callable(getaccount) or not callable(getinstrument):
            raise ValueError("broker account and instrument facts are required")
        account = getaccount()
        if account.get("stale") or account.get("unavailable"):
            raise ValueError("account equity is stale or unavailable")
        equity = _sizing_number(account.get("equity"), "account equity")
        currency = account.get("currency")
        if not isinstance(currency, str) or not currency:
            raise ValueError("account currency is unavailable")
        instrument = getinstrument(data)
        if instrument.get("settlement_currency") != currency:
            raise ValueError("instrument settlement currency must match the account currency")
        if instrument.get("is_inverse") or instrument.get("is_quanto"):
            raise ValueError("a linear instrument is required")
        multiplier = _sizing_number(instrument.get("multiplier"), "multiplier", positive=True)
        increment = _sizing_number(
            instrument.get("size_increment"), "size_increment", positive=True,
        )
        minimum = instrument.get("min_quantity")
        maximum = instrument.get("max_quantity")
        if minimum is not None:
            minimum = _sizing_number(minimum, "min_quantity", positive=True)
        if maximum is not None:
            maximum = _sizing_number(maximum, "max_quantity", positive=True)
        if minimum is not None and maximum is not None and minimum > maximum:
            raise ValueError("min_quantity exceeds max_quantity")
        facts.update(
            equity=equity, currency=currency, multiplier=multiplier,
            qty_increment=increment, qty_min=minimum, qty_max=maximum,
        )
        if account.get("account_ts_init") is not None:
            facts["account_ts_ns"] = account["account_ts_init"]

        with localcontext() as ctx:
            ctx.prec = 80
            budget = max(equity, Decimal(0)) * self._risk_per_trade
            loss = abs(entry - stop) * multiplier
            facts.update(risk_budget=budget, loss_per_unit=loss)
            if equity <= 0:
                return 0.0, "non_positive_equity"
            raw_qty = budget / loss
            steps = budget // (loss * increment)
            if maximum is not None:
                steps = min(steps, maximum // increment)
            quantity = steps * increment
        facts["raw_qty"] = raw_qty
        if quantity == 0:
            return 0.0, "below_quantity_increment"
        if minimum is not None and quantity < minimum:
            return 0.0, "below_minimum_quantity"
        result = float(quantity)
        if not math.isfinite(result) or decimal_fact(result) != quantity:
            raise ValueError("quantity cannot be represented without changing the sizing result")
        return result, None
