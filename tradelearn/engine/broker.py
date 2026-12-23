"""Engine broker facade: the shared native broker plus explicit Backtrader gaps.

Backtrader's ``BackBroker`` public configuration methods that this backend does not implement fail loudly
here instead of surfacing as a bare ``AttributeError`` (or, worse, being accepted and ignored). The list is
the single source for those gaps; ``tests/unit/engine/test_bt_compat_matrix.py`` keeps it in step with
the installed official ``backtrader``.
"""

from tradelearn.backtest.broker import RustBroker

#: Public BackBroker methods that are not implemented, with the reason shown to the caller.
UNIMPLEMENTED_BROKER_METHODS = {
    "set_slippage_fixed": "use broker.configure_matching(slippage=FixedSlippage(...))",
    "set_slippage_perc": "use broker.configure_matching(slippage=PercentSlippage(...))",
    "set_filler": "orders fill in full against OHLCV bars",
    "set_coo": "broker-level cheat-on-open is not qualified",
    "set_shortcash": "short-cash accounting is not configurable",
    "set_checksubmit": "submission margin checks are not configurable",
    "set_eosbar": "end-of-session bar handling is not configurable",
    "seteosbar": "end-of-session bar handling is not configurable",
    "set_int2pnl": "interest accounting is not configurable",
    "set_fund_history": "fund history replay is not implemented",
    "add_order_history": "order history replay is not implemented",
    "get_leverage": "leveraged valuation is not implemented",
    "get_value_lever": "leveraged valuation is not implemented",
}


def _unimplemented(name: str, reason: str):
    def method(self, *args, **kwargs):
        raise NotImplementedError(f"BackBroker.{name} is not implemented: {reason}")

    method.__name__ = name
    method.__qualname__ = f"BackBroker.{name}"
    return method


class BackBroker(RustBroker):
    """Broker bound to ``engine.Cerebro``; Backtrader gaps raise ``NotImplementedError``."""


for _name, _reason in UNIMPLEMENTED_BROKER_METHODS.items():
    setattr(BackBroker, _name, _unimplemented(_name, _reason))
del _name, _reason
