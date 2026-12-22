"""Backtrader compatibility matrix: every public official interface is parity-tested, raises, or is n/a.

The matrix itself lives in ``bt_compat_matrix.py``. This module (1) fails when the installed official
backtrader exposes an item the matrix does not list (or the matrix lists something that no longer exists),
(2) checks every ``parity`` citation resolves to a real test or scenario, (3) runs every ``parity`` scenario on
both official backtrader and ``tradelearn.engine`` and compares the results, (4) calls every ``raises`` entry and
asserts the error, and (5) keeps the table in ``docs/guides/engine.md`` in step with the matrix.
"""

from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import backtrader as official
import pandas as pd
import pytest

from tests.unit.engine import bt_compat_matrix as matrix
from tradelearn import engine as tl

TESTS_ROOT = Path(__file__).resolve().parents[2]
OPENS = [10.0 + i for i in range(10)]
TERMINAL = {"Completed", "Expired", "Canceled", "Margin", "Rejected", "Partial"}


def _frame() -> pd.DataFrame:
    frame = pd.DataFrame(
        {"open": OPENS, "high": [o + 1.5 for o in OPENS], "low": [o - 1.5 for o in OPENS],
         "close": [o + 0.5 for o in OPENS]},
        index=pd.date_range("2026-01-01", periods=len(OPENS)),
    )
    frame["volume"] = 100.0
    return frame


# --------------------------------------------------------------------------------------------------------------
# Scenario runner: one tiny backtest executed on official backtrader and on tradelearn.engine
# --------------------------------------------------------------------------------------------------------------
@dataclass
class Scenario:
    steps: dict[int, Callable[[Any, Any, dict], Any]]
    cerebro: dict = field(default_factory=dict)
    setup: Callable[[Any], None] | None = None
    account: bool = False
    info: bool = False
    observers: bool = False
    order_trace: bool = False
    frame: Callable[[], pd.DataFrame] = _frame


def _run(api, scenario: Scenario) -> dict:
    result: dict[str, Any] = {"events": [], "errors": [], "account": [], "info": {}}
    memory: dict = {}
    traces: dict[int, list[tuple]] = {}
    orders = []

    class Probe(api.Strategy):
        def next(self):
            step = scenario.steps.get(len(self))
            if step is not None:
                try:
                    returned = step(self, api, memory)
                except Exception as error:
                    result["errors"].append((len(self), type(error).__name__))
                else:
                    if scenario.order_trace and returned is not None:
                        batch = returned if isinstance(returned, list) else [returned]
                        orders.extend(order for order in batch if order is not None)
                    if scenario.info and hasattr(returned, "info"):
                        result["info"] = dict(returned.info)
            if scenario.account:
                broker, data = self.broker, self.data
                values = (
                    broker.getcash(), broker.get_cash(), broker.getvalue(), broker.get_value(),
                    broker.getvalue(mkt=True) + 0.0, broker.getvalue(lever=True), broker.getvalue(datas=[data]),
                    broker.get_value(datas=[data], mkt=True) + 0.0, broker.getposition(data).size,
                    broker.getcommissioninfo(data).getcommission(2, 10.0),
                )
                result["account"].append((len(self), *(round(float(v), 6) for v in values)))

        def notify_order(self, order):
            if scenario.order_trace:
                size = order.executed.size
                traces.setdefault(order.ref, []).append((
                    order.getstatusname(), len(self), size, order.executed.price,
                    order.executed.dt if size else None,
                ))
            if order.getstatusname() in TERMINAL:
                result["events"].append((order.getstatusname(), round(order.executed.size),
                                         round(order.executed.price, 6), len(self)))

    cerebro = api.Cerebro(**{"stdstats": False, **scenario.cerebro})
    cerebro.broker.setcash(100000.0)
    if scenario.setup:
        scenario.setup(cerebro.broker)
    cerebro.adddata(api.feeds.PandasData(dataname=scenario.frame(), name="d"))
    cerebro.addstrategy(Probe)
    strategies = cerebro.run()
    result["events"].sort()
    if scenario.observers:
        observers = strategies[0].observers
        registered = dict(observers.getitems())
        # BT exposes a per-data observer group by attribute, outside getitems().
        if isinstance(buysell := getattr(observers, "buysell", None), list):
            registered["buysell"] = buysell[0]
        result["observers"] = {name: type(obs).__name__ for name, obs in registered.items()}
    if scenario.order_trace:
        result["orders"] = [(order.getstatusname(), traces.get(order.ref, [])) for order in orders]
    return result


def _once(call, bar=2):
    return Scenario({bar: call})


def _held(call, bar=5):
    """Hold two units from bar 2, then run ``call`` on ``bar``."""
    return Scenario({2: lambda s, a, m: s.buy(size=2), bar: call})


def _close(s):
    return float(s.data.close[0])


_day = dt.timedelta(days=1)
SCENARIOS: dict[str, Scenario] = {
    "market_buy": _once(lambda s, a, m: s.buy(size=1)),
    "size_from_sizer": _once(lambda s, a, m: s.buy()),
    "size_negative": _once(lambda s, a, m: s.buy(size=-1)),
    "size_zero": _once(lambda s, a, m: s.buy(size=0)),
    "data_feed": _once(lambda s, a, m: s.buy(data=s.data, size=1)),
    "data_name": _once(lambda s, a, m: s.buy(data="d", size=1)),
    "price_ignored_on_market": _once(lambda s, a, m: s.buy(size=1, price=5.0)),
    "exectype_close": _once(lambda s, a, m: s.buy(size=1, exectype=a.Order.Close)),
    "exectype_limit": _once(lambda s, a, m: s.buy(size=1, exectype=a.Order.Limit, price=_close(s) - 1)),
    "exectype_stop": _once(lambda s, a, m: s.buy(size=1, exectype=a.Order.Stop, price=_close(s) + 1)),
    # Stop below the open of the next bar: the stop triggers on the opening gap.
    "exectype_stoplimit_gap": _once(lambda s, a, m: s.buy(
        size=1, exectype=a.Order.StopLimit, price=_close(s) - 1, plimit=_close(s) + 3)),
    "exectype_stoptrail": _once(lambda s, a, m: s.buy(size=1, exectype=a.Order.StopTrail, trailamount=1.0)),
    "trailpercent": _once(lambda s, a, m: s.buy(size=1, exectype=a.Order.StopTrail, trailpercent=0.05)),
    "exectype_stoptraillimit": _once(lambda s, a, m: s.buy(
        size=1, exectype=a.Order.StopTrailLimit, trailamount=1.0, price=_close(s) - 1, plimit=_close(s) - 2)),
    "valid_timedelta": _once(lambda s, a, m: s.buy(size=1, exectype=a.Order.Limit, price=1.0, valid=_day)),
    "valid_datetime": _once(lambda s, a, m: s.buy(
        size=1, exectype=a.Order.Limit, price=1.0, valid=dt.datetime(2026, 1, 5))),
    "valid_date": _once(lambda s, a, m: s.buy(size=1, exectype=a.Order.Limit, price=1.0, valid=dt.date(2026, 1, 5))),
    "valid_float": _once(lambda s, a, m: s.buy(
        size=1, exectype=a.Order.Limit, price=1.0, valid=official.date2num(dt.datetime(2026, 1, 5)))),
    "valid_day": _once(lambda s, a, m: s.buy(size=1, exectype=a.Order.Limit, price=1.0, valid=a.Order.DAY)),
    "valid_past": _once(lambda s, a, m: s.buy(
        size=1, exectype=a.Order.Limit, price=1.0, valid=dt.datetime(2025, 1, 1))),
    "valid_zero": _once(lambda s, a, m: s.buy(size=1, exectype=a.Order.Limit, price=1.0, valid=0)),
    "valid_invalid_type": _once(lambda s, a, m: s.buy(size=1, exectype=a.Order.Limit, price=1.0, valid="x")),
    "oco_pair": _once(lambda s, a, m: s.buy(
        size=1, exectype=a.Order.Limit, price=_close(s) - 5,
        oco=s.buy(size=1, exectype=a.Order.Limit, price=_close(s) - 4))),
    "manual_bracket": _once(lambda s, a, m: _manual_bracket(s, a)),
    "unknown_kwargs_become_order_info": Scenario({2: lambda s, a, m: s.buy(size=1, foo=1)}, info=True),
    "close_all": _held(lambda s, a, m: s.close()),
    "close_size": _held(lambda s, a, m: s.close(size=1)),
    "close_data": _held(lambda s, a, m: s.close(data=s.data)),
    "close_exectype_close": _held(lambda s, a, m: s.close(exectype=a.Order.Close)),
    "close_limit": _held(lambda s, a, m: s.close(exectype=a.Order.Limit, price=1.0)),
    "close_valid": _held(lambda s, a, m: s.close(exectype=a.Order.Limit, price=1.0, valid=_day)),
    "close_unknown_kwargs": _held(lambda s, a, m: s.close(foo=1)),
    "order_target_size": _held(lambda s, a, m: s.order_target_size(data=s.data, target=5)),
    "order_target_size_zero": _held(lambda s, a, m: s.order_target_size(target=0)),
    "order_target_size_limit": _held(lambda s, a, m: s.order_target_size(
        target=5, exectype=a.Order.Limit, price=_close(s) - 1)),
    "order_target_size_valid": _held(lambda s, a, m: s.order_target_size(
        target=5, exectype=a.Order.Limit, price=1.0, valid=_day)),
    "order_target_value": _held(lambda s, a, m: s.order_target_value(data=s.data, target=100.0)),
    "order_target_value_price_limit": _held(lambda s, a, m: s.order_target_value(
        target=100.0, price=_close(s) - 1, exectype=a.Order.Limit)),
    "order_target_value_price_market": _held(lambda s, a, m: s.order_target_value(target=100.0, price=14.0)),
    "order_target_percent": _held(lambda s, a, m: s.order_target_percent(target=0.5)),
    "order_target_percent_data": _held(lambda s, a, m: s.order_target_percent(data=s.data, target=0.5)),
    "order_target_percent_price": _held(lambda s, a, m: s.order_target_percent(target=0.5, price=1.0)),
    "buy_bracket_limit_main": _once(lambda s, a, m: s.buy_bracket(
        size=1, price=_close(s) - 0.5, stopprice=_close(s) - 4, limitprice=_close(s) + 4)),
    "buy_bracket_market_main": _once(lambda s, a, m: s.buy_bracket(
        size=1, exectype=a.Order.Market, stopprice=_close(s) - 4, limitprice=_close(s) + 4)),
    "sell_bracket_market_main": _once(lambda s, a, m: s.sell_bracket(
        size=1, exectype=a.Order.Market, stopprice=_close(s) + 4, limitprice=_close(s) - 4)),
    "bracket_plimit": _once(lambda s, a, m: s.buy_bracket(
        size=1, price=12.0, plimit=13.0, exectype=a.Order.StopLimit, stopprice=1.0, limitprice=100.0)),
    "bracket_valid": _once(lambda s, a, m: s.buy_bracket(
        size=1, price=1.0, valid=_day, stopprice=1.0, limitprice=2.0)),
    "bracket_trailamount": _once(lambda s, a, m: s.buy_bracket(
        size=1, exectype=a.Order.StopTrail, trailamount=1.0, stopprice=1.0, limitprice=100.0)),
    "bracket_trailpercent": _once(lambda s, a, m: s.buy_bracket(
        size=1, exectype=a.Order.StopTrail, trailpercent=0.05, stopprice=1.0, limitprice=100.0)),
    "bracket_oargs": _once(lambda s, a, m: s.buy_bracket(
        size=1, exectype=a.Order.Market, stopprice=1.0, limitprice=100.0, oargs=dict(valid=_day))),
    "bracket_stopexec_none": _once(lambda s, a, m: s.buy_bracket(
        size=1, exectype=a.Order.Market, limitprice=100.0, stopexec=None)),
    "bracket_stopargs": _once(lambda s, a, m: s.buy_bracket(
        size=1, exectype=a.Order.Market, stopprice=1.0, limitprice=100.0,
        stopargs=dict(valid=dt.timedelta(days=30)))),
    "bracket_unknown_kwargs": _once(lambda s, a, m: s.buy_bracket(
        size=1, exectype=a.Order.Market, stopprice=1.0, limitprice=100.0, foo=1)),
    "broker_account_values": Scenario(
        {2: lambda s, a, m: s.buy(size=2), 5: lambda s, a, m: s.close()},
        setup=lambda broker: broker.setcommission(commission=0.001), account=True),
    "broker_cancel": Scenario(
        {2: lambda s, a, m: m.__setitem__("order", s.buy(size=1, exectype=a.Order.Limit, price=1.0)),
         3: lambda s, a, m: s.broker.cancel(m["order"])}),
    "runonce_false": Scenario({2: lambda s, a, m: s.buy(size=1)}, cerebro={"runonce": False}),
    "stdstats_false": Scenario({2: lambda s, a, m: s.buy(size=1)}, cerebro={"stdstats": False}, observers=True),
}


def _manual_bracket(s, a):
    c = _close(s)
    main = s.buy(size=1, transmit=False)
    stop = s.sell(size=1, price=c - 3, exectype=a.Order.Stop, parent=main, transmit=False)
    s.sell(size=1, price=c + 3, exectype=a.Order.Limit, parent=main, oco=stop, transmit=True)


@pytest.mark.parametrize("name", sorted(SCENARIOS))
def test_scenario_matches_official_backtrader(name):
    scenario = SCENARIOS[name]
    expected, actual = _run(official, scenario), _run(tl, scenario)
    assert actual == expected


# --------------------------------------------------------------------------------------------------------------
# The matrix itself
# --------------------------------------------------------------------------------------------------------------
def test_matrix_lists_exactly_the_official_public_surface():
    surface = matrix.official_surface()
    assert sorted(surface - matrix.MATRIX.keys()) == [], "official interfaces missing from the matrix"
    assert sorted(matrix.MATRIX.keys() - surface) == [], "matrix entries that no longer exist in official backtrader"


def test_matrix_is_pinned_to_the_tested_backtrader_version():
    assert official.__version__ == "1.9.78.123"


def _test_names() -> set[str]:
    names: set[str] = set()
    for path in TESTS_ROOT.rglob("test_*.py"):
        names.update(re.findall(r"^\s*def (test_\w+)\(", path.read_text(encoding="utf-8"), flags=re.M))
    return names


def test_parity_citations_resolve_to_existing_tests_or_scenarios():
    test_names, missing = _test_names(), []
    for key, entry in matrix.MATRIX.items():
        if entry.kind != matrix.PARITY:
            continue
        assert entry.detail, f"{key}: parity needs at least one citation"
        for citation in entry.detail:
            if citation.startswith("scenario:"):
                found = citation.removeprefix("scenario:") in SCENARIOS
            else:
                found = citation in test_names
            if not found:
                missing.append((key, citation))
    assert missing == []


def test_every_scenario_is_cited_by_the_matrix():
    cited = {c.removeprefix("scenario:") for e in matrix.MATRIX.values() if e.kind == matrix.PARITY
             for c in e.detail if c.startswith("scenario:")}
    assert sorted(set(SCENARIOS) - cited) == []


def test_not_applicable_entries_state_a_reason():
    for key, entry in matrix.MATRIX.items():
        if entry.kind == matrix.NA:
            assert isinstance(entry.detail, str) and len(entry.detail) > 20, key


RAISES = sorted(k for k, e in matrix.MATRIX.items() if e.kind == matrix.RAISES)


@pytest.mark.parametrize("key", RAISES)
def test_raises_entries_fail_loudly(key):
    call, reason, exception = matrix.MATRIX[key].detail
    assert reason
    with pytest.raises(exception):
        call()


def test_matrix_documentation_table_is_current():
    text = matrix.DOC.read_text(encoding="utf-8")
    assert matrix.render_block() in text, (
        "run: python -m tests.unit.engine.bt_compat_matrix --write")


# --------------------------------------------------------------------------------------------------------------
# Behavior fixed together with the matrix
# --------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", sorted(matrix.UNIMPLEMENTED_BROKER_METHODS))
def test_unimplemented_broker_methods_are_explicit_not_attribute_errors(name):
    broker = tl.Cerebro().broker
    assert callable(getattr(broker, name))
    with pytest.raises(NotImplementedError, match=name):
        getattr(broker, name)(*matrix._STUB_ARGS[name])


@pytest.mark.parametrize("exectype,kwargs", [
    ("StopTrail", {}), ("StopTrail", {"price": 11.0}), ("StopTrailLimit", {"price": 11.0, "plimit": 10.0}),
])
def test_trailing_orders_without_a_trail_distance_are_rejected_at_submission(exectype, kwargs):
    call = matrix.in_strategy(lambda s: s.buy(size=1, exectype=getattr(tl.Order, exectype), **kwargs))
    with pytest.raises(ValueError, match="trailamount or trailpercent"):
        call()


def test_extra_buy_keywords_are_kept_on_the_order_info_like_backtrader():
    expected = _run(official, SCENARIOS["unknown_kwargs_become_order_info"])["info"]
    assert expected == {"foo": 1}
    assert _run(tl, SCENARIOS["unknown_kwargs_become_order_info"])["info"] == expected


# --------------------------------------------------------------------------------------------------------------
# Order and observer regression tests against the fixed official release
# --------------------------------------------------------------------------------------------------------------
def _assert_full_order_parity(steps, **kwargs):
    scenario = Scenario(steps, order_trace=True, **kwargs)
    expected = _run(official, scenario)
    assert expected["errors"] == []
    assert expected["orders"]
    assert _run(tl, scenario) == expected
    return expected


@pytest.mark.parametrize("case,bar,limit,fill_bar,fill_price", [
    ("buy-at-stop", [12, 14, 11, 13], 13.5, 3, 13),
    ("buy-on-retrace", [12, 14, 10, 11], 11.5, 3, 11.5),
    ("buy-next-bar", [12, 14, 10, 13], 11.5, 4, 11.5),
    ("sell-at-stop", [14, 15, 12, 13], 12.5, 3, 13),
    ("sell-on-retrace", [14, 16, 12, 15], 14.5, 3, 14.5),
])
def test_stoplimit_triggered_intrabar(case, bar, limit, fill_bar, fill_price):
    def frame():
        values = _frame()
        values.iloc[2, :4] = bar
        values.iloc[3, :4] = [12, 13, 11, 12]
        return values

    def submit(s, a, _):
        submit_order = s.buy if case.startswith("buy") else s.sell
        return submit_order(size=1, exectype=a.Order.StopLimit, price=13, plimit=limit)

    result = _assert_full_order_parity({2: submit}, frame=frame)
    size = 1 if case.startswith("buy") else -1
    assert result["events"] == [("Completed", size, fill_price, fill_bar)]


def test_standalone_transmit_false():
    result = _assert_full_order_parity({2: lambda s, a, m: s.buy(size=1, transmit=False)})
    assert result["orders"] == [("Created", [])]
    assert result["events"] == []


def test_transmit_true_child_releases_held_parent():
    def parent(s, a, m):
        m["parent"] = s.buy(size=1, transmit=False)
        return m["parent"]

    def child(s, a, m):
        return s.sell(size=1, exectype=a.Order.Limit, price=15, parent=m["parent"])

    result = _assert_full_order_parity({2: parent, 4: child})
    assert result["events"] == [("Completed", -1, 15.0, 6), ("Completed", 1, 14.0, 5)]


@pytest.mark.parametrize("manual", [False, True])
def test_bracket_stop_expiry_cancels_limit_sibling(manual):
    def submit(s, a, _):
        if not manual:
            return s.buy_bracket(size=1, exectype=a.Order.Market, stopprice=1.0, limitprice=14.0,
                                 stopargs=dict(valid=_day))
        entry = s.buy(size=1, transmit=False)
        stop = s.sell(size=1, exectype=a.Order.Stop, price=1.0, valid=_day, parent=entry, transmit=False)
        limit = s.sell(size=1, exectype=a.Order.Limit, price=14.0, parent=entry)
        return [entry, stop, limit]

    result = _assert_full_order_parity({2: submit})
    assert result["events"] == [("Canceled", 0, 0, 4), ("Completed", 1, 12.0, 3), ("Expired", 0, 0, 4)]


def test_stdstats_true_observer_set():
    result = _assert_full_order_parity(
        {2: lambda s, a, m: s.buy(size=1), 4: lambda s, a, m: s.close()},
        cerebro={"stdstats": True}, observers=True,
    )
    assert result["observers"] == {"broker": "Broker", "buysell": "BuySell", "trades": "Trades"}


@pytest.mark.parametrize("exectype,plimit,price", [
    ("Limit", None, 11.5), ("Stop", None, 12.0), ("StopLimit", None, 11.5), ("StopLimit", 12.5, 12.5),
])
def test_priced_order_without_price(exectype, plimit, price):
    result = _assert_full_order_parity({
        2: lambda s, a, m: s.buy(size=1, exectype=getattr(a.Order, exectype), plimit=plimit),
    })
    assert result["events"] == [("Completed", 1, price, 3)]


def test_default_bracket_entry_without_price():
    result = _assert_full_order_parity({2: lambda s, a, m: s.buy_bracket(size=1, stopprice=1.0, limitprice=100.0)})
    assert result["events"] == [("Completed", 1, 11.5, 3)]


@pytest.mark.parametrize("exectype,price", [("Market", None), ("Limit", 11.5), ("Stop", 12.0)])
def test_plimit_on_non_stoplimit_order(exectype, price):
    def submit(s, a, _):
        return s.buy(size=1, exectype=getattr(a.Order, exectype), price=price, plimit=5.0)

    result = _assert_full_order_parity({2: submit})
    assert result["events"] == [("Completed", 1, 11.5 if exectype == "Limit" else 12.0, 3)]
