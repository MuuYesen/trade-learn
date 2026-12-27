"""Backtrader compatibility matrix: the single source for what ``tradelearn.engine`` supports.

Every public surface item of the installed official ``backtrader`` (see ``official_surface``) must appear here
exactly once as one of

* ``parity``  - covered by a comparison test against official backtrader. Citations are either existing test
  function names or ``scenario:<id>`` (an entry of ``SCENARIOS``, run against both implementations by
  ``test_bt_compat_matrix.py``);
* ``raises``  - the call fails loudly (``NotImplementedError`` unless another exception is given); the matrix test
  performs the call and asserts the error;
* ``n/a``     - not applicable to TradeLearn, with the reason.

``python -m tests.unit.engine.bt_compat_matrix --write`` regenerates the table in ``docs/guides/engine.md``.
"""

from __future__ import annotations

import datetime as dt
import inspect
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from tradelearn.engine.broker import UNIMPLEMENTED_BROKER_METHODS

PARITY, RAISES, NA = "parity", "raises", "n/a"
BUY_SELL = ("buy", "sell")


@dataclass(frozen=True)
class Entry:
    kind: str
    detail: Any  # parity: tuple of citations; raises: (call, reason, exception); n/a: reason


def parity(*citations: str) -> Entry:
    return Entry(PARITY, citations)


def scenario(*ids: str) -> Entry:
    return Entry(PARITY, tuple(f"scenario:{name}" for name in ids))


def raises(call: Callable[[], Any], reason: str, exception: type[BaseException] = NotImplementedError) -> Entry:
    return Entry(RAISES, (call, reason, exception))


def na(reason: str) -> Entry:
    return Entry(NA, reason)


# --------------------------------------------------------------------------------------------------------------
# Official surface (introspection)
# --------------------------------------------------------------------------------------------------------------
STRATEGY_METHODS = (
    "buy", "sell", "close", "order_target_size", "order_target_value", "order_target_percent",
    "buy_bracket", "sell_bracket",
)


def _parameters(function) -> list[str]:
    names = []
    for name, parameter in inspect.signature(function).parameters.items():
        if name == "self":
            continue
        names.append("kwargs" if parameter.kind is inspect.Parameter.VAR_KEYWORD else name)
    return names


def _keys(prefix: str, function) -> list[str]:
    params = _parameters(function)
    return [f"{prefix}({name})" for name in params] if len(params) > 1 else [prefix]


def official_surface() -> set[str]:
    """Public interface keys of the installed official backtrader."""
    import backtrader as official

    keys = {f"Order.ExecTypes.{name}" for name in official.Order.ExecTypes}
    keys |= {
        f"Order.{name}" for name in dir(official.Order)
        if name == "DAY" or name.startswith(("T_", "V_"))
    }
    keys |= {f"Cerebro.params.{name}" for name, _ in official.Cerebro.params._getitems()}
    for method in STRATEGY_METHODS:
        keys |= set(_keys(f"Strategy.{method}", getattr(official.Strategy, method)))
    for name in dir(official.BackBroker):
        if name.startswith("_"):
            continue
        attribute = getattr(official.BackBroker, name)
        if callable(attribute) and not isinstance(attribute, type):
            keys |= set(_keys(f"BackBroker.{name}", attribute))
        else:
            keys.add(f"BackBroker.{name}")
    return keys


# --------------------------------------------------------------------------------------------------------------
# Raising calls
# --------------------------------------------------------------------------------------------------------------
def _engine():
    from tradelearn import engine

    return engine


def in_strategy(call: Callable[[Any], Any], *, bar: int = 2) -> Callable[[], None]:
    """Run ``call(strategy)`` on bar ``bar`` of a small engine backtest and re-raise whatever it raised."""

    def run():
        import pandas as pd

        engine = _engine()
        frame = pd.DataFrame(
            {"open": [10.0 + i for i in range(6)], "high": [11.5 + i for i in range(6)],
             "low": [8.5 + i for i in range(6)], "close": [10.5 + i for i in range(6)], "volume": 100.0},
            index=pd.date_range("2026-01-01", periods=6),
        )
        captured: list[BaseException] = []

        class Probe(engine.Strategy):
            def next(self):
                if len(self) == bar:
                    try:
                        call(self)
                    except Exception as error:  # re-raised after the run
                        captured.append(error)

        cerebro = engine.Cerebro(stdstats=False)
        cerebro.adddata(engine.feeds.PandasData(dataname=frame))
        cerebro.addstrategy(Probe)
        cerebro.run()
        if captured:
            raise captured[0]

    return run


def cerebro_param(name: str, value: Any) -> Callable[[], Any]:
    return lambda: _engine().Cerebro(**{name: value})


def broker_call(call: Callable[[Any], Any]) -> Callable[[], Any]:
    return lambda: call(_engine().Cerebro().broker)


def _order() -> Any:
    return _engine().Order


_CEREBRO_UNSUPPORTED = {
    "preload": (False, "preloading is always on"),
    "maxcpus": (2, "parallel optimization is not implemented; maxcpus is None or 1"),
    "oldbuysell": (True, "legacy buy/sell observer layout is not implemented"),
    "oldtrades": (True, "legacy trade observer layout is not implemented"),
    "lookahead": (1, "lookahead is not implemented"),
    "exactbars": (1, "memory-saving exactbars modes are not implemented"),
    "optdatas": (False, "optimization always shares preloaded data"),
    "objcache": (True, "object cache is not implemented"),
    "live": (True, "live mode goes through the Nautilus store, not this flag"),
    "writer": (True, "writer lifecycle is not implemented; use an independent Reporter"),
    "tradehistory": (True, "trade history recording is not implemented"),
    "oldsync": (True, "legacy data synchronization is not implemented"),
    "tz": ("UTC", "a custom Cerebro timezone is not implemented"),
    "cheat_on_open": (True, "cheat-on-open is not qualified"),
    "broker_coo": (False, "broker cheat-on-open follows cheat_on_open and is not qualified"),
    "quicknotify": (True, "quick notification is not implemented"),
}

_STUB_ARGS = {
    "set_slippage_fixed": (1.0,), "set_slippage_perc": (0.01,), "set_coo": (True,),
    "set_checksubmit": (False,), "set_eosbar": (True,), "seteosbar": (True,),
    "set_int2pnl": (False,), "set_fund_history": ([],), "add_order_history": ([],),
    "get_leverage": (), "get_value_lever": (),
}

_SETCOMMISSION_UNSUPPORTED = {
    "mult": {"mult": 5.0}, "leverage": {"leverage": 2.0},
    "automargin": {"automargin": 1}, "name": {"name": "A"},
}


# --------------------------------------------------------------------------------------------------------------
# The matrix
# --------------------------------------------------------------------------------------------------------------
def _build() -> dict[str, Entry]:
    matrix: dict[str, Entry] = {}

    def put(key: str, entry: Entry) -> None:
        assert key not in matrix, key
        matrix[key] = entry

    # Order.ExecTypes ------------------------------------------------------------------------------------------
    for name, scenarios in {
        "Market": ("market_buy",), "Close": ("exectype_close",), "Limit": ("exectype_limit",),
        "Stop": ("exectype_stop",), "StopLimit": ("exectype_stoplimit_gap",),
        "StopTrail": ("exectype_stoptrail", "trailpercent"), "StopTrailLimit": ("exectype_stoptraillimit",),
    }.items():
        citations = scenario(*scenarios).detail
        if name in ("Limit", "Stop", "StopLimit"):
            citations += ("test_priced_order_without_price",)
        if name == "StopLimit":
            citations += ("test_stoplimit_triggered_intrabar",)
        put(f"Order.ExecTypes.{name}", parity(*citations))
    put("Order.ExecTypes.Historical", raises(
        in_strategy(lambda s: s.buy(size=1, exectype=_order().Historical)),
        "historical (pre-recorded) executions are not simulated"))

    # Order validity ---------------------------------------------------------------------------------------------
    put("Order.DAY", scenario("valid_day", "valid_timedelta", "valid_datetime", "valid_float", "valid_date",
                              "valid_past", "valid_zero", "valid_invalid_type"))
    for name in ("T_Close", "T_Date", "T_Day", "T_None", "V_None"):
        put(f"Order.{name}", na("internal Backtrader validity-type tag set by the broker, never passed by users; "
                                "TradeLearn normalizes valid= to a deadline"))

    # Cerebro.params / constructor ------------------------------------------------------------------------------
    put("Cerebro.params.runonce", scenario("runonce_false"))
    put("Cerebro.params.stdstats", parity("scenario:stdstats_false", "test_stdstats_true_observer_set"))
    put("Cerebro.params.optreturn", parity("test_opt_results_are_nested_and_default_lightweight"))
    for name, (value, reason) in _CEREBRO_UNSUPPORTED.items():
        put(f"Cerebro.params.{name}", raises(cerebro_param(name, value), reason))

    # Strategy.buy / sell -----------------------------------------------------------------------------------------
    for method in BUY_SELL:
        prefix = f"Strategy.{method}"
        put(f"{prefix}(data)", scenario("data_feed", "data_name"))
        put(f"{prefix}(size)", scenario("market_buy", "size_from_sizer", "size_negative", "size_zero"))
        put(f"{prefix}(price)", parity("scenario:exectype_limit", "scenario:exectype_stop",
                                          "scenario:price_ignored_on_market", "test_priced_order_without_price"))
        put(f"{prefix}(plimit)", parity("scenario:exectype_stoplimit_gap", "scenario:exectype_stoptraillimit",
                                           "test_plimit_on_non_stoplimit_order"))
        put(f"{prefix}(exectype)", scenario("exectype_limit", "exectype_stop", "exectype_close"))
        put(f"{prefix}(valid)", scenario("valid_timedelta", "valid_datetime", "valid_float", "valid_day"))
        put(f"{prefix}(tradeid)", raises(
            in_strategy(lambda s, m=method: getattr(s, m)(size=1, tradeid=1)),
            "per-tradeid trade accounting is not implemented"))
        put(f"{prefix}(oco)", scenario("oco_pair", "manual_bracket"))
        put(f"{prefix}(trailamount)", scenario("exectype_stoptrail"))
        put(f"{prefix}(trailpercent)", scenario("trailpercent"))
        put(f"{prefix}(parent)", scenario("manual_bracket"))
        put(f"{prefix}(transmit)", parity("scenario:manual_bracket", "test_standalone_transmit_false",
                                             "test_transmit_true_child_releases_held_parent"))
        put(f"{prefix}(kwargs)", scenario("unknown_kwargs_become_order_info"))

    # Strategy.close / order_target_* ------------------------------------------------------------------------------
    put("Strategy.close(data)", scenario("close_data"))
    put("Strategy.close(size)", scenario("close_all", "close_size"))
    put("Strategy.close(kwargs)", scenario("close_exectype_close", "close_limit", "close_valid", "close_unknown_kwargs"))
    put("Strategy.order_target_size(data)", scenario("order_target_size"))
    put("Strategy.order_target_size(target)", scenario("order_target_size", "order_target_size_zero"))
    put("Strategy.order_target_size(kwargs)", scenario("order_target_size_limit", "order_target_size_valid"))
    put("Strategy.order_target_value(data)", scenario("order_target_value"))
    put("Strategy.order_target_value(target)", scenario("order_target_value"))
    put("Strategy.order_target_value(price)", scenario("order_target_value_price_limit", "order_target_value_price_market"))
    put("Strategy.order_target_value(kwargs)", scenario("order_target_value_price_limit"))
    put("Strategy.order_target_percent(data)", scenario("order_target_percent_data"))
    put("Strategy.order_target_percent(target)", scenario("order_target_percent"))
    put("Strategy.order_target_percent(kwargs)", scenario("order_target_percent_price"))

    # Strategy.buy_bracket / sell_bracket ---------------------------------------------------------------------------
    for method in ("buy_bracket", "sell_bracket"):
        prefix = f"Strategy.{method}"
        side = "buy" if method == "buy_bracket" else "sell"
        main = {"buy": ("buy_bracket_limit_main", "buy_bracket_market_main"), "sell": ("sell_bracket_market_main",)}[side]
        put(f"{prefix}(data)", scenario(*main))
        put(f"{prefix}(size)", scenario(*main))
        put(f"{prefix}(price)", parity(*scenario(*main).detail, "test_default_bracket_entry_without_price"))
        put(f"{prefix}(plimit)", scenario("bracket_plimit"))
        put(f"{prefix}(exectype)", scenario(*main))
        put(f"{prefix}(valid)", scenario("bracket_valid"))
        put(f"{prefix}(tradeid)", raises(
            in_strategy(lambda s, m=method: getattr(s, m)(
                size=1, exectype=_order().Market, stopprice=1.0, limitprice=100.0, tradeid=1)),
            "per-tradeid trade accounting is not implemented"))
        put(f"{prefix}(trailamount)", scenario("bracket_trailamount"))
        put(f"{prefix}(trailpercent)", scenario("bracket_trailpercent"))
        put(f"{prefix}(oargs)", scenario("bracket_oargs"))
        put(f"{prefix}(stopprice)", scenario(*main))
        put(f"{prefix}(stopexec)", scenario("bracket_stopexec_none", *main))
        put(f"{prefix}(stopargs)", parity("scenario:bracket_stopargs",
                                              "test_bracket_stop_expiry_cancels_limit_sibling"))
        put(f"{prefix}(limitprice)", scenario(*main))
        put(f"{prefix}(limitexec)", scenario(*main))
        put(f"{prefix}(limitargs)", scenario(*main))
        put(f"{prefix}(kwargs)", scenario("bracket_unknown_kwargs"))

    # BackBroker ---------------------------------------------------------------------------------------------------
    put("BackBroker.add_cash", parity("test_runtime_cash_mutation_and_fund_units_match_fixed_bt_without_second_account"))
    put("BackBroker.setcash", scenario("broker_account_values"))
    put("BackBroker.set_cash", scenario("broker_account_values"))
    put("BackBroker.getcash", scenario("broker_account_values"))
    put("BackBroker.get_cash", scenario("broker_account_values"))
    put("BackBroker.getvalue(datas)", scenario("broker_account_values"))
    put("BackBroker.getvalue(mkt)", scenario("broker_account_values"))
    put("BackBroker.getvalue(lever)", scenario("broker_account_values"))
    put("BackBroker.get_value(datas)", scenario("broker_account_values"))
    put("BackBroker.get_value(mkt)", scenario("broker_account_values"))
    put("BackBroker.get_value(lever)", scenario("broker_account_values"))
    put("BackBroker.getposition", scenario("broker_account_values"))
    put("BackBroker.getcommissioninfo", scenario("broker_account_values"))
    put("BackBroker.get_orders_open", parity("test_order_queries_and_safe_open_order_snapshot_match_bt"))
    put("BackBroker.set_coc", parity("test_market_entry_at_next_open_and_close_exit_at_next_close"))
    put("BackBroker.set_fundmode(fundmode)", parity("test_fund_units_and_three_analyzer_profiles_match_bt_without_cashflows"))
    put("BackBroker.set_fundmode(fundstartval)", parity("test_fund_units_and_three_analyzer_profiles_match_bt_without_cashflows"))
    put("BackBroker.set_fundstartval", parity("test_fund_units_and_three_analyzer_profiles_match_bt_without_cashflows"))
    for name in ("get_fundmode", "get_fundshares", "get_fundvalue", "fundmode", "fundshares", "fundvalue"):
        put(f"BackBroker.{name}", parity("test_fund_units_and_three_analyzer_profiles_match_bt_without_cashflows"))
    put("BackBroker.cancel(order)", scenario("broker_cancel"))
    put("BackBroker.cancel(bracket)", raises(
        in_strategy(lambda s: s.broker.cancel(s.buy(size=1, price=1.0, exectype=_order().Limit), bracket=True)),
        "bracket-group cancel is expressed through order.parent/oco links", TypeError))

    put("BackBroker.setcommission(commission)", parity(
        "test_broker_commission_parameters_and_percent_normalization_are_executed", "scenario:broker_account_values"))
    put("BackBroker.setcommission(percabs)", parity("test_broker_commission_parameters_and_percent_normalization_are_executed"))
    put("BackBroker.setcommission(stocklike)", parity("test_broker_commission_parameters_and_percent_normalization_are_executed"))
    for name in ("margin", "commtype"):
        put(f"BackBroker.setcommission({name})", parity(
            "test_backtrader_fixed_margin_keeps_fixed_per_contract_commission"))
    for name in ("interest", "interest_long"):
        put(f"BackBroker.setcommission({name})", parity("test_interest_matches_official_backtrader"))
    put("BackBroker.set_filler", parity("test_single_order_matches_official_backtrader"))
    put("BackBroker.set_shortcash", parity("test_shortcash_matches_official_backtrader"))
    for name, value in _SETCOMMISSION_UNSUPPORTED.items():
        put(f"BackBroker.setcommission({name})", raises(
            broker_call(lambda broker, kw=value: broker.setcommission(**kw)),
            "only the default stock-like percentage commission is qualified for native execution"))
    put("BackBroker.addcommissioninfo(comminfo)", parity(
        "test_commission_semantics_match_official",
        "test_python_commission_override_is_not_silently_ignored_by_native_execution"))
    put("BackBroker.addcommissioninfo(name)", raises(
        broker_call(lambda broker: broker.addcommissioninfo(_engine().CommInfoBase(), name="A")),
        "per-data commission schemes are not qualified"))

    assert set(_STUB_ARGS) == set(UNIMPLEMENTED_BROKER_METHODS)
    for name, args in _STUB_ARGS.items():
        reason = UNIMPLEMENTED_BROKER_METHODS[name]
        if name in ("set_slippage_fixed", "set_slippage_perc"):
            for param in ("slip_open", "slip_limit", "slip_match", "slip_out"):
                put(f"BackBroker.{name}({param})", raises(
                    broker_call(lambda broker, n=name, a=args: getattr(broker, n)(*a)), reason))
            put(f"BackBroker.{name}({'fixed' if name.endswith('fixed') else 'perc'})", raises(
                broker_call(lambda broker, n=name, a=args: getattr(broker, n)(*a)), reason))
        elif name == "add_order_history":
            for param in ("orders", "notify"):
                put(f"BackBroker.{name}({param})", raises(
                    broker_call(lambda broker, n=name, a=args: getattr(broker, n)(*a)), reason))
        elif name == "get_value_lever":
            for param in ("datas", "mkt"):
                put(f"BackBroker.{name}({param})", raises(
                    broker_call(lambda broker, n=name, a=args: getattr(broker, n)(*a)), reason))
        else:
            put(f"BackBroker.{name}", raises(
                broker_call(lambda broker, n=name, a=args: getattr(broker, n)(*a)), reason))

    internal = "internal Backtrader event-loop hook; the native broker has its own lifecycle and exposes no such entry"
    for name in ("BrokerBase", "frompackages", "packages", "params", "init", "start", "stop", "next", "notify",
                 "get_notification", "orderstatus", "check_submitted", "transmit(order)", "transmit(check)",
                 "submit(order)", "submit(check)", "submit_accept"):
        put(f"BackBroker.{name}", na(internal))
    for name in ("buy", "sell"):
        put(f"BackBroker.{name}(owner)", na("internal order entry; strategies submit through Strategy.buy/sell"))
        for param in ("data", "size", "price", "plimit", "exectype", "valid", "tradeid", "oco", "trailamount",
                      "trailpercent", "parent", "transmit", "histnotify", "_checksubmit", "kwargs"):
            put(f"BackBroker.{name}({param})", na("internal order entry; strategies submit through Strategy.buy/sell"))
    return matrix


MATRIX: dict[str, Entry] = _build()


# --------------------------------------------------------------------------------------------------------------
# Documentation table
# --------------------------------------------------------------------------------------------------------------
BEGIN = "<!-- bt-compat-matrix:begin (generated by tests/unit/engine/bt_compat_matrix.py --write) -->"
END = "<!-- bt-compat-matrix:end -->"
STATUS_TEXT = {PARITY: "支持（对照官方）", RAISES: "显式报错", NA: "不适用"}
DOC = Path(__file__).resolve().parents[3] / "docs" / "guides" / "engine.md"


def _section(key: str) -> str:
    if key.startswith("Strategy."):
        return key.split("(")[0]
    if key.startswith("Order.ExecTypes."):
        return "Order.ExecTypes"
    if key.startswith("Order."):
        return "Order 有效期"
    if key.startswith("Cerebro.params."):
        return "Cerebro 参数"
    return "BackBroker"


def _short(key: str) -> str:
    if key.startswith("Strategy."):
        match = re.search(r"\((.*)\)", key)
        return match.group(1) if match else "(无参数)"
    if key.startswith("Order.ExecTypes."):
        return key.rsplit(".", 1)[1]
    if key.startswith("Cerebro.params."):
        return key.rsplit(".", 1)[1]
    return key.split(".", 1)[1]


def _evidence(entry: Entry) -> str:
    if entry.kind == PARITY:
        return "；".join(f"`{c}`" for c in entry.detail)
    if entry.kind == RAISES:
        return entry.detail[1]
    return entry.detail


def render_table() -> str:
    """Rows grouped by (section, status, evidence); keys inside a row are listed together."""
    groups: dict[tuple[str, str, str], list[str]] = {}
    for key, entry in MATRIX.items():
        groups.setdefault((_section(key), entry.kind, _evidence(entry)), []).append(_short(key))
    lines = ["| 接口 | 项 | 状态 | 依据 |", "| --- | --- | --- | --- |"]
    for (section, kind, evidence), items in groups.items():
        names = ", ".join(f"`{item}`" for item in items)
        lines.append(f"| `{section}` | {names} | {STATUS_TEXT[kind]} | {evidence.replace('|', '/')} |")
    return "\n".join(lines)


def render_block() -> str:
    counts = {kind: sum(1 for e in MATRIX.values() if e.kind == kind) for kind in (PARITY, RAISES, NA)}
    summary = (
        f"共 {len(MATRIX)} 项：支持（对照官方）{counts[PARITY]}、显式报错 {counts[RAISES]}、不适用 {counts[NA]}。"
    )
    return f"{BEGIN}\n\n{summary}\n\n{render_table()}\n\n{END}"


def write_docs() -> None:
    text = DOC.read_text(encoding="utf-8")
    block = render_block()
    if BEGIN in text:
        head, rest = text.split(BEGIN, 1)
        _, tail = rest.split(END, 1)
        text = head + block + tail
    else:
        raise SystemExit(f"{DOC} has no {BEGIN} marker; add the section heading and markers first")
    DOC.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    if "--write" in sys.argv:
        write_docs()
    else:
        print(render_block())
