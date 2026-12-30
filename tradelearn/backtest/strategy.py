from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from tradelearn.backtest.models import Order, Position
from tradelearn.backtest.order_observation import submission_observation
from tradelearn.backtest.order_purpose import (
    cancellation_details,
    retain_order_intent,
    submission_details,
    target_order,
    target_order_scope,
)
from tradelearn.backtest.sizer import RiskSizer
from tradelearn.backtest.targets import TargetWeightSnapshot, build_target_weight_intents
from tradelearn.core.strategy_events import (
    add_observer,
    assert_observer_allows_mutation,
    capture_observation_clock,
    dispatch_callback,
    emit_domain,
    observation_failures,
    observer_mutation_guard,
    remove_observer,
)


class Strategy:
    """Minimalist strategy base class for core execution."""

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        # Declarative framework guard, not runtime monkeypatching or SDK wrapping.
        names = (
            "__init__",
            "_setup",
            "init",
            "start",
            "stop",
            "prenext",
            "next",
            "notify_order",
            "notify_trade",
            "notify_cashvalue",
            "notify_fund",
            "notify_data",
            "_pre_next",
        )
        for name in names:
            callback = vars(cls).get(name)
            if callable(callback):
                setattr(cls, name, observer_mutation_guard(callback))

    @observer_mutation_guard
    def __init__(self, *args, **kwargs) -> None:
        if not hasattr(self, "_sizers"):
            self._sizers = {}
        if not hasattr(self, "_sizer"):
            self._sizer = None
        if not hasattr(self, "_positions"):
            self._positions = {}
        if not hasattr(self, "_pending_size"):
            self._pending_size = {}
        if not hasattr(self, "datas"):
            self.datas = []
        if not hasattr(self, "data"):
            self.data = None
        if not hasattr(self, "broker"):
            self.broker = None
        if not hasattr(self, "analyzers"):
            self.analyzers = {}
        if not hasattr(self, "_indicators"):
            self._indicators = []
        if not hasattr(self, "_manual_min_period"):
            self._manual_min_period = 0
        if not hasattr(self, "_research_result"):
            self._research_result = None

    @property
    def _bound_research_result(self) -> Any:
        """Return the current strategy-bound research result."""
        return getattr(self, "_research_result", None)

    @_bound_research_result.setter
    def _bound_research_result(self, result: Any) -> None:
        bound = self._bind_research_result(result) if result is not None else None
        self._research_result = bound
        if bound is not None:
            self._append_research_result(bound)

    def _bind_research_result(self, result: Any) -> Any:
        """Adapt research results for strategy-time access.

        The core backtest runtime deliberately does not import the research
        layer. User facades that support ResearchResult binding override this
        hook.
        """
        return result

    def _add_observer(self, observer, **options):
        return add_observer(self, observer, **options)

    def _remove_observer(self, subscription):
        return remove_observer(self, subscription)

    def _observation_failures(self):
        return observation_failures(self)

    @observer_mutation_guard
    def start(self):
        pass

    @observer_mutation_guard
    def _init(self):
        pass

    @observer_mutation_guard
    def prenext(self):
        pass

    @observer_mutation_guard
    def next(self):
        pass

    def nextstart(self):
        self.next()

    @observer_mutation_guard
    def stop(self):
        pass

    def _record_research_result(self, result: Any) -> Any:
        """Expose the research result executed on the current bar to analyzers."""
        self._bound_research_result = result
        return self._bound_research_result

    def _append_research_result(self, result: Any) -> None:
        history = getattr(self, "research_results_history", None)
        if history is None:
            history = []
            self.research_results_history = history
        history.append(result)

    @observer_mutation_guard
    def notify_order(self, order: Any):
        pass

    @observer_mutation_guard
    def notify_trade(self, trade: Any):
        pass

    @observer_mutation_guard
    def notify_cashvalue(self, cash: float, value: float):
        pass

    @observer_mutation_guard
    def notify_fund(self, cash, value, fundvalue, shares):
        pass

    @observer_mutation_guard
    def notify_data(self, data, status, *args, **kwargs):
        """Data status change (backtrader signature). Live runs deliver the instrument trading
        state here: ``status`` is one of ``data.MARKETOPEN/PREOPEN/MARKETHALT/MARKETCLOSED``
        and ``kwargs`` carry ``action``, ``ts_event_ns``, ``next_open`` and ``reason``."""
        pass

    @observer_mutation_guard
    def _set_bar_advancers(self, advancers: tuple[Any, ...]) -> None:
        """Install the internal per-bar cursor advance plan."""
        self._bar_advancers = advancers

    def _pre_next(self, cursor: int) -> None:
        """Advance data and indicator cursors before broker/strategy callbacks."""
        for advance in getattr(self, "_bar_advancers", ()):
            advance(cursor)

    @property
    def position(self) -> Position:
        return self.getposition()

    def _decision_datetime(self):
        runtime = getattr(self,"_runtime",None)
        if runtime is not None and runtime.profile == "batch" and self.datas:
            import pandas as pd
            if runtime._cursor < 0:
                return None
            stamp = pd.Timestamp(int(runtime._clock.timestamps[runtime._cursor]), unit=runtime._clock.unit)
            timezone = self.datas[0]._frame.index.tz
            return stamp.tz_localize("UTC").tz_convert(timezone) if timezone is not None else stamp
        context = getattr(self, "runtime_context", None)
        if context is not None:
            import pandas as pd
            return pd.Timestamp(context.ts_event_ns, unit="ns", tz="UTC")
        return self.datas[0].datetime.datetime(0) if self.datas else None

    def _resolve_data(self, data: Any = None) -> Any:
        resolved = self.data if data is None else data
        if resolved is None:
            raise ValueError("strategy has no data feed bound")
        return resolved

    def _fallback_position(self, data: Any) -> Position:
        if data not in self._positions:
            self._positions[data] = Position()
        return self._positions[data]

    def log_lifecycle(self, phase: str, *, state: str | None = None, reason: str | None = None) -> None:
        """Record a run-level phase in the trading log: ``startup_flatten`` or ``fatal_stop`` (``state`` engaged or
        released, ``reason`` optional). Live runs with monitoring only; a no-op elsewhere."""
        writer = getattr(self.broker, "log_lifecycle", None)
        if writer is not None:
            writer(phase, state=state, reason=reason)

    def log_rebalance(self, batch_id: str, phase: str, **facts: Any) -> None:
        """Record one rebalance-batch fact in the trading log (live runs with monitoring; a no-op elsewhere).

        ``phase`` is started|selling|buying|completed|aborted; terminal phases need ``outcome_id`` and
        ``status`` (succeeded|partial|failed). Optional: ``reason``, ``targets_count``, ``targets`` (symbol -> planned weight, with ``started``), ``orders``.
        """
        writer = getattr(self.broker, "log_rebalance", None)
        if writer is not None:
            writer(batch_id, phase, **facts)

    def getposition(self, data: Any = None) -> Position:
        data = self._resolve_data(data)
        if self.broker and hasattr(self.broker, "getposition"):
            return self.broker.getposition(data)
        return self._fallback_position(data)

    def getdatabyname(self, name: str) -> Any:
        for data in reversed(self.datas):
            if getattr(data, "_name", None) == name:
                return data
        raise KeyError(f"data feed {name!r} not found")

    def getpositionbyname(self, name: str) -> Position:
        return self.getposition(self.getdatabyname(name))

    @observer_mutation_guard
    def setsizer(self, sizer: Any, name: Any = None) -> Any:
        if name is None:
            self._sizer = sizer
        else:
            self._sizers[name] = sizer
        if self.broker:
            sizer._set(self, self.broker)
        return sizer

    def getsizer(self) -> Any:
        return self._sizer

    def getsizing(self, data: Any = None, isbuy: bool = True) -> float:
        data = self._resolve_data(data)
        sizer = self._sizers.get(data, self._sizer)
        if sizer is None:
            return 1.0
        return sizer.getsizing(data, isbuy)

    def _order_sizing(self, data, isbuy, exectype, price, pricelimit):
        sizer = self._sizers.get(data, self._sizer)
        if isinstance(sizer, RiskSizer):
            return sizer._size_order(data, isbuy, exectype, price, pricelimit)
        return self.getsizing(data, isbuy=isbuy)

    def _submit_order(
        self,
        side: int,
        data: Any = None,
        size: float | None = None,
        price: float | None = None,
        exectype: int | None = None,
        **kwargs,
    ):
        """Submit a shared event-driven order through the bound broker."""
        assert_observer_allows_mutation()
        entry_clock = capture_observation_clock(self, "intent.submit_order")
        return self._submit_order_observed(entry_clock, side, data, size, price, exectype, **kwargs)

    def _submit_order_observed(self, entry_clock, side, data=None, size=None,
                               price=None, exectype=None, **kwargs):
        """Continue one submission with its facade's original observation clock."""
        assert_observer_allows_mutation()
        runtime = getattr(self, "_runtime", None)
        if runtime is not None:
            runtime.assert_can_submit()
        data = self._resolve_data(data)
        if self.broker is None:
            raise RuntimeError("strategy has no broker bound")
        isbuy = side == Order.Buy
        if size is None:
            size = self._order_sizing(data, isbuy, exectype, price, kwargs.get("pricelimit"))
            if size == 0 and isinstance(self._sizers.get(data, self._sizer), RiskSizer):
                return None
        import math
        if isinstance(size, bool) or not math.isfinite(float(size)) or float(size) <= 0:
            raise ValueError("size must be a positive finite order quantity")
        actual_size = float(size)
        pending_delta = actual_size if isbuy else -actual_size
        intent = submission_details(self, data, kwargs, pending_delta)
        self._pending_size[data] = self._pending_size.get(data, 0.0) + pending_delta
        details = dict(
            side=side, data=data, size=actual_size, price=price, exectype=exectype, controls=kwargs, **intent
        )
        emit_domain(self, "intent.submit_order", "before", details, observed_clock=entry_clock)
        try:
            with submission_observation(self, intent):
                order = self.broker._submit(self, data, side, actual_size, price, exectype, **kwargs)
            retain_order_intent(order, intent)
            emit_domain(self, "intent.submit_order", "after", dict(details, order=order, entry_clock=entry_clock))
            return order
        except Exception as error:
            emit_domain(self, "intent.submit_order", "error", details, error=error)
            pending_size = self._pending_size.get(data, 0.0) - pending_delta
            if abs(pending_size) < 1e-12:
                self._pending_size.pop(data, None)
            else:
                self._pending_size[data] = pending_size
            raise

    def buy(
        self,
        data: Any = None,
        size: float | None = None,
        price: float | None = None,
        exectype: int | None = None,
        **kwargs,
    ):
        return self._submit_order(Order.Buy, data, size, price, exectype, **kwargs)

    def sell(
        self,
        data: Any = None,
        size: float | None = None,
        price: float | None = None,
        exectype: int | None = None,
        **kwargs,
    ):
        return self._submit_order(Order.Sell, data, size, price, exectype, **kwargs)

    def _buy_data(
        self,
        data: Any,
        size: float | None = None,
        price: float | None = None,
        exectype: int | None = None,
        **kwargs,
    ):
        return self.buy(data=data, size=size, price=price, exectype=exectype, **kwargs)

    def _sell_data(
        self,
        data: Any,
        size: float | None = None,
        price: float | None = None,
        exectype: int | None = None,
        **kwargs,
    ):
        return self.sell(data=data, size=size, price=price, exectype=exectype, **kwargs)

    def close(self, data: Any = None, size: float | None = None, **kwargs):
        data = self._resolve_data(data)
        pos = self.getposition(data)
        effective_size = pos.size
        if effective_size > 0:
            return self.sell(data=data, size=size or abs(effective_size), **kwargs)
        elif effective_size < 0:
            return self.buy(data=data, size=size or abs(effective_size), **kwargs)
        return None

    def cancel(self, order: Any):
        assert_observer_allows_mutation()
        details = cancellation_details(order)
        emit_domain(self, "intent.cancel_order", "before", details)
        try:
            result = self.broker.cancel(order)
        except BaseException as error:
            emit_domain(self, "intent.cancel_order", "error", details, error=error)
            raise
        emit_domain(self, "intent.cancel_order", "after", details)
        return result

    def _current_price(self, data: Any) -> float:
        close = getattr(data, "close", None)
        if close is not None:
            return float(close[0])
        return float(data.get_array("close")[data._cursor])

    def _position_mult(self, data: Any) -> float:
        getcommissioninfo = getattr(self.broker, "getcommissioninfo", None)
        if callable(getcommissioninfo):
            comminfo = getcommissioninfo(data)
            return float(getattr(getattr(comminfo, "p", comminfo), "mult", 1.0))
        return float(getattr(self.broker, "_mult", 1.0))

    def _target_pending_size(self, data):
        getter = getattr(self.broker,"get_orders_open",None)
        if callable(getter):
            orders = getter(owner=self) if getattr(self.broker,"_supports_order_owner",False) else getter()
            return sum((1 if order.isbuy() else -1)*(abs(order.size)-abs(order.executed.size))
                       for order in orders if order.data is data and order.parent is None)
        return self._pending_size.get(data,0.0)

    def _submit_target_delta(self, data, delta, **kwargs):
        if delta > 0:
            return self._buy_data(data=data, size=delta, **kwargs)
        if delta < 0:
            return self._sell_data(data=data, size=abs(delta), **kwargs)
        return None

    @target_order("size")
    def order_target_size(self, data: Any = None, target: float = 0, **kwargs):
        """Move the selected feed to a target signed position."""
        data = self._resolve_data(data)
        position = self.getposition(data).size
        if getattr(self, "_bt_minperiods", False):
            if not target and position:
                return self.close(data=data, size=position, **kwargs)
        else:
            position += self._target_pending_size(data)
        return self._submit_target_delta(data, target - position, **kwargs)

    @target_order("value")
    def order_target_value(
        self,
        data: Any = None,
        target: float = 0.0,
        price: float | None = None,
        **kwargs,
    ):
        """Move the selected feed toward a target account-currency value."""
        data = self._resolve_data(data)
        bt_sizing = getattr(self, "_bt_minperiods", False)
        pending = 0 if bt_sizing else self._target_pending_size(data)
        position = self.getposition(data).size + pending
        if not target and position:
            if bt_sizing:
                return self.close(data=data, size=position, price=price, **kwargs)
            return self._submit_target_delta(data, -position, price=price, **kwargs)

        reference = price if price is not None else self._current_price(data)
        current = self.broker.getvalue(datas=[data])
        if bt_sizing:
            delta = target - current
            if not delta:
                return None
            comminfo = self.broker.getcommissioninfo(data)
            quantity = comminfo.getsize(reference, abs(delta))
            submit = self._buy_data if delta > 0 else self._sell_data
            return submit(data=data, size=quantity, price=reference, **kwargs)

        unit_value = float(reference) * self._position_mult(data)
        delta = float(target) - float(current) - pending * unit_value
        if abs(delta) < 1e-12:
            return None
        size = int(abs(delta) / unit_value)
        return self._submit_target_delta(data, size if delta > 0 else -size, **kwargs)

    def order_target_percent(self, data: Any = None, target: float = 0.0, **kwargs):
        """Target an equity fraction using the existing value-order sizing.

        A target of 0.2 means 20% of equity. Standard stock sizing truncates the
        requested absolute quantity for the value difference to whole shares.
        Zero target uses the existing close-to-zero behavior.
        """
        return self._order_target_percent(
            target, self.order_target_value, self.broker.getvalue, data=self._resolve_data(data),
            **kwargs,
        )

    def _order_target_percent(self, target, order_target_value, equity, **kwargs):
        with target_order_scope(self, "percent", target):
            return order_target_value(target=float(target) * float(equity()), **kwargs)

    def _collect_target_weight_snapshots(self, data_by_name):
        return {
            name: TargetWeightSnapshot(
                price=self._current_price(data),
                size=float(self.getposition(data).size + self._target_pending_size(data)),
                mult=self._position_mult(data),
            )
            for name, data in data_by_name.items()
        }

    def _target_weights(
        self,
        weights: Mapping[str, float],
        *,
        close_missing: bool = True,
        constraints: Any | None = None,
    ) -> list[Any]:
        """Move all data feeds toward symbol target weights."""
        data_by_name = self._target_weight_data_map()
        snapshots = self._collect_target_weight_snapshots(data_by_name)
        intents = build_target_weight_intents(
            weights,
            data_by_symbol=data_by_name,
            snapshots=snapshots,
            equity=float(self.broker.getvalue()) if self.broker is not None else 0.0,
            close_missing=close_missing,
            unknown_label="symbol(s)",
            constraints=constraints,
        )
        orders: list[Any] = []
        for intent in intents:
            with target_order_scope(self, "weight", intent.target_weight):
                if intent.side == "buy":
                    order = self._buy_data(data=intent.data, size=intent.qty)
                else:
                    order = self._sell_data(data=intent.data, size=intent.qty)
            if order is not None:
                orders.append(order)
        return orders

    def _target_weight_data_map(self) -> dict[str, Any]:
        return {
            str(getattr(data, "_name", None) or f"data{i}"): data
            for i, data in enumerate(self.datas)
        }

    def buy_bracket(
        self,
        data: Any = None,
        size: float | None = None,
        price: float | None = None,
        stopprice: float | None = None,
        limitprice: float | None = None,
        pricelimit: float | None = None,
        exectype: int = Order.Limit,
        stopexec: int = Order.Stop,
        limitexec: int = Order.Limit,
        oargs: dict[str, Any] | None = None,
        stopargs: dict[str, Any] | None = None,
        limitargs: dict[str, Any] | None = None,
        **kwargs,
    ) -> list[Any]:
        """Create a bracket order group (low side = buy, high side = sell).

        Behavior mirrors ``backtrader.Strategy.buy_bracket``:

          - main side : **buy** with ``exectype`` (default ``Limit``)
          - low  side : **sell** with ``stopexec``  (default ``Stop``)
          - high side : **sell** with ``limitexec`` (default ``Limit``)

        High/low sides can be suppressed by passing ``None``:

          - ``limitexec=None`` suppresses the *high side* (take-profit)
          - ``stopexec=None``  suppresses the *low side*  (stop-loss)

        Returns a list of exactly 3 orders ``[main, stop, limit]``; suppressed
        entries are ``None``.
        """
        return self._submit_bracket(
            True, data, size, price, stopprice, limitprice, pricelimit,
            exectype, stopexec, limitexec, oargs, stopargs, limitargs, kwargs,
        )

    def sell_bracket(
        self,
        data: Any = None,
        size: float | None = None,
        price: float | None = None,
        stopprice: float | None = None,
        limitprice: float | None = None,
        pricelimit: float | None = None,
        exectype: int = Order.Limit,
        stopexec: int = Order.Stop,
        limitexec: int = Order.Limit,
        oargs: dict[str, Any] | None = None,
        stopargs: dict[str, Any] | None = None,
        limitargs: dict[str, Any] | None = None,
        **kwargs,
    ) -> list[Any]:
        """Create a bracket order group (low side = sell, high side = buy).

        Mirror image of :meth:`buy_bracket`; same suppress semantics:

          - main side : **sell** with ``exectype`` (default ``Limit``)
          - high side : **buy**  with ``stopexec``  (default ``Stop``)
          - low  side : **buy**  with ``limitexec`` (default ``Limit``)

        Suppress sides by passing ``None`` (``stopexec=None`` / ``limitexec=None``).
        Returns ``[main, stop, limit]`` with ``None`` for suppressed entries.
        """
        return self._submit_bracket(
            False, data, size, price, stopprice, limitprice, pricelimit,
            exectype, stopexec, limitexec, oargs, stopargs, limitargs, kwargs,
        )

    def _submit_bracket(
        self, isbuy, data, size, price, stopprice, limitprice, pricelimit,
        exectype, stopexec, limitexec, oargs, stopargs, limitargs, controls,
    ):
        assert_observer_allows_mutation()
        main_args = dict(data=data, size=size, price=price, exectype=exectype)
        if pricelimit is not None:
            main_args["pricelimit"] = pricelimit
        main_args.update(controls)
        main_args.update(oargs or {})
        main_args["data"] = data = self._resolve_data(main_args["data"])
        main_args["transmit"] = limitexec is None and stopexec is None
        stop_args = {**dict(data=data, price=stopprice, exectype=stopexec), **(stopargs or {})}
        limit_args = {**dict(data=data, price=limitprice, exectype=limitexec), **(limitargs or {})}
        sizer = self._sizers.get(data, self._sizer)
        if main_args["size"] is None and isinstance(sizer, RiskSizer):
            if (stopexec is None or stop_args["exectype"] != Order.Stop
                    or self._resolve_data(stop_args["data"]) is not data
                    or (limitexec is not None and self._resolve_data(limit_args["data"]) is not data)):
                raise ValueError("RiskSizer requires a bracket Stop on the entry instrument")
            if "plimit" in main_args and "pricelimit" in main_args:
                raise ValueError("plimit and pricelimit conflict")
            main_args["size"] = sizer._size_order(
                data, isbuy, main_args["exectype"], main_args["price"],
                main_args.get("plimit", main_args.get("pricelimit")),
                protection=stop_args["price"],
            )
            if not main_args["size"]:
                return [None, None, None]

        entry, exit_order = (
            (self._buy_data, self._sell_data) if isbuy else (self._sell_data, self._buy_data)
        )
        main = entry(**main_args)
        if main is None:
            return [None, None, None]

        stop = limit = None
        if stopexec is not None:
            stop_args.update(size=abs(main.size), parent=main, transmit=limitexec is None)
            stop = exit_order(**stop_args)
        if limitexec is not None:
            limit_args.update(size=abs(main.size), parent=main, oco=stop, transmit=True)
            limit = exit_order(**limit_args)
        return [main, stop, limit]

    @observer_mutation_guard
    def _on_fill(self, data: Any, signed_size: float, price: float) -> None:
        """Handle fills produced by the Python fallback path.

        Rust-backed runs synchronize fills in ``RustBroker._process_rust_fills_batch``;
        this hook is intentionally not called from that path.
        """
        self._pending_size[data] = self._pending_size.get(data, 0.0) - signed_size
        if abs(self._pending_size[data]) < 1e-9:
            self._pending_size[data] = 0.0

        pos = self.getposition(data)
        old_size = pos.size
        old_price = pos.price

        pos.update(signed_size, price)

        new_size = pos.size

        # Simple Trade tracking for notification
        if old_size == 0 and new_size != 0:
            from tradelearn.backtest.models import Trade

            trade = Trade(data=data, size=new_size, price=price, status=Trade.Open)
            trade.pnl = 0.0
            trade.pnlcomm = 0.0
            trade.isopen = True
            dispatch_callback(self, "notify_trade", trade)
        elif old_size != 0 and (old_size * new_size <= 0):
            # Trade closed or flipped
            from tradelearn.backtest.models import Trade

            trade = Trade(data=data, size=new_size, price=old_price, status=Trade.Closed)
            trade.pnl = (price - old_price) * old_size * getattr(self.broker, "_mult", 1.0)
            trade.pnlcomm = trade.pnl  # Simplified
            trade.isclosed = True
            dispatch_callback(self, "notify_trade", trade)

    @observer_mutation_guard
    def _register_indicator(self, indicator: Any):
        if not any(existing is indicator for existing in self._indicators):
            self._indicators.append(indicator)
        runtime = getattr(self, "_runtime", None)
        if runtime is not None:
            runtime._register_indicator(indicator)

    @observer_mutation_guard
    def addminperiod(self, minperiod: int) -> None:
        """Extend the strategy warmup period used before calling ``next``."""
        self._manual_min_period = max(int(minperiod), int(self._manual_min_period))

    def __len__(self) -> int:
        if self.data is not None:
            return len(self.data)
        return 0
