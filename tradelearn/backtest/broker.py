"""Rust-backed broker proxy for high-performance backtesting."""

from __future__ import annotations

import datetime
from collections import deque
from decimal import Decimal
import math
import numbers
from types import MappingProxyType, SimpleNamespace
from typing import TYPE_CHECKING, Any

from tradelearn.backtest._broker_helpers import (
    _EMPTY_ORDER_BUFFER,
    CompactFillBatch,
    OrderPayload,
    TwapSliceMixin,
    _CommissionInfoView,
    current_bar_vectors,
    event_bar_vectors,
    fill_batch_len,
    is_compact_fill_batch,
    iter_rust_fills,
    project_fill_trade,
    rust_order_type,
)
from tradelearn.backtest.models import ExecutedInfo, Order, Position, Trade, _notify_order
from tradelearn.backtest.strategy import Strategy as CoreStrategy
from tradelearn.core.broker_events import BrokerEventPump
from tradelearn.core.costs import FixedSlippage, PercentSlippage
from tradelearn.core.execution_algo import EXECUTION_CONTROL_KEYS, ExecutionBroker, resolve_order_execution
from tradelearn.core.local_risk import (
    Exposure, RiskLimits, _RiskBroker, decimal_fact, order_exposures, quote_metrics, record_risk,
)
from tradelearn.backtest.order_observation import current_submission, quote_mid, signal_fields
from tradelearn.core.strategy_events import (
    dispatch_callback, has_observers, invoke_component, observer_mutation_guard,
)

if TYPE_CHECKING:
    from tradelearn.backtest.strategy import Strategy


class RustBroker(TwapSliceMixin, _RiskBroker, ExecutionBroker):
    """Proxy for the high-performance Rust backtesting engine."""

    _RUST_MATCH_MODES = {"exact", "smart"}
    _supports_event_clock = True
    _order_control_keys = EXECUTION_CONTROL_KEYS

    def __init__(
        self,
        cash: float = 100000.0,
        commission: float = 0.0,
        mult: float = 1.0,
        match_mode: str = "exact",
    ):
        if match_mode not in self._RUST_MATCH_MODES:
            raise ValueError(
                f"Unsupported match_mode={match_mode!r}; expected one of "
                f"{sorted(self._RUST_MATCH_MODES)}"
            )
        self._cash = cash
        self._fundmode = False
        self._fundstartval = self._fundval = 100.0
        self._fundshares = cash / self._fundval
        self._fund_epoch = None
        self._valuation_epoch=0
        self._valuation_view_override=None
        self._setcash_lever_override=None
        self._cash_control_buffer = []
        self._pending_cash_requests = {}
        self._next_cash_command = 1
        self._setcash_value_override = None
        self._clock_unit = 's'
        self.commission_ratio = commission
        self._mult = mult
        self.match_mode = match_mode
        self._engine = None  # Initialized in engine.py
        self._step_open_collect = None
        self._step_open_collect_compact = None
        self._step_close = None
        self._step_close_compact = None
        self._step_open_bars_compact = None
        self._step_bars_with_quotes_compact = None
        self._step_close_bars_compact = None
        self._get_new_fills = None
        self._get_new_fills_compact = None
        self._close_prices = None
        self._curr_idx = 0
        self._orders: list[Order] = []
        self._active_orders: dict[int,Order] = {}
        self._orders_by_ref: dict[int, Order] = {}
        self._orders_by_native_ref: dict[int, Order] = {}
        self._fills: list[dict[str, Any]] = []
        self._fills_frame_cache: Any = None
        self._fills_frame_cache_len = -1
        self._pending_orders: list[Order] = []
        self._held_orders: dict[int, list[tuple[Strategy, Order]]] = {}
        self._deferred_child_orders: dict[int, list[tuple[Order, bool, float, float | None]]] = {}
        self._oco_order_count = 0
        self._order_count = 0
        self._risk_submit_times = deque()
        self._signal_log_disabled = False
        self._backtest_signal_log = None
        self._closed_trade_count = 0
        self._winning_trade_count = 0
        self._last_fill_idx = 0
        self._rust_state_cache: tuple[int, float, float, float] | None = None
        self._position_state_cache: dict[str, tuple[int, float, float]] = {}
        self._step_fills_from_collect: list[Any] | CompactFillBatch | None = None
        self._active_datas: list[Any] = []
        self._spread_points = None
        self._spread_rate = None
        self._spread_sources = {}
        self._margin_config: dict[str, Any] | None = None
        self._stopout_level: float | None = None
        self._swap_rates: tuple[float | None, float | None] | None = None
        self._swap_source: str | None = None
        self._shortcash = True
        self._filler_perc: float | None = None
        self._liquidations: list[dict[str, Any]] = []
        self._swap_records: list[dict[str, Any]] = []
        self._instruments = {}
        self._account_currency = None
        self._buffer_order_submissions = False
        self._terminal_order_suppression = False
        self._bt_notifications = False
        self._order_notifications = []
        self._trade_notifications = []
        self._trade_states = {}
        self._realized_trade_pnl = {}
        self._next_trade_ref = 1
        self._notification_cycle = None
        self._order_submit_buffer: list[OrderPayload] = []
        # 缓冲旁路：按 order.ref 携带 trail 参数，保持 OrderPayload 7 元组契约不变
        self._trail_params_by_ref: dict[int, tuple[float | None, float | None]] = {}
        self._cancel_buffer: list[int] = []
        self._bound_orders: set[int] = set()
        self._control_updates: dict[int, Order] = {}
        self._market_eligibility_updates = {}
        self._init_twap_state()
        self._market_close_updates = {}
        self._submission_checks = {}
        self._target_expiry_updates = set()
        self._order_owners: dict[int, Strategy] = {}
        self._order_deadlines: dict[int, int | None] = {}
        self._native_order_events: list[tuple[int, str]] = []
        self._authoritative_terminal_refs: set[int] = set()
        self._proxy_events: list[Any] = []
        self._trade_on_close = False
        # For 'bt' mode, we maintain state in Python
        self._pos = Position(size=0.0, price=0.0)
        self._positions: dict[Any, Position] = {}
        self._position_views: dict[Any, Position] = {}
        self._active_cash = cash
        self._comminfo: Any = None
        self._comminfo_factory = None
        self._slippage_model: Any = None
        self._commission_model: Any = None
        self._storage: dict[str, Any] | None = None

    @observer_mutation_guard
    def configure_matching(
        self,
        *,
        trade_on_close: bool | None = None,
        slippage: Any | None = None,
        commission: Any | None = None,
        spread_rate: float | None = None,
    ) -> None:
        """Configure matching options exposed to facade runners."""
        if slippage is not None:
            if self._engine is not None:
                raise NotImplementedError("slippage changes after native initialization are not implemented")
            kind, value = self._slippage_parameters(slippage)
            slippage = FixedSlippage(value) if kind == "fixed" else PercentSlippage(value)
        if spread_rate is not None:
            if self._engine is not None:
                raise ValueError("spread must be configured before the backtest")
            rate = self._economic_number("spread", spread_rate, low=0)
            if rate > 0 and self._spread_points is not None:
                raise ValueError("spread_rate and setspread points cannot be combined")
            self._spread_rate = rate if rate > 0 else None
        if trade_on_close is not None:
            self._trade_on_close = bool(trade_on_close)
        if slippage is not None:
            self._slippage_model = slippage
        if commission is not None:
            self._commission_model = commission

    @staticmethod
    def _slippage_parameters(model: Any) -> tuple[str, float]:
        if type(model) is FixedSlippage:
            kind, value = "fixed", float(model.amount)
        elif type(model) is PercentSlippage:
            kind, value = "percent", float(model.ratio)
        else:
            raise NotImplementedError(
                "native slippage requires FixedSlippage or PercentSlippage"
            )
        if not math.isfinite(value) or value < 0 or (kind == "percent" and value >= 1):
            raise ValueError("slippage must be finite and non-negative, with a percent ratio below 1")
        return kind, value

    def _configured_slippage(self) -> tuple[str, float] | None:
        if self._slippage_model is None:
            return None
        kind, value = self._slippage_parameters(self._slippage_model)
        return (kind, value) if value else None

    @observer_mutation_guard
    def set_storage(self, storage: dict[str, Any] | None) -> None:
        """Attach facade-level run storage without exposing broker internals."""
        self._storage = storage

    @property
    def storage(self) -> dict[str, Any] | None:
        return self._storage

    def _uses_rust_matching(self) -> bool:
        return self._engine is not None

    @observer_mutation_guard
    def bind_engine(self, engine: Any) -> None:
        """Bind a Rust engine and cache optional FFI methods once."""
        precision = getattr(engine, '_configure_bt_precision', None)
        if self._bt_notifications and not callable(precision):
            raise RuntimeError('BT input precision requires the matching candidate TL native kernel')
        if callable(precision):
            precision(bool(self._bt_notifications))
        slippage = self._configured_slippage()
        if slippage is not None:
            configure_slippage = getattr(engine, "_configure_slippage", None)
            if not callable(configure_slippage):
                raise RuntimeError("slippage requires the matching TradeLearn native kernel")
            configure_slippage(*slippage)
        self._configure_margin_account(engine)
        self._engine = engine
        # The one runtime constructs this native account from the same cash
        # configuration; do not add a second FFI account read during binding.
        self._fundval = self._fundstartval
        self._fundshares = self._cash / self._fundval
        self._fund_epoch = None
        self._step_open_collect = getattr(engine, "step_open_collect", None)
        self._step_open_collect_compact = getattr(engine, "step_open_collect_compact", None)
        self._step_close = getattr(engine, "step_close", None)
        self._step_close_compact = getattr(engine, "step_close_compact", None)
        self._step_open_bars_compact = getattr(engine, "step_open_bars_compact", None)
        self._step_bars_with_quotes_compact = getattr(engine, "step_bars_with_quotes_compact", None)
        self._step_bars_with_quote_views_compact = getattr(engine, "step_bars_with_quote_views_compact", None)
        self._step_close_bars_compact = getattr(engine, "step_close_bars_compact", None)
        self._get_new_fills = getattr(engine, "get_new_fills", None)
        self._get_new_fills_compact = getattr(engine, "get_new_fills_compact", None)
        self._clear_state_caches()

    @observer_mutation_guard
    def set_fundmode(self, fundmode, fundstartval=None):
        self._fundmode = fundmode
        if fundstartval is not None:
            self.set_fundstartval(fundstartval)

    def get_fundmode(self):
        return self._fundmode

    fundmode = property(get_fundmode, set_fundmode)

    @observer_mutation_guard
    def set_fundstartval(self, fundstartval):
        self._fundstartval = fundstartval

    def get_fundshares(self):
        return self._fundshares

    fundshares = property(get_fundshares)

    def get_fundvalue(self):
        if self._engine is None:
            return self._fundval
        # Unit metadata is sampled once per actual native bar. Only applied
        # native deposit/withdrawal acknowledgements change the share count.
        if self._rust_state_cache is not None and self._fund_epoch != self._curr_idx:
            self._fundval = RustBroker.getvalue(self) / self._fundshares
            self._fund_epoch = self._curr_idx
        return self._fundval

    fundvalue = property(get_fundvalue)

    @observer_mutation_guard
    def setcash(self, cash: float) -> None:
        cash=float(cash)
        if not math.isfinite(cash):raise ValueError('finite cash required')
        if self._engine is not None:
            self._setcash_lever_override=(self._valuation_epoch,self.getvalue(lever=True))
            self._queue_cash_control('set',cash)
            self._setcash_value_override=(self._curr_idx,cash)
            if self._rust_state_cache is not None:
                i,_,size,price=self._rust_state_cache
                self._rust_state_cache=(i,cash,size,price)
        self._cash = cash
        self._active_cash = cash

    @observer_mutation_guard
    def add_cash(self, cash: float) -> None:
        cash=float(cash)
        if not math.isfinite(cash):raise ValueError('finite cash addition required')
        self._queue_cash_control('add',cash)

    def _queue_cash_control(self,kind,amount):
        if len(self._pending_cash_requests)>=4096:raise ValueError('cash command capacity exceeded')
        if self._engine is not None and not callable(getattr(self._engine,'apply_cash_controls',None)):
            raise RuntimeError('cash mutation requires the matching candidate TL native kernel')
        cid=self._next_cash_command;self._next_cash_command+=1
        self._pending_cash_requests[cid]=(kind,amount)
        self._cash_control_buffer.append((cid,kind,amount))
        if self._engine is not None and not self._buffer_order_submissions:
            self._flush_cash_controls()

    def drain_cash_controls(self):
        commands,self._cash_control_buffer=self._cash_control_buffer,[]
        return commands

    def receive_cash_events(self,events):
        shares=self._fundshares;seen=set()
        for cid,kind,amount,balance in events:
            if (type(cid) is not int or cid in seen or cid<=0
                    or self._pending_cash_requests.get(cid)!=(kind,amount)
                    or kind not in ('set','add') or isinstance(balance,bool)
                    or not math.isfinite(balance)):
                raise ValueError('unknown, repeated or conflicting native cash acknowledgement')
            seen.add(cid)
            if kind=='add':
                if self._risk_limits.observes_equity:
                    self._order_risk().add_cash_flow(decimal_fact(amount))
                if not self._fundval:raise ValueError('native cash flow requires a nonzero prior fund unit')
                shares+=amount/self._fundval
                if not math.isfinite(shares) or shares==0:
                    raise ValueError('native cash flow cannot qualify finite nonzero fund units')
        self._fundshares=shares
        for cid in seen:del self._pending_cash_requests[cid]

    def _flush_cash_controls(self):
        commands=self.drain_cash_controls()
        if commands:
            apply=getattr(self._engine,'apply_cash_controls',None)
            if not callable(apply):raise RuntimeError('cash mutation requires the matching candidate TL native kernel')
            apply(commands)
        drain=getattr(self._engine,'drain_cash_events',None)
        if callable(drain):self.receive_cash_events(drain())

    @observer_mutation_guard
    def set_cash(self, cash: float) -> None:
        self.setcash(cash)

    @observer_mutation_guard
    def set_coc(self, coc):
        self.configure_matching(trade_on_close=bool(coc))

    @observer_mutation_guard
    def setspread(self, *, points):
        """Configure the fallback full bar spread in price units."""
        if self._engine is not None:
            raise ValueError("setspread must be configured before the backtest")
        if isinstance(points, bool) or not math.isfinite(points) or points < 0:
            raise ValueError("spread points must be finite and nonnegative")
        if self._spread_rate is not None:
            raise ValueError("spread_rate and setspread points cannot be combined")
        self._spread_points = float(points)

    def _bind_spreads(self, datas):
        import numpy as np

        from .clock import native_timestamps
        from .data import native_data_symbols

        sources = {}
        profiles = []
        for symbol, data in zip(native_data_symbols(datas), datas, strict=True):
            frame = getattr(data, "_frame", None)
            column = frame is not None and "spread" in frame.columns
            aggregate_spread = frame is not None and frame.attrs.get("_execution_spread_source")
            source = (
                "column"
                if column
                else "points"
                if self._spread_points is not None
                else "rate"
                if self._spread_rate is not None
                else None
            )
            sources[id(data)] = source
            if (source or aggregate_spread) and hasattr(data, "_execution_quote_values"):
                raise ValueError("spread requires ordinary source bars, without replay/resample views")
            if source is None:
                continue
            if source == "column":
                spreads = np.asarray(frame["spread"], dtype=float)
            elif source == "rate":
                spreads = np.asarray(data._close, dtype=float) * self._spread_rate
            else:
                spreads = self._spread_points
            prices = np.asarray(data._low, dtype=float)
            invalid = ~np.isfinite(spreads) | (spreads < 0) | ~np.isfinite(prices) | (prices <= spreads / 2)
            if np.any(invalid):
                row = int(np.flatnonzero(invalid)[0])
                raise ValueError(f"invalid spread or execution price for {symbol}, row {row}")
            timestamps = native_timestamps(data, self._clock_unit)
            if len(timestamps) > 1 and np.any(timestamps[1:] <= timestamps[:-1]):
                raise ValueError(f"spread requires unique increasing execution bars for {symbol}")
            profiles.append((symbol, timestamps.tolist(),
                             [spreads] * len(timestamps) if source == "points" else spreads.tolist()))
        if self._spread_points is not None and "points" not in sources.values():
            raise ValueError("setspread points are unused because all feeds supply spread")
        if self._spread_rate is not None and "rate" not in sources.values():
            raise ValueError("spread rate is unused because all feeds supply spread")
        if self._engine is not None and profiles:
            configure = getattr(self._engine, "configure_spreads", None)
            if configure is None:
                raise RuntimeError("bar spread requires the matching TradeLearn native kernel")
            configure(profiles)
        self._spread_sources = sources

    @observer_mutation_guard
    def setcommission(self, commission=0.0, margin=None, mult=1.0, commtype=None,
                      percabs=True, stocklike=False, interest=0.0,
                      interest_long=False, leverage=1.0, automargin=False, name=None,
                      margin_init=None, margin_maint=None, swap_long=None, swap_short=None):
        """Configure commission; ``margin`` keeps Backtrader's fixed-amount meaning.

        ``margin_init``/``margin_maint`` select the Nautilus-style rate model (initial and
        maintenance ratio of leveraged notional). ``swap_long``/``swap_short`` are signed
        daily rates of notional (negative debits) and need one of the margin models.
        """
        factory = self._comminfo_factory
        interest_rates = self._interest_swap_rates(interest, interest_long, swap_long, swap_short)
        interest = interest_long = False
        if margin_init is not None or margin_maint is not None:
            self._configure_rate_margin(
                factory, commission=commission, margin=margin, mult=mult, commtype=commtype,
                percabs=percabs, stocklike=stocklike, interest=interest,
                interest_long=interest_long, leverage=leverage, automargin=automargin,
                name=name, margin_init=margin_init, margin_maint=margin_maint,
            )
        elif callable(factory):
            if self._engine is not None:
                raise NotImplementedError("commission changes after native initialization are not implemented")
            info = factory(commission=commission, margin=margin, mult=mult,
                           commtype=commtype, percabs=percabs, stocklike=stocklike,
                           interest=interest, interest_long=interest_long,
                           leverage=leverage, automargin=automargin)
            self.addcommissioninfo(info,name=name)
        else:
            if (margin not in (None,0) or commtype is not None or not percabs or stocklike
                    or interest or interest_long or leverage != 1 or automargin or name is not None):
                raise NotImplementedError("commission economics require a qualified broker profile")
            self._configure_commission(commission=commission, mult=mult)
        if interest_rates is not None:
            self._configure_swap(*interest_rates, source="interest")
        elif swap_long is not None or swap_short is not None:
            self._configure_swap(swap_long, swap_short)

    def _interest_swap_rates(self, interest, interest_long, swap_long, swap_short):
        """Backtrader's ``interest`` is the same daily financing ledger as ``swap_*``."""
        if not isinstance(interest_long, bool):
            raise ValueError("interest_long must be a bool")
        rate = self._economic_number("interest", interest, low=0)
        if not rate:
            return None
        if swap_long is not None or swap_short is not None:
            raise ValueError("interest and swap_long/swap_short describe the same cost; configure one")
        daily = -rate / 365
        return (daily if interest_long else 0.0, daily)

    @observer_mutation_guard
    def set_shortcash(self, shortcash):
        """Backtrader ``shortcash``: whether short-sale proceeds are credited to cash (default)."""
        if self._engine is not None:
            raise ValueError("set_shortcash must be configured before the backtest")
        if not isinstance(shortcash, bool):
            raise ValueError("shortcash must be a bool")
        self._shortcash = shortcash

    @staticmethod
    def _economic_number(name, value, *, low=None, high=None, strict_low=False):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"{name} must be a finite number")
        value = float(value)
        if low is not None and (value <= low if strict_low else value < low):
            raise ValueError(f"{name} is below its valid range")
        if high is not None and value > high:
            raise ValueError(f"{name} is above its valid range")
        return value

    def _configure_rate_margin(self, factory, *, commission, margin, mult, commtype, percabs,
                               stocklike, interest, interest_long, leverage, automargin, name,
                               margin_init, margin_maint):
        if self._engine is not None:
            raise NotImplementedError("commission changes after native initialization are not implemented")
        if margin not in (None, 0):
            raise ValueError("margin (Backtrader fixed amount) and margin_init cannot be combined")
        if margin_init is None:
            raise ValueError("margin_maint requires margin_init")
        comm_perc = factory.COMM_PERC if callable(factory) else None
        if ((commtype is not None and commtype != comm_perc) or (not callable(factory) and not percabs)
                or stocklike or interest or interest_long or automargin or name is not None):
            raise NotImplementedError("rate margin supports only percentage commission without interest, automargin or names")
        initial = self._economic_number("margin_init", margin_init, low=0, high=1, strict_low=True)
        maintenance = initial if margin_maint is None else self._economic_number(
            "margin_maint", margin_maint, low=0, high=initial, strict_low=True)
        multiplier = self._economic_number("mult", mult, low=0, strict_low=True)
        levered = self._economic_number("leverage", leverage, low=1)
        self._economic_number("commission", commission, low=0)
        if callable(factory):
            # The comminfo is only the BT sizing estimate; Rust owns the account.
            info = factory(commission=commission, mult=multiplier, commtype=factory.COMM_PERC,
                           percabs=percabs, stocklike=False, leverage=1.0,
                           automargin=multiplier * initial / levered)
            self._set_comminfo(info)
        else:
            self._configure_commission(commission=commission, mult=multiplier)
        self._margin_config = {"mode": "rate", "initial": initial, "maintenance": maintenance,
                               "leverage": levered, "mult": multiplier, "commission": None}

    def _fixed_margin_config(self, comminfo):
        """Qualify Backtrader's futures-like fixed margin for the native account."""
        params = comminfo.p
        margin = self._economic_number("margin", params.margin, low=0, strict_low=True)
        multiplier = self._economic_number("mult", params.mult, low=0, strict_low=True)
        levered = self._economic_number("leverage", params.leverage, low=1)
        commission = self._economic_number("commission", params.commission, low=0)
        if comminfo._commtype == comminfo.COMM_FIXED:
            fixed_commission = commission
        elif multiplier == 1:
            fixed_commission = None
        else:
            raise NotImplementedError("percentage commission with a multiplier is not qualified for fixed margin")
        return {"mode": "fixed", "initial": margin, "maintenance": margin, "leverage": levered,
                "mult": multiplier, "commission": fixed_commission}

    @observer_mutation_guard
    def set_filler(self, filler):
        """Cap each bar's executable volume (Backtrader ``fillers.FixedBarPerc``); ``None`` fills whole."""
        if self._engine is not None:
            raise ValueError("set_filler must be configured before the backtest")
        if filler is None:
            self._filler_perc = None
        elif getattr(type(filler), "_tl_filler", None) == "FixedBarPerc":
            self._filler_perc = filler.p.perc
        else:
            raise NotImplementedError("set_filler supports only None or fillers.FixedBarPerc")

    def _bind_filler(self, datas, instruments):
        if self._filler_perc is None:
            return
        import numpy as np

        from .data import native_data_symbols

        steps = {}
        for symbol, data in zip(native_data_symbols(datas), datas, strict=True):
            if hasattr(data, "_execution_quote_values"):
                raise ValueError("set_filler requires ordinary source bars, without replay/resample views")
            frame = getattr(data, "_frame", None)
            if frame is None or not any(name in frame.columns for name in ("volume", "Volume")):
                raise ValueError(f"set_filler needs a volume column for {symbol}")
            volume = np.asarray(data._volume, dtype=float)
            invalid = ~np.isfinite(volume) | (volume < 0)
            if np.any(invalid):
                raise ValueError(f"invalid volume for {symbol}, row {int(np.flatnonzero(invalid)[0])}")
            step = instruments[id(data)]["size_increment"]
            if step is not None:
                steps[symbol] = float(step)
        configure = getattr(self._engine, "configure_filler", None) if self._engine is not None else None
        if not callable(configure):
            raise RuntimeError("set_filler requires the matching TradeLearn native kernel")
        configure(self._filler_perc, steps)

    def _configure_swap(self, swap_long, swap_short, source="swap"):
        if self._engine is not None:
            raise NotImplementedError("swap changes after native initialization are not implemented")
        rates = tuple(None if rate is None else self._economic_number(name, rate)
                      for name, rate in (("swap_long", swap_long), ("swap_short", swap_short)))
        self._swap_rates = rates
        self._swap_source = source

    @observer_mutation_guard
    def setstopout(self, *, level=0.5):
        """Liquidate the largest loser when equity falls below ``level`` of maintenance margin."""
        if self._engine is not None:
            raise ValueError("setstopout must be configured before the backtest")
        self._stopout_level = self._economic_number("stopout level", level, low=0, strict_low=True)

    def _configure_margin_account(self, engine):
        config = self._margin_config
        if self._swap_rates is not None:
            configure_swap = getattr(engine, "configure_swap", None)
            if not callable(configure_swap):
                raise RuntimeError("swap and interest require the matching TradeLearn native kernel")
            long, short = self._swap_rates
            configure_swap(long or 0.0, short or 0.0, self._swap_source == "interest",
                           self._clock_unit == "ns")
        if config is None:
            if self._stopout_level is not None:
                raise ValueError("setstopout requires margin_init or margin")
            if not self._shortcash:
                configure_short_cash = getattr(engine, "configure_short_cash", None)
                if not callable(configure_short_cash):
                    raise RuntimeError("set_shortcash requires the matching TradeLearn native kernel")
                configure_short_cash(False)
            return
        if not self._shortcash:
            raise ValueError("shortcash=False conflicts with a margin account: margin accounts "
                             "do not credit short proceeds to cash")
        configure = getattr(engine, "configure_margin", None)
        if not callable(configure):
            raise RuntimeError("margin accounts require the matching TradeLearn native kernel")
        configure(config["initial"], config["maintenance"], config["leverage"],
                  config["mode"] == "fixed", config["commission"], self._stopout_level)

    def _configure_commission(self, commission=0.0, margin=0.0, mult=1.0):
        """Internal legacy Rust economics; not a BT broker configuration facade."""
        self.commission_ratio = float(commission)
        self._mult = float(mult)
        self._comminfo = None

    @observer_mutation_guard
    def _set_comminfo(self, comminfo: Any) -> None:
        self._comminfo = comminfo
        if hasattr(comminfo, "p") and hasattr(comminfo.p, "mult"):
            self._mult = comminfo.p.mult
        if hasattr(comminfo, "p") and hasattr(comminfo.p, "commission"):
            self.commission_ratio = comminfo.p.commission

    @observer_mutation_guard
    def addcommissioninfo(self, comminfo, name=None):
        margin_config = None
        if callable(self._comminfo_factory):
            factory = self._comminfo_factory
            custom = any(getattr(type(comminfo), method) is not getattr(factory, method)
                         for method in ("getcommission", "_getcommission", "confirmexec",
                                        "getoperationcost", "getvaluesize", "getvalue",
                                        "profitandloss", "cashadjust"))
            if (custom or self._engine is not None or name is not None
                    or comminfo.p.interest or comminfo.p.automargin):
                raise NotImplementedError("commission economics are not qualified for this native backtest broker")
            if comminfo.stocklike:
                if (comminfo._commtype != comminfo.COMM_PERC or comminfo.p.mult != 1
                        or comminfo.p.leverage != 1):
                    raise NotImplementedError("commission economics are not qualified for this native backtest broker")
            else:
                margin_config = self._fixed_margin_config(comminfo)
        elif name is not None:
            raise NotImplementedError("named commission economics are not implemented")
        self._set_comminfo(comminfo)
        self._margin_config = margin_config

    def getcash(self) -> float:
        if self._engine is not None:
            if (
                self._buffer_order_submissions
                and self._rust_state_cache is not None
                and self._rust_state_cache[0] == self._curr_idx
            ):
                return float(self._rust_state_cache[1])
            _, cash, _, _ = self._get_rust_state()
            return cash
        return self._active_cash

    def get_cash(self) -> float:
        return self.getcash()

    def getvalue(self, datas: list[Any] | tuple[Any, ...] | None = None, mkt=False, lever=False) -> float:
        if datas is not None:
            selected=list(datas)
            for data in selected:
                if not any(data is bound for bound in self._active_datas):
                    raise ValueError('valuation data does not belong to this broker')
            if self._engine is None:
                return self._active_cash if len(selected)!=1 else 0.0
            observe=getattr(self._engine,'observe_valuation',None)
            if not callable(observe):raise RuntimeError('subset valuation requires the matching candidate TL native kernel')
            symbols=[self._rust_symbol(data) for data in selected] if selected else None
            # A single-data BT query settles cash but returns before refreshing
            # cached total/market valuation or the fund unit value.
            prior=(self.getvalue(),self.getvalue(mkt=True)) if len(selected)==1 else None
            self._flush_cash_controls()
            cash,value,market=observe(symbols,len(selected)!=1,True)
            self.receive_cash_events(self._engine.drain_cash_events())
            self._clear_state_caches()
            if len(selected)!=1:
                # This is BT's cached valuation view, not a second account.
                self._valuation_view_override=(self._valuation_epoch,value,market)
                self._setcash_value_override=None;self._setcash_lever_override=None
                self._fundval=value/self._fundshares;self._fund_epoch=self._curr_idx
            elif prior is not None:
                self._valuation_view_override=(self._valuation_epoch,*prior)
            return float(value)

        cached=self._valuation_view_override
        view=cached if cached is not None and cached[0]==self._valuation_epoch else None
        if mkt:
            if view is not None:return float(view[2])
            if self._engine is None:return 0.0
            observe=getattr(self._engine,'observe_valuation',None)
            if not callable(observe):raise RuntimeError('market valuation requires the matching candidate TL native kernel')
            return float(observe(None,False,False)[2])
        if lever:
            prior=self._setcash_lever_override
            if prior is not None and prior[0]==self._valuation_epoch:return float(prior[1])
        if view is not None and self._setcash_value_override is None:return float(view[1])

        override=self._setcash_value_override
        if override is not None and override[0]==self._curr_idx:return override[1]
        if self._engine is not None and (self._margin_config is not None or not self._shortcash):
            # Margin equity is balance plus unrealized PnL; held short collateral is part of
            # equity too. Never recompute either as cash plus signed notional.
            return float(self._engine.get_equity())
        if self._engine is not None:
            if (
                self._rust_state_cache is not None
                and self._rust_state_cache[0] == self._curr_idx
            ):
                _, cash, size, _price = self._rust_state_cache
                if len(self._active_datas) <= 1 and size != 0 and self._close_prices is not None:
                    return float(cash + size * self._close_prices[self._curr_idx] * self._mult)
                if len(self._active_datas) > 1:
                    value = float(cash)
                    for data, position in self._positions.items():
                        if position.size:
                            value += position.size * self._current_close(data) * self._mult
                    return value
                return float(cash)
            if (
                self._buffer_order_submissions
                and self._rust_state_cache is not None
                and self._rust_state_cache[0] == self._curr_idx
            ):
                value = float(self._rust_state_cache[1])
                for data, position in self._positions.items():
                    if position.size:
                        value += position.size * self._current_close(data) * self._mult
                return value
            get_equity = getattr(self._engine, "get_equity", None)
            if callable(get_equity):
                return float(get_equity())
            _, cash, size, _price = self._get_rust_state()
            val = cash
            if size != 0 and self._close_prices is not None:
                current_price = self._close_prices[self._curr_idx]
                val += size * current_price * self._mult
            return val

        # BT mode or fallback
        val = self._active_cash
        if self._pos.size != 0:
            if self._close_prices is not None:
                current_price = self._close_prices[self._curr_idx]
                val += self._pos.size * current_price * self._mult
        return val

    def get_value(self, datas=None, mkt=False, lever=False) -> float:
        return self.getvalue(datas,mkt=mkt,lever=lever)

    def _position_view(self,data,size,price):
        if data is None and self._active_datas:
            data=self._active_datas[0]
        view=self._position_views.setdefault(data,Position())
        view.size,view.price=size,price
        return view

    def getposition(self, data: Any = None) -> Position:
        if self._engine is not None:
            if (
                self._rust_state_cache is not None
                and self._rust_state_cache[0] == self._curr_idx
                and len(self._active_datas) <= 1
            ):
                _, _cash, size, price = self._rust_state_cache
                return self._position_view(data,size,price)
            if (
                self._buffer_order_submissions
                and self._rust_state_cache is not None
                and self._rust_state_cache[0] == self._curr_idx
                and len(self._active_datas) > 1
            ):
                position = self._positions.get(data)
                if position is not None:
                    return self._position_view(data,position.size,position.price)
                return self._position_view(data,0.0,0.0)
            get_position_for_symbol = getattr(self._engine, "get_position_for_symbol", None)
            if callable(get_position_for_symbol):
                symbol = self._rust_symbol(data)
                cached = self._position_state_cache.get(symbol)
                if cached is not None and cached[0] == self._curr_idx:
                    _, size, price = cached
                    return self._position_view(data,size,price)
                size, price = get_position_for_symbol(symbol)
                self._position_state_cache[symbol] = (self._curr_idx, size, price)
                return self._position_view(data,size,price)
            _, _cash, size, price = self._get_rust_state()
            return self._position_view(data,size,price)
        if data is None:
            return self._pos
        return self._positions.setdefault(data, Position(size=0.0, price=0.0))

    def get_position_size(self) -> float:
        if self._engine is not None:
            _, _cash, size, _price = self._get_rust_state()
            return size
        return self._pos.size

    def current_position_size(self) -> float:
        return self.get_position_size()

    @observer_mutation_guard
    @property
    def positions(self):
        for data in self._active_datas:
            self.getposition(data)
        return self._position_views if self._engine is not None else self._positions

    def bind_datas(self, datas: list[Any]) -> None:
        instruments = {id(data): self._instrument_facts(data) for data in datas}
        self._bind_spreads(datas)
        self._bind_filler(datas, instruments)
        currencies = {facts["settlement_currency"] for facts in instruments.values()}
        self._active_datas = list(datas)
        self._instruments = instruments
        self._account_currency = next(iter(currencies)) if len(currencies) == 1 else None

    def getinstrument(self, data):
        """Read the validated instrument facts of a bound historical feed."""
        return self._instruments[id(data)]

    def getaccount(self):
        """Read account values in the known common settlement currency."""
        account = {"equity": self.getvalue(), "cash": self.getcash(),
                   "currency": self._account_currency}
        if self._margin_config is not None and self._engine is not None:
            balance, reserved, maintenance = self._engine.account_margins()
            account.update(balance=balance, margin_init=reserved, margin_maint=maintenance)
        return account

    def margin_equity_series(self, index):
        """Return native margin-account equity aligned to ``index``; ``None`` for cash mode."""
        if self._engine is None or self._margin_config is None:
            return None
        import pandas as pd

        stamps, _cash, values = self._engine.get_equity_curve()
        curve = pd.Series(values, index=pd.to_datetime(stamps, unit=self._clock_unit, utc=True), dtype=float)
        curve = curve[~curve.index.duplicated(keep="last")]
        target = pd.DatetimeIndex(index)
        target = target.tz_localize("UTC") if target.tz is None else target.tz_convert("UTC")
        aligned = curve.reindex(curve.index.union(target)).ffill().reindex(target)
        return pd.Series(aligned.fillna(float(self._cash)).to_numpy(), index=index, name="equity", dtype=float)

    def _instrument_facts(self, data):
        frame = getattr(data, "_frame", None)
        raw = getattr(frame, "attrs", {}).get("instrument_metadata", {})
        facts = {}
        for name in ("size_increment", "min_quantity", "max_quantity"):
            value = raw.get(name)
            if value is not None:
                if isinstance(value, bool):
                    raise ValueError(f"{name} must be a positive finite quantity")
                value = float(value)
                if not math.isfinite(value) or value <= 0:
                    raise ValueError(f"{name} must be a positive finite quantity")
            facts[name] = value
        minimum, maximum = facts["min_quantity"], facts["max_quantity"]
        if minimum is not None and maximum is not None and minimum > maximum:
            raise ValueError("min_quantity exceeds max_quantity")
        currency = raw.get("settlement_currency")
        if currency is not None and (not isinstance(currency, str) or not currency.strip()):
            raise ValueError("settlement_currency must be a nonempty currency code")
        precision = raw.get("size_precision")
        if precision is not None:
            if isinstance(precision, bool) or not isinstance(precision, numbers.Integral) or precision < 0:
                raise ValueError("size_precision must be a non-negative integer")
            precision = int(precision)
        facts["size_precision"] = precision
        facts["settlement_currency"] = currency
        facts["multiplier"] = self._mult
        return MappingProxyType(facts)

    def _rust_symbol(self, data: Any = None) -> str:
        if data is None or len(self._active_datas) <= 1:
            return "data0"
        from .data import native_data_symbols
        return next((symbol for candidate, symbol in zip(self._active_datas, native_data_symbols(self._active_datas))
                     if candidate is data), "data0")

    @staticmethod
    def _current_close(data: Any) -> float:
        close = getattr(data, "close", None)
        if close is not None:
            return float(close[0])
        return float(data.get_array("close")[data._cursor])

    @staticmethod
    def _current_bar_vectors(
        datas: list[Any], *, unit="s",
    ) -> tuple[
        list[str],
        list[int],
        list[float],
        list[float],
        list[float],
        list[float],
        list[float],
    ]:
        return current_bar_vectors(datas, unit=unit)

    @observer_mutation_guard
    def drain_proxy_events(self) -> list[Any]:
        events = self._proxy_events
        self._proxy_events = []
        return events

    def event_pump(self) -> BrokerEventPump:
        return BrokerEventPump(self.drain_proxy_events)

    def fills_frame(self):
        import pandas as pd

        if self._fills_frame_cache is None or self._fills_frame_cache_len != len(self._fills):
            frame = pd.DataFrame(self._fills)
            if not frame.empty and "datetime" in frame.columns:
                datetimes = frame["datetime"]
                if pd.api.types.is_numeric_dtype(datetimes):
                    frame["datetime"] = pd.to_datetime(datetimes, unit="s", utc=True)
                else:
                    frame["datetime"] = pd.to_datetime(datetimes, utc=True)
            self._fills_frame_cache = frame
            self._fills_frame_cache_len = len(self._fills)
        return self._fills_frame_cache

    def trade_summary(self) -> tuple[int, int]:
        return self._closed_trade_count, self._winning_trade_count

    def _event_bar_vectors(self):
        return event_bar_vectors(
            self._active_datas,
            clock_unit=self._clock_unit,
            event_clock_timestamp=getattr(self, "_event_clock_timestamp", None),
        )

    def _step_event_bars(self, *, trade_on_close=False):
        vectors = self._event_bar_vectors()
        quoted = any(hasattr(data, '_execution_quote_values') for data in self._active_datas)
        if not quoted:
            step = self._step_close_bars_compact if trade_on_close else self._step_open_bars_compact
            return step(*vectors)
        if self._step_bars_with_quotes_compact is None:
            raise RuntimeError('resample execution ticks require the matching candidate TL native kernel')
        from .data import native_data_symbols
        by_symbol = dict(zip(native_data_symbols(self._active_datas), self._active_datas))
        quotes = [[], [], [], []]
        for index, symbol in enumerate(vectors[0]):
            data = by_symbol[symbol]
            values = getattr(data, '_execution_quote_values', None)
            row = values[data._cursor] if values is not None else [vectors[field][index] for field in (2, 3, 4, 5)]
            for column, value in zip(quotes, row):
                column.append(float(value))
        views=[]
        for symbol,data in by_symbol.items():
            if getattr(data,'_native_delivery_views',False) and data._cursor>=0 and symbol in vectors[0]:
                # A BT broker turn can revisit a held/withdrawn clone quote
                # after another feed advances. Identity belongs to this unique
                # runtime turn; source row identity remains data._cursor.
                views.append((symbol,self._curr_idx+1,int(data._delivery_date_ranks[data._cursor])))
        if views:
            if self._step_bars_with_quote_views_compact is None:
                raise RuntimeError('configured replay requires the candidate native delivery-view ABI')
            return self._step_bars_with_quote_views_compact(*vectors,*quotes,trade_on_close,views)
        return self._step_bars_with_quotes_compact(*vectors, *quotes, trade_on_close)

    def _fill_datetime(self, data: Any) -> Any:
        timestamps = getattr(data, "_datetime", None)
        if timestamps is None:
            return None
        try:
            cursor = getattr(data, "_cursor", self._curr_idx)
            if cursor < 0 or cursor >= len(timestamps):
                return None
            value = timestamps[cursor]
            if getattr(data,'_native_delivery_views',False):
                import pandas as pd
                return pd.Timestamp(int(data._delivery_datetime[cursor]),unit='ns',tz='UTC')
            if self._clock_unit == 'ns':
                import pandas as pd
                from .clock import native_timestamps
                return pd.Timestamp(int(native_timestamps(data, 'ns')[cursor]), unit='ns', tz='UTC')
        except (IndexError, TypeError):
            return None
        try:
            return int(value)
        except (TypeError, ValueError, OverflowError):
            return value

    def _record_fill(
        self,
        order: Order,
        signed_size: float,
        price: float,
        comm: float,
        *,
        pnl: float = 0.0,
        trade_closed: bool = False,
        slippage: float = 0.0,
    ) -> None:
        self._fills.append(
            {
                "datetime": self._fill_datetime(order.data),
                "ref": order.ref,
                "data": getattr(order.data, "_name", None),
                "side": "buy" if order.isbuy() else "sell",
                "size": signed_size,
                "price": price,
                "commission": comm,
                "value": abs(signed_size) * price * self._mult,
                "pnl": pnl,
                "trade_closed": trade_closed,
            }
        )
        source = self._spread_sources.get(id(order.data))
        spread = self._spread_points if source == "points" else None
        if source == "column":
            spread = getattr(order, "_spread_at_close", None)
            if spread is None:
                spread = order.data.get_value("spread")
        elif source == "rate":
            spread = getattr(order, "_spread_at_close", None)
            if spread is None:
                spread = float(order.data.get_value("close")) * self._spread_rate
        if self._filler_perc is not None:
            self._fills[-1].update(remaining_qty=abs(order.executed.remsize),
                                   bar_volume=order.data.get_value("volume"))
        self._fills[-1].update(spread=spread, spread_source=source,
                               price_reference=price - slippage, slippage=slippage)
        if getattr(order.data,'_native_delivery_views',False):
            import pandas as pd
            self._fills[-1]['source_quote_datetime']=pd.Timestamp(int(order.data._clock_timestamps[order.data._cursor]),unit='ns',tz='UTC')

    def _notify_order_event(self, owner: Strategy, order: Order) -> None:
        if order.alive():self._active_orders[order.ref]=order
        else:self._active_orders.pop(order.ref,None)
        if self._bt_notifications:
            self._order_notifications.append((owner, order, order.clone()))
            return
        self._deliver_order_notification(owner, order)

    def _deliver_order_notification(self, owner, order):
        for observer in getattr(owner, 'observers', {}).values():
            callback = getattr(observer, '_notify_order', None)
            if callable(callback):invoke_component(owner, callback, order)
        if (getattr(type(owner), "notify_order", None) is not CoreStrategy.notify_order
                or has_observers(owner,"business.notify_order")):
            _notify_order(owner, order)
        for analyzer in getattr(owner, "analyzers", {}).values():
            callback = getattr(analyzer,"notify_order",None)
            if callable(callback):
                invoke_component(owner,callback,order)
            on_order = getattr(analyzer, "on_order", None)
            if callable(on_order):
                invoke_component(owner,on_order,order)

    def _notify_fill_event(
        self, owner: Strategy, order: Order, signed_size: float, price: float, comm: float
    ) -> None:
        callbacks = [
            on_fill
            for analyzer in getattr(owner, "analyzers", {}).values()
            if callable(on_fill := getattr(analyzer, "on_fill", None))
        ]
        if not callbacks:
            return
        fill = SimpleNamespace(
            order=order,
            ref=order.ref,
            data=order.data,
            size=signed_size,
            price=price,
            commission=comm,
        )
        for on_fill in callbacks:
            invoke_component(owner,on_fill,fill)

    def _notify_trade_event(self, owner: Strategy, trade: Trade) -> None:
        if self._bt_notifications:
            from copy import copy
            self._trade_notifications.append((owner, copy(trade)))
            return
        self._deliver_trade_notification(owner, trade)

    def _deliver_trade_notification(self, owner, trade):
        for observer in getattr(owner, 'observers', {}).values():
            callback = getattr(observer, '_notify_trade', None)
            if callable(callback):invoke_component(owner, callback, trade)
        notify_trade = getattr(owner, "notify_trade", None)
        if callable(notify_trade):
            dispatch_callback(owner,"notify_trade",trade)
        for on_trade in self._trade_callbacks(owner):
            invoke_component(owner,on_trade,trade)

    def _dispatch_cycle_notifications(self):
        if not self._bt_notifications or self._notification_cycle == self._curr_idx:
            return
        self._notification_cycle = self._curr_idx
        orders, self._order_notifications = self._order_notifications, []
        trades, self._trade_notifications = self._trade_notifications, []
        # Admission is one broker phase in BT: all submitted intents precede
        # their accepted snapshots, even though the existing native route is
        # called synchronously for each intent. Keep terminal/control event
        # boundaries and native fill order intact; this only projects the
        # queued admission phase, not another admission or matching loop.
        phased = []
        admission = []
        def flush_admission():
            phased.extend(item for item in admission if item[2].status == Order.Submitted)
            phased.extend(item for item in admission if item[2].status == Order.Accepted)
            admission.clear()
        for item in orders:
            if item[2].status in (Order.Submitted, Order.Accepted):
                admission.append(item)
            else:
                flush_admission()
                phased.append(item)
        flush_admission()
        for owner, original, snapshot in phased:
            snapshot.ref = original.ref
            self._deliver_order_notification(owner, snapshot)
        for owner, trade in trades:
            self._deliver_trade_notification(owner, trade)

    @staticmethod
    def _trade_callbacks(owner: Strategy) -> tuple[Any, ...]:
        return tuple(callback for analyzer in getattr(owner,"analyzers",{}).values()
                     for name in ("notify_trade","on_trade")
                     if callable(callback := getattr(analyzer,name,None)))

    @staticmethod
    def _strategy_wants_trade(owner: Strategy) -> bool:
        notify_trade = getattr(type(owner), "notify_trade", None)
        return ((notify_trade is not None and notify_trade is not CoreStrategy.notify_trade)
                or has_observers(owner,"business.notify_trade"))

    def _wants_trade_event(self, owner: Strategy) -> bool:
        return (self._strategy_wants_trade(owner) or bool(self._trade_callbacks(owner))
                or any(getattr(observer, '_observes_trades', False)
                       for observer in getattr(owner, 'observers', {}).values()))

    def _get_rust_state(self) -> tuple[int, float, float, float]:
        """Return cached Rust cash/position for the current bar."""
        if self._rust_state_cache is not None and self._rust_state_cache[0] == self._curr_idx:
            return self._rust_state_cache
        cash = self._engine.get_cash()
        size, price = self._engine.get_position()
        self._rust_state_cache = (self._curr_idx, cash, size, price)
        return self._rust_state_cache

    def _clear_state_caches(self) -> None:
        """Drop same-bar Rust state mirrors after a state-changing operation."""
        self._rust_state_cache = None
        self._position_state_cache.clear()

    def get_mult(self, data: Any = None) -> float:
        return self._mult

    def getcommissioninfo(self, data: Any) -> _CommissionInfoView:
        if self._comminfo is not None:
            return self._comminfo
        return _CommissionInfoView(self.commission_ratio)

    def get_orders_history(self) -> list[Order]:
        return list(self._orders)

    _supports_order_owner = True

    def get_orders_open(self, safe: bool = False, *, owner=None):
        orders = [order for order in self._active_orders.values() if order.alive()
                  and (self._order_owners.get(id(order)) is owner if owner is not None
                       else order.status in (Order.Accepted, Order.Partial))]
        if safe:
            orders = [order.clone() for order in orders]
        return tuple(orders) if owner is not None else orders

    def begin_order_buffering(self) -> None:
        """Delay Rust order submission until callbacks return."""
        self._buffer_order_submissions = True

    def begin_terminal_order_suppression(self) -> None:
        """Return terminal-bar order objects without routing them to the broker."""
        self._terminal_order_suppression = True

    def end_terminal_order_suppression(self) -> None:
        """Restore normal order routing after a terminal-bar strategy callback."""
        self._terminal_order_suppression = False

    @observer_mutation_guard
    def flush_order_buffer(self) -> None:
        """Submit buffered orders to Rust and update Python order refs."""
        submitted = False
        for (
            provisional_ref,
            symbol,
            side_str,
            ot_str,
            actual_size,
            limit_price,
            stop_price,
        ) in self.drain_order_buffer():
            trail_amount, trail_percent = self._trail_params_by_ref.pop(
                provisional_ref, (None, None)
            )
            order_id = self._submit_payload_to_engine(
                symbol,
                side_str,
                ot_str,
                actual_size,
                limit_price,
                stop_price,
                trail_amount,
                trail_percent,
            )
            self.bind_rust_order_ref(provisional_ref, order_id)
            submitted = True
        self._flush_order_controls()
        if (
            submitted
            and self._trade_on_close
            and self._engine is not None
            and not self._bt_notifications  # BT applies COC at the next broker turn.
        ):
            self._clear_state_caches()
            if self._active_datas and self._step_close_bars_compact is not None:
                fills, cash, size, price = self._step_event_bars(trade_on_close=True)
                self._step_fills_from_collect = fills
                self._rust_state_cache = (self._curr_idx, cash, size, price)
            elif self._step_close_compact is not None:
                self._step_fills_from_collect = self._step_close_compact(self._curr_idx)
            elif self._step_close is not None:
                self._step_fills_from_collect = self._step_close(self._curr_idx)

        drain_cash=getattr(self._engine,'drain_cash_events',None)
        if callable(drain_cash):self.receive_cash_events(drain_cash())
        drain_events = getattr(self._engine, "drain_order_events", None)
        if drain_events is not None:
            self.receive_order_events(drain_events())

    @observer_mutation_guard
    def drain_order_buffer(self) -> list[OrderPayload] | tuple[()]:
        """Return buffered order payloads without calling back into Rust.

        缓冲契约保持 7 元组不变（OrderPayload）；跟踪止损的 trail 参数不在元组内，
        由 Rust 侧在消化订单时经 `pop_trail_params(ref)` 旁路取出。
        """
        buffered = self._order_submit_buffer
        self._buffer_order_submissions = False
        if not buffered:
            return _EMPTY_ORDER_BUFFER
        self._order_submit_buffer = []
        return [payload for payload in buffered
                if (order := self._orders_by_ref.get(payload[0])) is not None and order.alive()]

    def pop_trail_params(self, provisional_ref: int) -> tuple[float | None, float | None]:
        """取出并移除某个（临时）订单 ref 的 trail 参数（供 Rust 订单消化时调用）。

        仅在存在 trail 参数时返回非空，使无跟踪订单保持与历史一致的行为。
        """
        return self._trail_params_by_ref.pop(provisional_ref, (None, None))

    def bind_rust_order_ref(self, provisional_ref: int, rust_ref: int) -> None:
        """Bind native identity without changing the public order reference."""
        order = self._orders_by_ref[provisional_ref]
        order._native_ref = rust_ref
        self._orders_by_native_ref[rust_ref] = order
        self._bound_orders.add(id(order))
        owner=self._order_owners.get(id(order))
        reference=float(order.created.price)
        if (self._margin_config is not None or (self._bt_notifications and getattr(owner,'_bt_minperiods',False))) and math.isfinite(reference):
            self._submission_checks[rust_ref]=reference

        self._control_updates[id(order)] = order
        held_slice = getattr(order, "_twap_seq", 0) > 0
        if hasattr(order, "_twap_parent"):
            self._bind_slice(order, rust_ref)
        if getattr(order, '_bt_dates', False) and self._order_deadlines.get(id(order)) is not None:
            self._target_expiry_updates.add(rust_ref)
        if (not held_slice and order.exectype in (Order.Market, Order.Close) and getattr(order, '_bt_dates', False)
                and order.created.dt is not None):
            from .clock import bt_date_upper_tick,bt_date_rank
            self._market_eligibility_updates[rust_ref] = (bt_date_rank(order.created.dt) if getattr(order.data,'_native_delivery_views',False)
                                                        else bt_date_upper_tick(order.created.dt, self._clock_unit))
        if (not held_slice and order.exectype==Order.Market and self._trade_on_close
                and getattr(order,'_bt_dates',False)):
            order._bt_coc=True
            self._market_close_updates[rust_ref]=float(order.created.pclose)
            if self._spread_sources.get(id(order.data)) == "column":
                order._spread_at_close = order.data.get_value("spread")
            elif self._spread_sources.get(id(order.data)) == "rate":
                order._spread_at_close = float(order.data.get_value("close")) * self._spread_rate
        for other in self._orders if self._oco_order_count else ():
            if other.oco is order and id(other) in self._bound_orders:
                self._control_updates[id(other)] = other

    def bind_rust_order_refs(self, bindings: list[tuple[int, int]]) -> None:
        for public_ref, native_ref in bindings:
            self.bind_rust_order_ref(public_ref, native_ref)

    @observer_mutation_guard
    def submit_drained_order(
        self,
        provisional_ref: int,
        side_str: str,
        ot_str: str,
        actual_size: float,
        limit_price: float | None,
        stop_price: float | None,
    ) -> int:
        """Submit one drained order payload through Python's engine handle."""
        trail_amount, trail_percent = self._trail_params_by_ref.pop(
            provisional_ref, (None, None)
        )
        order_id = self._submit_payload_to_engine(
            "data0",
            side_str,
            ot_str,
            actual_size,
            limit_price,
            stop_price,
            trail_amount,
            trail_percent,
        )
        self.bind_rust_order_ref(provisional_ref, order_id)
        return order_id

    def _submit_payload_to_engine(
        self,
        symbol: str,
        side_str: str,
        ot_str: str,
        actual_size: float,
        limit_price: float | None,
        stop_price: float | None,
        trail_amount: float | None = None,
        trail_percent: float | None = None,
    ) -> int:
        submit_for_symbol = getattr(self._engine, "submit_order_for_symbol", None)
        if callable(submit_for_symbol):
            if trail_amount is None and trail_percent is None:
                # 无跟踪参数时保持历史 6 参签名，避免第三方/测试 FakeEngine 破契约
                return submit_for_symbol(
                    symbol, side_str, ot_str, actual_size, limit_price, stop_price
                )
            return submit_for_symbol(
                symbol,
                side_str,
                ot_str,
                actual_size,
                limit_price,
                stop_price,
                trail_amount,
                trail_percent,
            )
        if trail_amount is None and trail_percent is None:
            return self._engine.submit_order(
                side_str, ot_str, actual_size, limit_price, stop_price
            )
        return self._engine.submit_order(
            side_str,
            ot_str,
            actual_size,
            limit_price,
            stop_price,
            trail_amount,
            trail_percent,
        )

    def _submit_to_rust_engine(
        self,
        order: Order,
        symbol: str,
        side_str: str,
        ot_str: str,
        actual_size: float,
        limit_price: float | None,
        stop_price: float | None,
        trail_amount: float | None = None,
        trail_percent: float | None = None,
    ) -> None:
        order_id = self._submit_payload_to_engine(
            symbol,
            side_str,
            ot_str,
            actual_size,
            limit_price,
            stop_price,
            trail_amount,
            trail_percent,
        )
        self.bind_rust_order_ref(order.ref, order_id)
        self._flush_order_controls()

    def _rust_order_payload(
        self,
        order: Order,
        side_str: str,
        actual_size: float,
        price: float | None,
    ) -> tuple[str, str, str, float, float | None, float | None]:
        symbol = self._rust_symbol(order.data)
        ot_str = rust_order_type(order.exectype)
        limit_price = None
        stop_price = None
        if order._bt_dates and order.exectype in (Order.Limit, Order.Stop, Order.StopLimit):
            price = order.created.price
        if order.exectype == Order.Limit:
            limit_price = price
        elif order.exectype == Order.Stop:
            stop_price = price
        elif order.exectype == Order.StopLimit:
            stop_price = price
            limit_price = order.created.pricelimit if order._bt_dates else order.pricelimit
        elif order.exectype in (Order.StopTrail, Order.StopTrailLimit):
            # 跟踪止损：初始止损价作为首帧水位基准；回撤量由 trail* 传入
            stop_price = price if price is not None else float(order.data.close[0])
            if order.exectype == Order.StopTrailLimit:
                limit_price = order.created.pricelimit
        return symbol, side_str, ot_str, actual_size, limit_price, stop_price

    def _trail_params(self, order: Order) -> tuple[float | None, float | None]:
        """提取跟踪止损的 trailamount / trailpercent（仅跟踪类订单需要）。"""
        if order.exectype in (Order.StopTrail, Order.StopTrailLimit):
            return order.trailamount, order.trailpercent
        return None, None

    @observer_mutation_guard
    def _submit(
        self,
        owner: Strategy,
        data: Any,
        side: int,
        size: float,
        price: float | None = None,
        exectype: Any = None,
        **kwargs,
    ) -> Order:
        """Core submission entry point called by Strategy.buy/sell."""
        rust_order_type(exectype or Order.Market)
        execution = resolve_order_execution(
            self._execution_default, kwargs,
            standalone_market=(exectype or Order.Market) == Order.Market and kwargs.get("parent") is None
            and kwargs.get("oco") is None and bool(kwargs.get("transmit", True)))
        twap_plan = twap_note = None
        if execution is not None:
            if self._engine is None:
                raise RuntimeError("TWAP slicing requires the Rust engine")
            twap_plan, twap_note = self._twap_plan_for(
                data, float(size if size is not None else 1.0), execution)
        if 'post_only' in kwargs:
            if type(kwargs['post_only']) is not bool:
                raise TypeError('post_only must be boolean')
            if kwargs['post_only']:
                raise NotImplementedError('post-only venue policy is not simulated by the OHLCV backend')
        self._order_count += 1
        actual_size = float(size if size is not None else 1.0)
        pricelimit = kwargs.get("pricelimit")
        if getattr(owner, "_bt_minperiods", False) and exectype not in (Order.StopLimit, Order.StopTrailLimit):
            pricelimit = None

        order = Order(
            ref=self._order_count,
            data=data,
            ordtype=side,
            size=actual_size,
            price=price,
            pricelimit=pricelimit,
            exectype=exectype or Order.Market,
            valid=kwargs.get("valid"),
            oco=kwargs.get("oco"),
            parent=kwargs.get("parent"),
            transmit=bool(kwargs.get("transmit", True)),
            trailamount=kwargs.get("trailamount"),
            trailpercent=kwargs.get("trailpercent"),
            info={**dict(kwargs.get("info", {})), **({"tag": kwargs["tag"]} if "tag" in kwargs else {})},
        )
        if kwargs.get("client_oid"):
            order.info["client_oid"] = kwargs["client_oid"]
        order._initialize_clock(owner, self._submission_datetime(owner, order.data))
        order._tl_submission = current_submission(owner)
        if twap_plan is not None:
            order._twap_plan = twap_plan
        if twap_note is not None:
            order.info['execution_note'] = twap_note
        group = id(order.parent) if order.parent is not None else id(order)
        if not order.transmit:
            self._held_orders.setdefault(group, []).append((owner, order))
            return order
        staged = self._held_orders.pop(group, [])
        staged.append((owner, order))
        for staged_owner, staged_order in staged:
            if self._terminal_order_suppression:
                self._stage_terminal_order(staged_owner, staged_order)
            else:
                self._register_and_route_order(staged_owner, staged_order, staged_order.isbuy(),
                                               abs(staged_order.size), staged_order.price)
        return order

    @observer_mutation_guard
    def _submit_basic(
        self,
        owner: Strategy,
        data: Any,
        side: int,
        size: float,
        price: float | None,
        exectype: Any,
    ) -> Order:
        """Fast path for facade orders without optional Backtrader metadata."""
        rust_order_type(exectype or Order.Market)
        self._order_count += 1
        is_buy = side == Order.Buy
        actual_size = float(size if size is not None else 1.0)
        exectype = exectype or Order.Market

        order = Order(
            ref=self._order_count,
            data=data,
            ordtype=side,
            size=actual_size,
            price=price,
            exectype=exectype,
        )
        order._initialize_clock(owner, self._submission_datetime(owner, order.data))
        order._tl_submission = current_submission(owner)
        if self._terminal_order_suppression:
            self._stage_terminal_order(owner, order)
            return order
        self._register_and_route_order(owner, order, is_buy, actual_size, price)

        return order

    @observer_mutation_guard
    def submit_basic(
        self,
        owner: Strategy,
        data: Any,
        side: int,
        size: float,
        price: float | None,
        exectype: Any,
    ) -> Order:
        """Public fast path for facade orders without optional metadata."""
        return self._submit_basic(owner, data, side, size, price, exectype)

    def _submission_datetime(self, owner, data):
        runtime = getattr(owner, "_runtime", None)
        if runtime is not None and runtime.profile == "batch" and runtime._cursor >= 0:
            timeline = (runtime._clock._deliveries if getattr(runtime._clock,'has_delivery_views',False)
                        else runtime._clock.timestamps)
            value = int(timeline[runtime._cursor])
            if runtime._clock.unit == 'ns':
                import pandas as pd
                return pd.Timestamp(value, unit='ns', tz='UTC')
            return value
        clock = getattr(owner, "data", None)
        return self._fill_datetime(clock if clock is not None else data)

    def _stage_terminal_order(self, owner, order):
        """Keep a submitted intent when no next broker cycle remains."""
        order.status = Order.Submitted
        self._order_owners[id(order)] = owner
        self._order_deadlines[id(order)] = self._normalize_deadline(order)
        self._orders.append(order)
        self._orders_by_ref[order.ref] = order
        self._active_orders[order.ref] = order

    def _validate_risk_startup(self, owner):
        if self._signal_log_disabled and self._risk_limits != RiskLimits():
            raise ValueError('setrisk requires the local order log')

    def _backtest_order_log(self, owner, data=None):
        logger = getattr(owner, 'monitor_logger', None)
        if logger is None and self._signal_log_disabled:
            return None
        if logger is None and self._backtest_signal_log is None:
            from pathlib import Path
            from uuid import uuid4
            from leafquant_monitor.filesystem import create_private_directory
            from leafquant_monitor.logger import MonitorSettings, TradeLogger

            state_dir = Path('.tradelearn/logs/backtest') / uuid4().hex
            # The recorder requires its nearest existing directory to be private on Windows, and the
            # surrounding project directory usually is not: create the run directory owner-only first.
            create_private_directory(state_dir)
            settings = MonitorSettings(
                source='tradelearn-backtest', strategy_id=type(owner).__name__,
                account_id='simulation', state_dir=str(state_dir),
            )
            self._backtest_signal_log = TradeLogger(settings, console=False)
            for feed in self._active_datas:
                self._backtest_signal_log.register_instrument(
                    dict(feed._frame.attrs.get('instrument_metadata', {}), id=self._rust_symbol(feed)),
                )
        if logger is None:
            logger = self._backtest_signal_log
        if data is not None:
            logger.register_instrument(
                dict(data._frame.attrs.get('instrument_metadata', {}), id=self._rust_symbol(data)),
            )
        return logger

    def bind(self, owner):
        """Bind the running strategy owner to this broker."""
        self.owner = owner

    def reset_drawdown(self, owner=None):
        """Release the max_drawdown breaker and restart the peak from the current equity.

        Call from the strategy as ``self.broker.reset_drawdown()`` or
        ``self.broker.reset_drawdown(self)``.
        """
        owner = owner or getattr(self, 'owner', None)
        if owner is None:
            raise ValueError('reset_drawdown requires a bound strategy owner')
        now_ns = self._stamp_to_ns(self._submission_datetime(owner, None))
        state, reason = self._order_risk().reset_drawdown(decimal_fact(self.getvalue()))
        logger = self._backtest_order_log(owner)
        if logger is not None:
            logger.log_lifecycle('risk_state', state=state, reason=reason, observed_ts_ns=now_ns)

    def _observe_simulated_risk_day(self, owner, now_ns):
        if self._risk_limits.observes_equity:
            _, transition = self._order_risk().observe(
                now_ns=now_ns, equity=decimal_fact(self.getvalue()),
            )
            if transition is not None:
                logger = self._backtest_order_log(owner)
                if logger is not None:
                    state, reason = transition
                    logger.log_lifecycle('risk_state', state=state, reason=reason, observed_ts_ns=now_ns)

    def _simulated_quote(self, data):
        if data._cursor < 0:
            return None
        arrays = data._arrays
        if not all(name in arrays for name in ('bid', 'ask')):
            return None
        exact_ns = data._clock_timestamps
        event_ns = (
            int(exact_ns[data._cursor]) if exact_ns is not None
            else int(data._datetime[data._cursor]) * 1_000_000_000
        )
        return {
            'bid': arrays['bid'][data._cursor], 'ask': arrays['ask'][data._cursor],
            'tick': data.get_value('price_increment'),
            'ts_event': event_ns, 'ts_init': event_ns,
        }

    def _simulated_native_denial(self, owner, order, now_ns, exposure):
        limit = self._risk_limits.max_notional_per_order
        if limit is not None:
            price = decimal_fact(order.price)
            if price is None:
                price = exposure.mark_in_account_currency if exposure is not None else None
            else:
                mult = decimal_fact(owner._position_mult(order.data))
                if mult is None:
                    return '无可用估值乘数'
                price *= mult
            if price is None:
                return '无可用估值价格'
            notional = abs(Decimal(str(order.size))) * price
            if notional > limit:
                return f'单笔名义金额 {notional} / {limit}'
        limit = self._risk_limits.max_order_rate
        if limit is not None:
            sent = self._risk_submit_times
            while sent and sent[0] <= now_ns - 1_000_000_000:
                sent.popleft()
            if len(sent) >= int(limit[:-2]):
                return f'提交速率 {len(sent) + 1}/s / {limit}'
            sent.append(now_ns)
        return None

    @staticmethod
    def _stamp_to_ns(stamp):
        import numbers
        import pandas as pd
        if stamp is None or pd.isna(stamp):
            return 0
        if isinstance(stamp, pd.Timestamp):
            ts = stamp.tz_localize('UTC') if stamp.tzinfo is None else stamp.tz_convert('UTC')
            return max(0, int(ts.value))
        if isinstance(stamp, datetime.datetime):
            ts = pd.Timestamp(stamp)
            ts = ts.tz_localize('UTC') if ts.tzinfo is None else ts.tz_convert('UTC')
            return max(0, int(ts.value))
        if isinstance(stamp, numbers.Real) and not isinstance(stamp, bool):
            val = float(stamp)
            if val >= 10**17:
                return int(stamp)
            if val >= 10**8:
                return int(val * 1_000_000_000)
            if val > 0:
                from .clock import num2date
                ts = pd.Timestamp(num2date(val), tz='UTC')
                return max(0, int(ts.value))
        return 0

    def _admit_simulated_order(self, owner, order):
        from tradelearn.core.observation_clock import monotonic_ns

        details = getattr(order, '_tl_submission', None)
        if details is None:
            return True
        now_ns = self._stamp_to_ns(order.created_ts)
        cid = order.info.get('client_oid') or f'backtest-{order.ref}'
        instrument = self._rust_symbol(order.data)
        quote = self._simulated_quote(order.data)
        quote_age, spread = quote_metrics(quote, now_ns)
        mark_by_symbol = {}
        datas = list(self._active_datas)
        if order.data not in datas:
            datas.append(order.data)
        for data in datas:
            data_quote = self._simulated_quote(data)
            mark = quote_mid(data_quote)
            if mark is None and data._cursor >= 0:
                mark = decimal_fact(data.close[0])
            multiplier = decimal_fact(owner._position_mult(data))
            position = decimal_fact(self.getposition(data).size)
            if position is not None:
                mark_by_symbol[self._rust_symbol(data)] = Exposure(
                    position, mark_in_account_currency=(
                        mark * multiplier if mark is not None and mark > 0 and multiplier is not None else None
                    ),
                )
        pending = (item for item in self.get_orders_open() if item is not order)
        exposures = order_exposures(mark_by_symbol, pending, symbol_of=self._rust_symbol)
        risk = self._order_risk()
        result = risk.check(
            now_ns=now_ns, instrument=instrument, delta=Decimal(str(order.size)),
            exposures=exposures, equity=decimal_fact(self.getvalue()),
            quote_age_ms=quote_age, spread_ticks=spread,
        )
        logger = self._backtest_order_log(owner, order.data)
        trace = None
        if logger is not None and result.passed:
            if order.parent is not None:
                trace = getattr(order.parent, '_tl_trace_id', None)
            else:
                fields = signal_fields(details, order, client_order_id=cid, instrument_id=instrument)
                if quote_age is not None:
                    fields['mid_price'] = quote_mid(quote)
                trace = logger.signal(fields, observed_ts_ns=now_ns)
                order._tl_trace_id = trace
        record_risk(logger, result, cid, instrument_id=instrument, trace_id=trace, now_ns=now_ns)
        if not result.passed:
            order.info['risk_reason'] = result.reason
            return False
        risk.reserve_order()
        if logger is not None:
            clock = monotonic_ns()
            logger.log_order_intent(
                dict(client_order_id=cid, instrument_id=instrument,
                     side='BUY' if order.isbuy() else 'SELL',
                     quantity=format(Decimal(str(abs(order.size))), 'f'),
                     submit_mono_ns=clock, submit_utc_ns=now_ns, trace_id=trace),
                dispatch={}, decision=dict(observed_mono_ns=clock, observed_ts_ns=now_ns, details=details),
                observed_ts_ns=now_ns, observed_mono_ns=clock,
            )
        native_denial = self._simulated_native_denial(owner, order, now_ns, exposures.get(instrument))
        if native_denial is None:
            return True
        order.info['risk_reason'] = native_denial
        if logger is not None:
            logger._emit(
                'order_denied',
                dict(type='OrderDenied', instrument_id=instrument, client_order_id=cid, event_id=f'{cid}:denied',
                     ts_event=now_ns, ts_init=now_ns, reason=native_denial, trace_id=trace, simulated=True),
                observed_ts_ns=now_ns, source_ts_ns=now_ns,
            )
        return False

    def _register_and_route_order(
        self,
        owner: Strategy,
        order: Order,
        is_buy: bool,
        actual_size: float,
        price: float | None,
    ) -> None:
        self._order_owners[id(order)] = owner
        self._order_deadlines[id(order)] = self._normalize_deadline(order)
        order.status = Order.Submitted
        self._orders.append(order)
        self._orders_by_ref[order.ref] = order
        if order.parent is not None and not order.parent.alive():
            self.cancel(order)
            return
        if not self._admit_simulated_order(owner, order):
            order.status = Order.Rejected
            self._notify_order_event(owner, order)
            return
        if order.oco is not None:
            self._oco_order_count += 1
        self._notify_order_event(owner, order)
        # Submitted notifications are actionable; do not resurrect an intent
        # canceled before it reached either the native or deferred queue.
        if not order.alive():
            return

        if order.parent is not None and order.parent.status != Order.Completed:
            if not order.parent.alive():
                self.cancel(order)
                return
            self._deferred_child_orders.setdefault(id(order.parent), []).append(
                (order, is_buy, actual_size, price)
            )
            order.status = Order.Accepted
            self._notify_order_event(owner, order)
            return

        self._route_accepted_order_to_matcher(order, is_buy, actual_size, price)
        self._notify_order_event(owner, order)

    def _route_accepted_order_to_matcher(
        self,
        order: Order,
        is_buy: bool,
        actual_size: float,
        price: float | None,
    ) -> None:
        if self._is_twap_parent(order):
            self._route_twap_slices(order, is_buy)
            order.status = Order.Accepted
            return
        if self._engine is not None:
            side_str = "buy" if is_buy else "sell"
            payload = self._rust_order_payload(order, side_str, actual_size, price)
            if self._buffer_order_submissions:
                # 缓冲契约保持 7 元组不变；trail 参数经 _trail_params_by_ref 旁路携带
                self._trail_params_by_ref[order.ref] = self._trail_params(order)
                self._order_submit_buffer.append((order.ref, *payload))
            else:
                trail_amount, trail_percent = self._trail_params(order)
                self._submit_to_rust_engine(order, *payload, trail_amount, trail_percent)
            order.status = Order.Accepted
        else:
            order.status = Order.Accepted
            self._pending_orders.append(order)

    @observer_mutation_guard
    def cancel(self, order: Order) -> None:
        """Cancel an intent, including children that have not reached the kernel."""
        order = self._orders_by_ref.get(order.ref, order)
        if order.status == Order.Created or order.ref in self._authoritative_terminal_refs:
            return
        if not self._cancel_order_mirror(order):
            return
        if id(order) in self._bound_orders:
            self._cancel_buffer.append(order.ref)
        if self._is_twap_parent(order):
            self._cancel_twap_slices(order)
        for child, *_ in self._deferred_child_orders.pop(id(order), ()):
            self.cancel(child)

    def _cancel_order_mirror(self, order: Order, owner: Strategy | None = None) -> bool:
        if not order.alive():
            return False
        self._finish_order(order, Order.Canceled, owner)
        return True

    def _finish_order(self, order: Order, status: int, owner: Strategy | None = None) -> None:
        if not order.alive():
            return
        order.status = status
        self._pending_orders = [pending for pending in self._pending_orders if pending is not order]
        owner = owner or self._order_owners.get(id(order))
        if owner is not None:
            pending = owner._pending_size.get(order.data, 0.0)
            size = order.size
            owner._pending_size[order.data] = pending - size
            self._notify_order_event(owner, order)

    def _cancel_oco_siblings(self, owner: Strategy, completed: Order) -> None:
        # Native matching enforces exclusion atomically. Mirror peers, including
        # deferred orders; this also supports existing broker test adapters.
        if completed.oco is None and self._oco_order_count == 0:
            return
        group = {id(completed)}
        changed = True
        while changed:
            changed = False
            for order in self._orders:
                if order.oco is not None and (id(order) in group or id(order.oco) in group):
                    before = len(group)
                    group.update((id(order), id(order.oco)))
                    changed |= len(group) != before
        for order in self._orders:
            if order is not completed and id(order) in group and order.alive():
                self.cancel(order)

    def _normalize_deadline(self, order: Order) -> int | None:
        valid = order.valid
        if valid is None:
            return None
        owner = self._order_owners.get(id(order))
        if getattr(owner, "_bt_minperiods", False):
            # The Engine front normalized BT dates/durations to ordinal days.
            # Market never expires, and numeric0 is distinct from timedelta DAY.
            if order.exectype in (Order.Market, Order.Close) or not valid:
                return None
            from .clock import bt_date_upper_tick,bt_date_rank
            return bt_date_rank(valid) if getattr(order.data,'_native_delivery_views',False) else bt_date_upper_tick(valid, self._clock_unit)
        import numbers

        import pandas as pd
        if isinstance(valid, (datetime.timedelta, numbers.Real)):
            # The primary runtime clock defines submission time, not the last
            # available secondary-feed bar.
            data = getattr(self._order_owners.get(id(order)), "data", None) or order.data
            ts = order.created_ts if order.created_ts is not None else self._fill_datetime(data)
            if ts is None:
                raise ValueError("relative order.valid requires a submission timestamp")
            base = pd.Timestamp(ts, unit="s", tz="UTC") if isinstance(ts, numbers.Real) else pd.Timestamp(ts)
            delta = valid if isinstance(valid, datetime.timedelta) else datetime.timedelta(seconds=float(valid))
            deadline = base + delta
        elif isinstance(valid, (datetime.datetime, datetime.date)):
            deadline = pd.Timestamp(valid)
        else:
            raise ValueError("order.valid must be a date, datetime, timedelta or relative seconds")
        deadline = deadline.tz_localize("UTC") if deadline.tzinfo is None else deadline.tz_convert("UTC")
        return int(deadline.value) if self._clock_unit == 'ns' else int(deadline.timestamp())

    def drain_order_controls(self) -> tuple[list[int], list[tuple[int, int | None, int | None]]]:
        updates = []
        for order in self._control_updates.values():
            peer = order.oco or getattr(order, "_bracket_oco", None)
            peer_ref = peer._native_ref if peer is not None and id(peer) in self._bound_orders else None
            updates.append((order._native_ref, self._order_deadlines.get(id(order)), peer_ref))
        self._control_updates.clear()
        cancels, self._cancel_buffer = self._cancel_buffer, []
        return [getattr(self._orders_by_ref[ref], "_native_ref", ref) for ref in cancels], updates

    def drain_target_expiry_clocks(self):
        updates, self._target_expiry_updates = self._target_expiry_updates, set()
        return list(updates)

    def drain_market_eligibility(self):
        updates, self._market_eligibility_updates = self._market_eligibility_updates, {}
        return list(updates.items())

    def drain_submission_checks(self):
        updates,self._submission_checks=self._submission_checks,{}
        return list(updates.items())

    def drain_rust_controls(self):
        """Return all pending native control batches in one FFI call, or None if idle."""
        if not (
            self._cash_control_buffer
            or self._submission_checks
            or self._control_updates
            or self._cancel_buffer
            or self._target_expiry_updates
            or self._market_eligibility_updates
            or self._slice_gate_updates
            or self._slice_resize_updates
        ):
            return None
        cash = self.drain_cash_controls()
        checks = self.drain_submission_checks()
        cancels, updates = self.drain_order_controls()
        expiry = self.drain_target_expiry_clocks()
        market = self.drain_market_eligibility()
        return (cash, checks, cancels, updates, expiry, market,
                self.drain_slice_gates(), self.drain_slice_resizes())

    def _flush_order_controls(self) -> None:
        if self._engine is None:
            return
        self._flush_cash_controls()
        checks=self.drain_submission_checks()
        configure_submission=getattr(self._engine,'configure_submission_check',None)
        if callable(configure_submission):
            for ref,price in checks:configure_submission(ref,price)
        cancels, updates = self.drain_order_controls()
        configure = getattr(self._engine, "configure_order", None)
        if configure is not None:
            for update in updates:
                configure(*update)
        expiry_updates = self.drain_target_expiry_clocks()
        configure_expiry_clock = getattr(self._engine, 'configure_order_expiry_clock', None)
        if expiry_updates and configure_expiry_clock is None:
            raise RuntimeError('BT ordered-feed expiry requires the matching candidate TL native kernel')
        for ref in expiry_updates:
            configure_expiry_clock(ref, True)
        market_updates = self.drain_market_eligibility()
        configure_market = getattr(self._engine, 'configure_market_eligibility', None)
        if market_updates and configure_market is None:
            raise RuntimeError('BT market eligibility requires the matching candidate TL native kernel')
        for update in market_updates:
            configure_market(*update)
        for update in self.drain_slice_gates():
            self._engine.configure_slice_gate(*update)
        for update in self.drain_slice_resizes():
            self._engine.resize_pending(*update)
        close_updates,self._market_close_updates=self._market_close_updates,{}
        configure_close=getattr(self._engine,'configure_market_close_reference',None)
        if close_updates and configure_close is None:
            raise RuntimeError('adjusted BT replay COC requires candidate native close references')
        for ref,price in close_updates.items():configure_close(ref,price)
        cancel = getattr(self._engine, "cancel_order", None)
        if cancel is not None:
            for ref in cancels:
                cancel(ref)

    def _process_order_events(self, strategy: Strategy) -> None:
        self._process_slice_events(strategy)
        events, self._native_order_events = self._native_order_events, []
        for ref, status in events:
            order = self._orders_by_ref.get(ref)
            if order is not None:
                if status=='submission_margin':
                    self._order_notifications=[item for item in self._order_notifications
                                               if not (item[1] is order and item[2].status==Order.Accepted)]
                self._finish_order(order, {
                    "expired": Order.Expired, "canceled": Order.Canceled,
                    "margin": Order.Margin, "submission_margin":Order.Margin, "rejected": Order.Rejected,
                }[status], strategy)
                for child, *_ in self._deferred_child_orders.pop(id(order), ()):
                    self.cancel(child)

    def _activate_child_orders(self, owner: Strategy, parent: Order) -> None:
        """Route deferred bracket child orders once the parent has filled."""
        children = self._deferred_child_orders.pop(id(parent), ())
        first_child = None
        for child, is_buy, actual_size, price in children:
            if child.alive():
                if first_child is None:
                    first_child = child
                elif child.oco is None:
                    child._bracket_oco = first_child
                if self._engine is not None and hasattr(self._engine, "run_bar_loop"):
                    side_str = "buy" if is_buy else "sell"
                    payload = self._rust_order_payload(child, side_str, actual_size, price)
                    # 缓冲契约保持 7 元组不变；trail 参数旁路携带
                    self._trail_params_by_ref[child.ref] = self._trail_params(child)
                    self._order_submit_buffer.append((child.ref, *payload))
                    child.status = Order.Accepted
                else:
                    self._route_accepted_order_to_matcher(child, is_buy, actual_size, price)
                if not self._bt_notifications:
                    self._notify_order_event(owner, child)

    def buy(
        self,
        owner: Strategy,
        data: Any,
        size: float,
        price: float | None = None,
        exectype: Any = None,
        **kwargs,
    ) -> Order:
        return self._submit(owner, data, Order.Buy, size, price, exectype, **kwargs)

    def sell(
        self,
        owner: Strategy,
        data: Any,
        size: float,
        price: float | None = None,
        exectype: Any = None,
        **kwargs,
    ) -> Order:
        return self._submit(owner, data, Order.Sell, size, price, exectype, **kwargs)

    @observer_mutation_guard
    def step(self, i: int) -> None:
        self._curr_idx = i
        self._clear_state_caches()
        self._step_fills_from_collect = None
        self._flush_order_controls()
        if self._engine is not None:
            if self._active_datas and self._step_open_bars_compact is not None:
                fills, cash, size, price = self._step_event_bars()
                self._step_fills_from_collect = fills
                self._rust_state_cache = (self._curr_idx, cash, size, price)
            elif self._step_open_collect_compact is not None:
                fills, cash, size, price = self._step_open_collect_compact(
                    i,
                    self._last_fill_idx,
                )
                self._step_fills_from_collect = fills
                self._rust_state_cache = (self._curr_idx, cash, size, price)
            elif self._step_open_collect is not None:
                fills, cash, size, price = self._step_open_collect(i, self._last_fill_idx)
                self._step_fills_from_collect = fills
                self._rust_state_cache = (self._curr_idx, cash, size, price)
            else:
                self._engine.step_open(i)
                self._rust_state_cache = None

        drain_cash=getattr(self._engine,'drain_cash_events',None)
        if callable(drain_cash):self.receive_cash_events(drain_cash())
        drain_events = getattr(self._engine, "drain_order_events", None)
        if drain_events is not None:
            self.receive_order_events(drain_events())

    @staticmethod
    def _fill_batch_len(fills: Any) -> int:
        return fill_batch_len(fills)

    @staticmethod
    def _is_compact_fill_batch(fills: Any) -> bool:
        return is_compact_fill_batch(fills)

    @observer_mutation_guard
    def process_fills(self, strategy: Strategy, i: int) -> None:
        """Synchronize a native batch without permitting retroactive cancellation."""
        new_fills = []
        if self._engine is not None and self._margin_config is not None:
            self._adopt_liquidations(strategy)
        if self._engine is not None:
            if self._step_fills_from_collect is None:
                if self._get_new_fills_compact is not None:
                    new_fills = self._get_new_fills_compact(self._last_fill_idx)
                else:
                    new_fills = self._get_new_fills(self._last_fill_idx)
            else:
                new_fills = self._step_fills_from_collect
                self._step_fills_from_collect = None

        if new_fills is None:
            new_fills = []
        # The kernel has already resolved these orders, even though Python
        # notifications are delivered sequentially. Preserve outer batch guards
        # if a callback causes nested processing.
        previous_terminal_refs = self._authoritative_terminal_refs
        self._authoritative_terminal_refs = previous_terminal_refs | {
            ref for ref, _ in self._native_order_events
        } | {int(fill[0]) for fill in self._iter_rust_fills(new_fills)}
        try:
            self._process_order_events(strategy)
            if self._engine is not None:
                fill_count = self._fill_batch_len(new_fills)
                if fill_count:
                    filled_order_refs = self._process_rust_fills_batch(strategy, new_fills)
                    self._last_fill_idx += fill_count
                else:
                    filled_order_refs = set()
                # Modern kernels report actual rejections. An Accepted market
                # order may be deferred, buffered, or awaiting its symbol's bar.
                if not callable(getattr(self._engine, "drain_order_events", None)):
                    self._reconcile_unfilled_market_orders(strategy, filled_order_refs)
            elif self._pending_orders:
                raise RuntimeError("RustBroker requires a Rust engine for order matching")
            self._dispatch_cycle_notifications()
        finally:
            self._authoritative_terminal_refs = previous_terminal_refs

    def _iter_rust_fills(self, fills: Any):
        return iter_rust_fills(fills, self._public_order_ref)

    def _drain_account_events(self) -> None:
        """Move native liquidation and swap facts into the one Python result record."""
        if self._engine is None:
            return
        if self._margin_config is not None:
            for record in self._engine.drain_liquidations():
                record.update(source="simulation", reason="maintenance_margin_stopout",
                              liquidation_id=record.pop("episode"))
                self._liquidations.append(record)
        if self._swap_rates is not None:
            self._swap_records.extend(
                {**record, "source": self._swap_source} for record in self._engine.drain_swap())

    def _adopt_liquidations(self, strategy: Strategy) -> None:
        """Project native stop-out orders as ordinary completed orders before their fills."""
        from .data import native_data_symbols

        self._drain_account_events()
        for record in self._liquidations:
            native_ref = record.get("native_order_ref")
            if record["phase"] != "filled" or native_ref is None or "order_ref" in record:
                continue
            data = next((feed for feed, symbol in zip(
                self._active_datas, native_data_symbols(self._active_datas), strict=True)
                if symbol == record["symbol"]), None)
            if data is None:
                raise RuntimeError(f"liquidation symbol {record['symbol']} has no bound feed")
            self._order_count += 1
            size = record["signed_size"]
            order = Order(ref=self._order_count, data=data,
                          ordtype=Order.Buy if size > 0 else Order.Sell,
                          size=abs(size), price=None, exectype=Order.Close)
            order._initialize_clock(strategy, self._submission_datetime(strategy, data))
            order._liquidation = True
            order.status = Order.Accepted
            order._native_ref = int(native_ref)
            self._order_owners[id(order)] = strategy
            self._orders.append(order)
            self._orders_by_ref[order.ref] = order
            self._orders_by_native_ref[int(native_ref)] = order
            self._active_orders[order.ref] = order
            self._bound_orders.add(id(order))
            record["order_ref"] = order.ref

    def _process_rust_fills_batch(self, strategy: Strategy, fills: Any) -> set[int]:
        """Synchronize a batch of Rust fills while preserving notification order."""
        self._position_state_cache.clear()
        orders_by_ref_get = self._orders_by_ref.get
        pending_size = strategy._pending_size
        mult = self._mult
        wants_trade_event = self._wants_trade_event(strategy)
        filled_order_refs: set[int] = set()

        for order_id, signed_size, price, comm, pnl, slippage in self._iter_rust_fills(fills):
            order = orders_by_ref_get(order_id)
            if order is None:
                continue
            filled_order_refs.add(int(order_id))

            abs_size = abs(signed_size)
            previous = order.executed
            prior_size = previous.size if order.status == Order.Partial else 0.0
            total_size = prior_size + signed_size
            leftover = 0.0
            twap_parent = self._is_twap_parent(order)
            if twap_parent:
                self._twap_on_fill(order, self._mapped_slice, signed_size)
            if (self._filler_perc is not None or twap_parent) and not getattr(order, "_liquidation", False):
                leftover = float(order.size) - total_size
                if abs(leftover) <= 1e-9 * max(1.0, abs(float(order.size))):
                    leftover = 0.0
            if prior_size:
                value = previous.value + abs_size * price * mult
                average = value / (abs(total_size) * mult)
                comm_total = previous.comm + comm
            else:
                value, average, comm_total = abs_size * price * mult, price, comm
            order.status = Order.Partial if leftover else Order.Completed
            order.executed = ExecutedInfo(
                price=average,
                size=total_size,
                comm=comm_total,
                value=value,
                remsize=leftover,
            )

            order._set_execution_clock(self._fill_datetime(order.data))
            if getattr(order,'_bt_coc',False):order.executed.dt=order.created.dt
            data = order.data
            if not getattr(order, "_liquidation", False):
                settled = signed_size if leftover else float(order.size) - prior_size
                pending = pending_size.get(data, 0.0) - settled
                pending_size[data] = 0.0 if abs(pending) < 1e-9 else pending

            pos = self._positions.setdefault(data, Position(size=0.0, price=0.0))
            old_size = pos.size
            old_price = pos.price
            pos.update(signed_size, price)
            if data is None:
                self._pos = pos
            new_size = pos.size

            trade_closed = old_size != 0 and old_size * new_size <= 0
            accumulated_pnl = self._realized_trade_pnl.get(data, 0.0) + pnl
            if trade_closed:
                self._closed_trade_count += 1
                if accumulated_pnl > 0:
                    self._winning_trade_count += 1
                self._realized_trade_pnl.pop(data, None)
            elif new_size:
                self._realized_trade_pnl[data] = accumulated_pnl
            if wants_trade_event:
                self._project_fill_trade(strategy, order, old_size, old_price,
                                         signed_size, price, comm, pnl, True)

            self._record_fill(
                order,
                signed_size,
                price,
                comm,
                pnl=pnl,
                trade_closed=trade_closed,
                slippage=slippage,
            )
            self._notify_fill_event(strategy, order, signed_size, price, comm)
            self._notify_order_event(strategy, order)
            if not leftover:
                self._activate_child_orders(strategy, order)
            self._cancel_oco_siblings(strategy, order)
            if leftover and twap_parent:
                self._settle_parent_without_slices(order, strategy)
        return filled_order_refs

    def _project_fill_trade(self, owner, order, old_size, old_price,
                            signed_size, price, commission, pnl, notify):
        project_fill_trade(
            self, owner, order, old_size, old_price,
            signed_size, price, commission, pnl, notify,
        )

    def _reconcile_unfilled_market_orders(
        self,
        strategy: Strategy,
        filled_order_refs: set[int],
    ) -> None:
        """Mirror market orders the Rust matcher dropped because they could not fill."""
        pending_size = strategy._pending_size
        for order in self._orders:
            if order.status != Order.Accepted or order.exectype not in (Order.Market, Order.Close):
                continue
            if int(order.ref) in filled_order_refs:
                continue
            requested_size = float(order.size)
            pending = pending_size.get(order.data, 0.0) - requested_size
            pending_size[order.data] = 0.0 if abs(pending) < 1e-9 else pending
            order.status = Order.Margin
            self._notify_order_event(strategy, order)
