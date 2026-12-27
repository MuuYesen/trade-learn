"""Synchronous, broker-neutral incremental strategy lifecycle.

Callers own scheduling and authoritative broker state. Each market step exposes
only the received per-symbol prefix; no matching engine or background loop runs.
"""

from __future__ import annotations

import inspect
from collections.abc import Mapping
import math
import re
import warnings
from dataclasses import dataclass
from threading import get_ident
from types import MappingProxyType, SimpleNamespace
from weakref import WeakValueDictionary

import numpy as np
import pandas as pd

from tradelearn.backtest.data import RollingBarBuffer
from tradelearn.backtest.lines import Lines, LineSeries, _window_result
from tradelearn.backtest._bt_datetime import BTDateLine
from tradelearn.backtest.strategy import Strategy
from tradelearn.core.market_status import MarketStatusMixin
from tradelearn.core.strategy_context import engine_context, _G


def _safe_cleanup_diagnostic(primary_error, cleanup_error):
    """Best-effort diagnostics must never replace the original exception.

    Python 3.10 has no BaseException.add_note. Custom error renderers, note
    methods and warning handlers are also user code and can fail themselves.
    """
    try:
        try:
            detail = str(cleanup_error)
        except BaseException:
            detail = "<unprintable cleanup exception>"
        message = (
            "TradeLearn cleanup failed while preserving the primary exception: "
            + type(cleanup_error).__name__ + ": " + detail
        )
    except BaseException:
        message = "TradeLearn cleanup failed: <unprintable cleanup exception>"
    try:
        add_note = getattr(primary_error, "add_note", None)
        if callable(add_note):
            add_note(message)
            return
    except BaseException:  # silent-except: add_note is best effort; the warning below carries the same message
        pass
    try:
        warnings.warn(message, RuntimeWarning, stacklevel=3)
    except BaseException:  # silent-except: last-resort channel; the primary failure is raised unchanged
        pass  # Warning handlers/filters cannot override the primary failure.


def _function_minimum(function, args, kwargs):
    """Shared inferred lookback for vector compilation and prefix plans."""
    bound = inspect.signature(function._func).bind_partial(*args, **kwargs)
    supplied = set(bound.arguments)
    bound.apply_defaults()
    for key,value in getattr(function,"params",{}).items():
        if key not in supplied:
            bound.arguments[key] = value
    lookback = max([1] + [int(bound.arguments[k])
        for k in ("period", "length", "window", "timeperiod")
        if isinstance(bound.arguments.get(k), int)])
    name = getattr(function, "name", "")
    if name == "talib.MACD":
        fast = int(bound.arguments["fastperiod"])
        slow = int(bound.arguments["slowperiod"])
        signal = int(bound.arguments["signalperiod"])
        lookback = max(fast, slow) + signal - 1
    elif name in {"talib.RSI", "talib.ATR"}:
        lookback = int(bound.arguments["timeperiod"]) + 1
    factory = getattr(function,"_stream_factory",None)
    if factory is not None:
        params = {**function.params, **{k:bound.arguments[k] for k in function.params if k in bound.arguments}}
        backend = factory(params)
        lookback = int(getattr(backend,"minimum",getattr(backend,"warmup",lookback)))
    dependency = max([0] + [int(getattr(value, "min_period", 0))
                           for value in (*args, *kwargs.values())])
    return max(1, dependency) + lookback - 1


@dataclass(frozen=True)
class RuntimeContext:
    symbol: str
    event: object
    ts_event_ns: int
    sequence: int
    market_entry_clock: tuple[int, int] | None = None
    market_callback: str | None = None


class RuntimeLine(LineSeries):
    """A causal line. Public views are bounded; full-prefix graphs retain seeds."""

    def __init__(
        self, feed, *, field=None, compute=None, dependencies=(), min_period=0, history="window"
    ):
        self.feed = feed
        self._runtime = feed.runtime
        self._runtime._owner()
        self.field = field
        self.compute = compute
        self.dependencies = dependencies
        self.history = history
        self.min_period = min_period
        self._eligibility_owner = _G.current_component
        self._is_datetime = field == "datetime"
        self._cache_key = None
        self._cache = None
        self._revision = 0
        self._version_epoch = -1
        self._version_state = None
        self._version_id = 0
        self._full_ready = False
        count = feed.retained - (
            1 if self._runtime._stepping and getattr(feed, '_symbol', feed._name) in self._runtime._active_market_symbols else 0
        )
        self._output = [np.nan] * max(0, count)
        self._all_output = None
        self._append_received = max(0, feed.received - (1 if self._runtime._stepping and getattr(feed, '_symbol', feed._name) in self._runtime._active_market_symbols else 0))
        if compute is not None:
            if len(self._runtime._plans) >= self._runtime.max_plans:
                raise RuntimeError("runtime graph plan limit reached")
            self._runtime._plans[id(self)] = self
        if history == "full":
            self.require_full()

    @property
    def _cursor(self):
        return self.feed._cursor

    @property
    def _values(self):
        return self.to_series().to_numpy(dtype=float)

    def _advance(self, cursor):
        pass

    def require_full(self):
        if self._full_ready:
            return
        self._runtime._owner()
        self.feed.retain_full()
        if self.history != "full":
            self._cache_key = None
            self._runtime._mutation_epoch += 1
        self.history = "full"
        for dependency in self.dependencies:
            if isinstance(dependency, RuntimeLine):
                dependency.require_full()
        if self.field is None and self.compute is None and self._all_output is None:
            self._all_output = [np.nan] * (self.feed.received - len(self._output)) + list(
                self._output
            )

        self._full_ready = True

    def full_series(self):
        self.require_full()
        if self.field is not None:
            return pd.Series(self._field_values(full=True), dtype=float)
        if self.compute is None:
            return pd.Series(self._all_output, dtype=float)
        return self._evaluate().copy()

    def _evaluate(self):
        try:
            return self._compute()
        except BaseException:
            self._runtime._failed = True
            raise

    def _compute(self):
        key = self.version
        if key != self._cache_key:
            from tradelearn.core.strategy_events import assert_observer_allows_mutation
            assert_observer_allows_mutation()
            count = self.feed.received if self.history == "full" else self.feed.retained
            result = (
                self.compute()
                if count >= self.min_period
                else pd.Series(np.nan, index=range(count))
            )
            if isinstance(result, pd.DataFrame):
                raise ValueError(
                    "runtime prefix function requires one output Series; select columns explicitly"
                )
            values = pd.Series(result, dtype=float)
            if len(values) != count:
                raise ValueError("runtime prefix result must preserve input history length")
            self._cache = values.reset_index(drop=True)
            self._cache_key = key
        return self._cache

    @property
    def version(self):
        epoch = self._runtime._mutation_epoch
        if self._version_epoch != epoch:
            state = (
                self.feed.revision,
                self._revision,
                self.history,
                tuple(d.version for d in self.dependencies if isinstance(d, RuntimeLine)),
            )
            if state != self._version_state:
                self._version_state = state
                self._version_id += 1
            self._version_epoch = epoch
        return self._version_id

    def _field_values(self, full=False):
        if (self.field=='datetime' and self.feed is getattr(self._runtime,'_clock_feed',None)
                and getattr(self._runtime,'_timer_phase',False)):
            return self.feed._buffer.arrays[self.field][:max(0,self.feed.retained-1)]
        if self.field == "openinterest" and self.field not in self.feed._buffer.arrays:
            # Native OHLCV bars carry no OI fact. Match BT's missing field, never zero.
            return np.full(self.feed.received if full else self.feed.retained, np.nan)
        if full:
            return self.feed._history[self.field][:self.feed.received]
        return self.feed._buffer.arrays[self.field][:self.feed.retained]

    def to_series(self):
        if self.field is not None:
            return pd.Series(
                self._field_values().copy(), dtype=float
            )
        if self.compute is None:
            return pd.Series(self._output, dtype=float)
        return (
            self._evaluate().iloc[-self.feed.retained :].reset_index(drop=True).copy()
            if self.feed.retained
            else pd.Series(dtype=float)
        )

    def __len__(self):
        return getattr(self,'_bt_output_count',len(self.feed))

    def __getitem__(self, ago):
        if isinstance(ago, slice):
            return self.to_series().to_numpy()[ago]
        if not isinstance(ago, (int, np.integer)):
            return self
        if ago > 0:
            raise ValueError("runtime lines cannot address future observations")
        if self.field is not None:
            values = self._field_values()
        elif self.compute is None:
            values = self._output
        else:
            values = self._evaluate().to_numpy()[-self.feed.retained:] if self.feed.retained else ()
        i = len(values) - 1 + int(ago)
        value = np.nan if i < 0 else values[i]
        return self._format_value(value) if self._is_datetime else value

    def __setitem__(self, ago, value):
        self._runtime._owner()
        if ago != 0 or self.compute is not None or self.field is not None:
            raise ValueError("only incremental indicator current output is writable")
        if not self._output:
            raise RuntimeError("indicator output has no current market step")
        self._output[-1] = float(value)
        self._revision += 1
        self._runtime._mutation_epoch += 1
        if self._all_output is not None:
            self._all_output[-1] = float(value)

    def _append_output(self):
        self._revision += 1
        self._runtime._mutation_epoch += 1
        self._output.append(np.nan)
        if len(self._output) > getattr(self,'_bt_output_capacity',self.feed._buffer.capacity):
            self._output.pop(0)
        if self._all_output is not None:
            self._all_output.append(np.nan)

    def get(self, ago=0, size=1):
        if ago > 0:
            raise ValueError("runtime lines cannot address future observations")
        values = self.to_series().to_numpy()
        end = max(0, len(values) + int(ago))
        return _window_result(self, values[max(0, end - int(size)) : end])

    def __call__(self, ago=0):
        if ago > 0:
            raise ValueError("runtime lines cannot address future observations")
        result = RuntimeLine(
            self.feed,
            compute=lambda: (
                self.full_series() if result.history == "full" else self.to_series()
            ).shift(-ago),
            dependencies=(self,),
            min_period=max(1, self.min_period) + abs(ago),
        )
        return result

    def _math_op(self, other, op):
        target = other.lines[0] if hasattr(other, "lines") else other
        if self._runtime.profile == "batch" and isinstance(target, LineSeries):
            target = self._runtime.causal_line(target)
        if not isinstance(target, RuntimeLine) and not np.isscalar(target):
            raise ValueError("runtime arithmetic requires a scalar or tracked runtime line")
        if isinstance(target, RuntimeLine) and target.feed is not self.feed:
            raise ValueError("cross-feed line arithmetic needs explicit timestamp alignment")

        def compute():
            a = self.full_series() if result.history == "full" else self.to_series()
            b = (
                (target.full_series() if result.history == "full" else target.to_series())
                if isinstance(target, RuntimeLine)
                else target
            )
            return op(a, b)

        result = RuntimeLine(
            self.feed,
            compute=compute,
            dependencies=(self, target),
            min_period=max(self.min_period, getattr(target, "min_period", 0)),
        )
        return result

    def _runtime_function(self, function, args, kwargs, *, history="full"):
        if hasattr(function, "bind_stream"):
            if function.supports_streaming:
                return _PersistentIndicatorPlan(self._runtime, self.feed, function, args, kwargs).result
            raise NotImplementedError(f"{function.name} has no qualified persistent implementation")
        if history not in ("full", "window"):
            raise ValueError("history must be full or window")

        def line_of(x):
            value = x.lines[0] if hasattr(x, "lines") else x
            if self._runtime.profile == "batch" and isinstance(value, LineSeries):
                return self._runtime.causal_line(value)
            return value

        inputs = tuple(line_of(x) for x in args)
        options = {k: line_of(v) for k, v in kwargs.items()}
        for value in (*inputs, *options.values()):
            if not isinstance(value, RuntimeLine) and value is not None and not np.isscalar(value):
                raise ValueError("prefix inputs require scalar parameters or tracked runtime lines")
            if isinstance(value, RuntimeLine):
                if value.feed is not self.feed:
                    raise ValueError("cross-feed prefix needs explicit timestamp alignment")

        def resolve(x):
            return (
                (x.full_series() if history == "full" else x.to_series())
                if isinstance(x, RuntimeLine)
                else x
            )

        def compute():
            return function.compute(
                *(resolve(a) for a in inputs), **{k: resolve(v) for k, v in options.items()}
            )

        minimum = _function_minimum(function, inputs, options)
        if minimum > self.feed._buffer.capacity:
            raise ValueError("indicator warmup exceeds retained runtime capacity")
        if len(self._runtime._plans) >= self._runtime.max_plans:
            raise RuntimeError("runtime graph plan limit reached")
        if history == "full":
            lines = [v for v in (*inputs, *options.values()) if isinstance(v, RuntimeLine)]
            for line in lines:
                if line.feed._history is None and line.feed.received > len(line.feed):
                    raise ValueError("full-prefix indicator required history was discarded")
            for line in lines:
                line.require_full()
        return RuntimeLine(
            self.feed,
            compute=compute,
            dependencies=(*inputs, *options.values()),
            min_period=minimum,
            history=history,
        )

    def wrap_indicator(self, values, name=None):
        raise ValueError(
            "runtime line requires a prefix function plan; use runtime.prefix or FunctionIndicator"
        )


class _PersistentIndicatorPlan:
    """One state transition per accepted feed event, shared by all output lines."""
    def __init__(self, runtime, feed, function, args, kwargs):
        from tradelearn.backtest.indicator_cache import IndicatorBundle
        if feed.received:
            raise ValueError("persistent indicators must be defined before delivery; reset/replay required")
        self.data = feed
        self.binding = function.bind_stream(args, kwargs)
        self.binding.inputs = tuple(value.lines[0] if hasattr(value,"lines") else value
                                    for value in self.binding.inputs)
        self.runtime = runtime
        for value in self.binding.inputs:
            if not isinstance(value, LineSeries) and not np.isscalar(value):
                raise ValueError("persistent inputs require tracked lines or scalar constants")
            if isinstance(value, LineSeries) and runtime._feed_for(value) is not feed:
                raise ValueError("cross-feed indicator inputs require explicit timestamp alignment")
        configured = self.binding.indicator
        self._lines_def = tuple(getattr(configured, "output_names", ("value",)))
        dependency = max([1] + [int(getattr(value,"min_period",0)) for value in self.binding.inputs])
        self._minperiod = dependency + configured.minimum_period - 1
        self._closed = False
        self._replay_checkpoint = None
        self._replay_checkpoints = {}
        self._replay_count = None
        self.lines = SimpleNamespace()
        for name in self._lines_def:
            setattr(self.lines, name, RuntimeLine(feed, min_period=self._minperiod))
        self.result = (getattr(self.lines, self._lines_def[0]) if len(self._lines_def)==1 else
                       IndicatorBundle({name:getattr(self.lines,name) for name in self._lines_def}))
        runtime._register_indicator(self)

    def next(self):
        replay = (getattr(self.data, '_live_replay', False)
                  or self.runtime.profile=='stream' and self.runtime._bt_line_views
                  or hasattr(getattr(self.data, 'source', None), '_replay_lengths')
                  or self.runtime.profile=='batch' and self.runtime._bt_line_views
                  and (getattr(getattr(self.runtime,'_clock',None),'strategy_lengths',None) is not None
                       or getattr(self.runtime,'_bt_event_indicators',False)))
        if replay:
            count=self.data.received
            baseline=self._replay_checkpoints.get(count)
            if baseline is None:
                baseline=self.binding._checkpoint()
                self._replay_checkpoints[count]=baseline
                # A historical clone can withdraw only its current bar. Keep
                # both adjacent baselines, never a growing committed prefix.
                if len(self._replay_checkpoints)>2:
                    del self._replay_checkpoints[min(self._replay_checkpoints)]
            else:self.binding._restore_checkpoint(baseline)
            self._replay_checkpoint=baseline
            self._replay_count=count
        values = [value[0] if isinstance(value, LineSeries) else value
                  for value in self.binding.inputs]
        value = self.binding.update(*values)
        outputs = value if isinstance(value, tuple) else (value,)
        if len(outputs) != len(self._lines_def):
            raise ValueError("persistent indicator output arity changed")
        for name, value in zip(self._lines_def, outputs):
            getattr(self.lines, name)[0] = value

    def stop(self):
        """Release only backend ownership; retain the copied output histories."""
        if not self._closed:
            self._closed = True
            self._replay_checkpoint = None
            self._replay_checkpoints.clear()
            self.binding.reset()

    # Native states must consume their seed bars during warmup as well.
    prenext = next


class _EngineRuntimeDateLine(BTDateLine, RuntimeLine):
    """The Engine face shares the same BT conversion as preloaded feeds."""


class RuntimeFeed(MarketStatusMixin):
    def __init__(self, runtime, symbol, capacity, buffer=None):
        self.runtime = runtime
        self._name = self._symbol = symbol
        self._buffer = buffer if buffer is not None else RollingBarBuffer(capacity)
        self.revision = 0
        self.quote = None
        self._history_materializations = 0
        self.received = (
            len(buffer)
            if hasattr(buffer, "__len__")
            else (buffer.cursor + 1 if buffer is not None else 0)
        )
        self._history = None
        self.lines = self.l = Lines(self)
        for name in ("datetime", "open", "high", "low", "close", "volume"):
            line = RuntimeLine(self, field=name)
            setattr(self, name, line)
            setattr(self.lines, name, line)

    def retain_full(self):
        if self._history is None:
            if self.received > self.retained:
                raise ValueError(
                    "full-prefix indicator cannot start after required history was discarded"
                )
            self._history = {
                n: self._buffer.arrays[n][: self.retained].tolist() for n in self._buffer.arrays
            }

    def __len__(self):
        return self.received

    @property
    def retained(self):
        return self._buffer.cursor + 1

    def buflen(self):
        return self.retained

    @property
    def _cursor(self):
        return self._buffer.cursor

    @property
    def _frame(self):
        self._history_materializations += 1
        n = self.retained
        return pd.DataFrame(
            {
                name: self._buffer.arrays[name][:n]
                for name in ("open", "high", "low", "close", "volume")
            },
            index=pd.to_datetime(self._buffer.arrays["datetime"][:n], unit="s", utc=True),
        )


class _RuntimeClockFeed(RuntimeFeed):
    """One bounded view of the existing market dispatch clock, never a subscription."""

    def __init__(self, runtime, capacity):
        self.runtime = runtime
        self._name = object()
        self._buffer = RollingBarBuffer(capacity, fields=("datetime",))
        self.received = self.revision = 0
        self._history = None
        self.last_ns = None

    def append(self, timestamp):
        # This is BT's visible Data clock, not the native source/receive clock.
        # A legitimately late view can move backwards after its clone withdraws.
        self.last_ns = timestamp
        value = timestamp / 1_000_000_000
        self._buffer.append({"datetime": value})
        self.received += 1
        self.revision += 1
        if self._history is not None:
            self._history["datetime"].append(value)


class _EngineRuntimeFeed(RuntimeFeed):
    """Existing Engine line order, with unavailable native openinterest left missing."""
    lines = ("close", "low", "high", "open", "volume", "openinterest", "datetime")

    @property
    def _indicator_line(self):
        return self.close

    def date2num(self, value):
        from tradelearn.backtest.clock import date2num
        from tradelearn.core._timezone import localize
        return date2num(localize(value,getattr(self.datetime,'_tz',None)))

    def num2date(self, value=None, tz=None, naive=True):
        from tradelearn.backtest.clock import num2date
        return num2date(self.datetime[0] if value is None else value,
                       tz=tz or getattr(self.datetime,'_tz',None),naive=naive)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.datetime = _EngineRuntimeDateLine(self, field="datetime")
        self.openinterest = RuntimeLine(self, field="openinterest")
        self.lines.datetime = self.datetime
        self.lines.openinterest = self.openinterest


class _BoundBuffer:
    """Cursor view of a backend's preloaded storage; owns no second window."""
    def __init__(self, data):
        self.data = data
        self.arrays = {}
        self._cursor = -1
        for name in ("datetime", "open", "high", "low", "close", "volume"):
            line = getattr(data, name, None)
            self.arrays[name] = line._values if line is not None else getattr(data, "_" + name)
        aliases = getattr(getattr(data, "lines", None), "getlinealiases", None)
        for name in aliases() if callable(aliases) else ():
            line = getattr(data, name, None)
            if name not in self.arrays and hasattr(line, "_values"):
                self.arrays[name] = line._values
        self.capacity = max(2, len(self.arrays["close"]))

    @property
    def cursor(self):
        visible = vars(self.data).get('_replay_visible')
        return visible._cursor if visible is not None else getattr(self.data, "_cursor", self._cursor)


class BoundFeed(RuntimeFeed):
    def __init__(self, runtime, symbol, data):
        self.runtime, self._name, self.source = runtime, symbol, data
        self._buffer = _BoundBuffer(data)
        self.revision = 0
        self.quote = None
        self._history_materializations = 0
        self._history = None
        self.lines = self.l = Lines(self)
        for name in self._buffer.arrays:
            line = RuntimeLine(self, field=name)
            setattr(self, name, line)
            setattr(self.lines, name, line)

    @property
    def received(self):
        return self._buffer.cursor + 1

    def retain_full(self):
        if self._history is None:
            self._history = self._buffer.arrays


class _BoundClockBuffer:
    """Borrow the existing preloaded calendar; no second data or price buffer."""

    def __init__(self, runtime):
        self.runtime = runtime
        replay = runtime._clock.strategy_lengths is not None
        size = int(runtime._clock.strategy_lengths[-1]) if replay and len(runtime._clock) else len(runtime._clock)
        self.arrays = {"datetime": np.full(size,np.nan) if replay else runtime._clock.unixseconds}
        self._epoch_ns_values = np.zeros(size,dtype=np.int64) if replay else None
        self.capacity = max(2, size)

    @property
    def cursor(self):
        return self.runtime._strategy_cursor


class _BoundClockFeed(RuntimeFeed):
    """Output-line clock view for components observing every Strategy step."""

    def __init__(self, runtime):
        self.runtime, self._name = runtime, object()
        self._buffer = _BoundClockBuffer(runtime)
        self.revision = 0
        self._history = None

    @property
    def received(self):
        return self._buffer.cursor + 1

    def retain_full(self):
        self._history = self._buffer.arrays


class StrategyRuntime:
    """One owner thread, one strategy, explicit ordered market/broker steps.

    ``bar`` events require timezone-aware ts and valid OHLCV. ``tick`` events
    retain the original object and use ts_event in nanoseconds, without bars.
    Equal timestamps are separate observations in call order. Late bars fail;
    tick event timestamps may be late, preserving source safety diagnostics.

    The default ``stream`` profile owns causal rolling feeds. ``batch`` binds
    preloaded research data and retains vectorized indicator precomputation;
    matching backends advance that graph through ``advance_bound`` and submit
    each callback through ``step_bound``. Both profiles own init/start/stop and
    business notification dispatch. Lite supports the batch profile only.
    """

    def __init__(
        self,
        strategy_cls=None,
        *,
        strategy=None,
        strategy_args=(),
        feeds=None,
        profile="stream",
        data_feeds=None,
        broker=None,
        parameters=None,
        capacity=4096,
        buffers=None,
        feed_metadata=None,
        feed_names=None,
        prefix_history_limit=100000,
        max_indicators=1024,
        max_plans=4096,
    ):
        from tradelearn.core.strategy_events import assert_observer_allows_mutation
        assert_observer_allows_mutation()
        self.profile = profile
        if profile == "batch":
            if feed_metadata is not None:
                raise ValueError("batch feed metadata is owned by the provided DataFeed")
            self._init_bound(strategy_cls, strategy_args, parameters, data_feeds, broker,
                             prefix_history_limit, max_indicators, max_plans)
            return
        if profile != "stream":
            raise ValueError("profile must be stream or batch")
        if (strategy_cls is None) == (strategy is None):
            raise ValueError("provide strategy_cls or strategy, exclusively")
        profile = strategy_cls if strategy_cls is not None else type(strategy)
        if not issubclass(profile, Strategy):
            raise TypeError("runtime requires TradeLearn Strategy")
        if not feeds or any(v not in ("bar", "tick") for v in feeds.values()):
            raise ValueError("explicit symbol -> bar/tick feeds required")
        if type(capacity) is not int or capacity < 2:
            raise ValueError("capacity must be at least two")
        if type(prefix_history_limit) is not int or prefix_history_limit < capacity:
            raise ValueError("prefix_history_limit must be an integer at least capacity")
        self.prefix_history_limit = prefix_history_limit
        if any(type(n) is not int or n < 1 for n in (max_indicators, max_plans)):
            raise ValueError("runtime graph budgets must be positive integers")
        self.max_indicators, self.max_plans = max_indicators, max_plans
        self._mutation_epoch = 0
        self._thread = get_ident()
        self._started = self._stopped = self._failed = False
        self._sequence = 0
        self._last_ts = {}
        self.context = None
        self._indicators = []
        self._plans = WeakValueDictionary()
        self._stepping = False
        self.modes = MappingProxyType(dict(feeds))
        self._bt_line_views = bool(getattr(profile, "_bt_minperiods", False))
        self._clock_feed = _RuntimeClockFeed(self, capacity) if self._bt_line_views else None
        self._strategy_datetime_line = (
            _EngineRuntimeDateLine(self._clock_feed, field="datetime")
            if self._clock_feed is not None else None
        )
        feed_type = _EngineRuntimeFeed if self._bt_line_views else RuntimeFeed
        self.feeds = {s: feed_type(self, s, capacity, (buffers or {}).get(s)) for s in feeds}
        if feed_names is not None:
            if set(feed_names) != set(self.feeds):
                raise ValueError('public feed names must match declared runtime symbols')
            for symbol, feed in self.feeds.items():
                feed._name = feed_names[symbol]
        metadata = {} if feed_metadata is None else feed_metadata
        if not isinstance(metadata, dict) or set(metadata) - set(self.feeds):
            raise ValueError("feed period metadata must match declared runtime symbols")
        from tradelearn.backtest.parameters import Params
        for symbol, feed in self.feeds.items():
            period = metadata.get(symbol, {})
            if not isinstance(period, dict) or set(period) - {"timeframe", "compression", "tz", "sessionstart", "sessionend", "calendar", "_timeframe", "_compression"}:
                raise ValueError("unknown feed period metadata")
            feed.p = feed.params = Params({"timeframe": None, "compression": None},
                **{name:value for name,value in period.items() if name not in ('_timeframe','_compression')})
            feed._timeframe = period.get('_timeframe',feed.p.timeframe)
            feed._compression = period.get('_compression',feed.p.compression)
            if 'tz' in period:
                from tradelearn.core._timezone import resolve_timezone
                feed.datetime._tz = resolve_timezone(period['tz'])
        datas = list(self.feeds.values())
        self.broker = broker
        self.strategy = strategy if strategy is not None else self._construct_strategy(
            strategy_cls, datas, broker, strategy_args, parameters
        )
        if not isinstance(self.strategy, Strategy):
            raise TypeError("runtime requires TradeLearn Strategy")
        if getattr(self.strategy, "_runtime", None) is not None:
            raise ValueError("strategy already belongs to a runtime")
        self.strategy._runtime = self
        self.strategy.datas = datas
        self.strategy.data = datas[0]
        self.strategy.runtime_context = None
        for i, feed in enumerate(datas):
            setattr(self.strategy, f"data{i}", feed)
        if broker is not None:
            self.strategy.broker = broker
        self.broker = self.strategy.broker
        for indicator in self.strategy._indicators:
            self._register_indicator(indicator)
        if callable(getattr(self.broker, "bind_runtime", None)):
            self.broker.bind_runtime(self)
        if callable(getattr(self.broker, "bind", None)):
            self.broker.bind(self.strategy)
        from tradelearn.core.strategy_events import assemble_observers
        assemble_observers(self.strategy)

    def add_observer(self, observer, **kwargs):
        self._owner()
        return self.strategy._add_observer(observer, **kwargs)

    def remove_observer(self, observer):
        self._owner()
        return self.strategy._remove_observer(observer)

    def invoke_component(self, callback, *args, **kwargs):
        """Coordinate legacy analyzer/value-sampling component callbacks."""
        self._owner()
        if not self._stopped:
            self._start_attempted = True
        try:
            with engine_context(data=self.strategy.data, datas=self.strategy.datas,
                                strategy=self.strategy):
                return callback(*args, **kwargs)
        except BaseException as error:
            self._failed = True
            self.cleanup(error)
            raise

    def _construct_strategy(self, strategy_cls, datas, broker, args, parameters):
        with engine_context(data=datas[0], datas=datas):
            if hasattr(strategy_cls, "_base_init"):
                return strategy_cls(*args, **(parameters or {}))
            instance = strategy_cls.__new__(strategy_cls)
            instance.datas, instance.data = datas, datas[0]
            instance._indicators = []
            instance.broker = broker
            owner=getattr(broker,'cerebro',None)
            if owner is not None:instance.cerebro=owner
            for i, feed in enumerate(datas):
                setattr(instance, f"data{i}", feed)
            with engine_context(strategy=instance):
                strategy_cls.__init__(instance, *args, **(parameters or {}))
            return instance

    def _init_bound(self, strategy_cls, args, parameters, datas, broker,
                    prefix_limit, max_indicators, max_plans):
        """Preloaded storage backend for the shared incremental indicator graph."""
        self._bt_line_views = bool(getattr(strategy_cls, "_bt_minperiods", False))
        self._thread = get_ident()
        self._started = self._stopped = self._failed = False
        self._initialized = self._stepping = False
        self._mutation_epoch = self._sequence = 0
        self.context = None
        self._indicators = []
        self._plans = WeakValueDictionary()
        self._compiled_lines = WeakValueDictionary()
        self.max_indicators, self.max_plans = max_indicators, max_plans
        self.prefix_history_limit = prefix_limit
        self.broker = broker
        self.feeds, self._bound_feeds = {}, {}
        public_names=[str(getattr(data,'_name',None) or i) for i,data in enumerate(datas)]
        from .data import native_data_symbols
        execution_names=native_data_symbols(datas)
        for i, data in enumerate(datas):
            # Public names are aliases, not feed identity. Duplicate aliases
            # must not overwrite an explicit Data object's graph or changed mask.
            symbol=execution_names[i] if public_names.count(public_names[i])>1 else public_names[i]
            feed = BoundFeed(self, symbol, data)
            self.feeds[symbol] = feed
            self._bound_feeds[id(data)] = feed
            data.runtime = self
            for name in feed._buffer.arrays:
                line = getattr(data, name, None)
                if line is not None:
                    line._runtime, line._bound_feed, line._runtime_field = self, feed, name
        self.modes = MappingProxyType({symbol: "bar" for symbol in self.feeds})
        from .clock import BatchClock
        self._clock = BatchClock(datas)
        self._cursor = self._strategy_cursor = -1
        self._clock_feed = _BoundClockFeed(self) if self._bt_line_views else None
        self.strategy = self._construct_strategy(strategy_cls, datas, broker, args, parameters)
        self.strategy._runtime = self
        self.strategy.datas, self.strategy.data = datas, datas[0]
        self.strategy.broker = broker
        self.strategy.runtime_context = None
        self._bound_advancers = ()
        self._bound_data_advance = None
        self._bound_seen = {symbol: 0 for symbol in self.feeds}
        for indicator in tuple(self.strategy._indicators):
            self._register_indicator(indicator)
        from tradelearn.core.strategy_events import assemble_observers
        assemble_observers(self.strategy)

    def initialize(self):
        self._owner()
        if getattr(self, "_initialized", False):
            return
        self._start_attempted = True
        self._initialized = True
        if callable(getattr(self.strategy, "_setup", None)):
            self._invoke("_setup")
        if callable(getattr(self.strategy, "init", None)):
            self._invoke("init")

    def configure_bound(self, advancers, advance_datas=None):
        self._owner()
        self._bound_advancers = tuple(advancers)
        self._bound_data_advance = advance_datas
        install = getattr(self.strategy, "_set_bar_advancers", None)
        if callable(install):
            install(self._bound_advancers)

    def advance_bound(self, cursor, data_cursors=None):
        self._running()
        if data_cursors is not None:
            for data, position in zip(self.strategy.datas, data_cursors):
                data._advance(max(-1, position))
        elif self._bound_data_advance is not None:
            data_cursors = self._bound_data_advance(cursor)
        self._cursor = cursor
        logical = self._clock.strategy_lengths
        self._strategy_cursor = cursor if logical is None else int(logical[cursor])-1
        if logical is not None and self._clock_feed is not None:
            buffer=self._clock_feed._buffer
            buffer.arrays['datetime'][self._strategy_cursor]=self._clock.unixseconds[cursor]
            buffer._epoch_ns_values[self._strategy_cursor]=int(self._clock.timestamps[cursor])*(1_000_000_000 if self._clock.unit=='s' else 1)
        if getattr(self.broker, "_supports_event_clock", False):
            self.broker._event_clock_timestamp = int(self._clock.timestamps[cursor])
        if callable(getattr(self.strategy, "_pre_next", None)):
            self._invoke("_pre_next", cursor)
        else:
            for advance in self._bound_advancers:
                advance(cursor)
        for index, feed in enumerate(self.feeds.values()):
            feed._buffer._cursor = data_cursors[index] if data_cursors is not None else cursor
        self._sequence += 1
        self._mutation_epoch += 1
        if hasattr(self.broker,'_valuation_epoch'):self.broker._valuation_epoch=self._sequence
        primary = next(iter(self.feeds.values()))
        event_timeline = self._clock._deliveries if getattr(self._clock,'has_delivery_views',False) else self._clock.timestamps
        timestamp = int(event_timeline[cursor]) * (1_000_000_000 if self._clock.unit == 's' else 1)
        active = []
        for symbol, feed in self.feeds.items():
            source = feed.source
            position = source._cursor
            if feed.received<=0:
                self._bound_seen[symbol]=position+1
                continue
            if position+1 <= self._bound_seen[symbol]:
                continue
            stamp = (pd.Timestamp(int(source._clock_timestamps[position]), unit='ns', tz='UTC')
                     if getattr(source, '_clock_unit', 's') == 'ns' else feed.datetime[0])
            event = MappingProxyType(dict(
                symbol=symbol, ts=stamp,
                **{name: float(getattr(feed, name)[0])
                   for name in ("open", "high", "low", "close", "volume")}
            ))
            active.append((symbol, feed, event))
        primary_context = self._market_context(
            [(symbol, event) for symbol, _, event in active], primary._name, timestamp
        )
        self._active_market_symbols = frozenset(symbol for symbol, _, _ in active)
        self._stepping = True
        try:
            for symbol, feed, event in active:
                feed.revision += 1
                self._bound_seen[symbol] = feed.source._cursor+1
                self.context = RuntimeContext(symbol, event, int(event["ts"].value), self._sequence)
                self.strategy.runtime_context = self.context
                if getattr(self,'_defer_bound_indicators',False):
                    pending=getattr(self,'_pending_bound_indicators',None)
                    if pending is None:self._pending_bound_indicators=pending=[]
                    pending.append((symbol,self.context))
                elif not (self._bt_line_views and (self._clock.strategy_lengths is not None or getattr(self,'_bt_event_indicators',False))):
                    for indicator in tuple(self._indicators):
                        self._update_indicator(indicator, symbol)
            self.context = primary_context
            self.strategy.runtime_context = primary_context
            if not getattr(self,'_defer_bound_indicators',False):self._update_bound_replay_indicators()
        except BaseException as error:
            self._failed = True
            self._stepping = False
            self.cleanup(error)
            raise

    def _warming_up(self):
        """One eligibility rule for every storage/clock profile."""
        minimum = int(getattr(self.strategy, "_manual_min_period", 0))
        if getattr(self.strategy, "_bt_minperiods", False):
            minimum = max(1, minimum)
        if any(feed.received < minimum for symbol, feed in self.feeds.items()
               if self.modes[symbol] == "bar"):
            return True
        explicit = getattr(type(self.strategy), "min_period", 0)
        explicit = explicit(self.strategy) if callable(explicit) else explicit
        primary = next(iter(self.feeds.values()))
        if int(explicit or 0) > 0 and primary.received <= int(explicit):
            return True
        for indicator in self._indicators:
            if getattr(indicator, "_eligibility_owner", None) is not None:
                continue
            feed = self._feed_for(indicator.data)
            if feed is not None and feed.received < indicator._minperiod:
                return True
        for line in tuple(self._plans.values()):
            if getattr(line, "_eligibility_owner", None) is not None:
                continue
            if line.feed.received < line.min_period:
                return True
        for line in getattr(self, "_compiled_lines", {}).values():
            if getattr(line, "_eligibility_owner", None) is not None:
                continue
            feed = self._feed_for(line)
            if feed is not None and feed.received < line.min_period:
                return True
        return False

    def _bt_next_callback(self):
        clock_feeds = {id(feed): feed for feed in self.feeds.values()}
        minima = {id(feed): max(1, int(getattr(self.strategy, "_manual_min_period", 0)))
                  for feed in self.feeds.values()}
        for indicator in self._indicators:
            if getattr(indicator, "_eligibility_owner", None) is not None:
                continue
            feed = self._feed_for(indicator.data)
            if feed is not None:
                clock_feeds[id(feed)] = feed
                minima[id(feed)] = max(minima.get(id(feed), 1), indicator._minperiod)
        for line in (*tuple(self._plans.values()), *tuple(getattr(self,"_compiled_lines",{}).values())):
            if getattr(line, "_eligibility_owner", None) is not None:
                continue
            feed = self._feed_for(line)
            if feed is not None:
                clock_feeds[id(feed)] = feed
                minima[id(feed)] = max(minima.get(id(feed), 1), line.min_period)
        return "nextstart" if any(feed.received == minima[key] for key, feed in clock_feeds.items()) else "next"

    def _next_callback(self, ready):
        if not ready:
            return "prenext"
        if getattr(self.strategy, "_bt_minperiods", False):
            return self._bt_next_callback()
        if not getattr(self, "_next_started", False):
            self._next_started = True
            return "nextstart"
        return "next"

    def _sample_analyzers(self):
        from contextlib import nullcontext
        scope=getattr(self.strategy.broker,'_account_observation_scope',None)
        with scope() if callable(scope) else nullcontext():
            self._sample_analyzer_observation()

    def _sample_analyzer_observation(self):
        # Observe authoritative broker facts before user business code can mutate them.
        from tradelearn.backtest.strategy import Strategy
        callback = getattr(type(self.strategy), 'notify_fund', Strategy.notify_fund)
        fund_callbacks = [method for analyzer in getattr(self.strategy, 'analyzers', {}).values()
                          if callable(method := getattr(analyzer, 'notify_fund', None))
                          and not getattr(method, '_default_fund_notification', False)]
        broker = self.strategy.broker
        if self.profile=='batch' and (self._clock.strategy_lengths is not None
                                      or getattr(broker,'_bt_notifications',False) and getattr(broker,'_trade_on_close',False)):
            # Report the existing native account observation at each actual
            # delivery turn. Reconstructing from duplicate raw quote dates
            # loses logical phases and cannot be an equity authority.
            if not hasattr(self,'_delivery_equity_samples'):self._delivery_equity_samples=[]
            self._delivery_equity_samples.append(float(broker.getvalue()))
        fund_source = getattr(broker, '_fund_notification_facts', None)
        # Native optional facts are read as one provider observation. Merely
        # inspecting a property must not turn an ordinary strategy into a
        # requirement for an unavailable venue NAV/units source.
        native_fund = callable(fund_source)
        wants_fund = callback is not Strategy.notify_fund or bool(fund_callbacks)
        facts = fund_source() if native_fund and wants_fund else None
        has_fund = facts is not None if native_fund else (
            hasattr(broker, 'fundvalue') and hasattr(broker, 'fundshares'))
        if callback is not Strategy.notify_fund or (has_fund and fund_callbacks):
            if not has_fund:
                raise NotImplementedError('notify_fund requires authoritative broker fund facts')
            if not native_fund:
                facts = (broker.getcash(), broker.getvalue(), broker.fundvalue, broker.fundshares)
            if callback is not Strategy.notify_fund:
                self.invoke_business('notify_fund', *facts)
            for method in fund_callbacks:
                self.invoke_component(method, *facts)
        for observer in getattr(self.strategy, 'observers', {}).values():
            sample = getattr(observer, '_before_business', None)
            if callable(sample):
                self.invoke_component(sample)
        for analyzer in getattr(self.strategy, "analyzers", {}).values():
            sample = getattr(analyzer, "_before_business", None)
            if callable(sample):
                self.invoke_component(sample)

    def _advance_analyzers(self, ready):
        for analyzer in getattr(self.strategy,"analyzers",{}).values():
            if not ready:
                name = "prenext"
            elif getattr(self.strategy, "_bt_minperiods", False):
                name = self._bt_next_callback()
            elif not getattr(analyzer,"_next_started",False):
                analyzer._next_started = True
                name = "nextstart"
            else:
                name = "next"
            before = getattr(analyzer, "_before_next", None)
            if callable(before) and self.invoke_component(before, name) is False:
                continue
            callback = getattr(analyzer,name,None)
            if callable(callback):
                self.invoke_component(callback)

    def bound_ready(self, cursor):
        self._running()
        return not self._warming_up()

    def step_bound(self, cursor, dispatch):
        """Dispatch one preloaded observation after backend matching.

        The backend's dispatch closure only manages order buffers around the selected callback.
        Warmup and callback choice belong to this coordinator.
        """
        self._running()
        ready = self.bound_ready(cursor)
        try:
            timer_callback=getattr(self,'_timer_callback',None)
            if callable(timer_callback):timer_callback()
            pending=getattr(self,'_pending_bound_indicators',())
            self._pending_bound_indicators=[]
            context=self.context
            try:
                for symbol,event_context in pending:
                    self.context=event_context
                    self.strategy.runtime_context=event_context
                    if not (self._bt_line_views and (self._clock.strategy_lengths is not None or getattr(self,'_bt_event_indicators',False))):
                        for indicator in tuple(self._indicators):
                            self._update_indicator(indicator,symbol)
            finally:
                self.context=context;self.strategy.runtime_context=context
            if getattr(self,'_defer_bound_indicators',False):self._update_bound_replay_indicators()
            self._sample_analyzers()
            result = dispatch(cursor, self._next_callback(ready))
            self._advance_analyzers(ready)
            return ready, result
        finally:
            self._stepping = False

    def invoke_business(self, name, *args, **kwargs):
        self._owner()
        if (self._stopped or self._failed) and not getattr(self, "_stopping", False):
            raise RuntimeError("runtime is not accepting business callbacks")
        return self._invoke(name, *args, **kwargs)

    def _owner(self):
        from tradelearn.core.strategy_events import assert_observer_allows_mutation
        assert_observer_allows_mutation()
        if get_ident() != self._thread:
            raise RuntimeError("runtime events must use the owner thread")

    def _running(self):
        self._owner()
        if not self._started or self._stopped or self._failed:
            raise RuntimeError("runtime is not running")

    def _invoke(self, name, *args, **kwargs):
        try:
            with engine_context(
                data=self.strategy.data, datas=self.strategy.datas, strategy=self.strategy
            ):
                from tradelearn.core.strategy_events import invoke_callback
                return invoke_callback(self.strategy, name, *args, **kwargs)
        except BaseException as error:
            self._failed = True
            if name != "stop":
                self.cleanup(error)
            raise

    @property
    def accepts_new_orders(self):
        return not (self._failed or self._stopped or getattr(self, "_stopping", False))

    def assert_can_submit(self):
        self._owner()
        if not self.accepts_new_orders:
            raise RuntimeError("runtime is not accepting new orders")

    def cleanup(self, primary_error=None):
        """Stop once; preserve a primary failure and attach any stop failure."""
        self._owner()
        if primary_error is None:
            return self.stop()
        self._failed = True
        try:
            self.stop()
        except BaseException as cleanup_error:
            _safe_cleanup_diagnostic(primary_error, cleanup_error)

    def start(self):
        self._owner()
        if self._stopped or self._failed:
            raise RuntimeError("runtime cannot restart")
        validate_broker = getattr(self.broker, "_validate_risk_startup", None)
        if callable(validate_broker):
            validate_broker(self.strategy)
        if not self._started:
            self.initialize()
            self._started = True
            component_start = self.__dict__.pop("_component_start_callback", None)
            if callable(component_start):
                self.invoke_component(component_start)
            strategy = self.strategy
            params = inspect.getattr_static(strategy, "p", None)
            benchmark = inspect.getattr_static(params, "benchmark", inspect.getattr_static(strategy, "benchmark", None))
            self._run_context = {}
            if (isinstance(benchmark, str) and len(benchmark) <= 32
                    and re.fullmatch(r"(?:buy_hold|\^?[A-Z0-9][A-Z0-9._^-]*)", benchmark)):
                self._run_context["benchmark"] = benchmark
            self._invoke("start")
            after_start=self.__dict__.pop('_component_after_start_callback',None)
            if callable(after_start):self.invoke_component(after_start)

    def stop(self):
        self._owner()
        if (self._started or getattr(self, "_start_attempted", False)) and not self._stopped:
            self._stopped = True
            self._stopping = True
            primary = None
            try:
                self._invoke("stop")
            except BaseException as error:
                primary = error
            finally:
                for plan in reversed(tuple(self._indicators)):
                    if isinstance(plan, _PersistentIndicatorPlan):
                        try:
                            plan.stop()
                        except BaseException as error:
                            self._failed = True
                            if primary is None:
                                primary = error
                            else:
                                _safe_cleanup_diagnostic(primary,error)
                self._stopping = False
                from tradelearn.core.strategy_events import emit_domain
                emit_domain(self.strategy, "lifecycle.closed", "after", {"failed": self._failed})
            if primary is not None:
                raise primary

    def prefix(self, function, *inputs, history="full", **kwargs):
        """Causal window-recomputed Series function; not a constant-time promise."""
        self._owner()
        line = next((x for x in inputs if isinstance(x, RuntimeLine)), None)
        if line is None:
            raise ValueError("prefix needs a runtime line input")
        return line._runtime_function(
            SimpleNamespace(_func=function, compute=function), inputs, kwargs, history=history
        )

    def _register_precomputed(self, line, minimum):
        self._owner()
        line.min_period = max(line.min_period, minimum)
        line._eligibility_owner = _G.current_component
        self._compiled_lines[id(line)] = line
        return line

    def causal_line(self, value):
        self._owner()
        if isinstance(value, RuntimeLine):
            return value
        feed = self._feed_for(value)
        if feed is None:
            raise ValueError("line does not belong to this runtime feed")
        field = getattr(value, "_runtime_field", None)
        if field is not None:
            return getattr(feed, field)
        cached = getattr(value, "_causal_runtime_line", None)
        if cached is not None and cached._runtime is self:
            return cached
        line = RuntimeLine(feed, compute=lambda: pd.Series(value._values[:feed.received]),
                           min_period=getattr(value, "min_period", 0), history="full")
        value._causal_runtime_line = line
        return line

    def output_line(self, data=None):
        self._owner()
        feed = self._feed_for(data)
        return RuntimeLine(feed if feed is not None else next(iter(self.feeds.values())))

    def _feed_for(self, value):
        value = getattr(value, "_feed", value)
        if self.profile == "batch":
            bound = getattr(self, "_bound_feeds", {}).get(id(value))
            if bound is not None:
                return bound
            bound = getattr(value, "_bound_feed", None)
            if bound is not None:
                return bound
            source = getattr(value, "_cursor_source", None)
            bound = getattr(self, "_bound_feeds", {}).get(id(source))
            if bound is not None:
                return bound
        if isinstance(value, RuntimeFeed):
            return value
        if isinstance(value, RuntimeLine):
            return value.feed
        if hasattr(value, "lines"):
            try:
                return self._feed_for(value.lines[0])
            except (IndexError, TypeError):
                pass
        return None

    def normalize_indicator(self, indicator):
        self._owner()
        for name in indicator._lines_def:
            value = getattr(indicator.lines, name)
            if hasattr(value, "lines"):
                value = value.lines[0]
                setattr(indicator.lines, name, value)
            if isinstance(value, (int, float, np.number)):
                feed = self._feed_for(indicator.data)
                if feed is None:
                    feed = next(iter(self.feeds.values()))
                line = RuntimeLine(feed)
                line.compute = lambda v=float(value), f=feed, line=line: pd.Series(
                    v, index=range(f.received if line.history == "full" else f.retained)
                )
                if len(self._plans) >= self.max_plans:
                    raise RuntimeError("runtime graph plan limit reached")
                self._plans[id(line)] = line
                setattr(indicator.lines, name, line)

    @property
    def failed(self):
        return self._failed

    def _register_indicator(self, indicator):
        self._owner()
        if not hasattr(indicator, "_lines_def"):
            return  # Legacy LineRoot analyzers are components, not indicator graphs.
        if any(x is indicator for x in self._indicators):
            return
        if not hasattr(indicator, "_eligibility_owner"):
            indicator._eligibility_owner = _G.current_component
        if len(self._indicators) >= self.max_indicators:
            raise RuntimeError("runtime indicator limit reached")
        self.normalize_indicator(indicator)
        lines = [getattr(indicator.lines, n) for n in indicator._lines_def]
        if any(not isinstance(line, RuntimeLine) and not (
                self.profile == "batch" and isinstance(line, LineSeries)) for line in lines):
            raise ValueError("indicator must expose runtime lines or a prefix function plan")
        self._indicators.append(indicator)
        if self.context is not None:
            feed = self._feed_for(indicator.data)
            symbol = (getattr(feed, '_symbol', feed._name) if self._stepping and feed is not None
                      and getattr(feed, '_symbol', feed._name) in self._active_market_symbols else self.context.symbol)
            self._update_indicator(indicator, symbol)

    def _update_bound_replay_indicators(self):
        if (self.profile!='batch' or not self._bt_line_views or
                self._clock.strategy_lengths is None and not getattr(self,'_bt_event_indicators',False)):return
        for indicator in tuple(self._indicators):
            feed=self._feed_for(getattr(indicator,'data',None))
            if feed is not None:self._update_indicator(indicator,getattr(feed, '_symbol', feed._name))

    def _update_indicator(self, indicator, symbol):
        feed = self._feed_for(getattr(indicator, "data", None))
        if feed is None:
            feed = self.strategy.data
        clock = getattr(self, "_clock_feed", None)
        selected = clock if clock is not None and symbol is clock._name else self.feeds[symbol]
        mode = "bar" if selected is clock else self.modes[symbol]
        if feed is not selected or mode != "bar":
            return
        if getattr(indicator, "_runtime_sequence", None) == self._sequence:
            return
        indicator._runtime_sequence = self._sequence
        callback = getattr(indicator, "next", None)
        if callable(callback):
            for name in indicator._lines_def:
                line = getattr(indicator.lines, name)
                if (isinstance(line, RuntimeLine) and line.compute is None and line.field is None
                        and getattr(line, "_append_sequence", None) != self._sequence):
                    line._append_sequence = self._sequence
                    if (getattr(feed,'_live_replay',False) or
                            self.profile=='batch' and self._bt_line_views and (self._clock.strategy_lengths is not None or getattr(self,'_bt_event_indicators',False))):
                        # Fixed BT forwards an Indicator output once whenever
                        # its input clock length differs, even if a clone has
                        # temporarily withdrawn its current visible bar.
                        count=getattr(line,'_bt_output_count',len(line._output))
                        line._bt_output_capacity=(feed._buffer.capacity if self.profile=='stream'
                                                  else len(self._clock))
                        if count!=feed.received:
                            line._append_output();count+=1
                        line._bt_output_count=count
                        line._append_received=feed.received
                    elif line._append_received < feed.received:
                        line._append_output()
                        line._append_received = feed.received
            if feed.received<=0:return  # BT still forwards the Indicator output, but has no callback.
            if feed.received < indicator._minperiod:
                callback = getattr(indicator, "prenext", lambda: None)
            elif self._bt_line_views and feed.received == max(1, indicator._minperiod):
                indicator._next_started = True
                callback = getattr(indicator, "nextstart", callback)
            elif not self._bt_line_views and not getattr(indicator, "_next_started", False):
                indicator._next_started = True
                callback = getattr(indicator, "nextstart", callback)
            with engine_context(
                data=self.strategy.data, datas=self.strategy.datas, strategy=self.strategy
            ):
                callback()
        else:
            for name in indicator._lines_def:
                line = getattr(indicator.lines, name)
                if isinstance(line, RuntimeLine):
                    line.to_series()

    def _prepare_market(self, symbol, event, kind, *, source_ns=None, source_revision=False, logical_revision=False, completion_ns=None):
        if self.profile != "stream":
            raise ValueError("market ingestion requires the stream profile")
        clock = getattr(self, "_clock_feed", None)
        if clock is not None and clock._history is not None and clock.received >= self.prefix_history_limit:
            self._failed = True
            raise RuntimeError("full-prefix clock history limit reached before accepting event")
        if self.modes.get(symbol) != kind:
            raise ValueError("event does not match configured feed mode")
        feed = self.feeds[symbol]
        if kind == "tick":
            timestamp = int(event.ts_event)
            if timestamp < 0:
                raise ValueError("negative tick timestamp")
            return symbol, event, kind, timestamp, None, event
        values = dict(event) if isinstance(event, Mapping) else {
            name: getattr(event, name) for name in ("ts", "open", "high", "low", "close", "volume")
        }
        ts = pd.Timestamp(values["ts"])
        if ts.tzinfo is None:
            raise ValueError("bar timestamp must be timezone aware")
        timestamp = int(ts.value)
        if completion_ns is not None and (type(completion_ns) is not int or
                completion_ns<timestamp or type(source_ns) is not int or completion_ns<source_ns):
            raise ValueError('native completion observation must cover label and source')
        if source_ns is not None:
            if (type(source_ns) is not int or source_ns < 0 or
                    (source_ns < timestamp and not logical_revision and completion_ns is None)):
                raise ValueError('projected bar requires its observed source availability clock')
            timestamp = source_ns
        numbers = {name: float(values[name]) for name in ("open", "high", "low", "close", "volume")}
        if not all(math.isfinite(v) for v in numbers.values()) or numbers["volume"] < 0:
            raise ValueError("invalid bar numbers")
        if not numbers["low"] <= min(numbers["open"], numbers["close"]) <= max(
            numbers["open"], numbers["close"]
        ) <= numbers["high"]:
            raise ValueError("invalid OHLC bounds")
        if timestamp < self._last_ts.get(symbol, -1) and not source_revision:
            raise ValueError("bar timestamps must be monotonic per symbol")
        if feed._history is not None and feed.received >= self.prefix_history_limit:
            self._failed = True
            raise RuntimeError("full-prefix history limit reached; runtime stopped before accepting event")
        normalized = MappingProxyType(dict(symbol=symbol, ts=ts, **numbers))
        return symbol, event, kind, timestamp, dict(numbers, datetime=ts.timestamp()), normalized

    def _advance_market(self, prepared, *, logical_count=None):
        symbol, event, kind, timestamp, record, _ = prepared
        feed = self.feeds[symbol]
        if kind == "bar":
            withdrawing = logical_count is not None and logical_count<feed.received
            replacing = logical_count is not None and logical_count<=feed.received
            if withdrawing:
                # A BT clone can withdraw its single current logical bar. The
                # queue/preceding snapshot remains bounded in its source view;
                # no unobserved bar or earlier market quote is constructed.
                feed._buffer.withdraw_current()
                feed.received=logical_count
                if feed._history is not None:
                    for values in feed._history.values():values.pop()
            if replacing:
                if feed._buffer.cursor>=0:
                    for name,value in record.items():
                        feed._buffer.arrays[name][feed._buffer.cursor]=value
            else:
                feed._buffer.append(record)
                feed.received+=1
            feed._visible_label_ns=(int(pd.Timestamp(prepared[5]['ts']).value)
                                    if feed.received else None)
            feed.revision+=1
            self._mutation_epoch+=1
            if feed._history is not None:
                for name,value in record.items():
                    if replacing:
                        if feed._history[name]:feed._history[name][-1]=value
                    else:feed._history[name].append(value)
        else:
            feed.quote = event
        self._last_ts[symbol] = max(timestamp, self._last_ts.get(symbol, -1))

    def _market_context(self, active, clock_symbol, timestamp, entry_clock=None, market_callback=None):
        event = active[0][1] if len(active) == 1 else MappingProxyType(dict(
            clock_symbol=clock_symbol, ts=pd.Timestamp(timestamp, unit="ns", tz="UTC"),
            active_symbols=tuple(symbol for symbol, _ in active), bars=tuple(active),
        ))
        return RuntimeContext(clock_symbol, event, timestamp, self._sequence, entry_clock, market_callback)

    def _dispatch_market(self, prepared, entry_clock=None, market_callback=None, *, clock_count=None):
        # Every explicitly grouped window is visible before any indicator runs.
        self._sequence += 1
        active = [(item[0], item[5]) for item in prepared]
        context = self._market_context(active, prepared[0][0], prepared[0][3], entry_clock, market_callback)
        self._active_market_symbols = frozenset(symbol for symbol, _ in active)
        clock = getattr(self, "_clock_feed", None)
        if clock is not None:
            self._previous_strategy_count = clock.received
            visible_stamps=[getattr(feed,'_visible_label_ns',None)
                            for feed in self.feeds.values() if feed.received]
            visible_stamps=[value for value in visible_stamps if value is not None]
            stamp = (max(visible_stamps) if visible_stamps else
                     max(int(pd.Timestamp(item[5]['ts']).value) if item[2] == 'bar'
                         else item[3] for item in prepared))
            if clock_count is not None and clock_count == clock.received:
                clock._buffer.arrays['datetime'][clock._buffer.cursor] = stamp / 1_000_000_000
                clock.last_ns = stamp
                clock.revision += 1
                if clock._history is not None:
                    clock._history['datetime'][-1] = stamp / 1_000_000_000
            else:
                clock.append(stamp)
            self._strategy_count = clock.received
            self._mutation_epoch += 1
            self._active_market_symbols |= {clock._name}
        self._stepping = True
        try:
            self.context=context;self.strategy.runtime_context=context
            timer_callback=getattr(self,'_timer_callback',None)
            if callable(timer_callback):timer_callback()
            if self._bt_line_views and self.profile=='stream':
                by_symbol={item[0]:item for item in prepared}
                for indicator in tuple(self._indicators):
                    feed=self._feed_for(getattr(indicator,'data',None))
                    if feed is None:feed=self.strategy.data
                    symbol=getattr(feed,'_symbol',feed._name)
                    item=by_symbol.get(symbol)
                    self.context=(RuntimeContext(symbol,item[5],item[3],self._sequence,
                        entry_clock,market_callback) if item is not None else context)
                    self.strategy.runtime_context=self.context
                    self._update_indicator(indicator,symbol)
            else:
                for symbol, _, _, timestamp, _, event in prepared:
                    self.context=RuntimeContext(symbol,event,timestamp,self._sequence,
                        entry_clock,market_callback)
                    self.strategy.runtime_context=self.context
                    for indicator in tuple(self._indicators):
                        self._update_indicator(indicator,symbol)
            if clock is not None:
                for indicator in tuple(self._indicators):
                    self._update_indicator(indicator, clock._name)
            self.context = context
            self.strategy.runtime_context = context
            ready = not self._warming_up()
            self._sample_analyzers()
            self._invoke(self._next_callback(ready))
            self._advance_analyzers(ready)
        finally:
            self._stepping = False
        return context

    def _market_observation_clock(self):
        from tradelearn.core.strategy_events import capture_observation_clock
        return (capture_observation_clock(self.strategy, 'business.next') or
                capture_observation_clock(self.strategy, 'business.prenext'))

    def step_market(self, symbol, event, kind="bar"):
        """Accept one arrival and dispatch once; never waits for other symbols."""
        self._running()
        entry_clock = self._market_observation_clock()
        try:
            prepared = self._prepare_market(symbol, event, kind)
            self._advance_market(prepared)
            return self._dispatch_market((prepared,), entry_clock, 'runtime.step_market')
        except BaseException as error:
            self._failed = True
            self.cleanup(error)
            raise

    def _step_market_projection(self, symbol, event, source_ns, *, logical_count=None):
        """One observed native delivery, with a separately labelled bar view."""
        self._running()
        entry_clock = self._market_observation_clock()
        try:
            if logical_count is not None:
                count = self.feeds[symbol].received
                if type(logical_count) is not int or logical_count < 0 or logical_count not in (count-1,count,count+1):
                    raise ValueError('replay projection must revise current or append next logical bar')
            prepared = self._prepare_market(symbol,event,'bar',source_ns=source_ns,
                source_revision=logical_count is not None,logical_revision=logical_count is not None)
            self._advance_market(prepared,logical_count=logical_count)
            return self._dispatch_market((prepared,),entry_clock,'runtime.step_market',clock_count=logical_count)
        except BaseException as error:
            self._failed = True
            self.cleanup(error)
            raise

    def _step_market_projections(self, events, source_ns, *, dispatch=True, completion_ns=None):
        """Atomically expose views from one native source arrival, then dispatch."""
        self._running()
        prepared = []
        seen = set()
        prior_counts=getattr(self,'_last_projected_callback_counts',
            {symbol:feed.received for symbol,feed in self.feeds.items()})
        entry_clock = self._market_observation_clock()
        try:
            for symbol, event, logical_count in events:
                if symbol in seen:
                    raise ValueError('one projected revision per feed per delivery required')
                seen.add(symbol)
                count = self.feeds[symbol].received
                if logical_count is not None and (type(logical_count) is not int or
                        logical_count < 0 or logical_count not in (count-1,count,count+1)):
                    raise ValueError('replay projection must revise current or append next logical bar')
                prepared.append((self._prepare_market(symbol,event,'bar',source_ns=source_ns,
                    source_revision=True,logical_revision=logical_count is not None,
                    completion_ns=completion_ns),logical_count))
            if not prepared:
                return None
            for value, count in prepared:
                self._advance_market(value,logical_count=count)
            if not dispatch:
                return None  # Native idle clone check only withdraws a queued view.
            # BT forwards its strategy clock iff any Data length increased
            # since the previous callback. Restoring a withdrawn clone counts
            # as an increase even when another feed already has a larger len.
            clock=getattr(self,'_clock_feed',None)
            advanced=any(feed.received>prior_counts[symbol] for symbol,feed in self.feeds.items())
            clock_count=(clock.received+int(advanced) if clock is not None else None)
            self._last_projected_callback_counts={symbol:feed.received for symbol,feed in self.feeds.items()}
            return self._dispatch_market(tuple(value for value,_ in prepared),entry_clock,
                'runtime.step_market',clock_count=clock_count)
        except BaseException as error:
            self._failed = True
            self.cleanup(error)
            raise

    def step_market_batch(self, events):
        """Accept an explicit same-timestamp bar group and dispatch exactly once.

        Items are ``(symbol, bar)`` pairs or symbol-bearing StreamBar objects.
        No hidden buffering, alignment, execution report delivery or loop runs.
        Validation rejects empty groups, duplicate symbols and mixed source times
        before changing a feed. Input order supplies the explicit clock symbol.
        """
        self._running()
        entry_clock = self._market_observation_clock()
        prepared, symbols = [], set()
        for item in events:
            if isinstance(item, tuple) and len(item) == 2:
                symbol, event = item
            else:
                symbol = item.get("symbol") if isinstance(item, Mapping) else getattr(item, "symbol", None)
                event = item
            if symbol in symbols:
                raise ValueError("market group requires distinct symbols")
            symbols.add(symbol)
            try:
                value = self._prepare_market(symbol, event, "bar")
            except BaseException as error:
                self._failed = True
                self.cleanup(error)
                raise
            if prepared and value[3] != prepared[0][3]:
                raise ValueError("market group requires one source timestamp")
            prepared.append(value)
        if not prepared:
            raise ValueError("market group cannot be empty")
        try:
            for value in prepared:
                self._advance_market(value)
            return self._dispatch_market(prepared, entry_clock, 'runtime.step_market_batch')
        except BaseException as error:
            self._failed = True
            self.cleanup(error)
            raise

    def step_broker(self, event, kind="order", owner=None):
        self._owner()
        if self._stopped or self._failed:
            raise RuntimeError("runtime is not accepting broker events")
        if owner is not None and owner is not self.strategy:
            raise ValueError("broker event belongs to a different strategy")
        from tradelearn.core.broker_events import BrokerEvent

        if isinstance(event, BrokerEvent):
            if event.payload is None:
                return
            event = event.payload
        if kind not in ("order", "trade"):
            raise ValueError("broker notification kind must be order or trade")
        return self._invoke("notify_" + kind, event)


__all__ = ["StrategyRuntime", "RuntimeContext"]
