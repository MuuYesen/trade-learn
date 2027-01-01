"""Official Nautilus strategy hooks; observation failures never set trading policy.

Override ``on_strategy_*`` hooks, never the framework callback entries. This
adapter owns no subscriptions and makes no account or position calculations.
"""
from __future__ import annotations

from contextvars import ContextVar
import asyncio
from pathlib import Path
from datetime import timedelta
import logging
import os
import time
import uuid

from nautilus_trader.trading import Strategy

from .logger import MonitorSettings, TradeLogger
from decimal import Decimal
from .snapshots import public_fields, public_value


_CALLBACKS = frozenset(name for name in dir(Strategy) if name.startswith('on_'))
_CONCRETE_EVENTS = frozenset(name for name in _CALLBACKS
                            if name.startswith(('on_order_', 'on_position_'))
                            and name not in ('on_order_event', 'on_position_event'))
_FILL_DETAIL_EVENTS = frozenset({'on_order_filled', 'on_position_opened', 'on_position_changed', 'on_position_closed'})
# Former class settings: a strategy declares itself in exactly one place, and an old spelling is refused, not ignored.
_REMOVED_CLASS_SETTINGS = {
    'monitor_calendar': 'cerebro.addcalendar("XNYS")',
    **{f'monitor_{key}': f'cerebro.run(monitor={{"{key}": ...}}) (Nautilus: MonitorSettings(declarations=...))'
       for key in ('display_name', 'timezone', 'log_lead_seconds', 'log_tail_seconds', 'expected_order_interval_seconds')},
    'monitor_benchmark_instrument': 'cerebro.run(monitor={"benchmark": ...}) (Nautilus: MonitorSettings(declarations=...))',
    'monitor_market': 'derived from the exchange calendar or the instruments',
    'monitor_trading_calendar': 'derived from the exchange calendar or the instruments',
    'monitor_decision_interval_ns': 'cerebro.run(monitor={"decision_interval_ns": ...})',
}
# Legacy grid callbacks are absent from official v2. Silently accepting them
# would look migrated while dropping every quote/book delivery.
_RESERVED = _CALLBACKS | {'on_order_cancelled', 'on_quote_tick', 'on_order_book_deltas',
                          'submit_order', 'submit_order_list'}


from tradelearn.core.observation_clock import CLOCK_DOMAIN, monotonic_ns


def _close_scalars_of(event):
    """(closing account scalars with the real account currency, state clock) of an ``AccountState`` event, or None. The currency is
    the base currency or else the balance currency; the string 'None' (Nautilus' rendering of a missing one) is never a currency."""
    from .log import reports
    state = reports.account_state_dict(event)
    balance = reports.account_balance(state)
    if balance is None:
        return None
    return dict(reports.account_scalars(balance), ccy=balance['currency']), state['ts_event']


class TradeLogStrategy(Strategy):
    monitor_clock_domain = CLOCK_DOMAIN

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        for name in _RESERVED:
            if name in cls.__dict__ or (hasattr(cls, name) and
                    getattr(cls, name) is not getattr(TradeLogStrategy, name, None)):
                raise TypeError(f'{name} is owned by monitoring; use on_strategy_* hooks')
        for name, instead in _REMOVED_CLASS_SETTINGS.items():
            if any(name in base.__dict__ for base in cls.__mro__ if base is not TradeLogStrategy):
                raise TypeError(f'{name} is not a class setting any more: {instead} / '
                                f'{name} 不再写在类里：{instead}')

    def __new__(cls, config, *, monitor=None, recorder=None, sender_factory=None):
        # PyO3's constructor accepts only config; Python-only keywords must not
        # reach the native allocation step.
        return super().__new__(cls, config)

    def __init__(self, config, *, monitor: MonitorSettings, recorder=None, sender_factory=None):
        self._monitor_market_context = ContextVar("leafquant_market_context", default=None)
        self._monitor_market_sequence = 0
        self._monitor_callback_observation = None
        self._monitor_strategy_id = self.strategy_id
        self._monitor_clock = None
        self._monitor_cache = None
        self.logger = TradeLogger(monitor, recorder=recorder, sender_factory=sender_factory)
        self.logger._monotonic_ns = self._event_monotonic_ns
        self.monitor_error = None
        self._monitor_timer = 'leafquant-monitor-' + self.logger.run_id
        self._monitor_running = False
        self._monitor_last_account_ns = None
        self._monitor_last_account_snapshot_ns = None
        self._monitor_close_observer = None
        self._fill_details = None
        self._monitor_last_close_poll_ns = 0
        self._monitor_benchmark_closes, self._monitor_benchmark_requested = {}, set()
        self._monitor_account_query_pending = False
        self._monitor_account_query_handle = None
        self._monitor_market = {}
        self._monitor_expected_market = {}
        self._monitor_bar_sources = {}

    @property
    def id(self):
        # Official 2.0.0rc7 exposes strategy_id; no inherited id property exists.
        return self._monitor_strategy_id

    def _observation_error(self, exc, operation=None):
        self.monitor_error = type(exc).__name__
        # Category plus where it was raised (operation, innermost frame function:line); never the message,
        # payload, configuration or credentials.
        frame = None
        tb = exc.__traceback__
        while tb is not None and tb.tb_next is not None:
            tb = tb.tb_next
        if tb is not None:
            code = tb.tb_frame.f_code
            frame = f'{code.co_filename.rsplit("/", 1)[-1]}:{code.co_name}:{tb.tb_lineno}'
        name = getattr(operation, '__qualname__', None) or getattr(operation, '__name__', None)
        logging.getLogger(__name__).error('monitor observation failed category=%s operation=%s at=%s',
                                          self.monitor_error, name, frame)

    def _observe(self, operation, *args, **kwargs):
        try:
            return operation(*args, **kwargs)
        except Exception as exc:
            if getattr(operation, '__qualname__', '').endswith('record') and args and isinstance(args[0], str):
                self._observation_error(exc, f'{operation.__qualname__}[{args[0]}]')
            else:
                self._observation_error(exc, operation)
            return None

    def _business(self, name, *args):
        hook = getattr(self, name, None)
        if hook is None:
            return {} if name == 'on_strategy_save' else None
        measured = name in {'on_strategy_quote','on_strategy_book_deltas','on_strategy_trade','on_strategy_bar'}
        previous = self.logger._active_calculation
        context = None
        start = self._observe(self._event_monotonic_ns) if measured else None
        if type(start) is int and start >= 0:
            context = dict(calculation_id=f'{self.logger.run_id}:calculation:{uuid.uuid4().hex}',
                stage='business_hook',hook=name,start_mono_ns=start,
                clock_domain=self.monitor_clock_domain,trace_ids=[])
            self.logger._active_calculation=context
        outcome='ok'
        try:
            return hook(*args)
        except Exception as exc:
            outcome='exception'
            self._observe(self.logger.record, 'exception',
                          {'hook': name, 'exception_type': type(exc).__name__})
            raise
        finally:
            if context is not None:
                try:
                    end=self._observe(self._event_monotonic_ns)
                    if type(end) is int and end>=context['start_mono_ns'] and (context['trace_ids'] or outcome=='exception'):
                        self._observe(self.logger.record,'calculation',dict(context,end_mono_ns=end,outcome=outcome))
                finally:
                    self.logger._active_calculation=previous

    def prepare_monitor(self):
        """Bind public handles after registration, outside native lifecycle borrows.

        Official rc7's engine-driven callbacks hold a mutable Strategy borrow.
        Engine.run callbacks permit public access. Direct native start() holds
        a mutable borrow, so manual start needs this call after registration.
        """
        self._monitor_clock = self.clock
        self._monitor_cache = self.cache

    def _declared(self, key):
        return self.logger.settings.declarations.get(key)

    def _wall_ns(self):
        return self._monitor_clock.timestamp_ns() if self._monitor_clock is not None else time.time_ns()

    def _start_monitor(self):
        if str(self.id) != (self.logger.settings.framework_strategy_id or self.logger.settings.strategy_id):
            raise ValueError('monitor strategy binding does not match official strategy ID')
        if self._monitor_clock is None:
            self._observe(self.prepare_monitor)
        self._declare_registry_fields()
        self._monitor_running = True
        self._monitor_last_account_ns = None
        self._monitor_last_account_snapshot_ns = None
        self._observe(self._seed_fill_baselines)
        self._observe(self._set_monitor_timer)
        self._monitor_tick(None)

    def _declare_registry_fields(self):
        from .log.declared import FIELDS, declared_registry_fields
        from .log.derived import derived_registry_fields
        declarations = self.logger.settings.declarations
        instruments = self._monitor_instruments()
        sending = self.logger.settings.sender_config is not None or getattr(self.logger, '_sender_pending', False)
        if sending and not declarations.get('calendar'):
            exchange_traded = sorted({type(i).__name__ for i in instruments} & {'Equity', 'FuturesContract', 'OptionContract'})
            if exchange_traded:
                raise ValueError(f'{", ".join(exchange_traded)} trade on an exchange calendar: add '
                                 'cerebro.addcalendar("XNYS") (or the data feed\'s calendar) / '
                                 '股票、期货要写交易所日历：cerebro.addcalendar("XNYS")')
        fields = derived_registry_fields(declarations.get('calendar'), instruments)
        fields.update({k: v for k, v in declarations.items() if k in FIELDS})
        fields = declared_registry_fields(**fields)
        if fields:
            self.logger.writer.update_identity(**fields)
        if declarations.get('calendar'):
            self.logger.writer.update_identity(calendar=declarations['calendar'])

    def _monitor_instruments(self):
        cache = self._monitor_cache
        return [] if cache is None else list(cache.instruments())

    def _set_monitor_timer(self):
        if self._monitor_clock is None:
            raise RuntimeError('prepare_monitor required after registration for official engine-driven startup')
        if self._monitor_timer in self._monitor_clock.timer_names():
            self._monitor_clock.cancel_timer(self._monitor_timer)
        self._monitor_clock.set_timer(self._monitor_timer,
            timedelta(seconds=self.logger.settings.heartbeat_seconds), callback=self._monitor_tick)

    def _account_detector(self):
        """The single account-query decision of this host (shared with the native account refresh)."""
        detector = self.__dict__.get('_account_poller')
        if detector is None:
            from .account_poll import AccountPoller, polls
            detector = self._account_poller = AccountPoller(polls(self.logger.settings))
        return detector

    def _account_query_due(self, observed, period):
        """Poll the adapter for its account only when its descriptor says it has to be asked (see ``account_poll``)."""
        return self._account_detector().due(observed, self._account_marker(), period)

    def _account_marker(self):
        from nautilus_trader.model import AccountId
        try:
            settings = self.logger.settings
            account = self._monitor_cache.account(AccountId(settings.framework_account_id or settings.account_id))
            return getattr(getattr(account, 'last_event', None), 'ts_init', None)
        except Exception:  # An unreadable marker only makes the detector poll the adapter; trading is unaffected.
            from ._diagnostics import PROCESS
            PROCESS.report('account_marker_read_failed')
            return None

    def _request_monitor_account(self):
        # Logging owns this configured observation request, never user strategy glue.
        # Defer the public dispatch until the native callback's Strategy borrow ends.
        if self._monitor_account_query_pending:
            return False
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            # Synchronous/backtest environments keep their existing cache observations.
            return False
        self._monitor_account_query_pending = True
        self._monitor_account_query_handle = loop.call_soon(self._run_monitor_account_query)
        return True

    def _run_monitor_account_query(self):
        self._monitor_account_query_pending = False
        self._monitor_account_query_handle = None
        if not self._monitor_running:
            return
        try:
            from nautilus_trader.model import AccountId
            settings = self.logger.settings
            self.query_account(AccountId(settings.framework_account_id or settings.account_id))
        except Exception as exc:
            self._observation_error(exc, 'query_account')

    def _close_account_scalars(self):
        """Closing account scalars of the official cache and the clock of the state they come from, or None."""
        from nautilus_trader.model import AccountId, StrategyId
        from .log import reports
        settings = self.logger.settings
        account_id = AccountId(settings.framework_account_id or settings.account_id)
        account = self._monitor_cache.account(account_id)
        event = getattr(account, 'last_event', None)
        closing = None if event is None else _close_scalars_of(event)
        if closing is None:
            return None
        scalars, state_ns = closing
        if not self.logger.account_equity_verified(event, scalars['equity']):
            return None
        positions = self._monitor_cache.positions_open(
            strategy_id=StrategyId(settings.framework_strategy_id or settings.strategy_id), account_id=account_id)
        scalars.update(self.logger.account_info(event, reports.account_state_dict(event), positions))
        return scalars, state_ns

    def _benchmark_close(self, day):
        return self._monitor_benchmark_closes.get(day)

    def _request_benchmark(self, day):
        """Ask Nautilus' standard daily-bar request for the benchmark; the answer arrives in on_historical_data."""
        from datetime import datetime, timezone
        from nautilus_trader.model import BarType
        from .log.session_close_observer import benchmark_window
        bar_type = BarType.from_str(f'{self._declared("benchmark")}-1-DAY-LAST-EXTERNAL')
        now = datetime.fromtimestamp(self._wall_ns() // 1_000 / 1_000_000, timezone.utc)
        start, end = benchmark_window(day, now)
        self.request_bars(bar_type, start=start, end=end)

    def on_historical_data(self, data):
        self._observe(self._capture_benchmark, data)
        return self._business('on_strategy_historical_data', data)

    def on_historical_bars(self, bars):
        for bar in bars:
            self._observe(self._capture_benchmark, bar)
        return self._business('on_strategy_historical_bars', bars)

    def _capture_benchmark(self, data):
        from datetime import datetime
        from zoneinfo import ZoneInfo
        if self._declared("benchmark") is None or self._monitor_close_observer is None:
            return
        bar_type = getattr(data, 'bar_type', None)
        if bar_type is None or str(getattr(bar_type, 'instrument_id', '')) != str(self._declared("benchmark")):
            return
        zone = ZoneInfo(str(self._monitor_close_observer.timezone))
        day = datetime.fromtimestamp((data.ts_event - 1) / 1e9, zone).date().isoformat()
        self._monitor_benchmark_closes[day] = dict(instrument_id=str(self._declared("benchmark")),
                                                   close=str(data.close), source='request_bars',
                                                   observed_ts_ns=self._wall_ns())

    def _poll_session_close(self, observed):
        if self._declared("calendar") is None:
            return
        if self._monitor_close_observer is None:
            from .log.session_close_observer import SessionCloseObserver
            self._monitor_benchmark_closes, self._monitor_benchmark_requested = {}, set()
            self.logger.writer.update_identity(calendar=self._declared("calendar"))
            wants_benchmark = self._declared("benchmark") is not None
            self._monitor_close_observer = SessionCloseObserver(
                self._declared("calendar"), Path(self.logger.settings.state_dir) / 'session-close',
                emit=lambda kind, payload, ts=None: self.logger._emit(kind, payload, source_ts_ns=ts),
                account_scalars=self._close_account_scalars,
                benchmark_close=self._benchmark_close if wants_benchmark else None,
                request_benchmark=self._request_benchmark if wants_benchmark else None)
        if observed - self._monitor_last_close_poll_ns >= 30 * 10**9:
            self._monitor_last_close_poll_ns = observed
            self._monitor_close_observer.poll()

    def _stop_monitor(self):
        self._monitor_running = False
        self._observe(self._note_unrecognised_fill, None, flush=True)
        if self._monitor_account_query_handle is not None:
            self._monitor_account_query_handle.cancel()
            self._monitor_account_query_handle = None
        self._monitor_account_query_pending = False
        try:
            if self._monitor_clock is not None and self._monitor_timer in self._monitor_clock.timer_names():
                self._monitor_clock.cancel_timer(self._monitor_timer)
        except Exception as exc:
            self._observation_error(exc, 'cancel_monitor_timer')

    def on_start(self):
        self._start_monitor()
        self._observe(self.logger.record, 'lifecycle', {'state': 'started'})
        return self._business('on_strategy_start')

    def on_resume(self):
        self._start_monitor()
        self._observe(self.logger.record, 'lifecycle', {'state': 'resumed'})
        return self._business('on_strategy_resume')

    def on_stop(self):
        self._stop_monitor()
        self._observe(self.logger.record, 'lifecycle', {'state': 'stopped'})
        return self._business('on_strategy_stop')

    def on_reset(self):
        self._stop_monitor()
        self._observe(self.logger.record, 'lifecycle', {'state': 'reset'})
        return self._business('on_strategy_reset')

    def on_dispose(self):
        self._stop_monitor()
        try:
            self._observe(self.logger.record, 'lifecycle', {'state': 'disposed'})
            return self._business('on_strategy_dispose')
        finally:
            # Recorder close is local durability work. No sender/network operation.
            try:
                self._observe(self.logger.close)
            finally:
                # The default bound method delegates to this same clock. Once
                # disposed, a retained logger must not retain the native owner.
                self.logger._monotonic_ns = monotonic_ns

    def _monitor_tick(self, event):
        self._observe(self._emit_monitor_tick, event)

    def _session_is_open(self, observed_ns):
        """Whether the declared exchange calendar is trading now (a lunch break is not: the same rule as the Monitor read side); without a calendar (or if it cannot say) the session counts as
        open, which keeps the mid-price marks of continuous markets."""
        if self._declared("calendar") is None:
            return True
        try:
            import exchange_calendars
            import pandas as pd
            calendar = self.__dict__.get('_session_calendar') or exchange_calendars.get_calendar(self._declared("calendar"))
            self._session_calendar = calendar
            return bool(calendar.is_open_on_minute(pd.Timestamp(observed_ns, unit='ns', tz='UTC')))
        except Exception:
            logging.getLogger(__name__).warning('exchange calendar could not tell whether the session is open', exc_info=False)
            return True

    def _emit_monitor_tick(self, event):
        observed = self._wall_ns()
        self._observe(self.logger.record, 'heartbeat',
                      {'role': 'strategy', 'expected_running': self._monitor_running}, observed_ts_ns=observed)
        if self._monitor_running:
            # Observe raw retained events on the framework thread. Full snapshots
            # keep their configured cadence; no financial calculations run here.
            try:
                if self._monitor_cache is None:
                    raise RuntimeError('framework cache not bound; call prepare_monitor after registration')
                period = self.logger.settings.account_seconds * 1_000_000_000
                if (self._monitor_last_account_ns is None or observed - self._monitor_last_account_ns >= period):
                    if self._account_query_due(observed, period):
                        self._request_monitor_account()
                        if not getattr(getattr(self, '_account_refresh', None), 'active', False):
                            self._account_detector().queried(observed, self._account_marker(), period)
                    self._monitor_last_account_ns = observed
                    self._record_broker_fills(periodic=True)  # netting accounts get no callback at all for them
                # Atomic snapshot of the official cache; written only on change plus the 60 s heartbeat.
                self.logger.sample_account(self._monitor_cache, observed_ts_ns=observed,
                                           prefer_last=not self._session_is_open(observed))
            except Exception as exc:
                self._observation_error(exc, 'account_snapshot')
        self._observe(self._poll_session_close, observed)
        self._observe(self._market_summary, observed)

    def expect_market(self, instrument_id, *, session_active, subscription_expected):
        if type(session_active) is not bool or type(subscription_expected) is not bool:
            raise ValueError('explicit boolean market expectations required')
        key = str(instrument_id)
        if key not in self._monitor_expected_market and len(self._monitor_expected_market) >= self.logger.settings.capacity:
            raise ValueError('market expectation capacity exhausted')
        self._monitor_expected_market[key] = (session_active, subscription_expected)

    def _cache_market(self, kind, item):
        key = str(item.instrument_id)
        if key not in self._monitor_market and len(self._monitor_market) >= self.logger.settings.capacity:
            raise ValueError('market observation capacity exhausted')
        if self._monitor_cache is not None and key not in getattr(self.logger, '_instruments', {}):
            self.logger.register_instrument(self._instrument_metadata(item))
        observed, monotonic = self._wall_ns(), self._event_monotonic_ns()
        prices = {}
        if kind == 'quote':
            prices = dict(bid_price=str(item.bid_price), ask_price=str(item.ask_price))
        self._monitor_market[key] = dict(kind=kind, source_ts_ns=getattr(item, 'ts_event', None),
            observed_ts_ns=observed, observed_mono_ns=monotonic, **prices)

    MARKET_HEALTH_HEARTBEAT_NS = 60 * 1_000_000_000

    def _market_summary(self, observed):
        # Write on state change plus a 60 s heartbeat. The change key excludes the
        # per-tick callback timestamp (it moves on every quote); it keeps whether a
        # callback was seen at all and whether the feed has gone quiet (> 3 ticks).
        quiet_ns = 3 * self.logger.settings.heartbeat_seconds * 1_000_000_000
        last = self.__dict__.setdefault('_monitor_market_written', {})
        for key in sorted(self._monitor_market.keys() | self._monitor_expected_market.keys()):
            row = dict(self._monitor_market.get(key, {}))
            session, subscribed = self._monitor_expected_market.get(key, (None, None))
            callback = row.get('observed_ts_ns')
            state = (session, subscribed, row.get('kind'), callback is not None,
                     callback is not None and observed - callback > quiet_ns)
            previous = last.get(key)
            if previous and previous[0] == state and observed - previous[1] < self.MARKET_HEALTH_HEARTBEAT_NS:
                continue
            fields = dict(row, instrument_id=key, session_active=session,
                subscription_expected=subscribed, last_callback_ts_ns=callback)
            self.logger.record('market_health', fields, source_ts_ns=row.get('source_ts_ns'),
                               observed_ts_ns=observed)
            last[key] = (state, observed)

    def _market_origin(self, kind, item):
        # First SDK callback boundary, before cache/serialization/business work.
        # These are raw points, not socket receipt or calculated latency.
        mono, wall = self._event_monotonic_ns(), self._wall_ns()
        self._monitor_market_sequence += 1
        instrument = item.bar_type.instrument_id if kind == 'bar' else item.instrument_id
        return dict(callback_mono_ns=mono, callback_utc_ns=wall, kind=kind,
                    sequence=self._monitor_market_sequence, instrument_id=str(instrument),
                    source_ts_ns=getattr(item, 'ts_event', None),
                    data_init_ts_ns=getattr(item, 'ts_init', None))

    def _market_callback(self, kind, item, origin):
        # Context-local and stack-scoped: never retain the latest quote or an
        # entire native market object, and never leak it into another task/thread.
        scope = dict(origin=origin, active=True)
        token = self._monitor_market_context.set(scope)
        try:
            if kind == 'bar':
                self._observe(self._cache_bar, item)
            else:
                self._observe(self._cache_market, kind, item)
            return self._business('on_strategy_' + kind, item)
        finally:
            scope['active'] = False
            scope['origin'] = None
            self._monitor_market_context.reset(token)

    def on_quote(self, quote):
        origin = self._observe(self._market_origin, 'quote', quote)
        return self._market_callback('quote', quote, origin)

    def on_instrument_status(self, status):
        """Every native status change is logged as ``instrument_status`` before business code sees it."""
        self._observe(self._record_instrument_status, status)
        return self._business('on_strategy_instrument_status', status)

    def _record_instrument_status(self, status):
        from leafquant_monitor.status import status_fields
        fields = status_fields(status, getattr(self, '_status_fields', None))
        self.logger.record('instrument_status', fields, source_ts_ns=fields['ts_event'])

    def on_book_deltas(self, deltas):
        origin = self._observe(self._market_origin, 'book_deltas', deltas)
        return self._market_callback('book_deltas', deltas, origin)

    def on_trade(self, trade):
        origin = self._observe(self._market_origin, 'trade', trade)
        return self._market_callback('trade', trade, origin)

    def on_bar(self, bar):
        origin = self._observe(self._market_origin, 'bar', bar)
        return self._market_callback('bar', bar, origin)

    def register_bar_source(self, bar_type, *, closed_on_callback, timestamp_basis, source_reference,
                            price_currency=None, quantity_unit=None):
        if (type(closed_on_callback) is not bool or timestamp_basis not in {'open','close','unknown'}
                or not isinstance(source_reference,str) or not source_reference):
            raise ValueError('explicit verified bar source contract required')
        key=str(bar_type)
        if key not in self._monitor_bar_sources and len(self._monitor_bar_sources)>=self.logger.settings.capacity:
            raise ValueError('bar source capacity exhausted')
        profile=dict(closed_on_callback=closed_on_callback,timestamp_basis=timestamp_basis,
            source_reference=source_reference,price_currency=price_currency,quantity_unit=quantity_unit)
        if key in self._monitor_bar_sources and self._monitor_bar_sources[key]!=profile:
            raise ValueError('bar source cannot be rebound during a run')
        self._monitor_bar_sources[key]=profile

    def _cache_bar(self, bar):
        from types import SimpleNamespace
        self._cache_market('bar', SimpleNamespace(instrument_id=bar.bar_type.instrument_id,ts_event=bar.ts_event))
        profile=self._monitor_bar_sources.get(str(bar.bar_type))
        internal=bar.bar_type.is_internally_aggregated()
        time_bar=bar.bar_type.spec.is_time_aggregated()
        if internal:
            closed=True;status='official_internal_aggregator_completed'
            source='NautilusTrader2.0.0rc7/aggregation-completed-handler'
            # A time bar's build/initialization can be delayed and ts_event may
            # be the open. Completion does not prove a numeric close boundary.
            close_ns=bar.ts_event if not time_bar else None
            if time_bar and profile is not None and profile['timestamp_basis']=='close':
                close_ns=bar.ts_event
                source=profile['source_reference']
        elif profile is not None:
            closed=profile['closed_on_callback'];status='registered_source_contract'
            source=profile['source_reference']
            close_ns=bar.ts_event if closed and profile['timestamp_basis']=='close' else None
        else:
            closed=None;status='not_provided_by_external_bar';source=None;close_ns=None
        metadata=self._instrument_metadata(SimpleNamespace(instrument_id=bar.bar_type.instrument_id))
        fields=dict(public_fields(bar,('open','high','low','close','volume','ts_event','ts_init')),
            instrument_id=str(bar.bar_type.instrument_id),bar_type=str(bar.bar_type),
            aggregation_source=public_value(bar.bar_type.aggregation_source),closed=closed,
            closure_status=status,closure_source=source,close_ts_ns=close_ns,interval_complete=None,
            source_revision=None,revision_source=None,instrument_metadata=metadata,
            price_currency=profile['price_currency'] if profile else (metadata or {}).get('quote_currency'),
            quantity_unit=profile['quantity_unit'] if profile else None)
        self.logger.record('bar_observation',fields,source_ts_ns=bar.ts_event)

    def _intent_request(self, order, anchor):
        """The facts of one submission known before it reaches Nautilus (never evidence of venue submission)."""
        if not anchor:
            return None  # an entry clock failed: no intent is claimed; the order's latency stays missing
        mono, wall = anchor
        scope = self._monitor_market_context.get()
        origin = scope['origin'] if scope is not None and scope['active'] else None
        if origin is not None and origin['instrument_id'] != str(order.instrument_id):
            origin = None
        request = {k: v for k, v in public_fields(order, ('client_order_id', 'instrument_id', 'side', 'quantity',
                                                          'price')).items() if v is not None}
        request.update(submit_mono_ns=mono, submit_utc_ns=wall, causal_market=origin)
        return request

    def _write_intent(self, order, anchor, public_anchor):
        """``order_intent`` goes to the log BEFORE the order reaches Nautilus, so every later order event of this
        client order id finds its decision clock and timing origin."""
        request = self._intent_request(order, anchor)
        if request is None or not public_anchor:
            return
        # The instrument is registered before its first order, so multiplier/is_inverse are in run_start before any
        # fill, also for strategies without bars.
        self.logger.register_instrument(self._instrument_metadata(order))
        dispatch = dict(nautilus_api_entry_mono_ns=public_anchor[0], nautilus_api_entry_utc_ns=public_anchor[1])
        from tradelearn.core.local_risk import record_risk

        decision, signal, signal_quote, risk = self.logger._take_tl_order(order.client_order_id)
        trace = None
        reference = self.logger._take_order_reference(order.client_order_id)
        if reference is None:
            reference = self._submit_touch_reference(order)  # the framework binds it: no strategy code, any execution path
        parent_id = getattr(order, 'parent_order_id', None)
        if parent_id is not None:
            trace = self.logger._order_traces.get(str(parent_id))
        if trace is None and signal is not None:
            from tradelearn.backtest.order_observation import quote_mid

            signal['instrument_id'] = request['instrument_id']
            signal['mid_price'] = quote_mid(signal_quote)
            metadata = self._instrument_metadata(order) or {}
            signal['currency'] = metadata.get('quote_currency')
            trace = self.logger.signal(
                signal,
                observed_ts_ns=(decision or {}).get('observed_ts_ns', public_anchor[1]),
                observed_mono_ns=(decision or {}).get('observed_mono_ns', public_anchor[0]),
            )
        if trace is not None or reference is not None:
            self.logger.bind_order(order.client_order_id, trace, reference=reference)
        if risk is not None:
            record_risk(self.logger, risk, order.client_order_id, instrument_id=request['instrument_id'], trace_id=trace, now_ns=public_anchor[1])
        self.logger.log_order_intent(request, dispatch=dispatch, decision=decision,
                                     observed_ts_ns=public_anchor[1], observed_mono_ns=public_anchor[0])
        quote = None if self._monitor_cache is None else self._monitor_cache.quote(order.instrument_id)
        if quote is not None:  # the strategy's own latest quote; none in the cache = nothing written, nothing guessed
            self.logger.log_market_quote(client_order_id=order.client_order_id, instrument_id=order.instrument_id,
                                         quote=quote, observed_ts_ns=public_anchor[1], observed_mono_ns=public_anchor[0])

    @property
    def child_intent_sink(self):
        """Writer the Store hands to TL execution algorithms: one ``order_intent`` per released child."""
        return self

    def before_submit(self, child, primary, *, seq, offset_ns):
        """``order_intent`` of an algorithm-released child, written BEFORE it reaches the risk engine.

        The release is timer driven, so there is no strategy decision entry: the record keeps the SDK submit
        clock as its origin and inherits the parent's ``trace_id`` through ``bind_order``.
        """
        anchor = self._observe(lambda: (self._event_monotonic_ns(), self._wall_ns()))
        public_anchor = self._observe(lambda: (self._event_monotonic_ns(), self._wall_ns()))
        request = self._intent_request(child, anchor)
        if request is None or not public_anchor:
            return
        parent_cid = str(primary.client_order_id)
        trace = self.logger._order_traces.get(parent_cid)
        if trace is not None:
            self.logger.bind_order(child.client_order_id, trace)
            request['trace_id'] = trace
        self.logger.register_instrument(self._instrument_metadata(child))
        dispatch = dict(nautilus_api_entry_mono_ns=public_anchor[0], nautilus_api_entry_utc_ns=public_anchor[1])
        self.logger.log_order_intent(
            request, dispatch=dispatch,
            details=dict(exec_spawn_id=parent_cid, exec_algorithm_id=str(child.exec_algorithm_id),
                         spawn_seq=int(seq), planned_offset_ns=int(offset_ns)),
            observed_ts_ns=public_anchor[1], observed_mono_ns=public_anchor[0])

    def _before_native_submission(self,order,position_id=None,client_id=None,params=None):
        """Executor preflight; exceptions block dispatch and are never observer-isolated."""

    def submit_order(self, order, position_id=None, client_id=None, params=None):
        self._before_native_submission(order,position_id,client_id,params)
        anchor = self._observe(lambda: (self._event_monotonic_ns(), self._wall_ns()))
        public_anchor = self._observe(lambda: (self._event_monotonic_ns(), self._wall_ns()))
        self._observe(self._write_intent, order, anchor, public_anchor)
        try:
            result = super().submit_order(order, position_id=position_id, client_id=client_id, params=params)
        except Exception as exc:
            self._observe(self.logger.record, 'exception', {'operation': 'submit_order', 'exception_type': type(exc).__name__,
                                                          'client_order_id': str(order.client_order_id)})
            raise
        return result

    def submit_order_list(self, order_list, position_id=None, client_id=None, params=None):
        for order in order_list:self._before_native_submission(order,position_id,client_id,params)
        anchor = self._observe(lambda: (self._event_monotonic_ns(), self._wall_ns()))
        public_anchor = self._observe(lambda: (self._event_monotonic_ns(), self._wall_ns()))
        for order in order_list:
            self._observe(self._write_intent, order, anchor, public_anchor)
        try:
            result = super().submit_order_list(order_list, position_id=position_id, client_id=client_id, params=params)
        except Exception as exc:
            self._observe(self.logger.record, 'exception', {'operation': 'submit_order_list', 'exception_type': type(exc).__name__,
                                                          'client_order_ids': [str(o.client_order_id) for o in order_list]})
            raise
        return result

    def _submit_touch_reference(self, order):
        """The order's reference price when the strategy bound none: the touch it would hit at submit (buy at the ask, sell
        at the bid) from the node cache's latest quote, stamped with the quote's own event time. None when the cache has
        no quote or the instrument facts are incomplete: nothing is written, nothing guessed."""
        cache = self._monitor_cache
        quote = None if cache is None else cache.quote(order.instrument_id)
        side = str(order.side)
        meta = self._instrument_metadata(order) or {}
        if quote is None or side not in ('BUY', 'SELL') or not meta.get('quote_currency') or not meta.get('quantity_unit'):
            return None
        price = str(quote.ask_price if side == 'BUY' else quote.bid_price)
        return dict(instrument_id=str(order.instrument_id), side=side, price=price, price_currency=meta['quote_currency'],
                    quantity_unit=meta['quantity_unit'], source_ts_ns=int(quote.ts_event),
                    source_reference='strategy_consumed_quote_at_submit')

    def _instrument_metadata(self, event):
        instrument_id = getattr(event, 'instrument_id', None)
        if self._monitor_cache is None or instrument_id is None:
            return None
        instrument = self._monitor_cache.instrument(instrument_id)
        if instrument is None:
            return None
        # These are public instrument facts, not inferred trading units. The
        # server still validates its registered source/instrument profile.
        facts = dict(public_fields(instrument, ('id', 'base_currency', 'quote_currency', 'settlement_currency',
            'price_precision', 'size_precision', 'price_increment', 'size_increment',
            'multiplier', 'is_inverse', 'asset_class', 'instrument_class')),
            public_type=type(instrument).__name__)
        from .log.declared import quantity_unit as unit_of
        unit = unit_of(facts['public_type'], facts.get('base_currency'), facts.get('quote_currency'))
        if unit is not None:
            facts['quantity_unit'] = unit
        return facts

    def _event_monotonic_ns(self):
        return monotonic_ns()

    def _seed_fill_baselines(self):
        """Positions that already exist when the node starts (rebuilt from the broker at start-up) get the cache's current
        cumulative ``realized_pnl`` as the baseline of their fill details: the first fill after a restart is a change of that
        value, not of an unknown one (which made its realized PnL ``unknown``)."""
        cache = self._monitor_cache
        if cache is None:
            return
        deriver = self._fill_deriver()
        for position in cache.positions_open():
            realized = position.realized_pnl
            if realized is not None:
                deriver.seed(str(position.id), (Decimal(str(realized.as_decimal())), str(realized.currency)))

    def _fill_deriver(self):
        from .fill_detail import FillDetailDeriver
        if self._fill_details is None:
            self._fill_details = FillDetailDeriver()
        return self._fill_details

    def _derive_fill_detail(self, name, event):
        """``fill_detail`` of every fill from the standard events (commission of ``OrderFilled``, cumulative
        ``realized_pnl`` of the position event), whatever the adapter."""
        def money(value):
            return None if value is None else (Decimal(str(value.as_decimal())), str(value.currency))
        deriver = self._fill_deriver()
        if name == 'on_order_filled':
            detail = deriver.on_fill(
                trade_id=str(event.trade_id), client_order_id=str(event.client_order_id),
                instrument_id=str(event.instrument_id),
                position_id=None if event.position_id is None else str(event.position_id),
                side=str(event.order_side), commission=money(event.commission), reconciliation=event.reconciliation)
        else:
            detail = deriver.on_position(name[len('on_position_'):], position_id=str(event.position_id),
                                         position_side=str(event.side), realized=money(event.realized_pnl))
        if detail is not None and detail['trade_id'] in self.__dict__.get('_unlogged_fills', ()):
            self._unlogged_fills.discard(detail['trade_id'])
            detail = None
        if detail is not None:
            self.logger.log_fill_detail(**detail)

    UNRECOGNISED_FILL_REPORT_NS = 60 * 1_000_000_000

    def _note_unrecognised_fill(self, event, *, flush=False):
        """One run event per minute for the real broker fills this log did not recognise (a restart can bring back a whole day
        of executions): the first at once, the rest counted and reported together with their count and sample trade ids."""
        pending = self.__dict__.setdefault('_unrecognised', dict(count=0, trades=[], last_ns=None))
        if event is not None:
            pending['count'] += 1
            if len(pending['trades']) < 5:
                pending['trades'].append(f'{event.instrument_id} {event.trade_id}')
        now = self._wall_ns()
        due = pending['last_ns'] is None or now - pending['last_ns'] >= self.UNRECOGNISED_FILL_REPORT_NS
        if not pending['count'] or not (due or flush):
            return
        self.logger.record('exception', dict(
            operation='reconciled_fill_not_logged', exception_type='UNRECOGNISED_BROKER_FILL', fills=pending['count'],
            sample=pending['trades'],
            reason='券商返回了本日志不认识的订单的成交，未写成交记录，请人工核对 / '
                   'Broker fills of unknown orders were not logged; check them by hand'))
        pending.update(count=0, trades=[], last_ns=now)

    BROKER_FILL_RETRIES = 3  # account periods the broker's position may lag its fill before the fill is only reported

    def _record_broker_fills(self, *, periodic=False):
        """Fills Nautilus books to the EXTERNAL actor, so the strategy gets no fill callback: the broker's own (stop-out, a
        manual or server-side close, also while running) and, after a restart, fills of orders this strategy sent. They are
        read from the node cache; the log itself says which are this strategy's:

        - an order the log sent (client or venue order id): its own fill;
        - a position id the log still holds, the fill reducing it by no more than it holds;
        - netting (no position of its own): reducing fills of an instrument the log holds which, counted in, leave the log's
          quantity equal to the broker's (every open position of the instrument). The broker's position may arrive later,
          so a disagreement is looked at again for a few account periods.

        Anything else only raises the unrecognised-fill run event. Read-only: no orders, no strategy state."""
        cache = self._monitor_cache
        if cache is None:
            return
        from nautilus_trader.model import StrategyId
        settings = self.logger.settings
        account = settings.framework_account_id or settings.account_id
        done = self.__dict__.setdefault('_broker_seen', set())  # trades already recorded or reported: looked at once
        fills = []
        for order in cache.orders(strategy_id=StrategyId('EXTERNAL')):
            for event in order.events():
                if (type(event).__name__ == 'OrderFilled' and str(event.account_id) == account
                        and not str(event.venue_order_id).startswith('S-')  # made up by reconciliation: never a trade
                        and event.ts_event >= self.logger.broker_fill_floor_ns
                        and str(event.trade_id) not in done):
                    if self.logger.has_execution(event.instrument_id, event.trade_id) or self.logger.stale_fill(event):
                        done.add(str(event.trade_id))
                    else:
                        fills.append(event)
        netted = {}
        for event in sorted(fills, key=lambda e: e.ts_event):
            if self.logger.owns_order(event.client_order_id, event.venue_order_id):
                self._write_broker_fill(event, origin=None)
            elif event.position_id is None or str(event.position_id).endswith('-EXTERNAL'):
                netted.setdefault(str(event.instrument_id), []).append(event)
            else:
                held = self.logger.held_position(event.position_id)
                if held is not None and self._reduces(event, held[0]):
                    self._write_broker_fill(event)
                else:  # a position this log does not hold, or an addition: not ours to claim
                    done.add(str(event.trade_id))
                    self._note_unrecognised_fill(event)
        retries = self.__dict__.setdefault('_broker_retries', {})
        for instrument, events in netted.items():
            own, left, matched = self.logger.net_quantity(instrument), None, []
            left = abs(own)
            for event in events:
                if self._reduces(event, own) and Decimal(str(event.last_qty)) <= left:
                    matched.append(event)
                    left -= Decimal(str(event.last_qty))
                else:
                    done.add(str(event.trade_id))
                    self._note_unrecognised_fill(event)
            if not matched:
                continue
            broker = sum((self._signed(p.entry, p.quantity) for p in cache.positions_open(instrument_id=matched[0].instrument_id)
                          if str(p.account_id) == account), Decimal(0))
            if own + sum((self._signed(e.order_side, e.last_qty) for e in matched), Decimal(0)) == broker:
                for event in matched:
                    self._write_broker_fill(event)
                continue
            for event in matched:
                trade = str(event.trade_id)
                retries[trade] = retries.get(trade, 0) + bool(periodic)
                if retries[trade] >= self.BROKER_FILL_RETRIES:
                    done.add(trade)
                    self._note_unrecognised_fill(event)

    @staticmethod
    def _signed(side, quantity):
        return (-1 if str(side).endswith('SELL') else 1) * Decimal(str(quantity))

    def _reduces(self, event, held):
        change = self._signed(event.order_side, event.last_qty)
        return bool(held) and (change > 0) != (held > 0) and abs(change) <= abs(held)

    def _write_broker_fill(self, event, *, origin='broker'):
        """``order_filled`` and its ``fill_detail``. The realized result is stated only where the log itself holds the position
        the fill reduced (its average entry price); a netting account's is unknown."""
        held = None if event.position_id is None else self.logger.held_position(event.position_id)
        reduces = self._reduces(event, self.logger.net_quantity(event.instrument_id))
        if held is not None:
            reduces = self._reduces(event, held[0])
        self.logger.record_event('order_filled', event, observed_ts_ns=self._wall_ns(), origin=origin, adopt=origin is None)
        self._broker_seen.add(str(event.trade_id))
        commission = event.commission
        realized = dict(status='unknown' if reduces else 'not_applicable', position_effect='CLOSE' if reduces else 'OPEN')
        if commission is not None:
            fee = Decimal(str(commission.as_decimal()))
            realized.update(fee_gross_paid=format(max(fee, Decimal(0)), 'f'), fee_gross_rebate=format(max(-fee, Decimal(0)), 'f'))
        instrument = self._monitor_cache.instrument(event.instrument_id)
        if held is not None and reduces and instrument is not None and not instrument.is_inverse:
            # (close price - the average entry price) x quantity x contract multiplier, rounded once to the currency
            currency = str(instrument.quote_currency)
            if commission is None or str(commission.currency) == currency:
                move = (Decimal(str(event.last_px)) - held[1]) * (1 if held[0] > 0 else -1)
                gross = (move * Decimal(str(event.last_qty)) * Decimal(str(instrument.multiplier))).quantize(
                    Decimal(1).scaleb(-instrument.quote_currency.precision)) + 0
                amount = gross - (Decimal(0) if commission is None else Decimal(str(commission.as_decimal())))
                realized.update(status='complete', amount=format(amount, 'f'), ccy=currency,
                                gross_realized_pnl=format(gross, 'f'))
        self.logger.log_fill_detail(trade_id=str(event.trade_id), client_order_id=str(event.client_order_id),
                                    instrument_id=str(event.instrument_id), realized=realized)

    def _capture_event(self, callback, event):
        if callback == 'on_order_filled':
            decision = self.logger.reconciled_fill_decision(event)
            if decision != 'keep':
                # Reconciliation made this fill up, or replays one already recorded: no trade record, no fill_detail.
                self.__dict__.setdefault('_unlogged_fills', set()).add(str(event.trade_id))
                if decision == 'stale':
                    logging.getLogger(__name__).warning('fill %s reported again after its record aged out: not recorded',
                                                        event.trade_id)
                if decision == 'unrecognised':
                    self._observe(self._note_unrecognised_fill, event)
                return
        # Capture the first public callback boundary before metadata/log work.
        monotonic, observed = self._event_monotonic_ns(), self._wall_ns()
        self._monitor_callback_observation = dict(observed_ts_ns=observed, observed_mono_ns=monotonic)
        self._observe(self.logger.record_event, callback[3:], event,
                      observed_ts_ns=observed, observed_mono_ns=monotonic)


def _callback_entry(name):
    def entry(self, *args):
        previous = self._monitor_callback_observation
        market_token = self._monitor_market_context.set(None)
        if name in _CONCRETE_EVENTS:
            self._observe(self._capture_event, name, args[0])
        if name in _FILL_DETAIL_EVENTS:
            self._observe(self._derive_fill_detail, name, args[0])
        if name.startswith('on_position_'):
            self._observe(self._record_broker_fills)
        hook = 'on_strategy_fill' if name == 'on_order_filled' else 'on_strategy_' + name[3:]
        try:
            return self._business(hook, *args)
        finally:
            self._monitor_market_context.reset(market_token)
            if name in _CONCRETE_EVENTS:
                self._monitor_callback_observation = previous
    entry.__name__ = name
    entry.__doc__ = 'Owned framework entry; business hook is on_strategy_' + name[3:]
    return entry


# Include every public concrete event in the installed official release. Aggregate
# callbacks dispatch business hooks only, so concrete + aggregate never double log.
for _name in sorted(_CALLBACKS):
    if _name not in TradeLogStrategy.__dict__:
        setattr(TradeLogStrategy, _name, _callback_entry(_name))
