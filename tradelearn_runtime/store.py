"""Unified, inert, per-account NA assembly; execution stays in the existing native host.

The Store model is inspired by Backtrader's public API. No Backtrader source,
metaclasses or singleton implementation are used here.
"""
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import asyncio
import json
import logging

from .execution import create_execution_host  # validates optional dependency/version
from .broker import NautilusBroker
from leafquant_monitor.log.declared import RUN_KEYS as REGISTRY_KEYS
from leafquant_monitor.log.root import DEFAULT_STATE_DIR


# Nautilus keeps every closed order, closed position and account event in memory until told otherwise (its own suggested
# start: every 15 minutes, closed for 60). One value for every strategy; an explicit value of the node config wins.
CACHE_PURGE = dict(
    purge_closed_orders_interval_mins=15, purge_closed_orders_buffer_mins=60,
    purge_closed_positions_interval_mins=15, purge_closed_positions_buffer_mins=60,
    purge_account_events_interval_mins=15, purge_account_events_lookback_mins=60,
)


def with_cache_purge(config):
    """``config`` (LiveExecutionEngineConfig) with the unset cache purge settings filled in."""
    names = [name for name in dir(config) if not name.startswith('_') and not callable(getattr(config, name))]
    values = {name: getattr(config, name) for name in names}
    values.update({name: value for name, value in CACHE_PURGE.items() if values.get(name) is None})
    return type(config)(**values)


def _reject_old_adapter_names(adapter, given):
    """Old simple-adapter names fail here with the new spelling, before the adapter package loads."""
    renamed = {'practice': 'demo', 'testnet': 'demo', 'sandbox': 'demo'}
    for name in given:
        if name in renamed:
            raise ValueError(
                f'{adapter} 的参数 {name} 已改名为 demo：模拟环境写 demo=True，实盘写 demo=False')
    if adapter == 'ctrader':
        wanted = ('{"client_id": ..., "client_secret": ..., '
                  '"access_token": ..., "refresh_token": ...}')
        for name in ('client_id', 'client_secret', 'access_token', 'refresh_token'):
            if name in given:
                raise ValueError(f'ctrader 的 {name} 写在 credentials 里：credentials={wanted}')
    if adapter == 'mt5':
        if 'server' in given:
            raise ValueError('mt5 不接受参数 server；服务器名由网关 hello 回报 account_server')
        for name in ('token', 'data_token', 'trade_token'):
            if name in given:
                raise ValueError(
                    f'mt5 的 {name} 写在 credentials 里：credentials={{"data_token": ..., "trade_token": ...}}')


class _Disconnected:
    def __getattr__(self, name):
        raise RuntimeError('NautilusStore is not started')


@contextmanager
def _signals_seen():
    """The stop signals this process receives while the node runs (SIGTERM: docker stop, host restart; SIGINT: Ctrl-C).
    Only existing Python handlers are observed, and still called: a signal left at its default keeps killing the process."""
    import signal
    import threading
    seen, installed = [], []
    if threading.current_thread() is threading.main_thread():
        for name in ('SIGINT', 'SIGTERM', 'SIGHUP', 'SIGBREAK'):
            number = getattr(signal, name, None)
            previous = None if number is None else signal.getsignal(number)
            if not callable(previous):
                continue

            def observe(received, frame, previous=previous):
                seen.append(received)
                previous(received, frame)
            signal.signal(number, observe)
            installed.append((number, previous, observe))
    try:
        yield seen
    finally:
        for number, previous, observe in installed:
            if signal.getsignal(number) is observe:
                signal.signal(number, previous)


@dataclass(eq=False)
class _Subscription:
    _store: object
    bar_type: object
    _name: str
    is_live: bool = True
    _view_options: object = None

    def __post_init__(self):
        from tradelearn.backtest.parameters import Params
        from ._data_period import bar_period
        metadata = bar_period(self.bar_type)
        from .bar_views import feed_context
        self._view_context = feed_context({**metadata, **(self._view_options or {})})
        self.p = self.params = Params(self._view_context.p.asdict())
        self._tz = self._view_context._tz
        self._calendar = self._view_context._calendar
        self._declared_calendar = self._calendar
        self._timeframe = self.p.timeframe
        self._compression = self.p.compression

    def _getnexteos(self):
        from datetime import datetime
        source = getattr(self, '_eos_source', None)
        if source is not None:
            return source._getnexteos()
        feed = getattr(self, '_runtime_feed', None)
        return ((datetime.min,0.) if feed is None or not len(feed) else
                self._view_context._session_end_at(feed.datetime[0]))


@dataclass(frozen=True)
class _ClosedHost:
    """Python-only diagnostics retained after the owner-thread native disposal."""
    frontend: object
    logger: object = None


def _platform_id(class_name):
    """The platform strategy ID of a class: its name; ``S-<8 hex of the name>`` when it is not ASCII."""
    return class_name if class_name.isascii() else 'S-' + sha256(class_name.encode()).hexdigest()[:8]


# The StrategyConfig settings kept when the ID is filled in from the class name.
_STRATEGY_OPTIONS = ('external_order_instrument_ids', 'log_commands', 'log_events', 'log_rejected_due_post_only_as_warning',
                     'manage_contingent_orders', 'manage_gtd_expiry', 'manage_stop', 'market_exit_interval_ms',
                     'market_exit_max_attempts', 'market_exit_reduce_only', 'market_exit_time_in_force', 'oms_type',
                     'order_id_tag', 'use_hyphens_in_client_order_ids', 'use_uuid_client_order_ids')

_OFFICIAL_BUILTINS = ('ibkr', 'binance', 'bybit', 'okx')    # their factories are the official ones, checked as such


class NautilusStore:
    """One native Store for official factories and explicitly selected installed adapters.

    Construction/getdata/getbroker never build or connect a node. Native adapter
    parameters remain owned by NA; unknown Store/feed arguments raise TypeError.
    Each Store is single use. A new instance reopens the same durable identity.
    """

    _tradelearn_store_adapter_api = 2
    _tradelearn_store_interface = 1
    _strategy_id_lock_dir = None
    _tradelearn_default_strategy_id = True  # an adapter may pass a StrategyConfig without strategy_id

    @classmethod
    def register_adapter(cls, name, factory):
        """Explicitly trust an inert config -> versioned assembly factory."""
        from tradelearn_runtime._adapters import register
        register(name, factory)

    def __init__(self, config=None, *, adapter=None, data_factories=None,
                 exec_factories=None, strategy_config=None,
                 state_dir=None, account_provider=None, buffer_capacity=512, logging=None,
                 routed_execution=None, **adapter_parameters):
        if type(buffer_capacity) is not int or buffer_capacity < 2:
            raise ValueError("buffer_capacity must be an integer at least two")
        self.buffer_capacity = buffer_capacity
        from .diagnostics import diagnostic_config
        diagnostic_config(logging)  # Validate without I/O or global logger changes.
        self._diagnostic_logging = logging
        if adapter_parameters and adapter is None:
            raise TypeError('unknown native Store parameters; select an adapter for simple configuration')
        if adapter_parameters and config is not None:
            raise ValueError("simple adapter parameters and native config are mutually exclusive")
        self._close_adapter = None
        self._status_fields = None
        self._feed_compiler = None
        self._driver = None
        self._feed_validator = None
        self._prepare_feeds = None
        account_id = None
        independent = adapter is not None
        if independent:
            if (data_factories is not None or exec_factories is not None
                    or strategy_config is not None or state_dir is not None
                    or account_provider is not None or routed_execution is not None):
                raise ValueError('independent adapter config owns native assembly parameters')
            from tradelearn_runtime._adapters import resolve
            _reject_old_adapter_names(adapter, adapter_parameters)
            binding = resolve(adapter)(config, **adapter_parameters)
            if not isinstance(binding, dict) or binding.get('api_version') != 2:
                raise TypeError('adapter assembly API 2 mapping required')
            if 'driver' in binding:
                self._configure_driver(binding)
                return
            allowed = {'api_version', 'config', 'data_factories', 'exec_factories',
                       'account_id', 'strategy_config', 'state_dir', 'account_provider', 'status_fields',
                       'validate_feed', 'compile_feed', 'close_adapter', 'prepare'}
            if set(binding) - allowed:
                raise ValueError('unknown independent adapter assembly fields')
            config = binding.get('config')
            data_factories, exec_factories = binding.get('data_factories'), binding.get('exec_factories')
            account_id = binding.get('account_id')
            strategy_config = binding.get('strategy_config')
            state_dir = binding.get('state_dir')
            account_provider = binding.get('account_provider')
            self._status_fields = binding.get('status_fields')
            # An adapter whose official configs need the subscribed instruments rebuilds them at start.
            self._prepare_feeds = binding.get('prepare')
            self._close_adapter = binding.get('close_adapter')
            if self._close_adapter is not None and not callable(self._close_adapter):
                raise TypeError('adapter cleanup must be callable')
            self._feed_compiler = binding.get('compile_feed')
            if self._feed_compiler is not None and not callable(self._feed_compiler):
                raise TypeError('adapter feed compiler must be callable')
            self._feed_validator = binding.get('validate_feed')
            if self._feed_validator is not None and not callable(self._feed_validator):
                raise TypeError('adapter feed validator must be callable')
        self._configure_native(config, data_factories=data_factories,
            exec_factories=exec_factories, strategy_config=strategy_config,
            state_dir=state_dir or DEFAULT_STATE_DIR, account_provider=account_provider,
            account_id=account_id, independent=independent and adapter not in _OFFICIAL_BUILTINS,
            routed_execution=routed_execution)

    def _configure_native(self, config, *, data_factories, exec_factories,
                          strategy_config, state_dir, account_provider,
                          account_id, independent, routed_execution):
        from nautilus_trader.live import LiveNodeConfig, RoutingConfig
        from nautilus_trader.config import StrategyConfig
        from nautilus_trader.model import StrategyId
        if not isinstance(config, LiveNodeConfig):
            raise TypeError('official LiveNodeConfig required')
        execution_clients = config.exec_clients
        if routed_execution is not None:
            if execution_clients:
                raise ValueError('routed_execution owns the execution client registration')
            name, client_config, routing = routed_execution
            if not isinstance(routing, RoutingConfig):
                raise TypeError('official RoutingConfig required')
            execution_clients = {name: client_config}
        if len(execution_clients) != 1:
            raise ValueError('one native execution account per Store required')
        execution = next(iter(execution_clients.values()))
        configured_account = getattr(execution, 'account_id', None)
        if configured_account is not None:
            if account_id is not None and str(account_id) != str(configured_account):
                raise ValueError('adapter account differs from native execution config')
            account_id = configured_account
        if account_id is None:
            raise ValueError('native execution config or adapter must supply account_id')
        from nautilus_trader.model import AccountId
        account_id = AccountId(str(account_id))
        if not config.data_clients:
            raise ValueError('native data client configuration required')
        if set(data_factories) != set(config.data_clients) or set(exec_factories) != set(execution_clients):
            raise ValueError('native factory keys must match client configuration keys')
        if not independent:
            self._validate_official_factories(data_factories, exec_factories)
        else:
            self._validate_factory_types(data_factories, exec_factories)
        if strategy_config is not None and not isinstance(strategy_config, StrategyConfig):
            raise TypeError('official StrategyConfig required')
        self.config = config
        self.strategy_config = strategy_config
        self.account_id = str(account_id)
        self.data_factories = dict(data_factories)
        self.exec_factories = dict(exec_factories)
        self._routed_execution = routed_execution
        if account_provider == 'native':
            from .account_state import NativeAccountProvider
            account_provider = NativeAccountProvider(account_id, source=self._descriptor_source())
        if account_provider is not None and not callable(account_provider):
            raise TypeError('account_provider must be callable')
        self.account_provider = account_provider
        self._state_root = Path(state_dir).resolve()
        self._trader_id = str(config.trader_id)
        # Without a strategy ID (no StrategyConfig, or one that only sets order behaviour such as oms_type) the ID is the
        # strategy class name, resolved when run() sees the class; until then a placeholder keeps the account-isolated
        # state path available.
        self._default_identity = strategy_config is None or strategy_config.strategy_id is None
        self._identity_options = {}
        if self._default_identity and strategy_config is not None:
            self._identity_options = {name: value for name in _STRATEGY_OPTIONS
                                      if (value := getattr(strategy_config, name)) is not None}
        self._set_identity(StrategyConfig(strategy_id=StrategyId('PENDING-001'), **self._identity_options)
                           if self._default_identity else strategy_config)
        self._broker = NautilusBroker(_Disconnected())
        self._broker._store = self
        self._feeds = []
        self._notifications = deque()
        self._used = False
        self._handle = self._host = self._engine = None
        self._remote_monitor = None
        self._local_monitor = False
        self._monitor_error = None

    def _set_identity(self, strategy_config):
        self.strategy_config = strategy_config
        self.intent_identity = json.dumps([self._trader_id, self.account_id,
                                           str(strategy_config.strategy_id)], separators=(',', ':'))
        self.state_path = self._state_root / sha256(self.intent_identity.encode()).hexdigest()

    def _resolve_default_identity(self, engine):
        """No StrategyConfig given: the strategy ID is the strategy class name (deterministic, readable). Nautilus and
        the platform take ASCII IDs only, so a class named in another script gets ``S-<8 hex of the name>`` (the same on
        every start and machine) and keeps its name as the display name unless one is declared."""
        from .components import strategy_spec
        if not getattr(self, '_default_identity', False):
            # A StrategyConfig with its own framework ID (e.g. NAME-001): the platform ID is still the class name.
            self._default_strategy_id = _platform_id(strategy_spec(engine)[0].__name__)
            return
        from nautilus_trader.config import StrategyConfig
        from nautilus_trader.model import StrategyId
        strategy_cls = strategy_spec(engine)[0]
        name = strategy_cls.__name__
        if not name.isascii():
            self.__dict__.setdefault('_monitor_declaration', {}).setdefault('display_name', name)
        name = _platform_id(name)
        # The framework ID needs an order tag; the platform strategy ID (declared or default) is the bare class name.
        self._set_identity(StrategyConfig(strategy_id=StrategyId(f'{name}-001'), **self._identity_options))
        self._default_strategy_id = name

    def _declared_calendar_id(self, engine):
        """The exchange calendar of the run, as Backtrader declares it: ``cerebro.addcalendar()`` or the data feeds'
        ``calendar``. Two different ones are an error, never a silent choice."""
        names = {name for name in (getattr(engine, '_calendar_name', None),
                                   *(getattr(getattr(data, '_view_context', data), '_calendar_name', None)
                                     for data in engine.datas)) if name}
        if not names:
            return None
        if len(names) > 1:
            raise ValueError(f'one exchange calendar per run, got {sorted(names)}: make cerebro.addcalendar() and the '
                             'data feeds agree / cerebro.addcalendar() 与数据源的交易所日历要一致')
        import exchange_calendars
        name, = names
        exchange_calendars.get_calendar(name)   # unknown ID: fail at start
        return name

    def _declare_registered_identity(self, strategy_id):
        """Internal, for the two deployed strategies whose platform ID predates automatic IDs (see the strategy-log
        guide, maintainers' note). Not part of the public interface."""
        self._registered_strategy_id = strategy_id

    def _claim_default_strategy_id(self):
        """Two live runs of one class on one account would write one strategy's log twice: refuse the second at start.
        Other accounts are free: the platform tells strategies apart by customer and account."""
        try:
            import fcntl
        except ImportError:  # no advisory locks on this platform; the platform's registration still rejects a duplicate
            return
        import os
        import tempfile
        # Per machine, outside every state dir (tests set the class attribute to isolate it).
        directory = Path(self._strategy_id_lock_dir or Path(tempfile.gettempdir()) / 'tradelearn-strategy-ids')
        directory.mkdir(parents=True, exist_ok=True)
        account = sha256(self.account_id.encode()).hexdigest()[:8]
        handle = open(directory / f'{self._default_strategy_id}.{account}.lock', 'w')
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            handle.close()
            raise ValueError(
                f'a strategy class named like this one is already running on account {self.account_id} on this machine '
                f'(strategy ID {self._default_strategy_id!r}): give the second strategy a different class name / '
                '同一账户里同名策略类已在运行，请给第二个策略改一个不同的类名') from None
        self._strategy_id_lock = handle  # held for the run

    @staticmethod
    def _validate_factory_types(data_factories, exec_factories):
        from nautilus_trader.live.clients import DataClientFactory, ExecutionClientFactory
        for factories, expected in ((data_factories, DataClientFactory),
                                    (exec_factories, ExecutionClientFactory)):
            if any(not isinstance(factory, expected) for factory in factories.values()):
                raise TypeError('installed adapter must supply native factory instances')

    @staticmethod
    def _validate_official_factories(data_factories, exec_factories):
        from importlib.resources import files
        inventory = json.loads(files('tradelearn_runtime').joinpath('official_adapters.json').read_text())
        for kind, factories in (('data_factory', data_factories), ('execution_factory', exec_factories)):
            allowed = {entry['package'] for entry in inventory['adapters'] if entry[kind]}
            for factory in factories.values():
                module_name = type(factory).__module__
                module = module_name.split('.')
                if len(module) < 3 or module[:2] != ['nautilus_trader', 'adapters'] or module[2] not in allowed:
                    raise ValueError('official adapter factory or explicitly selected installed adapter required')
                import importlib
                public_module = importlib.import_module(module_name)
                if getattr(public_module, type(factory).__name__, None) is not type(factory):
                    raise ValueError('official adapter factory type identity mismatch')

    def _configure_driver(self, binding):
        allowed = {'api_version', 'driver', 'account_id', 'trader_id', 'strategy_id', 'state_dir'}
        if set(binding) != allowed:
            raise ValueError('exact driver identity and assembly fields required')
        driver = binding['driver']
        required = ('getdata', 'validate', 'run', 'runtime')
        if not all(callable(getattr(driver, name, None)) for name in required):
            raise TypeError('incomplete native driver contract')
        if not isinstance(getattr(driver, 'broker', None), NautilusBroker):
            raise TypeError('driver must use the existing NautilusBroker')
        from nautilus_trader.model import AccountId, TraderId, StrategyId
        if any(binding[k] is None or not str(binding[k]) for k in ('account_id', 'trader_id', 'strategy_id')):
            raise ValueError('explicit driver account/trader/strategy identity required')
        self.account_id = str(AccountId(str(binding['account_id'])))
        identity = [str(TraderId(str(binding['trader_id']))), self.account_id,
                    str(StrategyId(str(binding['strategy_id'])))]
        self.intent_identity = json.dumps(identity, separators=(',', ':'))
        self.state_path = Path(binding['state_dir']).resolve() / sha256(self.intent_identity.encode()).hexdigest()
        self._driver = driver
        self._broker = driver.broker
        self._broker._store = self
        self._feeds = []
        self._notifications = deque()
        self._used = False
        self._handle = self._host = self._engine = None
        self._remote_monitor = self._monitor_binding = None
        self._local_monitor = False
        self._monitor_error = None

    @property
    def strategy_spec(self):
        return getattr(self,'_compiled_strategy_spec',None) or self._engine.strats[0]

    @property
    def remote_monitor_requested(self):
        return self._remote_monitor is not None

    def resolve_monitor(self):
        if self._driver is None:
            raise RuntimeError('native host binds its monitoring context')
        if self._monitor_binding is None:
            if self._remote_monitor is None:
                raise ValueError('explicit SQS monitor settings required')
            settings = getattr(self._driver, 'monitor_settings', None)
            if not callable(settings):
                raise ValueError('driver has no monitoring context provider')
            self._monitor_binding = self._remote_monitor.bind(settings())
        return self._monitor_binding

    def bind_native(self, node, host):
        if self._host is not None:
            raise RuntimeError('Store already owns a native host')
        self._host = host
        self._handle = node.handle()

    def prepare_runtime(self, runtime):
        return self._prepare_runtime(runtime)

    def getbroker(self):
        return self._broker

    def getdata(self, bar_type=None, *, name=None, **parameters):
        from nautilus_trader.model import BarType
        if self._used:
            raise RuntimeError('cannot add subscriptions after Store start')
        if self._driver is not None:
            if bar_type is not None:
                raise TypeError('this driver requires its declared keyword-only feed parameters')
            if name is not None:
                parameters['name'] = name
            feed = self._driver.getdata(self, **parameters)
            if getattr(feed, '_store', None) is not self or not getattr(feed, 'is_live', False):
                raise ValueError('driver returned a foreign or non-live feed')
            if feed not in self._feeds:
                self._feeds.append(feed)
            return feed
        view_options = {name:parameters.pop(name) for name in
                        ('tz','sessionstart','sessionend','calendar') if name in parameters}
        if parameters:
            if bar_type is not None:
                raise ValueError('simple and native feed parameters are mutually exclusive')
            if self._feed_compiler is None:
                raise TypeError('this adapter requires native BarType configuration')
            bar_type = self._feed_compiler(**parameters)
        if isinstance(bar_type, str):
            bar_type = BarType.from_str(bar_type)
        if not isinstance(bar_type, BarType):
            raise TypeError('official BarType or its string representation required')
        if self._feed_validator is not None:
            self._feed_validator(bar_type)
        if any(feed.bar_type.instrument_id == bar_type.instrument_id for feed in self._feeds):
            raise ValueError('one bar subscription per instrument supported by the current bridge')
        name = str(bar_type.instrument_id) if name is None else name
        if not isinstance(name, str) or not name or any(feed._name == name for feed in self._feeds):
            raise ValueError('unique nonempty feed name required')
        feed = _Subscription(self, bar_type, name, _view_options=view_options)
        self._feeds.append(feed)
        return feed

    def subscribe_quotes(self, instrument_id):
        """Also subscribe QuoteTick for an instrument; read it with ``broker.getquote(data_or_instrument_id)``.
        Pricing logic stays in the strategy; this only makes bid/ask available."""
        from nautilus_trader.model import InstrumentId
        if self._used:
            raise RuntimeError('cannot add subscriptions after Store start')
        if isinstance(instrument_id, str):
            instrument_id = InstrumentId.from_str(instrument_id)
        quotes = self.__dict__.setdefault('_quote_instruments', [])
        if instrument_id not in quotes:
            quotes.append(instrument_id)
        return instrument_id

    def get_notifications(self):
        result = []
        while self._notifications:
            result.append(self._notifications.popleft())
        return result

    def stop(self, reason=None):
        """Request native shutdown; run() owns the awaited drain and disposal. ``reason`` (e.g. the session window
        closed) is written to the trading log as the stop's lifecycle reason."""
        self._stop_requested = True
        if reason is not None:
            logger = getattr(getattr(self, '_host', None), 'logger', None)
            if logger is not None:
                try:
                    logger.log_lifecycle('stop', reason=str(reason)[:200])
                except Exception:
                    logging.getLogger(__name__).warning('stop reason could not be written to the trading log', exc_info=False)
        if self._handle is not None:
            self._handle.stop()

    def _record_finished(self):
        """``lifecycle`` stopped/finished: the program ended its own run. Never written for a signal or an error, so a
        reader may treat the silence after it as intended; without it, silence stays unexplained."""
        logger = getattr(getattr(self, '_host', None), 'logger', None)
        if logger is not None:
            try:
                logger.log_lifecycle('stopped', reason='finished')
            except Exception:
                logging.getLogger(__name__).warning('stop reason could not be written to the trading log', exc_info=False)

    def _record_stop(self, error):
        """The abnormal end of the run as one standard ``exception`` record (why it stopped / did not trade)."""
        if isinstance(error, (KeyboardInterrupt, GeneratorExit)):
            return
        from leafquant_monitor.run_events import record_run_event, record_stop
        logger = getattr(getattr(self, '_host', None), 'logger', None)
        if logger is not None:
            record_stop(logger, error)
        elif (not getattr(self, '_monitor_disabled', False) and not getattr(error, '_lq_stop_recorded', False)
              and not getattr(error, '_lq_no_stop_record', False)):
            # The run failed before its host (and logger) existed: the same log, opened just for this record.
            try:
                if record_run_event(self._monitor_settings(), 'run_failed', error):
                    error._lq_stop_recorded = True
            except Exception:
                logging.getLogger(__name__).warning('stop reason could not be written to the trading log', exc_info=False)

    def _validate(self, engine, run_kwargs):
        if self._used:
            raise RuntimeError('NautilusStore is single use; construct a new Store to restart')
        if run_kwargs:
            raise ValueError(f'unsupported native run parameters: {sorted(run_kwargs)}')
        if engine.broker is not self._broker or not engine.datas:
            raise ValueError('set this Store broker and add its feeds before run')
        if any(data not in self._feeds for data in engine.datas):
            raise ValueError('native Store cannot mix foreign feeds or polling drivers')
        names = [data._name for data in engine.datas]
        if len({id(data) for data in engine.datas}) != len(engine.datas):
            raise ValueError('duplicate native feed registration')
        if engine.mode == 'paper' or set(engine.kwargs) - {'buffer_capacity'}:
            raise ValueError('native Store cannot combine paper/polling/runtime options')
        if engine._dooptimize:
            raise ValueError('native Store cannot optimize strategies')
        from .components import strategy_spec,validate_components
        self._compiled_strategy_spec = strategy_spec(engine)
        validate_components(engine,account_provider=getattr(self,'account_provider',None))
        if engine.calendars and self._driver is not None:
            raise NotImplementedError('driver calendar scheduling requires its source lifecycle')
        if self._driver is None:
            for data in engine.datas:
                context = data._view_context
                context._calendar = (data._declared_calendar if getattr(data.p,'calendar',None) is not None
                                     else engine._tradingcal)
                data._calendar = context._calendar
        if engine.trade_on_close:
            raise ValueError('native execution cannot use backtest trade_on_close')
        if self._driver is not None:
            self._driver.validate(self, engine)

    def get_logging_config(self, *, directory='logs'):
        """Official native diagnostics config; adapter assembly may supply its directory."""
        from .diagnostics import diagnostic_config
        native = getattr(getattr(self, 'config', None), 'logging', None)
        return diagnostic_config(self._diagnostic_logging, native=native, directory=directory)

    def _node_builder(self, name):
        from nautilus_trader.live import LiveNodeBuilder, LiveRiskEngineConfig

        builder = LiveNodeBuilder.from_config(
            name, self.config, data_factories=self.data_factories, exec_factories=self.exec_factories,
        )
        builder = builder.with_exec_engine_config(with_cache_purge(self.config.exec_engine))
        if self._routed_execution is not None:
            name, client_config, routing = self._routed_execution
            builder.add_exec_client(name, self.exec_factories[name], client_config, routing=routing)
        limits = self._broker._risk_limits
        if self._engine is None:
            if limits.max_notional_per_order is not None:
                raise ValueError('setrisk max_notional_per_order requires bound strategy data')
            instruments = set()
        else:
            instruments = {data.bar_type.instrument_id for data in self._engine.datas}
        updates = limits.native_options(instruments)
        if not updates:
            return builder
        current = self.config.risk_engine
        if current.bypass:
            raise ValueError('setrisk requires active Nautilus pre-trade checks')
        if ('max_order_submit_rate' in updates and current.max_order_submit_rate != '100/00:00:01'
                and current.max_order_submit_rate != updates['max_order_submit_rate']):
            raise ValueError('setrisk max_order_rate conflicts with LiveRiskEngineConfig.max_order_submit_rate')
        if 'max_notional_per_order' in updates:
            for key, value in updates['max_notional_per_order'].items():
                if key in current.max_notional_per_order and str(current.max_notional_per_order[key]) != str(value):
                    raise ValueError(f'setrisk max_notional_per_order conflicts with LiveRiskEngineConfig for {key}')
        values = dict(
            bypass=False, max_order_submit_rate=current.max_order_submit_rate,
            max_order_modify_rate=current.max_order_modify_rate,
            max_notional_per_order=current.max_notional_per_order,
            full_position_exit_venues=current.full_position_exit_venues, debug=current.debug,
        )
        if 'max_notional_per_order' in updates:
            updates['max_notional_per_order'] = {
                **current.max_notional_per_order, **updates['max_notional_per_order'],
            }
        values.update(updates)
        return builder.with_risk_engine_config(LiveRiskEngineConfig(**values))

    def register_exec_algorithms(self, node):
        """Register TL's execution algorithms on an Idle official node, before its strategy and run.

        Nautilus keeps only a weak reference to the Python instance, so the Store holds it.
        """
        from .exec_algorithms import create_twap_algorithm
        algorithm = create_twap_algorithm(intent_sink=getattr(self._host, 'child_intent_sink', None))
        node.add_exec_algorithm(algorithm)
        self._host.bind_exec_algorithm(algorithm)
        self._exec_algorithms = (algorithm,)

    def _build_node(self):
        return self._node_builder('TradeLearn').with_logging(
            self.get_logging_config(directory=str(self.state_path / 'diagnostics')),
        ).build()

    def _prepare_runtime(self, runtime):
        from tradelearn.core.strategy_events import ObserverSpec
        from .components import native_sizer
        runtime.strategy.setsizer(native_sizer(self._engine))
        runtime.strategy.cerebro = self._engine
        for symbol, data in getattr(self, '_runtime_feed_bindings',
                                    [(data._name,data) for data in self._engine.datas]):
            feed = runtime.feeds[symbol]
            if getattr(data, '_view_context', None) is not None:
                data._runtime_feed = feed
                context = data._view_context
                feed._getnexteos = data._getnexteos
                feed._calendar = data._calendar
            recipe = getattr(data, '_live_bar_recipe', None)
            if recipe is not None and recipe['kind'] == 'replay':
                runtime.feeds[symbol]._live_replay = True
        runtime._component_after_start_callback=lambda:self._engine._install_timers(runtime)
        provider = getattr(self,'account_provider',None)
        if self._engine.analyzers or self._engine.observers or self._engine.timers or (self._engine.stdstats and provider is not None):
            from .components import LiveComponents
            runtime._cerebro_components = LiveComponents(self._engine,runtime,account_provider=provider)
        def failed(event):
            self.stop()
        runtime.add_observer(failed, phases=('error',))
        def started(event):
            self._notifications.append(('RUNNING', (), {}))
        return ObserverSpec(observer=started, events=frozenset({'lifecycle.start'}), phases=('after',))

    def _make_host(self, engine):
        strategy_cls, args, parameters = self.strategy_spec
        parameters = dict(parameters)
        monitor = None
        sender_factory = None
        from leafquant_monitor.strategy import _REMOVED_CLASS_SETTINGS
        from leafquant_monitor.tradelearn import TradeLogStrategy
        for name, instead in _REMOVED_CLASS_SETTINGS.items():   # written on a Backtrader strategy: refuse, never ignore
            if any(name in base.__dict__ for base in strategy_cls.__mro__):
                raise ValueError(f'{name} is not a class setting any more: {instead} / {name} 不再写在类里：{instead}')
        if getattr(self, '_monitor_disabled', False):
            if issubclass(strategy_cls, TradeLogStrategy):
                raise ValueError('monitor=False conflicts with a TradeLogStrategy, which always logs')
        elif self._local_monitor or self._remote_monitor is not None or issubclass(strategy_cls, TradeLogStrategy):
            if 'monitor_config' in parameters or any('monitor_config' in base.__dict__ for base in strategy_cls.__mro__):
                raise ValueError('Store owns monitoring context; custom monitor_config is unsupported')
            from leafquant_monitor.tradelearn import TradeLogConfig
            monitor = self._monitor_settings()
            first_log_run = not Path(monitor.state_dir).exists()
            if self._remote_monitor is not None:
                from leafquant_monitor.bootstrap import MonitorBindingUnavailable
                try:
                    try:
                        monitor, sender_factory = self._remote_monitor.bind(monitor)
                    except MonitorBindingUnavailable:
                        raise
                    except Exception as denied:
                        denied._lq_no_stop_record = True  # a refused monitor leaves no local state, not even a stop record
                        raise
                except MonitorBindingUnavailable as unavailable:
                    # A queue ACK cannot establish archive authority. Keep the
                    # same native recorder locally, without a remote sender.
                    import warnings
                    self._monitor_error = 'TRUSTED_MONITOR_BINDING_UNAVAILABLE'
                    self._binding_pending = monitor
                    warnings.warn(f'trusted monitor binding unavailable ({unavailable}); local logs retained, remote '
                                  'delivery disabled until the binding is retried in the background',
                                  RuntimeWarning, stacklevel=2)
            # Provider runs after host construction; the native host owns the one
            # recorder/run_id. The business observer borrows it and starts no Sender.
            log_config = TradeLogConfig(
                context=dict(environment='live',
                             run_id='pending', source=monitor.source, strategy_id=monitor.strategy_id,
                             account_id=monitor.account_id, state_dir=monitor.state_dir),
                logger_provider=lambda strategy: self._host.logger)
            # Bind a per-run class attribute, not a synthetic user __init__ kwarg.
            # This keeps no-super callbacks and the existing TL params mechanism.
            strategy_cls = type(strategy_cls.__name__, (strategy_cls,),
                                {'_tl_monitor_config': log_config,
                                 'strategy_observer_factories': TradeLogStrategy.strategy_observer_factories,
                                 '__module__': strategy_cls.__module__})
        # Public names may repeat (a normal BT raw/derived clone). Durable
        # execution routes use stable private identities, never public aliases.
        from collections import Counter
        names = Counter(data._name for data in engine.datas)
        occupied = set(names)
        bindings = []
        for index, data in enumerate(engine.datas):
            symbol = data._name
            if not symbol or names[symbol] > 1:
                symbol = f'__tl_view_{index}'
                while symbol in occupied:
                    symbol += '_'
                occupied.add(symbol)
            bindings.append((symbol,data))
        self._runtime_feed_bindings = bindings
        host = create_execution_host(
            self.strategy_config, business_cls=strategy_cls, strategy_args=args,
            parameters=parameters, feeds={symbol:'bar' for symbol,data in bindings},
            instruments={symbol:data.bar_type.instrument_id for symbol,data in bindings},
            subscriptions=list(dict.fromkeys(data.bar_type for data in engine.datas)),
            account_id=self.account_id, account_provider=self.account_provider, status_fields=self._status_fields,
            intent_path=self.state_path / 'intents.sqlite', intent_identity=self.intent_identity,
            frontend_broker=self._broker, buffer_capacity=self.buffer_capacity,
            runtime_observer_factory=self._prepare_runtime, monitor=monitor, sender_factory=sender_factory,
            failure_callback=self.stop)
        from .bar_views import make_live_view
        host._live_bar_views = {
            symbol: make_live_view({**data._live_bar_recipe,'calendar':data._calendar})
            for symbol,data in bindings if getattr(data, '_live_bar_recipe', None) is not None}
        host._live_feed_metadata = {
            symbol: {**{name:getattr(data.p,name,None) for name in
                        ('timeframe','compression','tz','sessionstart','sessionend','calendar')},
                     '_timeframe':data._timeframe,'_compression':data._compression}
            for symbol,data in bindings}
        host._feed_names = {symbol:data._name for symbol,data in bindings}
        host._quote_instruments = tuple(getattr(self, '_quote_instruments', ()))
        host._source_bar_types = {symbol:data.bar_type for symbol,data in bindings}
        # Static factory capability is assembly metadata, never Store event forwarding.
        factory = next(iter(self.exec_factories.values()))
        groups = getattr(factory, '_tradelearn_order_groups', None)
        if groups is not None and type(groups) is not bool:
            raise TypeError('adapter linked-order capability must be boolean')
        host._adapter_supports_groups = groups
        if monitor is not None and first_log_run:
            self._announce_local_log(monitor.state_dir)
        pending = getattr(self, '_binding_pending', None)
        if monitor is not None and pending is not None:
            # Handshake failed at start: keep logging locally, retry in the background (never blocks trading).
            from leafquant_monitor.bootstrap import BindingRetry
            host.logger._sender_pending = True
            self._binding_retry = BindingRetry(self._remote_monitor, pending, host.logger.attach_sender).start()
        if monitor is not None:
            if self._monitor_error is not None:
                host.logger.record('exception', {'operation': 'monitor_binding', 'exception_type': self._monitor_error,
                                                 'remote_delivery': False})
            context = log_config.context
            context['run_id'] = host.logger.run_id
            context['environment'] = 'paper' if str(self.config.environment).lower() == 'sandbox' else 'live'
        return host

    def _monitor_settings(self):
        """The one definition of this Store's trading-log identity and local directory."""
        from leafquant_monitor import MonitorSettings
        declared = getattr(self, '_monitor_declaration', None) or {}
        from leafquant_monitor.log.declared import DECLARATION_KEYS
        return MonitorSettings(
            declarations={key: value for key, value in declared.items() if key in DECLARATION_KEYS},
            source=declared.get('source') or self._descriptor_source(),
            strategy_id=(getattr(self, '_registered_strategy_id', None) or getattr(self, '_default_strategy_id', None)
                         or str(self.strategy_config.strategy_id)),
            account_id=declared.get('account_id') or self.account_id, state_dir=str(self.state_path / 'logs'),
            framework_strategy_id=str(self.strategy_config.strategy_id), framework_account_id=self.account_id)

    def _descriptor_source(self):
        """The log ``source`` of this Store's account: the ``source`` of its adapter descriptor (never guessed from
        the account id text). An account without a descriptor must declare ``source`` in ``run(monitor={...})``."""
        from leafquant_monitor import adapters
        module = type(next(iter(self.exec_factories.values()))).__module__
        for descriptor in adapters.registry().values():
            package = descriptor['distribution']['package']
            if module == package or module.startswith(package + '.'):
                return descriptor['source']
        parts = module.split('.')
        # Several adapters in one distribution (dash in its name): module <distribution>.<descriptor name>.
        for name, descriptor in adapters.registry().items():
            prefix = f"{descriptor['distribution']['package'].replace('-', '_')}.{name}"
            if module == prefix or module.startswith(prefix + '.'):
                return descriptor['source']
        # No descriptor: the adapter's own name, e.g. nautilus_trader.adapters.binance -> BINANCE.
        name = parts[2] if parts[:2] == ['nautilus_trader', 'adapters'] and len(parts) > 2 else parts[0]
        if name == '__main__':
            raise ValueError('自建适配器请写 monitor={"source": ...}：工厂写在脚本里时来源会变成 __MAIN__')
        return name.upper()

    @staticmethod
    def _announce_local_log(directory):
        """Once, when the log directory is first created: where the trading log is and how to read or disable it."""
        import sys
        sys.stderr.write(
            f"[TradeLearn] 实盘策略日志默认写在本机：{directory}\n"
            "[TradeLearn] 查看：tradelearn logs " + str(directory) + "；不需要时在 cerebro.run(monitor=False) 关闭。"
            " / Live trading logs are written locally (above); read them with `tradelearn logs`; "
            "turn off with cerebro.run(monitor=False).\n")
        sys.stderr.flush()

    def _run_cerebro(self, engine, run_kwargs):
        """Entry of ``cerebro.run``: a failure before the run starts (bad configuration, duplicate identity, refused
        monitor options) is written to the same local trading log as any other stop reason, then raised."""
        try:
            return self._run_cerebro_checked(engine, run_kwargs)
        except BaseException as error:
            if run_kwargs.get('monitor') is not False:  # monitor=False: nothing is written
                self._record_stop(error)
            raise

    def _run_cerebro_checked(self, engine, run_kwargs):
        run_kwargs = dict(run_kwargs)
        remote = run_kwargs.pop('monitor', None)
        if isinstance(remote, dict):
            # Declarations ride beside the connection options: registered identity (as Sentinel registered it),
            # the session-close calendar/benchmark and the registry facts (display name, time zone, market, trading
            # calendar type). Only the remaining keys are connection options.
            for name, instead in (('strategy_id', 'the strategy is told apart by its class name, nothing to set / 策略以类名区分，无需设置'),
                                  ('calendar', 'cerebro.addcalendar("XNYS")'),
                                  ('market', 'derived from the calendar or the instruments'),
                                  ('trading_calendar', 'derived from the calendar or the instruments')):
                if name in remote:
                    raise ValueError(f'unknown monitor key {name!r}: {instead}')
            names = ('source', 'account_id', 'benchmark', *REGISTRY_KEYS)
            self._monitor_declaration = {k: remote[k] for k in names if k in remote}
            from leafquant_monitor.log.declared import check_registry_fields
            check_registry_fields({k: v for k, v in self._monitor_declaration.items() if k in REGISTRY_KEYS})
            remote = {k: v for k, v in remote.items() if k not in names} or True
        self._validate(engine, run_kwargs)
        calendar = self._declared_calendar_id(engine)
        if calendar is not None:
            self.__dict__.setdefault('_monitor_declaration', {})['calendar'] = calendar
        self._resolve_default_identity(engine)
        self._broker._load_risk_limits(Path.cwd())
        self._broker._monitoring = remote is not False
        self._broker._risk_started = True
        self._broker._execution_started = True
        if remote is False:
            from tradelearn.core.local_risk import RiskLimits

            if self._broker._risk_limits != RiskLimits():
                raise ValueError('setrisk requires the local order log')
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            pass
        else:
            misuse = RuntimeError('Cerebro.run requires a thread without a running event loop')
            misuse._lq_no_stop_record = True  # a rejected call has no side effects, not even a stop record
            raise misuse
        if remote is False:
            self._monitor_disabled = True  # explicit opt-out: nothing is written or sent
        elif remote is None:
            # Default: a live run writes the local trading log and sends nothing.
            if self._driver is None:
                self._local_monitor = True
        elif remote is True:
            if self._driver is not None:
                raise ValueError('local monitoring requires native host assembly')
            self._local_monitor = True
        else:
            from leafquant_monitor.bootstrap import MonitorConnection
            self._remote_monitor = MonitorConnection.from_options(remote)
        if remote is not False and getattr(self, '_default_strategy_id', None) \
                and not getattr(self, '_registered_strategy_id', None):
            self._claim_default_strategy_id()
        self._used = True
        self._engine = engine
        engine._active_store_driver = self
        self._notifications.append(('STARTING', (), {}))
        primary = None
        try:
            if self._driver is None:
                result = asyncio.run(self._run_native(engine))
            else:
                self._driver.run(self)
                runtime = self._driver.runtime(self._host)
                if runtime is not None and runtime.failed:
                    raise RuntimeError('business Runtime failed; reconciliation required')
                result = [runtime.strategy] if runtime is not None else []
        except BaseException as error:
            primary = error
            self._record_stop(error)
            self._notifications.append(('FAILED', (), {}))
            raise
        finally:
            self._handle = None
            engine._active_store_driver = None
            errors = []
            if self._driver is not None:
                logger = getattr(self._host, 'logger', None)
                if logger is not None:
                    try:
                        logger.finish_delivery()
                    except BaseException as cleanup:
                        errors.append(cleanup)
            lock = self.__dict__.pop('_strategy_id_lock', None)
            if lock is not None:
                lock.close()
            retry = getattr(self, '_binding_retry', None)
            if retry is not None:
                retry.stop()
            if self._remote_monitor is not None:
                try:
                    self._remote_monitor.close()
                except BaseException as cleanup:
                    errors.append(cleanup)
            if errors:
                from tradelearn.backtest.event_runtime import _safe_cleanup_diagnostic
                error = primary or errors.pop(0)
                for cleanup in errors:
                    _safe_cleanup_diagnostic(error, cleanup)
                if primary is None:
                    self._notifications.append(('FAILED', (), {}))
                    raise error
        self._notifications.append(('STOPPED', (), {}))
        engine._last_results = result
        return result

    async def _run_native(self, engine):
        self._stop_requested = False     # of this run only
        # Watched from the start: a signal that arrives while the node is being built counts too.
        with _signals_seen() as signals:
            return await self._drive_native(engine, signals)

    async def _drive_native(self, engine, signals):
        from tradelearn.backtest.event_runtime import _safe_cleanup_diagnostic
        node = None
        primary = None
        try:
            prepare_feeds = getattr(self, '_prepare_feeds', None)
            if prepare_feeds is not None:
                for name, value in prepare_feeds([feed.bar_type.instrument_id for feed in self._feeds]).items():
                    setattr(self, name, value)
            self._host = self._make_host(engine)
            node = self._build_node()
            self._handle = node.handle()  # rc7 moves the wrapper during run_async.
            self.register_exec_algorithms(node)
            node.add_strategy(self._host)
            prepare = getattr(self._host, 'prepare_monitor', None)
            if prepare is not None:
                prepare()
            await node.run_async()
            if self._host.frontend is not None and self._host.frontend.failed:
                raise RuntimeError('native business Runtime failed; reconciliation required')
            if getattr(self, '_stop_requested', False) and not signals:
                self._record_finished()
            return [self._host.frontend.strategy] if self._host.frontend is not None else []
        except BaseException as error:
            primary = error
            self._record_stop(error)
            raise
        finally:
            retry = getattr(self, '_binding_retry', None)
            if retry is not None:
                retry.stop()  # no sender may be attached to a logger that is being finished
            cleanup_errors = []
            if self._host is not None:
                runtime = self._host.frontend
                if runtime is not None:
                    try:
                        runtime.cleanup(primary)
                    except BaseException as error:
                        cleanup_errors.append(error)
                components = getattr(runtime,'_cerebro_components',None)
                if components is not None:
                    try:components.finish()
                    except BaseException as error:cleanup_errors.append(error)
                try:
                    await self._host.drain()
                except BaseException as error:
                    cleanup_errors.append(error)
            if node is not None:
                try:
                    node.dispose()
                except BaseException as error:
                    cleanup_errors.append(error)
            if self._close_adapter is not None:
                try:
                    await self._close_adapter()
                except BaseException as error:
                    cleanup_errors.append(error)
            if self._host is not None and hasattr(self._host, 'logger'):
                try:
                    await asyncio.to_thread(self._host.logger.finish_delivery)
                except BaseException as error:
                    cleanup_errors.append(error)
            # No unsendable native actor may be left in Store/feed/broker cycles
            # after the native node and durable workers have been disposed.
            if self._host is not None:
                self._host._release_runtime_owner()
                self._host = _ClosedHost(self._host.frontend, getattr(self._host, 'logger', None))
            self._exec_algorithms = ()
            from .execution import _release_exception_native_owners
            if primary is not None:
                _release_exception_native_owners(primary)
            for cleanup in cleanup_errors:
                _release_exception_native_owners(cleanup)
            if cleanup_errors:
                error = primary or cleanup_errors.pop(0)
                for cleanup in cleanup_errors:
                    _safe_cleanup_diagnostic(error, cleanup)
                if primary is None:
                    raise error
