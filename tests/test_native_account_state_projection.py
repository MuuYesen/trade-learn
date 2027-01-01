"""Default account projection from AccountState, account clock, quote access and monitor declarations."""
from types import SimpleNamespace as NS

import pytest

from tradelearn_runtime.account_state import NativeAccountProvider, project_account_state


class Ccy:
    def __init__(self, code):
        self.code = code

    def __eq__(self, other):
        return self.code == other.code

    def __hash__(self):
        return hash(self.code)


class Money:
    def __init__(self, value, code="USD"):
        self.value, self.currency = value, Ccy(code)

    def as_decimal(self):
        from decimal import Decimal
        return Decimal(str(self.value))


def account(balances, base="USD", margins=()):
    state = NS(balances=balances, margins=list(margins), ts_event=11, ts_init=22, is_reported=True)
    return NS(last_event=state, base_currency=None if base is None else Ccy(base))


def balance(total, free, code="USD"):
    return NS(total=Money(total, code), free=Money(free, code))


def test_projection_uses_base_currency_total_and_free_and_the_state_clock():
    margin = NS(currency=Ccy("USD"), initial=Money(5), maintenance=Money(3))
    values = project_account_state(account([balance(1000, 800), balance(7, 7, "EUR")], margins=[margin]))
    assert values["equity"] == 1000.0 and values["cash"] == 800.0 and values["currency"] == "USD"
    assert values["margin_init"] == 5.0 and values["margin_maint"] == 3.0
    assert (values["account_ts_event"], values["account_ts_init"], values["source_observed_utc_ns"]) == (11, 22, 22)


def test_ambiguous_or_missing_account_state_raises_instead_of_guessing():
    pytest.importorskip("nautilus_trader")
    with pytest.raises(ValueError, match="several balances"):
        project_account_state(account([balance(1, 1), balance(2, 2, "EUR")], base=None))
    with pytest.raises(ValueError, match="no AccountState"):
        project_account_state(NS(last_event=None, base_currency=None))
    cache = NS(account=lambda account_id: None)
    # No state yet: the provider reports "unavailable" instead of failing the run.
    assert NativeAccountProvider("IB-DU1")(cache) == dict(cash=None, equity=None, unavailable=True)


def test_broker_exposes_the_account_clock_and_the_full_snapshot():
    from tradelearn_runtime.broker import NautilusBroker
    snapshot = dict(cash=1.0, equity=2.0, account_ts_event=1, account_ts_init=2)
    broker = NautilusBroker.__new__(NautilusBroker)
    broker._check_thread = lambda: None
    broker._account_values = lambda: snapshot
    assert broker.account_clock == {"ts_event": 1, "ts_init": 2}
    assert broker.getaccount() == snapshot and broker.getaccount() is not snapshot
    snapshot.pop("account_ts_init")
    assert broker.account_clock is None


def test_projection_reads_a_real_native_account_state():
    pytest.importorskip("nautilus_trader")
    from nautilus_trader.backtest import BacktestEngine, BacktestEngineConfig
    from nautilus_trader.execution import FixedFeeModel
    from nautilus_trader.model import AccountType, Currency, Money, OmsType
    from nautilus_trader.testkit.providers import TestInstrumentProvider
    instrument = TestInstrumentProvider.btcusdt_perp_binance()
    native = BacktestEngine(BacktestEngineConfig(bypass_logging=True, run_analysis=False))
    native.add_venue(instrument.id.venue, OmsType.NETTING, AccountType.MARGIN,
                     [Money(1000000, Currency.from_str("USDT"))],
                     fee_model=FixedFeeModel(Money(0, Currency.from_str("USDT"))))
    native.add_instrument(instrument)
    from nautilus_trader.model import Bar, BarType
    bar_type = BarType.from_str(str(instrument.id) + "-1-SECOND-LAST-EXTERNAL")
    native.add_data([Bar(bar_type, *[instrument.make_price(1000)] * 4, instrument.make_qty(10),
                         (k + 1) * 10**9, (k + 1) * 10**9) for k in range(2)])
    native.run()
    found = native.cache.account_for_venue(instrument.id.venue)
    values = project_account_state(found)
    assert values["equity"] == 1000000.0 and values["cash"] == 1000000.0 and values["currency"] == "USDT"
    assert values["account_ts_init"] >= 0


def test_store_run_declares_identity_calendar_benchmark_and_serves_account_clock_and_quotes(tmp_path, monkeypatch):
    pytest.importorskip("nautilus_trader")
    from nautilus_trader.backtest import BacktestEngine, BacktestEngineConfig
    from nautilus_trader.execution import FixedFeeModel
    from nautilus_trader.model import AccountType, Bar, BarType, Currency, Money, OmsType, Price, Quantity, QuoteTick
    from nautilus_trader.testkit.providers import TestInstrumentProvider
    from tests.unit.engine.test_nautilus_store import store
    from tradelearn import engine as bt
    instrument = TestInstrumentProvider.btcusdt_perp_binance()
    native = BacktestEngine(BacktestEngineConfig(bypass_logging=True, run_analysis=False))
    native.add_venue(instrument.id.venue, OmsType.NETTING, AccountType.MARGIN,
                     [Money(1000000, Currency.from_str("USDT"))],
                     fee_model=FixedFeeModel(Money(0, Currency.from_str("USDT"))))
    native.add_instrument(instrument)
    bar_type = BarType.from_str(str(instrument.id) + "-1-SECOND-LAST-EXTERNAL")
    native.add_data([Bar(bar_type, *[instrument.make_price(1000)] * 4, instrument.make_qty(10),
                         (k + 1) * 10**9, (k + 1) * 10**9) for k in range(3)])
    native.add_data([QuoteTick(instrument.id, Price.from_str("999.5"), Price.from_str("1000.5"),
                               Quantity.from_str("1"), Quantity.from_str("1"), 10**9 - 1, 10**9 - 1)])
    seen, declared, api = [], [], []

    class Business(bt.Strategy):
        def next(self):
            host = self.broker.gateway
            api.append((self.broker.now_ns(), self.broker.quote_executable(self.data, 10**18),
                        self.broker.quote_executable(self.data, 0), self.broker.getpositions(self.data),
                        self.broker.getpositions(self.data, owned_only=False)))
            self.log_lifecycle("startup_flatten", state="engaged", reason="test")
            seen.append((self.broker.account_clock, self.broker.getquote(self.data), self.broker.getcash()))
            declared.append((host.logger.settings.source, host.logger.settings.strategy_id,
                             host.monitor_calendar, host.monitor_benchmark_instrument,
                             host.monitor_display_name, host.monitor_timezone, host.monitor_market,
                             host.monitor_trading_calendar, host.monitor_log_lead_seconds, host.monitor_log_tail_seconds))

    value = store(tmp_path, account_provider="native")
    value.subscribe_quotes(instrument.id)
    engine = bt.Cerebro(stdstats=False)
    engine.setbroker(value.getbroker())
    engine.adddata(value.getdata(bar_type))
    engine.addstrategy(Business)

    class ReplayNode:
        def add_exec_algorithm(self, algorithm):
            native.add_exec_algorithm(algorithm)

        def add_strategy(self, actor):
            self.actor = actor
            native.add_strategy(actor)

        def handle(self):
            return NS(stop=lambda: None)

        async def run_async(self):
            native.run()

        def dispose(self):
            nonlocal native
            self.actor = None
            native.dispose()
            native = None

    monkeypatch.setattr(value, "_build_node", ReplayNode)
    engine.run(monitor={"source": "TESTSRC", "strategy_id": "sheet-strategy", "account_id": "DU1",
                        "calendar": "XNYS", "benchmark": "SPY.ARCA", "display_name": "SP500", "timezone": "America/New_York",
                        "market": "US", "trading_calendar": "trading_days", "log_lead_seconds": 1500,
                        "log_tail_seconds": 900})
    now, fresh_enough, too_old, owned, everyone = api[0]
    assert now > 0 and fresh_enough is True and too_old is False and owned == [] and everyone == []
    assert declared[0] == ("TESTSRC", "sheet-strategy", "XNYS", "SPY.ARCA", "SP500", "America/New_York", "US",
                           "trading_days", 1500, 900)
    assert seen and seen[0][0]["ts_init"] > 0 and seen[0][1]["bid"] == 999.5 and seen[0][1]["mid"] == 1000.0
    assert seen[0][2] == 1000000.0


def test_an_empty_account_state_keeps_the_last_valid_projection_marked_stale():
    pytest.importorskip("nautilus_trader")
    # IB error 322 (account summary requests exceeded) leaves an AccountState with balances=[].
    good, empty = account([balance(1000, 800)]), account([])
    good.last_event.info = {"NetLiquidation": "1000.00"}
    current = {"value": good}
    provider = NativeAccountProvider("IB-DU1")
    cache = NS(account=lambda account_id: current["value"])
    assert provider(cache)["equity"] == 1000.0 and "stale" not in provider(cache)
    current["value"] = empty
    kept = provider(cache)
    assert kept["equity"] == 1000.0 and kept["cash"] == 800.0 and kept["stale"] is True
    fresh = NativeAccountProvider("IB-DU1")  # never had a valid state
    assert fresh(cache) == dict(cash=None, equity=None, unavailable=True)


def test_one_poller_decides_by_the_adapter_descriptor_and_never_queries_a_pushing_adapter():
    from leafquant_monitor import adapters
    from leafquant_monitor.account_poll import AccountPoller, polls
    s = 10**9
    period = 30 * s
    ibkr, bybit = (adapters.describe(name)["source"] for name in ("ibkr", "bybit"))
    assert adapters.describe("ibkr")["account_updates"] == "push"
    # push type (official IB): the descriptor says so, no AccountState ever triggers a query
    assert polls(NS(account_poll=None, source=ibkr)) is False
    assert polls(NS(account_poll=None, source=bybit)) is False
    push = AccountPoller(False)
    assert not any(push.due(t * s, marker, period) for t in (1, 61, 500, 5000) for marker in (None, "state-1"))
    # an unknown source is not queried unless configured; the explicit setting wins over the descriptor
    assert polls(NS(account_poll=None, source="NOSUCH")) is False
    assert polls(NS(account_poll=True, source=ibkr)) is True
    assert polls(NS(account_poll=False, source=ibkr)) is False
    # polling type: asked every period (no 60 s grace); back-off only while queries change nothing
    poll = AccountPoller(True)
    assert poll.due(31 * s, None, period) is True
    poll.queried(31 * s, None, period)
    assert poll.due(60 * s, None, period) is False and poll.due(61 * s, None, period) is True
    poll.queried(61 * s, None, period)  # the first query changed nothing: interval doubles
    assert poll.due(91 * s, None, period) is False and poll.due(121 * s, None, period) is True
    poll.queried(121 * s, None, period)  # doubles again
    assert poll.due(181 * s, None, period) is False and poll.due(241 * s, None, period) is True
    poll.queried(241 * s, None, period)
    assert poll.due(271 * s, "answered", period) is True  # a new state arrived: back-off is over


def test_a_polling_adapter_gets_a_fresh_account_state_every_period_in_a_quiet_market():
    """The monitor tick of a poll-type source queries the account every account_seconds; each answer is a new
    AccountState (the adapter stamps its own observation time), so ts_event advances even without trades."""
    from leafquant_monitor.account_poll import AccountPoller
    s = 10**9
    period = 30 * s
    poller = AccountPoller(True)
    state_ts, queries = 1, []
    for tick in range(1, 13):  # 12 monitor ticks of 10 s = two minutes
        now = tick * 10 * s
        if poller.due(now, state_ts, period):
            queries.append(now)
            poller.queried(now, state_ts, period)
            state_ts = now  # the adapter answered with a state observed now
    assert queries == [30 * s, 60 * s, 90 * s, 120 * s] and state_ts == 120 * s


def _refresh_host(account_events, provider_account_id="IB-DU1"):
    """A host double for NativeAccountRefresh: a clock, a cache whose account has a movable last_event, and
    a recording query_account (the official IB adapter would answer an unanswered query with error 322)."""
    queries, clock = [], NS(now=0)
    state = {"event": account_events[0]}
    account_obj = NS(id=provider_account_id, last_event=None)

    def sync():
        account_obj.last_event = state["event"]

    sync()
    clock.timestamp_ns = lambda: clock.now
    clock.timer_names = lambda: []
    clock.set_timer = lambda *a, **k: None
    clock.set_time_alert_ns = lambda *a, **k: None
    clock.cancel_timer = lambda *a, **k: None
    cache = NS(account=lambda account_id: account_obj)
    host = NS(_offline_test=False, _stopping=False, _account_id=provider_account_id,
              _callback_cache=cache, _callback_clock=clock, _worker_error=None, frontend=None,
              _failure_callback=None, query_account=lambda account_id: queries.append(clock.now),
              _account_provider=NativeAccountProvider(provider_account_id),
              account=lambda: host._account_provider(cache),
              logger=NS(settings=NS(account_seconds=30)))
    return host, clock, queries, state, sync


def _state(event_id, ts_init, balances=None):
    return NS(event_id=event_id, ts_init=ts_init, ts_event=ts_init,
              balances=[balance(100, 80)] if balances is None else balances, margins=[],
              is_reported=True, info={"NetLiquidation": "100.00"})


def test_native_refresh_never_queries_an_adapter_that_pushes_and_survives_an_unanswered_query():
    pytest.importorskip("nautilus_trader")
    import asyncio
    from tradelearn_runtime.account_refresh import NativeAccountRefresh
    s = 10**9

    async def run(pushing):
        from leafquant_monitor.account_poll import AccountPoller
        host, clock, queries, state, sync = _refresh_host([_state("e1", 1)])
        poller = AccountPoller(not pushing)  # the descriptor's account_updates decides, never an observed state
        host._account_detector = lambda: poller
        refresh = NativeAccountRefresh(host)
        refresh.loop = asyncio.get_running_loop()
        refresh.clock, refresh.cache = clock, host._callback_cache
        refresh.handle = None
        refresh._prepare = refresh._prepare  # activation path for the native provider
        refresh.active = True
        for second in range(0, 300, 5):
            clock.now = second * s
            refresh._run()
            if refresh.pending is not None and second % 10 == 0:
                refresh.pending = None  # the adapter never answered (error 322): the query just expires
        return queries, host._worker_error

    queries, error = asyncio.run(run(pushing=True))
    assert queries == [] and error is None  # push-type: never queried

    queries, error = asyncio.run(run(pushing=False))
    assert error is None and 1 <= len(queries) <= 6  # polling adapter: queried, with back-off, never fatal


def _position(pid, signed, qty, strategy, account="IB-DU1"):
    from decimal import Decimal
    return NS(id=pid, signed_qty=signed, quantity=NS(as_decimal=lambda: Decimal(str(qty))), strategy_id=strategy,
              account_id=account)


def test_getpositions_lists_long_and_short_and_owned_only_separates_foreign_ones():
    pytest.importorskip("nautilus_trader")
    from tradelearn_runtime.execution import _RuntimeBridge
    mine, theirs = "S-001", "OTHER-001"
    book = [_position("P-LONG", 0.5, 0.5, mine), _position("P-SHORT", -0.25, 0.25, mine),
            _position("P-FOREIGN", 1.0, 1.0, theirs), _position("P-OTHER-ACCOUNT", 2.0, 2.0, mine, "IB-DU2")]

    def positions_open(instrument_id=None, strategy_id=None, **_):
        return [p for p in book if strategy_id is None or p.strategy_id == strategy_id]

    host = NS(_account_id="IB-DU1", _instrument_ids={"AAPL": "AAPL.NASDAQ"}, _callback_cache=NS(
        positions_open=positions_open), _callback_strategy_id=mine, strategy_id=mine,
        _assert_account_binding=lambda: None)
    mine_only = _RuntimeBridge.native_positions(host, "AAPL", True)
    everyone = _RuntimeBridge.native_positions(host, "AAPL", False)
    from decimal import Decimal
    assert mine_only == [("P-LONG", "LONG", Decimal("0.5")), ("P-SHORT", "SHORT", Decimal("0.25"))]
    assert [p[0] for p in everyone] == ["P-LONG", "P-SHORT", "P-FOREIGN"]  # other accounts never appear
    assert everyone[2] == ("P-FOREIGN", "LONG", Decimal("1.0"))


def test_getpositions_reports_a_real_native_long_position(tmp_path, monkeypatch):
    pytest.importorskip("nautilus_trader")
    import asyncio
    from nautilus_trader.backtest import BacktestEngine, BacktestEngineConfig
    from nautilus_trader.execution import FixedFeeModel
    from nautilus_trader.model import AccountType, Bar, BarType, Currency, Money, OmsType, QuoteTick
    from nautilus_trader.testkit.providers import TestInstrumentProvider
    from tests.unit.backtest._engine_config import feed as as_feed
    from tests.unit.engine.test_nautilus_store import store
    from tradelearn import engine as bt
    instrument = TestInstrumentProvider.btcusdt_perp_binance()
    bars = BarType.from_str(str(instrument.id) + "-1-MINUTE-LAST-EXTERNAL")
    native = BacktestEngine(BacktestEngineConfig(bypass_logging=True, run_analysis=False))
    native.add_venue(instrument.id.venue, OmsType.NETTING, AccountType.MARGIN,
                     [Money(1000000, Currency.from_str("USDT"))],
                     fee_model=FixedFeeModel(Money(0, Currency.from_str("USDT"))))
    native.add_instrument(instrument)
    for index in range(8):
        stamp = (index + 1) * 60_000_000_000
        native.add_data([QuoteTick(instrument.id, instrument.make_price(999.9), instrument.make_price(1000),
                                   instrument.make_qty(5), instrument.make_qty(5), stamp - 1, stamp - 1)])
        native.add_data([Bar(bars, *[instrument.make_price(1000)] * 4, instrument.make_qty(10), stamp, stamp)])
    seen = []

    class Business(bt.Strategy):
        def next(self):
            seen.append((len(self), self.broker.getpositions(self.data), self.broker.getpositions(self.data, False)))
            if len(self) == 1:
                self.buy(size=0.125, price=1000, exectype=bt.Order.Limit)

    value = store(tmp_path, account_provider="native")
    engine = bt.Cerebro(stdstats=False)
    engine.setbroker(value.getbroker())
    engine.adddata(as_feed(value.getdata(bars)))
    engine.addstrategy(Business)

    class ReplayNode:
        def add_exec_algorithm(self, algorithm):
            native.add_exec_algorithm(algorithm)

        def add_strategy(self, actor):
            self.actor = actor
            native.add_strategy(actor)

        def handle(self):
            return NS(stop=lambda: None)

        async def run_async(self):
            for index in range(8):  # yield between batches so the durable admission worker can send the order
                native.run(end=(index + 1) * 60_000_000_000, streaming=True)
                while self.actor._tasks:
                    await asyncio.gather(*tuple(self.actor._tasks))
            native.end()

        def dispose(self):
            nonlocal native
            self.actor = None
            native.dispose()
            native = None

    monkeypatch.setattr(value, "_build_node", ReplayNode)
    engine.run(monitor=False)
    assert seen[0][1] == [] and seen[0][2] == []
    held = [row for row in seen if row[1]]
    assert held, "the bought position never showed up"
    position_id, side, quantity = held[0][1][0]
    assert side == "LONG" and str(quantity) == "0.125" and held[0][2] == held[0][1]
