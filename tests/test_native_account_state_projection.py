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
    state = NS(balances=balances, margins=list(margins), ts_event=11, ts_init=22)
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
    with pytest.raises(ValueError, match="several balances"):
        project_account_state(account([balance(1, 1), balance(2, 2, "EUR")], base=None))
    with pytest.raises(ValueError, match="no AccountState"):
        project_account_state(NS(last_event=None, base_currency=None))
    cache = NS(account=lambda account_id: None)
    with pytest.raises(ValueError, match="no native account"):
        NativeAccountProvider("IB-DU1")(cache)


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
    seen, declared = [], []

    class Business(bt.Strategy):
        def next(self):
            host = self.broker.gateway
            seen.append((self.broker.account_clock, self.broker.getquote(self.data), self.broker.getcash()))
            declared.append((host.logger.settings.source, host.logger.settings.strategy_id,
                             host.monitor_calendar, host.monitor_benchmark_instrument))

    value = store(tmp_path, account_provider="native")
    value.subscribe_quotes(instrument.id)
    engine = bt.Cerebro(stdstats=False)
    engine.setbroker(value.getbroker())
    engine.adddata(value.getdata(bar_type))
    engine.addstrategy(Business)

    class ReplayNode:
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
    engine.run(monitor={"source": "IBKR", "strategy_id": "ibkr-sheet", "account_id": "DU1",
                        "calendar": "XNYS", "benchmark": "SPY.ARCA"})
    assert declared[0] == ("IBKR", "ibkr-sheet", "XNYS", "SPY.ARCA")
    assert seen and seen[0][0]["ts_init"] > 0 and seen[0][1]["bid"] == 999.5 and seen[0][1]["mid"] == 1000.0
    assert seen[0][2] == 1000000.0
