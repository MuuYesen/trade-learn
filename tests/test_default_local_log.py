"""Live runs write the local trading log by default; monitor=False turns it off; the first run says where."""
from types import SimpleNamespace as NS

import pytest

pytest.importorskip("nautilus_trader")


def _run(tmp_path, monkeypatch, *, strategy_name='Business', keep=None, store_kwargs=None, **run_kwargs):
    from nautilus_trader.backtest import BacktestEngine, BacktestEngineConfig
    from nautilus_trader.execution import FixedFeeModel
    from nautilus_trader.model import AccountType, Bar, BarType, Currency, Money, OmsType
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
                         (k + 1) * 10**9, (k + 1) * 10**9) for k in range(2)])

    Business = type(strategy_name, (bt.Strategy,), {'next': lambda self: None})

    value = store(tmp_path, **(store_kwargs or {}))
    if keep is not None:
        keep.append(value)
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
    engine.run(**run_kwargs)
    return value.state_path / "logs"


def _written(directory):
    return directory.is_dir() and any(p.is_file() and p.stat().st_size for p in directory.rglob("*"))


def test_default_writes_the_local_log_and_says_so_once(tmp_path, monkeypatch, capsys):
    logs = _run(tmp_path, monkeypatch)
    first = capsys.readouterr().err
    assert _written(logs)
    assert str(logs) in first and "tradelearn logs" in first and "monitor=False" in first
    _run(tmp_path, monkeypatch)
    assert "monitor=False" not in capsys.readouterr().err  # the directory exists now: no repeat


def test_monitor_true_is_the_same_as_the_default(tmp_path, monkeypatch, capsys):
    assert _written(_run(tmp_path, monkeypatch, monitor=True))


def test_monitor_false_writes_nothing_and_prints_nothing(tmp_path, monkeypatch, capsys):
    logs = _run(tmp_path, monkeypatch, monitor=False)
    assert not _written(logs)
    assert "tradelearn logs" not in capsys.readouterr().err
