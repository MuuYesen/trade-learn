"""The live broker forgets orders closed for the retention time; never open, linked or position-holding ones, and
never that a client order ID was used."""
import time
from types import SimpleNamespace

import pytest

from tradelearn.core.retention import ORDER_RETENTION_SECONDS
from tradelearn_runtime.broker import NautilusBroker
from tradelearn_runtime.intents import IntentJournal

DAY = 86400 * 10**9


class Order:
    def __init__(self, oid, alive=False, group=None):
        self.info, self._alive = dict(client_oid=oid), alive
        if group:
            self._group_root = group

    def alive(self):
        return self._alive


def broker(*orders, used=()):
    result = NautilusBroker(SimpleNamespace(lookup_order=lambda oid: None, used_client_oid=lambda oid: oid in used,
                                            cancel=lambda oid: (_ for _ in ()).throw(ValueError('no such order'))))
    result.runtime = SimpleNamespace(step_broker=lambda *a, **k: None)
    result._check_mutation = lambda: None
    for order in orders:
        oid = order.info['client_oid']
        result._orders[oid] = order
        result._owners[oid] = object()
        result._seen[(oid, 'e1')] = ()
        result._notify(None, order)
    return result


def later(b, days):
    b._next_expiry_ns = 0
    b.expire_orders(max(b._closed_ns.values()) + days * DAY)


def test_only_old_closed_orders_leave_and_their_replay_keys_with_them():
    b = broker(Order('done'), Order('working', alive=True), Order('parent', group='G'), Order('child', alive=True, group='G'),
               Order('old-group', group='H'), Order('old-group-2', group='H'), Order('opener'), Order('unknown'))
    b._unresolved.add('unknown')
    b.hold('P1', 'opener')
    later(b, 1)
    assert len(b._orders) == 8
    later(b, 4)
    kept = {'working', 'parent', 'child', 'opener', 'unknown'}
    assert set(b._orders) == set(b._owners) == {key[0] for key in b._seen} == kept
    b.release('P1', 'opener')
    later(b, 5)
    assert set(b._orders) == kept - {'opener'}


def test_volume_never_fails_and_memory_returns():
    b = broker(*[Order(f'o{n}') for n in range(5000)])
    b.expire_orders(max(b._closed_ns.values()) + ORDER_RETENTION_SECONDS * 10**9 + 10**9)
    assert not b._orders and not b._seen and not b._closed_ns


def test_late_events_and_cancels_of_forgotten_orders_are_ignored_and_unknown_ids_still_fail(caplog):
    b = broker(Order('done'), used={'done'})
    later(b, 4)
    assert b.apply('done', status='CANCELED', filled_qty=0, event_id='late') is False
    assert 'ignored' in caplog.text
    assert b.cancel('done') is None
    with pytest.raises(RuntimeError, match='lacks recovered frontend intent'):
        b.apply('never-seen', status='CANCELED', filled_qty=0, event_id='late')
    with pytest.raises(ValueError):
        b.cancel('never-seen')


def test_a_client_order_id_stays_used_across_restarts(tmp_path):
    journal = IntentJournal(tmp_path / 'intents.sqlite', identity='x')
    journal.prepare('REBALANCE-20261231-AAPL', {})
    journal.terminal('REBALANCE-20261231-AAPL', dict(status='FILLED'))
    journal.close()
    again = IntentJournal(tmp_path / 'intents.sqlite', identity='x')
    assert again.used('REBALANCE-20261231-AAPL') and not again.used('other')
    with pytest.raises(ValueError, match='reused'):
        again.prepare('REBALANCE-20261231-AAPL', {})
    again.close()


@pytest.mark.parametrize('instruments', [1, 2])
def test_the_opening_order_is_there_when_the_position_reports_closed_days_later(monkeypatch, instruments):
    """A real native engine: buy, five days pass, sell. The opening order ages out only after PositionClosed."""
    pytest.importorskip('nautilus_trader')
    from nautilus_trader.backtest import BacktestEngine, BacktestEngineConfig
    from nautilus_trader.config import StrategyConfig
    from nautilus_trader.execution import FixedFeeModel
    from nautilus_trader.model import AccountType, Bar, BarType, Currency, Money, OmsType, QuoteTick, StrategyId
    from nautilus_trader.testkit.providers import TestInstrumentProvider

    from tradelearn import engine as bt
    from tradelearn_runtime import broker as broker_module
    from tradelearn_runtime import execution

    offset, real = [0], time.time_ns
    monkeypatch.setattr(broker_module, 'time', SimpleNamespace(time_ns=lambda: real() + offset[0]))
    seen = []
    project = execution._RuntimeBridge._project_position

    def watched(self, event, closed=False):
        if closed:
            seen.append(str(event.opening_order_id) in self.frontend_broker._orders)
        return project(self, event, closed)

    monkeypatch.setattr(execution._RuntimeBridge, '_project_position', watched)
    listed = [TestInstrumentProvider.btcusdt_perp_binance(), TestInstrumentProvider.ethusdt_binance()][:instruments]
    engine = BacktestEngine(BacktestEngineConfig(bypass_logging=True, run_analysis=False))
    engine.add_venue(listed[0].id.venue, OmsType.NETTING, AccountType.MARGIN, [Money(10_000_000, Currency.from_str('USDT'))],
                     fee_model=FixedFeeModel(Money(0, Currency.from_str('USDT'))))
    bars = {}
    for ins in listed:
        engine.add_instrument(ins)
        bars[str(ins.id)] = BarType.from_str(str(ins.id) + '-1-MINUTE-LAST-EXTERNAL')
        for i in range(10):
            ts = (i + 1) * 60_000_000_000
            engine.add_data([QuoteTick(ins.id, ins.make_price(999.0), ins.make_price(1000.0), ins.make_qty(10),
                                       ins.make_qty(10), ts - 1, ts - 1)])
            engine.add_data([Bar(bars[str(ins.id)], *[ins.make_price(1000.0)] * 4, ins.make_qty(10), ts, ts)])
    opener, held_after = [], []

    class Business(bt.Strategy):
        def next(self):
            n = len(self)
            if n == 2:
                opener.append(self.buy(data=self.datas[0], size=1).info['client_oid'])
            if n == 4:
                offset[0] = 5 * DAY
                self.broker._next_expiry_ns = 0
            if n == 5:
                self.sell(data=self.datas[0], size=1)
            if n == 6:
                self.broker._next_expiry_ns = 0
                self.broker.expire_orders()
                held_after.extend(o.info['client_oid'] for o in self.broker.get_orders_history())

    host = execution.create_execution_host(
        StrategyConfig(strategy_id=StrategyId('TL-001'), oms_type=OmsType.NETTING), business_cls=Business,
        feeds={str(i.id): 'bar' for i in listed}, instruments={str(i.id): i.id for i in listed},
        subscriptions=list(bars.values()), account_id='BINANCE-001', offline_test=True)
    engine.add_strategy(host)
    try:
        engine.run()
        assert seen == [True] and opener[0] not in held_after
    finally:
        engine.dispose()


def test_a_generated_id_is_not_looked_up_and_a_lookup_does_not_wait_for_a_stalled_write(tmp_path):
    import sqlite3
    journal = IntentJournal(tmp_path / 'intents.sqlite', identity='x')
    journal.prepare('A', {})
    writer = sqlite3.connect(journal.path)
    writer.execute('BEGIN EXCLUSIVE')  # a write stuck on a slow disk
    writer.execute("INSERT INTO intents(client_oid,payload) VALUES('B','{}')")
    started = time.perf_counter()
    assert journal.used('A') and not journal.used('B')
    assert time.perf_counter() - started < .2
    writer.rollback()
    writer.close()
    journal.close()


def test_a_late_pending_event_of_a_forgotten_order_is_ignored(caplog):
    pytest.importorskip('nautilus_trader')
    from tradelearn_runtime.execution import _RuntimeBridge

    host = SimpleNamespace(
        frontend_broker=SimpleNamespace(_orders={}), _account_id='A', _callback_strategy_id='S', _instrument_ids={'X': 'I'},
        intent_journal=SimpleNamespace(used=lambda oid: oid == 'done'),
        _callback_cache=SimpleNamespace(order=lambda cid: None))
    event = SimpleNamespace(account_id='A', strategy_id='S', instrument_id='I', client_order_id='done')
    _RuntimeBridge._project_pending_order(host, event, 'PENDING_CANCEL')
    assert 'ignored' in caplog.text
    event.client_order_id = 'never-seen'
    with pytest.raises(RuntimeError, match='lacks recovered frontend intent'):
        _RuntimeBridge._project_pending_order(host, event, 'PENDING_CANCEL')
