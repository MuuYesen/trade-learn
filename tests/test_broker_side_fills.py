"""Fills the broker makes on a strategy's holdings without an order of the strategy (stop-out, manual or server-side close):
Nautilus books them to the EXTERNAL actor, so the log reads them from the node cache. A real node, a fake execution client."""
import asyncio
import json
from decimal import Decimal

import pytest

pytest.importorskip("nautilus_trader")

from nautilus_trader import model as m
from nautilus_trader.common import Environment, LoggerConfig
from nautilus_trader.config import ExecutionClientConfig, LiveExecutionEngineConfig, LiveNodeConfig, StrategyConfig
from nautilus_trader.live import LiveNode
from nautilus_trader.live.clients import ExecutionClient, ExecutionClientFactory
from nautilus_trader.trading import Strategy

from leafquant_monitor.log import Decoder
from leafquant_monitor.logger import MonitorSettings, TradeLogger
from leafquant_monitor.strategy import TradeLogStrategy
from tests.windows_private_directory import make_private_test_directory

USD = m.Currency.from_str('USD')
INSTRUMENT = m.Cfd(m.InstrumentId.from_str('BTCUSD.MT5'), m.Symbol('BTCUSD'), m.AssetClass.CRYPTOCURRENCY, USD, 2, 2,
                   m.Price.from_str('0.01'), m.Quantity.from_str('0.01'), 0, 0)
ACCOUNT = m.AccountId('MT5-1')
# the two real MT5 cases (12-08 and 12-16): opened by the strategy, closed on the broker's side
SAMPLES = dict(a=('2155158554', '1733446283', '47557.37', '1733447531', '47557.36', '2155160122', '0'),
               b=('2176458662', '1751030814', '43977.45', '1751031905', '43963.37', '2176459930', '-0.14'))


class _Recorder:
    def __init__(self):
        self.lines = []

    def append(self, raw):
        self.lines.append(raw)
        return True

    def status(self):
        return json.dumps(dict(run_id='r1', accepted=len(self.lines), durable=len(self.lines), error=None))

    flush = close = status


def _logger(state_dir, recorder):
    return TradeLogger(MonitorSettings('TESTSRC', 'ic-test', '1', str(state_dir), framework_strategy_id='S-001',
                                       framework_account_id=str(ACCOUNT)), recorder=recorder)


def _run(state_dir, *, netting, sample='a', external_quantity='0.01', external_side='SELL', holds=True, held='0.01', other=False, age_ns=0):
    position, opening, opened_at, closing, closed_at, venue_order, _ = SAMPLES[sample]
    recorder, seen = _Recorder(), {}
    oms = m.OmsType.NETTING if netting else m.OmsType.HEDGING

    class Exec(ExecutionClient):
        async def _connect(self):
            self._handle_instrument(INSTRUMENT)
            cash = m.Money(10000, USD)
            self.generate_account_state([m.AccountBalance(cash, m.Money(0, USD), cash)], [], True, self.clock.timestamp_ns())

            async def broker_side():
                await asyncio.sleep(.6)
                now = self.clock.timestamp_ns() - age_ns
                where = {} if netting else dict(venue_position_id=m.PositionId(position))
                side = getattr(m.OrderSide, external_side)
                quantity = m.Quantity.from_str(external_quantity)
                self._handle_report(m.OrderStatusReport(ACCOUNT, INSTRUMENT.id, m.VenueOrderId(venue_order), side, m.OrderType.MARKET,
                                                        m.TimeInForce.GTC, m.OrderStatus.FILLED, quantity, quantity, now, now, now, **where))
                await asyncio.sleep(.1)
                self._handle_report(m.FillReport(ACCOUNT, INSTRUMENT.id, m.VenueOrderId(venue_order), m.TradeId(closing), side, quantity,
                                                 m.Price.from_str(closed_at), m.Money(0, USD), m.LiquiditySide.NO_LIQUIDITY_SIDE, now, now,
                                                 **where))
            self.task = asyncio.create_task(broker_side())

        async def _submit_order(self, command):
            order = command.order
            mine = str(order.strategy_id) == 'S-001'
            venue = m.VenueOrderId('880001' if mine else '880002')
            self.generate_order_submitted(order)
            await asyncio.sleep(.02)
            self.generate_order_accepted(order, venue, self.clock.timestamp_ns())
            await asyncio.sleep(.02)
            self.generate_order_filled(order, venue, None if netting else m.PositionId(position if mine else '42'),
                                       m.TradeId(opening if mine else '42'), order.quantity,
                                       m.Price.from_str(opened_at), USD, m.Money(0, USD), m.LiquiditySide.TAKER,
                                       self.clock.timestamp_ns())

        async def _disconnect(self):
            pass

        async def _generate_mass_status(self, lookback):
            return None

    class Factory(ExecutionClientFactory):
        def create(self, **kwargs):
            return Exec(**kwargs, venue=m.Venue('MT5'), account_id=ACCOUNT, account_type=m.AccountType.MARGIN, oms_type=oms,
                        base_currency=USD)

    class Host(Strategy):
        """The log's broker-fill path on a real node, with only what it reads from its strategy."""
        _record_broker_fills = TradeLogStrategy._record_broker_fills
        _write_broker_fill = TradeLogStrategy._write_broker_fill
        _signed = staticmethod(TradeLogStrategy._signed)

        def on_start(self):
            self.logger, self._monitor_cache = _logger(state_dir, recorder), self.cache
            self.unmatched = seen.setdefault('unmatched', [])

            async def trade():
                await asyncio.sleep(.2)
                if holds:
                    self.submit_order(self.order_factory.limit(INSTRUMENT.id, m.OrderSide.BUY, m.Quantity.from_str(held),
                                                               m.Price.from_str(opened_at)))
            self.task = asyncio.get_running_loop().create_task(trade())

        def _wall_ns(self):
            return self.clock.timestamp_ns()

        def _note_unrecognised_fill(self, event):
            self.unmatched.append(str(event.trade_id))

        def on_order_filled(self, event):
            self.logger.record_event('order_filled', event)

        def on_stop(self):
            self._record_broker_fills()
            self._record_broker_fills()  # reading the cache again writes nothing twice

    async def main():
        node = LiveNode.build('BROKER', LiveNodeConfig(
            environment=Environment.SANDBOX, trader_id=m.TraderId('TEST-001'), logging=LoggerConfig(bypass_logging=True),
            exec_engine=LiveExecutionEngineConfig(reconciliation=True, reconciliation_startup_delay_secs=0),
            timeout_connection_secs=2, timeout_disconnection_secs=1, delay_post_stop_secs=0,
            exec_clients={'MT5': ExecutionClientConfig()}), exec_factories={'MT5': Factory()})
        node.add_strategy(Host(StrategyConfig(strategy_id=m.StrategyId('S-001'), oms_type=oms)))
        if other:
            class Other(Strategy):  # another strategy on the same account holding the same instrument
                def on_start(self):
                    async def trade():
                        await asyncio.sleep(.3)
                        self.submit_order(self.order_factory.limit(INSTRUMENT.id, m.OrderSide.BUY, m.Quantity.from_str('0.05'),
                                                                   m.Price.from_str(opened_at)))
                    self.task = asyncio.get_running_loop().create_task(trade())
            node.add_strategy(Other(StrategyConfig(strategy_id=m.StrategyId('S-002'), oms_type=oms)))
        handle = node.handle()

        async def stop():
            await asyncio.sleep(1.2)
            handle.stop()
        stopper = asyncio.create_task(stop())
        async with asyncio.timeout(10):
            await node.run_async()
            await stopper
    asyncio.run(main())
    decoder = Decoder()
    records = [decoder.feed(line) for line in recorder.lines]
    return records, recorder, seen.get('unmatched', [])


def _state(tmp_path, name):
    folder = tmp_path / name
    make_private_test_directory(folder)
    return folder


def _raw(recorder, kind):
    return [r for r in map(json.loads, recorder.lines) if r['kind'] == kind]


@pytest.mark.parametrize('sample', ['a', 'b'])
def test_a_broker_side_close_of_a_position_the_log_traded_is_recorded_with_its_result(tmp_path, sample):
    position, opening, _, closing, closed_at, venue_order, pnl = SAMPLES[sample]
    state = _state(tmp_path, 'hedging')
    _, recorder, unmatched = _run(state, netting=False, sample=sample)
    filled = [r['p'] for r in _raw(recorder, 'order_filled')]
    assert [p['trade_id'] for p in filled] == [opening, closing] and not unmatched
    broker = filled[1]
    assert broker['origin'] == 'broker' and broker['strategy_id'] == 'S-001' and broker['position_id'] == position
    assert broker['venue_order_id'] == venue_order and Decimal(broker['last_px']) == Decimal(closed_at)
    assert 'origin' not in filled[0] and not _raw(recorder, 'order_submitted')  # order counts are not touched
    [detail] = [r['p'] for r in _raw(recorder, 'fill_detail')]
    assert detail['trade_id'] == closing and detail['realized']['status'] == 'complete'
    assert Decimal(detail['realized']['amount']) == Decimal(pnl) and detail['realized']['position_effect'] == 'CLOSE'
    # a restart recovers the execution from the segments and does not write it again
    (state / 'segments').mkdir(parents=True, exist_ok=True)
    (state / 'segments' / '1.log').write_text(''.join(line.rstrip('\n') + '\n' for line in recorder.lines))
    restored = _logger(state, _Recorder())
    assert restored.has_execution('BTCUSD.MT5', closing) and restored.holds_position(position)
    assert restored.net_quantity('BTCUSD.MT5') == 0


def test_netting_accounts_record_a_reducing_fill_that_agrees_with_the_broker_position(tmp_path):
    _, recorder, unmatched = _run(_state(tmp_path, 'netting'), netting=True)
    filled = [r['p'] for r in _raw(recorder, 'order_filled')]
    assert [p.get('origin') for p in filled] == [None, 'broker'] and not unmatched
    [detail] = [r['p'] for r in _raw(recorder, 'fill_detail')]
    assert detail['realized']['status'] == 'unknown' and detail['realized']['position_effect'] == 'CLOSE'


@pytest.mark.parametrize('netting,change', [
    (True, dict(external_quantity='0.02')),                        # more than the log holds: may be another source
    (True, dict(external_side='BUY')),                              # adds to the holding: not a close of ours
    (True, dict(holds=False)),                                      # the log holds nothing
    (False, dict(holds=False)),                                     # a position this log never traded
])
def test_a_fill_that_cannot_be_attributed_only_raises_the_run_event(tmp_path, netting, change):
    _, recorder, unmatched = _run(_state(tmp_path, 'other'), netting=netting, **change)
    assert all(r['p'].get('origin') is None for r in _raw(recorder, 'order_filled'))
    assert unmatched == ['1733447531'] and not _raw(recorder, 'fill_detail')


@pytest.mark.parametrize('netting', [False, True])
def test_a_partial_broker_side_close_is_recorded(tmp_path, netting):
    _, recorder, unmatched = _run(_state(tmp_path, 'partial'), netting=netting, held='0.03')
    [_, broker] = [r['p'] for r in _raw(recorder, 'order_filled')]
    assert broker['origin'] == 'broker' and Decimal(broker['last_qty']) == Decimal('0.01') and not unmatched


@pytest.mark.parametrize('netting', [False, True])
def test_another_strategy_on_the_account_is_never_claimed_from(tmp_path, netting):
    """Netting: the account's position is more than this log holds, so the fill may be the other strategy's: not guessed.
    Hedging: the position id says whose it is."""
    _, recorder, unmatched = _run(_state(tmp_path, 'other'), netting=netting, other=True)
    filled = [r['p'] for r in _raw(recorder, 'order_filled')]
    if netting:
        assert [p.get('origin') for p in filled] == [None] and unmatched == ['1733447531']
    else:
        assert [p.get('origin') for p in filled] == [None, 'broker'] and not unmatched


@pytest.mark.parametrize('netting', [False, True])
def test_the_account_history_from_before_this_log_is_never_taken(tmp_path, netting):
    _, recorder, unmatched = _run(_state(tmp_path, 'old'), netting=netting, age_ns=3600 * 10**9)
    assert [r['p'].get('origin') for r in _raw(recorder, 'order_filled')] == [None] and not unmatched
