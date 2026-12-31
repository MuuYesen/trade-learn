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


def _run(state_dir, *, netting, sample='a', external_quantity='0.01', external_side='SELL', holds=True, held='0.01', other=False, age_ns=0, broker=True, fill_own=True, purge=False):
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
            self.task = asyncio.create_task(broker_side()) if broker else None

        async def _submit_order(self, command):
            order = command.order
            mine = str(order.strategy_id) == 'S-001'
            venue = m.VenueOrderId('880001' if mine else '880002')
            self.generate_order_submitted(order)
            await asyncio.sleep(.02)
            self.generate_order_accepted(order, venue, self.clock.timestamp_ns())
            await asyncio.sleep(.02)
            if not fill_own:
                return  # the process stops before the fill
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
        _reduces = TradeLogStrategy._reduces
        BROKER_FILL_RETRIES = TradeLogStrategy.BROKER_FILL_RETRIES
        _signed = staticmethod(TradeLogStrategy._signed)

        def on_start(self):
            self.logger, self._monitor_cache = _logger(state_dir, recorder), self.cache
            self.unmatched = seen.setdefault('unmatched', [])

            async def trade():
                await asyncio.sleep(.2)
                if holds:
                    self.submit_order(self.order_factory.limit(INSTRUMENT.id, m.OrderSide.BUY, m.Quantity.from_str(held),
                                                               m.Price.from_str(opened_at)))
                if purge:  # the node has forgotten the closed opening order before the broker closes the position
                    await asyncio.sleep(.2)
                    self._purge()
            self.task = asyncio.get_running_loop().create_task(trade())

        def _purge(self):
            before = len(self.cache.orders())
            self.cache.purge_closed_orders(self.clock.timestamp_ns(), 0)
            self.cache.purge_closed_positions(self.clock.timestamp_ns(), 0)
            seen.setdefault('purged', []).append(before - len(self.cache.orders()))

        def _wall_ns(self):
            return self.clock.timestamp_ns()

        def _note_unrecognised_fill(self, event):
            self.unmatched.append(str(event.trade_id))

        def on_order_accepted(self, event):
            self.logger.record_event('order_accepted', event)

        def on_order_filled(self, event):
            self.logger.record_event('order_filled', event)

        def on_stop(self):
            for _ in range(4):  # account periods: reading the cache again writes nothing twice
                self._record_broker_fills(periodic=True)
            if purge:  # and purged broker orders are not written again either
                self._purge()
                self._record_broker_fills(periodic=True)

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
    if purge:
        assert sum(seen['purged']) >= 1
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
    assert restored.has_execution('BTCUSD.MT5', closing) and restored.held_position(position) is None
    assert restored.net_quantity('BTCUSD.MT5') == 0


@pytest.mark.parametrize('netting', [False, True])
def test_the_node_purging_closed_orders_changes_nothing_in_the_log(tmp_path, netting):
    position, opening, _, closing, _, _, _ = SAMPLES['a']
    _, recorder, unmatched = _run(_state(tmp_path, 'purge'), netting=netting, purge=True)
    assert [r['p']['trade_id'] for r in _raw(recorder, 'order_filled')] == [opening, closing] and not unmatched
    assert len(_raw(recorder, 'fill_detail')) == 1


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


def _restart(state, recorder, *, netting, reports, held):
    """A new process: the log restored from its segments, an empty node cache, and the venue's mass status at start-up.
    ``reports(now)`` -> (order reports, fill reports, position reports)."""
    (state / 'segments').mkdir(parents=True, exist_ok=True)
    (state / 'segments' / '1.log').write_text(''.join(line.rstrip('\n') + '\n' for line in recorder.lines))
    after, unmatched = _Recorder(), []
    oms = m.OmsType.NETTING if netting else m.OmsType.HEDGING

    class Exec(ExecutionClient):
        async def _connect(self):
            self._handle_instrument(INSTRUMENT)
            cash = m.Money(10000, USD)
            self.generate_account_state([m.AccountBalance(cash, m.Money(0, USD), cash)], [], True, self.clock.timestamp_ns())

        async def _disconnect(self):
            pass

        async def _generate_mass_status(self, lookback):
            now = self.clock.timestamp_ns()
            status = m.ExecutionMassStatus(m.ClientId('MT5'), ACCOUNT, m.Venue('MT5'), now)
            orders, fills, positions = reports(now)
            status.add_order_reports(orders)
            status.add_fill_reports(fills)
            status.add_position_reports(positions)
            return status

    class Factory(ExecutionClientFactory):
        def create(self, **kwargs):
            return Exec(**kwargs, venue=m.Venue('MT5'), account_id=ACCOUNT, account_type=m.AccountType.MARGIN, oms_type=oms,
                        base_currency=USD)

    class Host(Strategy):
        _record_broker_fills = TradeLogStrategy._record_broker_fills
        _write_broker_fill = TradeLogStrategy._write_broker_fill
        _reduces = TradeLogStrategy._reduces
        _signed = staticmethod(TradeLogStrategy._signed)
        BROKER_FILL_RETRIES = TradeLogStrategy.BROKER_FILL_RETRIES

        def on_start(self):
            self.logger, self._monitor_cache = _logger(state, after), self.cache

        def _wall_ns(self):
            return self.clock.timestamp_ns()

        def _note_unrecognised_fill(self, event):
            unmatched.append(str(event.trade_id))

        def on_order_filled(self, event):  # reconciliation may hand an own fill to the strategy: the logger decides as usual
            if self.logger.reconciled_fill_decision(event) == 'keep':
                self.logger.record_event('order_filled', event)

        def on_stop(self):
            for _ in range(4):
                self._record_broker_fills(periodic=True)

    async def main():
        node = LiveNode.build('RESTART', LiveNodeConfig(
            environment=Environment.SANDBOX, trader_id=m.TraderId('TEST-001'), logging=LoggerConfig(bypass_logging=True),
            exec_engine=LiveExecutionEngineConfig(reconciliation=True, reconciliation_startup_delay_secs=0),
            timeout_connection_secs=2, timeout_disconnection_secs=1, delay_post_stop_secs=0,
            exec_clients={'MT5': ExecutionClientConfig()}), exec_factories={'MT5': Factory()})
        node.add_strategy(Host(StrategyConfig(strategy_id=m.StrategyId('S-001'), oms_type=oms)))
        handle = node.handle()

        async def stop():
            await asyncio.sleep(1.0)
            handle.stop()
        stopper = asyncio.create_task(stop())
        async with asyncio.timeout(10):
            await node.run_async()
            await stopper
    asyncio.run(main())
    return [r['p'] for r in _raw(after, 'order_filled')], [r['p'] for r in _raw(after, 'fill_detail')], unmatched


def _order(venue_order, side, at, quantity='0.01', cid=None, position=None):
    quantity = m.Quantity.from_str(quantity)
    extra = dict(venue_position_id=m.PositionId(position)) if position else {}
    if cid:
        extra['client_order_id'] = m.ClientOrderId(cid)
    return m.OrderStatusReport(ACCOUNT, INSTRUMENT.id, m.VenueOrderId(venue_order), side, m.OrderType.MARKET, m.TimeInForce.GTC,
                               m.OrderStatus.FILLED, quantity, quantity, at, at, at, **extra)


def _fill(venue_order, trade, side, price, at, quantity='0.01', cid=None, position=None):
    extra = dict(venue_position_id=m.PositionId(position)) if position else {}
    if cid:
        extra['client_order_id'] = m.ClientOrderId(cid)
    return m.FillReport(ACCOUNT, INSTRUMENT.id, m.VenueOrderId(venue_order), m.TradeId(trade), side, m.Quantity.from_str(quantity),
                        m.Price.from_str(price), m.Money(0, USD), m.LiquiditySide.NO_LIQUIDITY_SIDE, at, at, **extra)


@pytest.mark.parametrize('netting', [False, True])
def test_a_close_made_while_the_process_was_down_is_recorded_after_the_restart(tmp_path, netting):
    position, opening, opened_at, closing, closed_at, venue_order, pnl = SAMPLES['b']
    state = _state(tmp_path, 'down')
    _, recorder, _ = _run(state, netting=netting, sample='b', broker=False)
    [first] = _raw(recorder, 'order_filled')
    where = None if netting else position
    cid, opened_ns = first['p']['client_order_id'], first['p']['ts_event']

    def reports(now):
        return ([_order('880001', m.OrderSide.BUY, opened_ns, cid=cid, position=where),
                 _order(venue_order, m.OrderSide.SELL, now, position=where)],
                [_fill('880001', opening, m.OrderSide.BUY, opened_at, opened_ns, cid=cid, position=where),
                 _fill(venue_order, closing, m.OrderSide.SELL, closed_at, now, position=where)], [])
    filled, details, unmatched = _restart(state, recorder, netting=netting, reports=reports, held='0.01')
    assert [(p['trade_id'], p.get('origin')) for p in filled] == [(closing, 'broker')] and not unmatched
    [detail] = details
    if netting:
        assert detail['realized']['status'] == 'unknown'
    else:
        assert Decimal(detail['realized']['amount']) == Decimal(pnl) and detail['realized']['status'] == 'complete'


@pytest.mark.parametrize('netting,with_cid', [(False, True), (False, False), (True, True), (True, False)])
def test_an_own_order_filled_while_the_process_was_down_is_recorded_as_own(tmp_path, netting, with_cid):
    """Accepted, then the process stops; the fill comes back only through start-up reconciliation."""
    position, opening, opened_at, *_ = SAMPLES['a']
    state = _state(tmp_path, 'own')
    _, recorder, _ = _run(state, netting=netting, broker=False, fill_own=False)
    [accepted] = _raw(recorder, 'order_accepted')
    cid = accepted['p']['client_order_id'] if with_cid else None
    where = None if netting else position

    def reports(now):
        side = m.OrderSide.BUY
        report = [] if netting else []
        return ([_order('880001', side, now, cid=cid, position=where)],
                [_fill('880001', opening, side, opened_at, now, cid=cid, position=where)], report)
    filled, details, unmatched = _restart(state, recorder, netting=netting, reports=reports, held='0')
    assert [(p['trade_id'], p.get('origin'), p['strategy_id']) for p in filled] == [(opening, None, 'S-001')] and not unmatched
    assert all(d['realized']['position_effect'] == 'OPEN' for d in details)


def test_the_books_survive_history_eviction_and_take_voided_fills_out(tmp_path):
    """Positions and holdings are the log's own books, not the bounded fill history (4096 rows, a day of a busy strategy)."""
    from dataclasses import replace
    from nautilus_trader.core import UUID4
    from tests.log_events import order_filled
    state = _state(tmp_path, 'books')
    settings = replace(MonitorSettings('TESTSRC', 'ic-test', '123', str(state), framework_strategy_id='IC-001',
                                       framework_account_id='TESTSRC-123'), capacity=4)
    recorder = _Recorder()
    logger = TradeLogger(settings, recorder=recorder)
    for number in range(12):
        logger.record_event('order_filled', order_filled(f'C{number}', f'T{number}'))
    assert logger.net_quantity('BTCUSD.TESTVENUE') == Decimal('0.12')
    assert logger.held_position('P1') == (Decimal('0.12'), Decimal('100.25'))
    last = order_filled('CL', 'TL', qty='0.05', venue_order_id='VL')
    logger.record_event('order_filled', last)
    logger.record_event('order_fill_voided', m.OrderFillVoided(
        trader_id=last.trader_id, strategy_id=last.strategy_id, instrument_id=last.instrument_id,
        client_order_id=last.client_order_id, venue_order_id=last.venue_order_id, account_id=last.account_id,
        correction_id='K1', trade_id=last.trade_id, voided_qty=last.last_qty, order_side=last.order_side,
        order_type=last.order_type, last_px=last.last_px, currency=last.currency, liquidity_side=last.liquidity_side,
        event_id=UUID4(), ts_event=last.ts_event, ts_init=last.ts_init, reconciliation=False, is_reopened=False,
        position_id=last.position_id))
    assert logger.net_quantity('BTCUSD.TESTVENUE') == Decimal('0.12')
    (state / 'segments').mkdir(parents=True, exist_ok=True)
    (state / 'segments' / '1.log').write_text(''.join(line.rstrip('\n') + '\n' for line in recorder.lines))
    restored = TradeLogger(settings, recorder=_Recorder())
    assert restored.net_quantity('BTCUSD.TESTVENUE') == Decimal('0.12') and restored.held_position('P1')[0] == Decimal('0.12')


def test_a_broker_position_that_arrives_late_is_looked_at_again_before_it_is_only_reported(tmp_path):
    from types import SimpleNamespace as N
    positions, reported, written = [], [], []

    def event(trade, side='SELL', quantity='0.01'):
        event = type('OrderFilled', (), {})()
        event.__dict__.update(account_id=str(ACCOUNT), venue_order_id=trade, client_order_id=trade, trade_id=trade,
                              instrument_id='X', position_id=None, order_side=side, last_qty=quantity, ts_event=1)
        return event
    fills = [event('good'), event('adds', side='BUY')]
    host = N(logger=N(settings=N(framework_account_id=str(ACCOUNT), account_id='1'), broker_fill_floor_ns=0,
                      has_execution=lambda *a: False, stale_fill=lambda e: False, owns_order=lambda *a: False, net_quantity=lambda i: Decimal('0.02')),
             _monitor_cache=N(orders=lambda **k: [N(events=lambda: fills)], positions_open=lambda **k: positions),
             BROKER_FILL_RETRIES=3, _note_unrecognised_fill=lambda e: reported.append(e.trade_id),
             _write_broker_fill=lambda e, **k: (written.append(e.trade_id), host._broker_seen.add(e.trade_id)))
    host._signed = TradeLogStrategy._signed
    host._reduces = lambda e, held: TradeLogStrategy._reduces(host, e, held)

    def scan(periodic=True):
        TradeLogStrategy._record_broker_fills(host, periodic=periodic)
    scan()
    assert reported == ['adds'] and not written           # the ineligible one alone; the other is not written off yet
    scan(periodic=False)                                  # position events do not use up the retries
    positions.append(N(account_id=str(ACCOUNT), entry='BUY', quantity='0.01'))
    scan()
    assert written == ['good'] and reported == ['adds']   # the broker position caught up
    fills.append(event('never'))
    positions.clear()                                     # the broker disagrees and stays so
    for _ in range(3):
        scan()
    assert reported == ['adds', 'never']


def test_after_segment_gc_an_accepted_orders_ids_are_still_known(tmp_path):
    from dataclasses import replace
    from leafquant_monitor.recovery import RecoveryIndex
    from tests.log_events import order_accepted
    state = _state(tmp_path, 'ids')
    settings = replace(MonitorSettings('TESTSRC', 'ic-test', '123', str(state), framework_strategy_id='IC-001',
                                       framework_account_id='TESTSRC-123'), capacity=3)  # no count limit on ids
    recorder = _Recorder()
    logger = TradeLogger(settings, recorder=recorder)
    for number in range(6):
        logger.record_event('order_accepted', order_accepted(f'C{number}', venue_order_id=f'V{number}'))
    (state / 'segments').mkdir(parents=True, exist_ok=True)
    segment = state / 'segments' / '1.log'
    segment.write_text(''.join(line.rstrip('\n') + '\n' for line in recorder.lines))
    RecoveryIndex.standard(settings).preserve(segment)
    segment.unlink()
    assert [row[:2] for row in RecoveryIndex.standard(settings).own_orders()] == [(f'C{n}', f'V{n}') for n in range(6)]
    restored = TradeLogger(settings, recorder=_Recorder())
    assert restored.owns_order('x', 'V5') and restored.owns_order('C3', 'x') and restored.owns_order('C0', 'V0')


def test_an_own_close_that_fills_after_the_strategy_stopped_is_recorded_with_its_result(tmp_path):
    """MT5 12-20: a close accepted, the strategy stops on a submit timeout, the broker fills seconds later."""
    from nautilus_trader import model as model
    from tests.log_events import order_accepted
    position, opening, opened_at, closing, closed_at, venue_order, pnl = SAMPLES['b']
    state = _state(tmp_path, 'late')
    _, recorder, _ = _run(state, netting=False, sample='b', broker=False)
    _logger(state, recorder).record_event('order_accepted', order_accepted(
        'M-CLOSE', strategy='S-001', account=str(ACCOUNT), instrument='BTCUSD.MT5', venue_order_id=venue_order))
    opened_ns = _raw(recorder, 'order_filled')[0]['p']['ts_event']

    def reports(now):
        return ([_order('880001', model.OrderSide.BUY, opened_ns, position=position),
                 _order(venue_order, model.OrderSide.SELL, now, position=position)],
                [_fill('880001', opening, model.OrderSide.BUY, opened_at, opened_ns, position=position),
                 _fill(venue_order, closing, model.OrderSide.SELL, closed_at, now, position=position)], [])
    filled, [detail], unmatched = _restart(state, recorder, netting=False, reports=reports, held='0.01')
    assert [(p['trade_id'], p.get('origin')) for p in filled] == [(closing, None)] and not unmatched
    assert detail['realized']['status'] == 'complete' and Decimal(detail['realized']['amount']) == Decimal(pnl)


def test_failed_restarts_do_not_move_the_point_broker_fills_are_read_from(tmp_path):
    """MT5 12-20: the fill came seconds after the stop, then 22 starts failed before the strategy ran again."""
    state = _state(tmp_path, 'floor')
    start = 1_797_000_000 * 10**9
    logger = _logger(state, recorder := _Recorder())
    logger.record('heartbeat', {}, observed_ts_ns=start)
    logger._emit('account_snapshot', dict(state={}, positions=dict(complete=True, reports=[])), observed_ts_ns=start + 10**9)
    logger.record('heartbeat', {}, observed_ts_ns=start + 20 * 60 * 10**9)   # a later start that never read the account
    (state / 'segments').mkdir(parents=True, exist_ok=True)
    (state / 'segments' / '1.log').write_text(''.join(line.rstrip('\n') + '\n' for line in recorder.lines))
    assert _logger(state, _Recorder()).broker_fill_floor_ns == start + 10**9 - 60 * 10**9
