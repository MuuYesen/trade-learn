"""Order records age out by time, never by count; open orders are never dropped."""
import pytest

pytest.importorskip('nautilus_trader')

from nautilus_trader.live import LiveExecutionEngineConfig

from tradelearn_runtime.store import CACHE_PURGE, with_cache_purge


def public(config):
    return {n: getattr(config, n) for n in dir(config) if not n.startswith('_') and not callable(getattr(config, n))}


def test_unset_purge_settings_are_filled_and_everything_else_is_unchanged():
    given = LiveExecutionEngineConfig(reconciliation=True, reconciliation_lookback_mins=1440,
                                      purge_closed_orders_buffer_mins=240)
    built = with_cache_purge(given)
    expected = public(given) | CACHE_PURGE | dict(purge_closed_orders_buffer_mins=240)
    assert public(built) == expected


# ---- the log's own order facts

import json
import time
from itertools import count

from leafquant_monitor.logger import ORDER_RETENTION_SECONDS, MonitorSettings, TradeLogger
from tests.log_events import order_accepted, order_filled
from tests.windows_private_directory import make_private_test_directory

DAY = 86400 * 10**9


RUNS = count(1)


class Recorder:
    def __init__(self):
        self.lines, self.run_id = [], f'r{next(RUNS)}'

    def append(self, raw):
        self.lines.append(raw)
        return True

    def status(self):
        return json.dumps(dict(run_id=self.run_id, accepted=len(self.lines), durable=len(self.lines), error=None))

    flush = close = status


def expire(logger, *args):
    logger.expire_orders(*args)
    logger.wait_state_saved()


def settings(state, **kwargs):
    return MonitorSettings('TESTSRC', 'ic-test', '1', str(state), framework_strategy_id='IC-001',
                           framework_account_id='TESTSRC-123', **kwargs)


def segment(state, recorder, name='1.log'):
    (state / 'segments').mkdir(parents=True, exist_ok=True)
    path = state / 'segments' / name
    path.write_text(''.join(line.rstrip('\n') + '\n' for line in recorder.lines))
    return path


def test_three_days_is_the_one_default():
    assert ORDER_RETENTION_SECONDS == MonitorSettings('s', 't', 'a', '/tmp/x').history_retention_seconds == 3 * 86400


def test_an_order_ages_out_unless_it_is_open(tmp_path):
    make_private_test_directory(tmp_path)
    logger = TradeLogger(settings(tmp_path), recorder=Recorder())
    for cid, venue in (('done', 'V1'), ('working', 'V2')):
        logger.record_event('order_accepted', order_accepted(cid, venue_order_id=venue))
        logger.record_event('order_filled', order_filled(cid, f'T-{cid}', venue_order_id=venue))
    later = time.time_ns() + 2 * DAY
    expire(logger, ['working'], later)
    assert logger.owns_order('done', 'V1') and logger.has_execution('BTCUSD.TESTVENUE', 'T-done')  # inside the window
    for days in (4, 40):
        expire(logger, ['working'], later + days * DAY)
    assert not logger.owns_order('done', 'V1') and not logger.has_execution('BTCUSD.TESTVENUE', 'T-done')
    assert logger.owns_order('working', 'x') and logger.has_execution('BTCUSD.TESTVENUE', 'T-working')
    assert len(logger._fill_events) == len(logger._fills) == len(logger._window) == 1


def test_positions_survive_a_restart_after_their_fills_left_the_index(tmp_path):
    from leafquant_monitor.recovery import RecoveryIndex
    make_private_test_directory(tmp_path)
    recorder = Recorder()
    config = settings(tmp_path, history_retention_seconds=1)
    logger = TradeLogger(config, recorder=recorder)
    logger.record_event('order_accepted', order_accepted('C1', venue_order_id='V1'))
    logger.record_event('order_filled', order_filled('C1', 'T1', venue_order_id='V1'))
    held = logger.held_position('P1')
    assert held is not None
    path = segment(tmp_path, recorder)
    expire(logger, [], time.time_ns() + DAY)
    RecoveryIndex.standard(config).preserve(path)
    path.unlink()
    time.sleep(1.1)
    assert list(RecoveryIndex.standard(config).records()) == [] and RecoveryIndex.standard(config).own_orders() == []
    restored = TradeLogger(config, recorder=Recorder())
    assert restored.held_position('P1') == held and restored.net_quantity('BTCUSD.TESTVENUE') == held[0]


def test_a_restart_counts_each_fill_into_the_books_once(tmp_path):
    make_private_test_directory(tmp_path)
    recorder = Recorder()
    logger = TradeLogger(settings(tmp_path), recorder=recorder)
    logger.record_event('order_filled', order_filled('C1', 'T1', ts_event=time.time_ns()))
    expire(logger, [])  # the books are saved up to here
    logger.record_event('order_filled', order_filled('C2', 'T2', ts_event=time.time_ns()))  # and this one only reached the log
    segment(tmp_path, recorder)
    restored = TradeLogger(settings(tmp_path), recorder=Recorder())
    assert restored.held_position('P1') == logger.held_position('P1')


def test_the_records_reach_disk_before_the_books_are_saved(tmp_path):
    make_private_test_directory(tmp_path)
    seen = []

    class Flushing(Recorder):
        def flush(self):
            seen.append((tmp_path / 'books.json').exists())
            return self.status()

    logger = TradeLogger(settings(tmp_path), recorder=Flushing())
    logger.record_event('order_filled', order_filled('C1', 'T1', ts_event=time.time_ns()))
    expire(logger, [])
    assert seen == [False] and (tmp_path / 'books.json').exists() and (tmp_path / 'open-orders.json').exists()


def test_books_are_not_saved_when_the_records_cannot_reach_disk(tmp_path):
    make_private_test_directory(tmp_path)

    class Broken(Recorder):
        def flush(self):
            raise RuntimeError('disk')

    logger = TradeLogger(settings(tmp_path), recorder=Broken())
    logger.record_event('order_filled', order_filled('C1', 'T1', ts_event=time.time_ns()))
    expire(logger, [])
    assert not (tmp_path / 'books.json').exists() and not (tmp_path / 'open-orders.json').exists()


def test_a_fill_on_disk_but_not_yet_in_the_saved_books_survives_four_days_down(tmp_path, monkeypatch):
    from leafquant_monitor.recovery import RecoveryIndex
    make_private_test_directory(tmp_path)
    recorder = Recorder()
    logger = TradeLogger(settings(tmp_path), recorder=recorder)
    logger.record_event('order_filled', order_filled('C1', 'T1', ts_event=time.time_ns()))
    expire(logger, [])
    logger.record_event('order_filled', order_filled('C2', 'T2', ts_event=time.time_ns()))  # reaches disk, the process dies before the next save
    held = logger.held_position('P1')
    path = segment(tmp_path, recorder)
    RecoveryIndex.standard(settings(tmp_path)).preserve(path)
    path.unlink()
    now = time.time_ns()
    monkeypatch.setattr(time, 'time_ns', lambda: now + 4 * DAY)
    restored = TradeLogger(settings(tmp_path), recorder=Recorder())
    assert restored.held_position('P1') == held and restored.has_execution('BTCUSD.TESTVENUE', 'T2')
    assert not restored.has_execution('BTCUSD.TESTVENUE', 'T1')  # already counted: aged out
    expire(restored, [], now + 4 * DAY)  # once saved, it ages out too
    again = TradeLogger(settings(tmp_path), recorder=Recorder())
    assert again.held_position('P1') == held and not again.has_execution('BTCUSD.TESTVENUE', 'T2')


def test_a_clock_behind_the_saved_state_is_warned(tmp_path, monkeypatch, caplog):
    make_private_test_directory(tmp_path)
    logger = TradeLogger(settings(tmp_path), recorder=Recorder())
    logger.record_event('order_filled', order_filled('C1', 'T1', ts_event=time.time_ns()))
    expire(logger, [])
    now = time.time_ns()
    monkeypatch.setattr(time, 'time_ns', lambda: now - DAY)
    TradeLogger(settings(tmp_path), recorder=Recorder())
    assert 'behind the saved log state' in caplog.text


@pytest.mark.parametrize('name', ['books.json', 'open-orders.json'])
def test_an_unreadable_state_file_names_itself_and_how_to_recover(tmp_path, name):
    make_private_test_directory(tmp_path)
    recorder = Recorder()
    logger = TradeLogger(settings(tmp_path), recorder=recorder)
    logger.record_event('order_filled', order_filled('C1', 'T1', ts_event=time.time_ns()))
    expire(logger, [])
    from leafquant_monitor.recovery import RecoveryIndex
    RecoveryIndex.standard(settings(tmp_path)).preserve(segment(tmp_path, recorder))
    (tmp_path / name).write_text('')
    with pytest.raises(ValueError, match=f'{name} is unreadable.*move that file away'):
        TradeLogger(settings(tmp_path), recorder=Recorder())


def test_a_fill_reported_again_after_it_aged_out_is_not_counted_twice(tmp_path, caplog):
    make_private_test_directory(tmp_path)
    recorder = Recorder()
    logger = TradeLogger(settings(tmp_path, history_retention_seconds=1), recorder=recorder)
    fill = order_filled('C1', 'T1', venue_order_id='V1', ts_event=time.time_ns())
    logger.record_event('order_filled', fill)
    held = logger.held_position('P1')
    expire(logger, [], time.time_ns() + DAY)
    time.sleep(1.1)
    lines = len(recorder.lines)
    again = order_filled('C1', 'T1', venue_order_id='V1', ts_event=fill.ts_event, commission='0.07')
    assert logger.stale_fill(again) and logger.reconciled_fill_decision(again) == 'stale'
    assert logger.record_event('order_filled', again) is None
    assert logger.held_position('P1') == held and len(recorder.lines) == lines
    assert 'not recorded again' in caplog.text


def test_a_fill_missed_while_down_is_newer_than_the_books_and_counted(tmp_path, monkeypatch):
    make_private_test_directory(tmp_path)
    recorder = Recorder()
    logger = TradeLogger(settings(tmp_path), recorder=recorder)
    logger.record_event('order_filled', order_filled('C1', 'T1', ts_event=time.time_ns()))
    expire(logger, [])
    held = logger.held_position('P1')[0]
    missed_ns = time.time_ns() + 3600 * 10**9  # executed an hour after the process stopped, read four days later
    segment(tmp_path, recorder)
    now = time.time_ns()
    monkeypatch.setattr(time, 'time_ns', lambda: now + 4 * DAY)
    restored = TradeLogger(settings(tmp_path), recorder=Recorder())
    missed = order_filled('C2', 'T2', ts_event=missed_ns)
    assert not restored.stale_fill(missed) and restored.record_event('order_filled', missed) is not None
    assert restored.held_position('P1')[0] == held * 2


def test_a_clock_step_back_does_not_lose_a_fill_from_the_books(tmp_path):
    make_private_test_directory(tmp_path)
    recorder = Recorder()
    logger = TradeLogger(settings(tmp_path), recorder=recorder)
    logger.record_event('order_filled', order_filled('C1', 'T1', ts_event=time.time_ns()), observed_ts_ns=time.time_ns())
    expire(logger, [])
    logger.record_event('order_filled', order_filled('C2', 'T2', ts_event=time.time_ns()), observed_ts_ns=time.time_ns() - 5 * 10**9)
    held = logger.held_position('P1')
    segment(tmp_path, recorder)
    assert TradeLogger(settings(tmp_path), recorder=Recorder()).held_position('P1') == held


def test_an_emulated_order_counts_as_open_and_its_spilled_reference_stays(tmp_path):
    from types import SimpleNamespace
    make_private_test_directory(tmp_path)
    logger = TradeLogger(settings(tmp_path, history_hot_limit=1, history_spill_batch=1, history_retention_seconds=3),
                         recorder=Recorder())
    for cid in ('R0', 'R1'):
        logger.bind_order(cid, f'trace-{cid}', reference=dict(instrument_id='BTCUSD.TESTVENUE', side='BUY', price='100',
            price_currency='USD', quantity_unit='base', source_ts_ns=1, source_reference='q'))
        logger._order_references.acknowledge(cid, f'r1:{cid}', accepted=0)
        logger._order_references.maybe_spill(lambda: 10**9)
    time.sleep(1.5)
    expire(logger, ['R0', 'R1'])
    time.sleep(2)
    logger._order_references.expire()
    assert logger._order_references.get('R0') is not None and logger._order_references.get('R1') is not None


def test_a_configuration_that_still_names_the_removed_budget_says_so(tmp_path):
    path = tmp_path / 'm.json'
    path.write_text(json.dumps(dict(source='X', strategy_id='s', account_id='a', state_dir=str(tmp_path), max_event_history=1)))
    with pytest.raises(ValueError, match='max_event_history was removed'):
        MonitorSettings.from_file(path)


def test_ids_from_the_previous_index_table_are_carried_over(tmp_path):
    import sqlite3
    make_private_test_directory(tmp_path)
    db = sqlite3.connect(tmp_path / 'recovery.sqlite')
    db.execute('CREATE TABLE recent_orders(ordinal INTEGER PRIMARY KEY AUTOINCREMENT,client_id TEXT UNIQUE NOT NULL,venue_id TEXT)')
    db.execute("INSERT INTO recent_orders(client_id,venue_id) VALUES('OLD1','VOLD1')")
    db.commit()
    db.close()
    assert TradeLogger(settings(tmp_path), recorder=Recorder()).owns_order('OLD1', 'VOLD1')


def test_cancelling_a_finished_order_is_ignored():
    from types import SimpleNamespace
    from tradelearn_runtime.broker import NautilusBroker

    def refuse(_):
        raise ValueError('cancel requires this strategy/account native order')

    broker = NautilusBroker(SimpleNamespace(cancel=refuse))
    finished = SimpleNamespace(info=dict(client_oid='gone'), alive=lambda: False)
    assert broker.cancel(finished) is None


@pytest.mark.parametrize('saves', [1, 3])
def test_a_fill_never_recorded_is_counted_however_late_it_arrives(tmp_path, saves):
    make_private_test_directory(tmp_path)
    logger = TradeLogger(settings(tmp_path, history_retention_seconds=1), recorder=Recorder())
    logger.record_event('order_accepted', order_accepted('C1', venue_order_id='V1'))
    for n in range(saves):  # the link to the broker is down; the books keep being saved
        expire(logger, ['C1'], time.time_ns() + n * DAY)
    time.sleep(1.1)
    late = order_filled('C1', 'T1', venue_order_id='V1', ts_event=time.time_ns() - 5 * DAY)
    assert not logger.stale_fill(late) and logger.record_event('order_filled', late) is not None
    assert logger.held_position('P1') is not None


def test_counted_fills_stay_known_across_restarts_however_long_and_memory_holds_none_of_them(tmp_path, monkeypatch):
    make_private_test_directory(tmp_path)
    logger = TradeLogger(settings(tmp_path), recorder=Recorder())
    fill = order_filled('C1', 'T1', ts_event=time.time_ns())
    logger.record_event('order_filled', fill)
    now = time.time_ns()
    expire(logger, [], now)
    expire(logger, [], now + 4 * DAY)
    assert not logger.owns_order('C1', 'x') and logger.stale_fill(fill) and not logger._marks._pending
    monkeypatch.setattr(time, 'time_ns', lambda: now + 400 * DAY)
    restored = TradeLogger(settings(tmp_path), recorder=Recorder())
    assert restored.stale_fill(fill) and restored.record_event('order_filled', fill) is None


@pytest.mark.parametrize('restart', [False, True])
def test_a_void_after_the_fill_aged_out_still_takes_it_back_once(tmp_path, restart):
    from nautilus_trader.core import UUID4
    from nautilus_trader.model import OrderFillVoided
    make_private_test_directory(tmp_path)
    recorder = Recorder()
    logger = TradeLogger(settings(tmp_path), recorder=recorder)
    fill = order_filled('C1', 'T1', venue_order_id='V1', ts_event=time.time_ns())
    logger.record_event('order_filled', fill)
    expire(logger, [], time.time_ns() + 4 * DAY)
    assert logger.held_position('P1') is not None and not logger.has_execution('BTCUSD.TESTVENUE', 'T1')
    void = OrderFillVoided(
        trader_id=fill.trader_id, strategy_id=fill.strategy_id, instrument_id=fill.instrument_id,
        client_order_id=fill.client_order_id, venue_order_id=fill.venue_order_id, account_id=fill.account_id,
        correction_id='CORR-1', trade_id=fill.trade_id, voided_qty=fill.last_qty, order_side=fill.order_side,
        order_type=fill.order_type, last_px=fill.last_px, currency=fill.currency, liquidity_side=fill.liquidity_side,
        event_id=UUID4(), ts_event=time.time_ns(), ts_init=time.time_ns(), reconciliation=True, is_reopened=False,
        commission_voided=fill.commission, position_id=fill.position_id)
    logger.record_event('order_fill_voided', void)
    assert logger.held_position('P1') is None and logger.net_quantity('BTCUSD.TESTVENUE') == 0
    if restart:
        segment(tmp_path, recorder)
        logger = TradeLogger(settings(tmp_path), recorder=Recorder())
        assert logger.held_position('P1') is None and logger.net_quantity('BTCUSD.TESTVENUE') == 0
    logger.record_event('order_fill_voided', void)  # reported again: nothing more is taken back
    assert logger.net_quantity('BTCUSD.TESTVENUE') == 0



def test_an_order_accepted_after_the_last_save_keeps_its_venue_id_through_a_long_stop(tmp_path, monkeypatch):
    from leafquant_monitor.recovery import RecoveryIndex
    make_private_test_directory(tmp_path)
    recorder = Recorder()
    logger = TradeLogger(settings(tmp_path), recorder=recorder)
    logger.record_event('order_accepted', order_accepted('C0', venue_order_id='V0'))
    expire(logger, [])
    logger.record_event('order_accepted', order_accepted('C1', venue_order_id='V1'))
    path = segment(tmp_path, recorder)
    RecoveryIndex.standard(settings(tmp_path)).preserve(path)
    path.unlink()
    now = time.time_ns()
    monkeypatch.setattr(time, 'time_ns', lambda: now + 4 * DAY)
    assert TradeLogger(settings(tmp_path), recorder=Recorder()).owns_order('x', 'V1')


def test_saving_never_blocks_the_callback_and_nothing_queues_behind_a_slow_disk(tmp_path):
    import threading
    make_private_test_directory(tmp_path)
    release, flushes = threading.Event(), []

    class Slow(Recorder):
        def flush(self):
            flushes.append(1)
            release.wait(5)
            return self.status()

    logger = TradeLogger(settings(tmp_path), recorder=Slow())
    logger.record_event('order_filled', order_filled('C1', 'T1', ts_event=time.time_ns()))
    now, started = time.time_ns(), time.perf_counter()
    logger.expire_orders([], now)
    logger.expire_orders([], now + DAY)  # the first write is still running: skipped, not queued
    assert time.perf_counter() - started < 1 and logger.stale_fill(order_filled('C1', 'T1')) is False
    release.set()
    logger.wait_state_saved()
    assert len(flushes) == 1 and (tmp_path / 'books.json').exists()


def test_a_failed_write_is_retried_and_does_not_raise(tmp_path):
    make_private_test_directory(tmp_path)
    broken = [True]

    class Flaky(Recorder):
        def flush(self):
            if broken:
                broken.pop()
                raise RuntimeError('disk')
            return self.status()

    logger = TradeLogger(settings(tmp_path), recorder=Flaky())
    logger.record_event('order_filled', order_filled('C1', 'T1', ts_event=time.time_ns()))
    now = time.time_ns()
    expire(logger, [], now)
    assert not (tmp_path / 'books.json').exists() and logger._marks._pending
    expire(logger, [], now + DAY)
    logger._forget_written_marks()
    assert (tmp_path / 'books.json').exists() and not logger._marks._pending


def test_a_venue_that_numbers_trades_again_does_not_lose_the_new_fill(tmp_path):
    make_private_test_directory(tmp_path)
    logger = TradeLogger(settings(tmp_path), recorder=Recorder())
    logger.record_event('order_filled', order_filled('C1', 'SIM-001', ts_event=time.time_ns()))
    expire(logger, [], time.time_ns() + 4 * DAY)
    again = order_filled('C2', 'SIM-001', ts_event=time.time_ns())
    assert not logger.stale_fill(again) and logger.record_event('order_filled', again) is not None
    assert logger.held_position('P1')[0] == 2 * again.last_qty.as_decimal()
