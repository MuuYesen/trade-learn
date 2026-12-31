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

from leafquant_monitor.logger import ORDER_RETENTION_SECONDS, MonitorSettings, TradeLogger
from tests.log_events import order_accepted, order_filled
from tests.windows_private_directory import make_private_test_directory

DAY = 86400 * 10**9


class Recorder:
    def __init__(self):
        self.lines = []

    def append(self, raw):
        self.lines.append(raw)
        return True

    def status(self):
        return json.dumps(dict(run_id='r1', accepted=len(self.lines), durable=len(self.lines), error=None))

    flush = close = status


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
    logger.expire_orders(['working'], later)
    assert logger.owns_order('done', 'V1') and logger.has_execution('BTCUSD.TESTVENUE', 'T-done')  # inside the window
    for days in (4, 40):
        logger.expire_orders(['working'], later + days * DAY)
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
    logger.expire_orders([], time.time_ns() + DAY)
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
    logger.record_event('order_filled', order_filled('C1', 'T1'))
    logger.expire_orders([])  # the books are saved up to here
    logger.record_event('order_filled', order_filled('C2', 'T2'))  # and this one only reached the log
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
    logger.record_event('order_filled', order_filled('C1', 'T1'))
    logger.expire_orders([])
    assert seen == [False] and (tmp_path / 'books.json').exists() and (tmp_path / 'open-orders.json').exists()


def test_books_are_not_saved_when_the_records_cannot_reach_disk(tmp_path):
    make_private_test_directory(tmp_path)

    class Broken(Recorder):
        def flush(self):
            raise RuntimeError('disk')

    logger = TradeLogger(settings(tmp_path), recorder=Broken())
    logger.record_event('order_filled', order_filled('C1', 'T1'))
    logger.expire_orders([])
    assert not (tmp_path / 'books.json').exists() and not (tmp_path / 'open-orders.json').exists()


def test_a_fill_on_disk_but_not_yet_in_the_saved_books_survives_four_days_down(tmp_path, monkeypatch):
    from leafquant_monitor.recovery import RecoveryIndex
    make_private_test_directory(tmp_path)
    recorder = Recorder()
    logger = TradeLogger(settings(tmp_path), recorder=recorder)
    logger.record_event('order_filled', order_filled('C1', 'T1'))
    logger.expire_orders([])
    logger.record_event('order_filled', order_filled('C2', 'T2'))  # reaches disk, the process dies before the next save
    held = logger.held_position('P1')
    path = segment(tmp_path, recorder)
    RecoveryIndex.standard(settings(tmp_path)).preserve(path)
    path.unlink()
    now = time.time_ns()
    monkeypatch.setattr(time, 'time_ns', lambda: now + 4 * DAY)
    restored = TradeLogger(settings(tmp_path), recorder=Recorder())
    assert restored.held_position('P1') == held and restored.has_execution('BTCUSD.TESTVENUE', 'T2')
    assert not restored.has_execution('BTCUSD.TESTVENUE', 'T1')  # already counted: aged out
    restored.expire_orders([], now + 4 * DAY)  # once saved, it ages out too
    again = TradeLogger(settings(tmp_path), recorder=Recorder())
    assert again.held_position('P1') == held and not again.has_execution('BTCUSD.TESTVENUE', 'T2')


def test_a_clock_behind_the_saved_state_is_warned(tmp_path, monkeypatch, caplog):
    make_private_test_directory(tmp_path)
    logger = TradeLogger(settings(tmp_path), recorder=Recorder())
    logger.record_event('order_filled', order_filled('C1', 'T1'))
    logger.expire_orders([])
    now = time.time_ns()
    monkeypatch.setattr(time, 'time_ns', lambda: now - DAY)
    TradeLogger(settings(tmp_path), recorder=Recorder())
    assert 'behind the saved log state' in caplog.text


@pytest.mark.parametrize('name', ['books.json', 'open-orders.json'])
def test_an_unreadable_state_file_names_itself_and_how_to_recover(tmp_path, name):
    make_private_test_directory(tmp_path)
    recorder = Recorder()
    logger = TradeLogger(settings(tmp_path), recorder=recorder)
    logger.record_event('order_filled', order_filled('C1', 'T1'))
    logger.expire_orders([])
    from leafquant_monitor.recovery import RecoveryIndex
    RecoveryIndex.standard(settings(tmp_path)).preserve(segment(tmp_path, recorder))
    (tmp_path / name).write_text('')
    with pytest.raises(ValueError, match=f'{name} is unreadable.*move that file away'):
        TradeLogger(settings(tmp_path), recorder=Recorder())
