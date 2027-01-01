"""Live resample close timing and backtrader takelate handling."""
import pandas as pd
from tradelearn.engine.base import TimeFrame
from tradelearn.engine.resampling import _ClosedBarResampler
from tradelearn_runtime.bar_views import LiveResample


OPTIONS = dict(timeframe=TimeFrame.Minutes, compression=1, bar2edge=True,
               adjbartime=True, rightedge=True, boundoff=0, takelate=True)
SOURCE = dict(timeframe=TimeFrame.Seconds, compression=1)
SECOND = 1_000_000_000
MINUTE = 60 * SECOND


def _row(i):
    return dict(open=100. + i, high=100.5 + i, low=99.5 + i, close=100.25 + i, volume=1.)


def _live(*, takelate=True, source=SOURCE, clone=False):
    options = dict(OPTIONS, takelate=takelate)
    return LiveResample(dict(kind='resample', clone=clone, source_period=source, options=options))


def _push_seconds(view, start, count, offset=0):
    emitted = []
    for i in range(count):
        emitted.extend(view.push(start + i * SECOND, _row(offset + i)))
    return emitted


def test_boundary_second_on_time_closes_the_minute_once():
    view = _live()
    start = pd.Timestamp('2026-01-02T09:00:31Z').value
    emitted = _push_seconds(view, start, 29)
    boundary = pd.Timestamp('2026-01-02T09:01:00Z').value
    emitted.extend(view.push(boundary, _row(29)))
    assert [item[0] for item in emitted] == [boundary]
    assert emitted[0][1]['volume'] == 30.0
    assert view.check(boundary) is None
    assert view.check(boundary + SECOND) is None


def test_boundary_second_late_by_a_few_milliseconds_still_joins_the_same_minute():
    view = _live()
    start = pd.Timestamp('2026-01-02T09:00:31Z').value
    emitted = _push_seconds(view, start, 29)
    boundary = pd.Timestamp('2026-01-02T09:01:00Z').value
    assert view.check(boundary) is None
    assert view.check(boundary + 5_000_000) is None
    emitted.extend(view.push(boundary, _row(29)))
    assert [item[0] for item in emitted] == [boundary]
    assert emitted[0][1]['volume'] == 30.0
    assert emitted[0][1]['close'] == 129.25


def test_missing_fifty_nine_second_still_waits_for_late_boundary_second():
    view = _live()
    start = pd.Timestamp('2026-01-02T09:00:01Z').value
    emitted = _push_seconds(view, start, 58)
    boundary = pd.Timestamp('2026-01-02T09:01:00Z').value
    assert view.builder._last == boundary - 2 * SECOND
    assert view.next_check_ns() == boundary + SECOND
    assert view.check(boundary) is None
    assert view.check(boundary + 200_000_000) is None
    emitted.extend(view.push(boundary, _row(59)))
    assert [item[0] for item in emitted] == [boundary]
    assert emitted[0][1]['volume'] == 59.0
    assert emitted[0][1]['close'] == 159.25


def test_boundary_second_late_by_one_and_a_half_seconds_takelate_true():
    view = _live(takelate=True)
    start = pd.Timestamp('2026-01-02T09:00:31Z').value
    emitted = _push_seconds(view, start, 29)
    boundary = pd.Timestamp('2026-01-02T09:01:00Z').value
    closed = view.check(boundary + SECOND)
    emitted.append(closed)
    first = dict(emitted[0][1])
    emitted.extend(view.push(boundary, _row(29)))
    emitted.extend(view.push(boundary + 2 * SECOND, _row(31)))
    closed = view.check(boundary + MINUTE + SECOND)
    if closed is not None:
        emitted.append(closed)
    assert [item[0] for item in emitted] == [boundary, boundary + MINUTE]
    assert emitted[0][1] == first
    assert emitted[1][1]['open'] == 129.0
    assert emitted[1][1]['volume'] == 2.0
    assert view.late_source_bars == 1


def test_boundary_second_late_by_one_and_a_half_seconds_takelate_false():
    view = _live(takelate=False)
    start = pd.Timestamp('2026-01-02T09:00:31Z').value
    emitted = _push_seconds(view, start, 29)
    boundary = pd.Timestamp('2026-01-02T09:01:00Z').value
    closed = view.check(boundary + SECOND)
    emitted.append(closed)
    first = dict(emitted[0][1])
    emitted.extend(view.push(boundary, _row(29)))
    emitted.extend(view.push(boundary + 2 * SECOND, _row(31)))
    closed = view.check(boundary + MINUTE + SECOND)
    if closed is not None:
        emitted.append(closed)
    assert [item[0] for item in emitted] == [boundary, boundary + MINUTE]
    assert emitted[0][1] == first
    assert emitted[1][1]['open'] == 131.0
    assert emitted[1][1]['volume'] == 1.0
    assert view.late_source_bars == 1


def test_boundary_second_never_arrives_closes_after_one_source_period():
    view = _live()
    start = pd.Timestamp('2026-01-02T09:00:01Z').value
    emitted = _push_seconds(view, start, 59)
    boundary = pd.Timestamp('2026-01-02T09:01:00Z').value
    assert view.check(boundary) is None
    closed = view.check(boundary + SECOND)
    assert closed is not None
    emitted.append(closed)
    assert [item[0] for item in emitted] == [boundary]
    assert emitted[0][1]['volume'] == 59.0
    assert view.check(boundary + 2 * SECOND) is None


def test_missing_boundary_second_closes_after_one_source_period():
    view = _live()
    start = pd.Timestamp('2026-01-02T09:00:31Z').value
    emitted = _push_seconds(view, start, 29)
    boundary = pd.Timestamp('2026-01-02T09:01:00Z').value
    assert view.check(boundary) is None
    closed = view.check(boundary + SECOND)
    assert closed is not None
    emitted.append(closed)
    assert [item[0] for item in emitted] == [boundary]
    assert emitted[0][1]['volume'] == 29.0


def test_boundary_second_later_than_one_source_period_does_not_reopen_the_minute():
    view = _live()
    start = pd.Timestamp('2026-01-02T09:00:31Z').value
    emitted = _push_seconds(view, start, 29)
    boundary = pd.Timestamp('2026-01-02T09:01:00Z').value
    closed = view.check(boundary + SECOND)
    emitted.append(closed)
    first = dict(emitted[0][1])
    emitted.extend(view.push(boundary, _row(29)))
    assert [item[0] for item in emitted] == [boundary]
    assert emitted[0][1] == first
    assert view.late_source_bars == 1


def test_takelate_false_discards_a_source_bar_after_the_minute_was_delivered():
    view = _live(takelate=False)
    start = pd.Timestamp('2026-01-02T09:00:31Z').value
    emitted = _push_seconds(view, start, 29)
    boundary = pd.Timestamp('2026-01-02T09:01:00Z').value
    emitted.append(view.check(boundary + SECOND))
    emitted.extend(view.push(boundary, _row(29)))
    emitted.extend(view.push(boundary + SECOND, _row(30)))
    closed = view.check(boundary + MINUTE + SECOND)
    if closed is not None:
        emitted.append(closed)
    labels = [item[0] for item in emitted]
    assert labels.count(boundary) == 1
    assert emitted[0][1]['volume'] == 29.0
    assert view.late_source_bars == 1
    nxt = [item for item in emitted if item[0] == boundary + MINUTE]
    assert nxt and nxt[0][1]['open'] == 130.0
    assert nxt[0][1]['volume'] == 1.0


def test_takelate_true_puts_the_late_source_bar_into_the_next_minute():
    view = _live(takelate=True)
    start = pd.Timestamp('2026-01-02T09:00:31Z').value
    emitted = _push_seconds(view, start, 29)
    boundary = pd.Timestamp('2026-01-02T09:01:00Z').value
    emitted.append(view.check(boundary + SECOND))
    first = dict(emitted[0][1])
    emitted.extend(view.push(boundary, _row(29)))
    emitted.extend(view.push(boundary + SECOND, _row(30)))
    closed = view.check(boundary + MINUTE + SECOND)
    if closed is not None:
        emitted.append(closed)
    assert emitted[0][1] == first
    nxt = [item for item in emitted if item[0] == boundary + MINUTE]
    assert nxt and nxt[0][1]['open'] == 129.0
    assert nxt[0][1]['volume'] == 2.0
    assert view.late_source_bars == 1


def test_whole_minute_without_source_bars_emits_nothing():
    view = _live()
    boundary = pd.Timestamp('2026-01-02T09:01:00Z').value
    assert view.check(boundary) is None
    assert view.check(boundary + SECOND) is None
    assert view.next_check_ns() is None


def test_consecutive_minutes_each_emit_once_with_distinct_labels():
    view = _live()
    start = pd.Timestamp('2026-01-02T09:00:01Z').value
    emitted = []
    for minute in range(3):
        base = start + minute * MINUTE
        emitted.extend(_push_seconds(view, base, 60, offset=minute * 60))
    first_close = pd.Timestamp('2026-01-02T09:01:00Z').value
    labels = [item[0] for item in emitted]
    assert labels == [first_close, first_close + MINUTE, first_close + 2 * MINUTE]
    assert [item[1]['volume'] for item in emitted] == [60.0, 60.0, 60.0]
    assert len(labels) == len(set(labels))


def test_consecutive_three_minutes_each_late_boundary_second_emits_once():
    view = _live()
    emitted = []
    first_close = pd.Timestamp('2026-01-02T09:01:00Z').value
    for minute in range(3):
        start = pd.Timestamp('2026-01-02T09:00:01Z').value + minute * MINUTE
        emitted.extend(_push_seconds(view, start, 59, offset=minute * 60))
        boundary = first_close + minute * MINUTE
        assert view.check(boundary) is None
        assert view.check(boundary + 5_000_000) is None
        emitted.extend(view.push(boundary, _row(minute * 60 + 59)))
    labels = [item[0] for item in emitted]
    assert labels == [first_close, first_close + MINUTE, first_close + 2 * MINUTE]
    assert [item[1]['volume'] for item in emitted] == [60.0, 60.0, 60.0]
    assert len(labels) == len(set(labels))


def test_five_second_source_waits_one_second_after_the_boundary():
    view = _live(source=dict(timeframe=TimeFrame.Seconds, compression=5))
    stamp = pd.Timestamp('2026-01-02T09:00:55Z').value
    view.push(stamp, _row(0))
    boundary = pd.Timestamp('2026-01-02T09:01:00Z').value
    assert view.next_check_ns() == boundary + SECOND
    assert view.check(boundary) is None
    assert view.check(boundary + SECOND) is not None


def test_minute_source_waits_one_second_after_the_boundary():
    view = _live(source=dict(timeframe=TimeFrame.Minutes, compression=1))
    stamp = pd.Timestamp('2026-01-02T09:00:30Z').value
    view.push(stamp, _row(0))
    boundary = pd.Timestamp('2026-01-02T09:01:00Z').value
    assert view.next_check_ns() == boundary + SECOND
    assert view.check(boundary) is None
    assert view.check(boundary + SECOND) is not None


def test_subsecond_source_waits_one_source_period_after_the_boundary():
    view = _live(source=dict(timeframe=TimeFrame.MicroSeconds, compression=500_000))
    stamp = pd.Timestamp('2026-01-02T09:00:59.500000Z').value
    view.push(stamp, _row(0))
    boundary = pd.Timestamp('2026-01-02T09:01:00Z').value
    half = 500_000_000
    assert view.next_check_ns() == boundary + half
    assert view.check(boundary) is None
    assert view.check(boundary + half) is not None


def _bt_historical_takelate(takelate):
    import backtrader as official
    rows = []
    class Business(official.Strategy):
        def prenext(self):
            self.next()
        def next(self):
            data = self.datas[-1]
            rows.append((data.datetime.datetime(0).isoformat(), data.open[0],
                         data.close[0], data.volume[0]))
    index = pd.to_datetime(['2026-01-02 09:00', '2026-01-02 09:02',
                            '2026-01-02 09:01', '2026-01-02 09:03', '2026-01-02 09:04'])
    frame = pd.DataFrame({name: [float(10 * (i + 1)) for i in range(len(index))]
                          for name in ('open', 'high', 'low', 'close', 'volume')},
                         index=index)
    cerebro = official.Cerebro(stdstats=False, runonce=False, preload=False)
    source = official.feeds.PandasData(dataname=frame, timeframe=official.TimeFrame.Minutes)
    cerebro.resampledata(source, timeframe=official.TimeFrame.Minutes,
                         compression=2, takelate=takelate)
    cerebro.addstrategy(Business)
    cerebro.run()
    return rows


def _tl_historical_takelate(takelate):
    from tradelearn import engine as bt
    rows = []
    class Business(bt.Strategy):
        def prenext(self):
            self.next()
        def next(self):
            data = self.datas[-1]
            rows.append((data.datetime.datetime(0).isoformat(), data.open[0],
                         data.close[0], data.volume[0]))
    index = pd.to_datetime(['2026-01-02 09:00', '2026-01-02 09:02',
                            '2026-01-02 09:01', '2026-01-02 09:03', '2026-01-02 09:04'])
    frame = pd.DataFrame({name: [float(10 * (i + 1)) for i in range(len(index))]
                          for name in ('open', 'high', 'low', 'close', 'volume')},
                         index=index)
    cerebro = bt.Cerebro(stdstats=False, runonce=False)
    source = bt.feeds.PandasData(dataname=frame, timeframe=bt.TimeFrame.Minutes)
    cerebro.resampledata(source, timeframe=bt.TimeFrame.Minutes,
                         compression=2, takelate=takelate)
    cerebro.addstrategy(Business)
    cerebro.run()
    return rows


def _bt_live_after_clock_close(takelate):
    import backtrader as official
    from datetime import datetime, timezone
    clock = {'ns': pd.Timestamp('2026-01-02T09:00:31Z').value}
    class ObservedClock(datetime):
        @classmethod
        def utcnow(cls):
            return datetime.fromtimestamp(clock['ns'] / 1e9, timezone.utc).replace(tzinfo=None)
    import backtrader.resamplerfilter as filters
    previous = filters.datetime
    filters.datetime = ObservedClock
    stamps = [pd.Timestamp('2026-01-02T09:00:31Z') + pd.Timedelta(i, unit='s')
              for i in range(29)]
    stamps += [pd.Timestamp('2026-01-02T09:01:00Z'),
               pd.Timestamp('2026-01-02T09:01:01Z'),
               pd.Timestamp('2026-01-02T09:02:00Z')]
    frame = pd.DataFrame({name: [100. + i for i in range(len(stamps))]
                          for name in ('open', 'high', 'low', 'close')},
                         index=pd.DatetimeIndex(stamps))
    frame['volume'] = 1.
    class IdleFeed(official.feeds.PandasData):
        def __init__(self):
            super().__init__()
            self.loaded = 0
        def _load(self):
            if self.loaded == 29 and not getattr(self, '_did_idle', False):
                self._did_idle = True
                clock['ns'] = pd.Timestamp('2026-01-02T09:01:00Z').value
                return None
            loaded = super()._load()
            if loaded:
                self.loaded += 1
                clock['ns'] = stamps[self._idx].value
            return loaded
    rows = []
    class Business(official.Strategy):
        def prenext(self):
            self.next()
        def next(self):
            data = self.datas[-1]
            rows.append((data.datetime.datetime(0).isoformat(), data.open[0],
                         data.close[0], data.volume[0]))
    try:
        cerebro = official.Cerebro(stdstats=False, runonce=False, preload=False)
        raw = IdleFeed(dataname=frame, timeframe=official.TimeFrame.Seconds)
        sampled = cerebro.resampledata(raw, timeframe=official.TimeFrame.Minutes,
                                       compression=1, takelate=takelate)
        sampled._last = lambda datamaster=None: False
        cerebro.addstrategy(Business)
        cerebro.run()
    finally:
        filters.datetime = previous
    return rows


def _live_after_clock_close(takelate):
    view = _live(takelate=takelate)
    start = pd.Timestamp('2026-01-02T09:00:31Z').value
    emitted = _push_seconds(view, start, 29)
    boundary = pd.Timestamp('2026-01-02T09:01:00Z').value
    closed = view.check(boundary + SECOND)
    if closed is not None:
        emitted.append(closed)
    emitted.extend(view.push(boundary, _row(29)))
    emitted.extend(view.push(boundary + SECOND, _row(30)))
    emitted.extend(view.push(boundary + MINUTE, _row(31)))
    return [(pd.Timestamp(item[0], unit='ns').isoformat(), item[1]['open'],
             item[1]['close'], item[1]['volume']) for item in emitted]


def test_late_boundary_second_does_not_rewind_last_or_double_count_a_duplicate():
    builder = _ClosedBarResampler(60_000_000_000)
    start = pd.Timestamp('2026-01-02T09:00:31Z').value
    for i in range(29):
        builder.push(start + i * SECOND, _row(i))
    label = pd.Timestamp('2026-01-02T09:01:00Z').value
    builder._bar = None
    builder._delivered = label
    builder.push(label + SECOND, _row(30))
    builder.push(label + 2 * SECOND, _row(31))
    assert builder._bar['volume'] == 2.0
    last_after_later_bars = builder._last
    builder.push(label, _row(29))
    assert builder._last == last_after_later_bars
    assert builder._bar['volume'] == 3.0
    try:
        builder.push(label + 2 * SECOND, _row(31))
    except ValueError as error:
        assert 'ordered distinct' in str(error)
    else:
        raise AssertionError('duplicate later source bar was accepted after a late boundary second')
    assert builder._bar['volume'] == 3.0


def test_configured_tz_path_rejects_a_duplicate_later_bar_after_a_late_boundary_second():
    view = _live(source=dict(SOURCE, tz='UTC'))
    assert type(view.builder).__name__ == '_ConfiguredSubdayResampler'
    start = pd.Timestamp('2026-01-02T09:00:31Z').value
    _push_seconds(view, start, 29)
    label = pd.Timestamp('2026-01-02T09:01:00Z').value
    closed = view.check(label + SECOND)
    assert closed is not None
    view.push(label + SECOND, _row(30))
    view.push(label + 2 * SECOND, _row(31))
    assert view.builder._bar['volume'] == 2.0
    last_after_later_bars = view.builder._last
    view.push(label, _row(29))
    assert view.builder._last == last_after_later_bars
    assert view.builder._bar['volume'] == 3.0
    try:
        view.push(label + 2 * SECOND, _row(31))
    except ValueError as error:
        assert 'ordered distinct' in str(error)
    else:
        raise AssertionError('configured path accepted a duplicate later source bar')
    assert view.builder._bar['volume'] == 3.0


def test_clone_pending_still_hands_a_late_bar_to_the_builder():
    start = pd.Timestamp('2026-01-02T09:00:31Z').value
    label = pd.Timestamp('2026-01-02T09:01:00Z').value
    late = label - SECOND
    for takelate in (True, False):
        clone = _live(takelate=takelate, clone=True)
        plain = _live(takelate=takelate, clone=False)
        for view in (clone, plain):
            _push_seconds(view, start, 28)
            closed = view.check(label + SECOND)
            if view.clone:
                assert closed is None
                assert view.pending is not None
            else:
                assert closed is not None
        held = clone.pending
        emitted = clone.push(late, _row(28))
        plain.push(late, _row(28))
        assert emitted == []
        assert clone.pending == held
        assert clone.late_source_bars == 1
        assert clone.late_source_bars == plain.late_source_bars
        if takelate:
            assert clone.builder._bar['volume'] == plain.builder._bar['volume'] == 1.0
        else:
            assert clone.builder._bar is None
            assert plain.builder._bar is None
        published = clone.push(label + SECOND, _row(30))
        plain.push(label + SECOND, _row(30))
        assert published and published[0][0] == label
        assert clone.pending is None
        if takelate:
            assert clone.builder._bar['volume'] == plain.builder._bar['volume'] == 2.0
        else:
            assert clone.builder._bar['volume'] == plain.builder._bar['volume'] == 1.0


def test_clone_late_bar_while_pending_matches_backtrader():
    import pytest
    pytest.importorskip('backtrader')
    start = pd.Timestamp('2026-01-02T09:00:31Z').value
    label = pd.Timestamp('2026-01-02T09:01:00Z').value
    late = label - SECOND
    for takelate in (True, False):
        clone = _live(takelate=takelate, clone=True)
        _push_seconds(clone, start, 28)
        clone.check(label + SECOND)
        clone.push(late, _row(28))
        emitted = clone.push(label + SECOND, _row(30))
        emitted.extend(clone.push(label + MINUTE, _row(31)))
        gold = _bt_live_after_clock_close(takelate)
        nxt = [item for item in emitted if item[0] > label]
        assert nxt
        if takelate:
            assert nxt[0][1]['volume'] == 3.0
            assert gold[1][3] == 3.0
        else:
            assert nxt[0][1]['volume'] == 2.0
            assert gold[1][3] == 2.0


def test_historical_1s_to_1m_resample_ohlcv_stays_bitwise_the_same():
    builder = _ClosedBarResampler(60_000_000_000)
    start = pd.Timestamp('2026-01-02T09:00:31Z').value
    emitted = []
    for i in range(90):
        emitted.extend(builder.push(start + i * SECOND, _row(i)))
    emitted.extend(builder.finish())
    got = [(label, values['open'], values['high'], values['low'], values['close'], values['volume'])
           for label, values, _ready in emitted]
    assert got == [
        (pd.Timestamp('2026-01-02T09:01:00Z').value, 100.0, 129.5, 99.5, 129.25, 30.0),
        (pd.Timestamp('2026-01-02T09:02:00Z').value, 130.0, 189.5, 129.5, 189.25, 60.0),
    ]


def test_historical_takelate_true_and_false_match_backtrader():
    import pytest
    pytest.importorskip('backtrader')
    pytest.importorskip('tradelearn._rust')
    for takelate in (True, False):
        assert _tl_historical_takelate(takelate) == _bt_historical_takelate(takelate)


def test_live_after_clock_close_takelate_matches_backtrader():
    import pytest
    pytest.importorskip('backtrader')
    for takelate in (True, False):
        live = _live_after_clock_close(takelate)
        gold = _bt_live_after_clock_close(takelate)
        assert [(label, open_, volume) for label, open_, _close, volume in live] == [
            (label, open_, volume) for label, open_, _close, volume in gold]
        assert live[0][0] == '2026-01-02T09:01:00'
        assert live[0][3] == 29.0
        if takelate:
            assert live[1][1] == 129.0 and live[1][3] == 3.0
        else:
            assert live[1][1] == 130.0 and live[1][3] == 2.0
