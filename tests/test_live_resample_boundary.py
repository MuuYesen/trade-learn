"""Live 1s-to-1m resample must keep the late boundary second in the same minute."""
import pandas as pd
from tradelearn.engine.base import TimeFrame
from tradelearn.engine.resampling import _ClosedBarResampler
from tradelearn_runtime.bar_views import LiveResample


OPTIONS = dict(timeframe=TimeFrame.Minutes, compression=1, bar2edge=True,
               adjbartime=True, rightedge=True, boundoff=0, takelate=True)
SOURCE = dict(timeframe=TimeFrame.Seconds, compression=1)


def _row(i):
    return dict(open=100. + i, high=100.5 + i, low=99.5 + i, close=100.25 + i, volume=1.)


def _live():
    return LiveResample(dict(kind='resample', clone=False, source_period=SOURCE, options=OPTIONS))


def test_late_boundary_second_does_not_emit_a_second_minute_with_the_same_label():
    view = _live()
    start = pd.Timestamp('2026-01-02T09:00:31Z').value
    emitted = []
    for i in range(29):
        emitted.extend(view.push(start + i * 1_000_000_000, _row(i)))
    boundary = pd.Timestamp('2026-01-02T09:01:00Z').value
    checked = view.check(boundary)
    if checked is not None:
        emitted.append(checked)
    emitted.extend(view.push(boundary, _row(29)))
    labels = [item[0] for item in emitted]
    assert labels == [boundary]
    values = emitted[0][1]
    assert values['volume'] == 30.0
    assert values['open'] == 100.0
    assert values['close'] == 129.25
    assert values['high'] == 129.5
    assert values['low'] == 99.5


def test_historical_1s_to_1m_resample_ohlcv_stays_bitwise_the_same():
    builder = _ClosedBarResampler(60_000_000_000)
    start = pd.Timestamp('2026-01-02T09:00:31Z').value
    emitted = []
    for i in range(90):
        emitted.extend(builder.push(start + i * 1_000_000_000, _row(i)))
    emitted.extend(builder.finish())
    got = [(label, values['open'], values['high'], values['low'], values['close'], values['volume'])
           for label, values, _ready in emitted]
    assert got == [
        (pd.Timestamp('2026-01-02T09:01:00Z').value, 100.0, 129.5, 99.5, 129.25, 30.0),
        (pd.Timestamp('2026-01-02T09:02:00Z').value, 130.0, 189.5, 129.5, 189.25, 60.0),
    ]
