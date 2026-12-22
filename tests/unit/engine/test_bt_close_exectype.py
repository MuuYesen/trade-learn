"""Order.Close fills at the next bar's close (backtrader semantics); unimplemented types fail loudly."""
import backtrader as official
import pandas as pd
import pytest

from tradelearn import engine as bt

OPENS = [10., 20., 30., 40., 50., 60.]
CLOSES = [11., 21., 31., 41., 51., 61.]


def _frame(volumes=None):
    frame = pd.DataFrame({'open': OPENS, 'high': [c + 1 for c in CLOSES], 'low': [o - 1 for o in OPENS],
                          'close': CLOSES}, index=pd.date_range('2026-01-01', periods=len(OPENS)))
    frame['volume'] = volumes or 100.
    return frame


def _run(api, *, exit_len, on_close=False, frame=None, exectype=None):
    """Market entry at len==1, Close exit placed at len==exit_len."""
    fills, statuses = [], []

    class S(api.Strategy):
        def next(self):
            if len(self) == 1:
                self.buy(size=1)
            elif len(self) == exit_len:
                self.sell(size=1, exectype=api.Order.Close if exectype is None else exectype)

        def notify_order(self, order):
            statuses.append((len(self), order.getstatusname()))
            if order.status == order.Completed:
                fills.append((order.isbuy(), order.executed.price, len(self)))

    cerebro = api.Cerebro(stdstats=False)
    cerebro.broker.setcash(10000.)
    cerebro.broker.set_coc(on_close)
    cerebro.adddata(api.feeds.PandasData(dataname=_frame() if frame is None else frame))
    cerebro.addstrategy(S)
    cerebro.run()
    return fills, statuses


@pytest.mark.parametrize('on_close', [False, True])
@pytest.mark.parametrize('api', [official, bt], ids=['backtrader', 'tradelearn'])
def test_market_entry_at_next_open_and_close_exit_at_next_close(api, on_close):
    h = 3  # entry decided on bar t (len 1), exit decided on bar t+h-1 (len 3), fills on bar t+h (len 4)
    fills, _ = _run(api, exit_len=1 + h - 1, on_close=on_close)
    entry = [f for f in fills if f[0]]
    exit_ = [f for f in fills if not f[0]]
    assert len(entry) == 1 and len(exit_) == 1
    # Market: next open (or same-bar close with coc); Close: next bar close, never affected by coc.
    assert entry[0][1] == (CLOSES[0] if on_close else OPENS[1])
    assert exit_[0][1] == CLOSES[3]
    assert exit_[0][2] == 4


def test_tradelearn_matches_backtrader_for_close_exit():
    for on_close in (False, True):
        assert _run(bt, exit_len=3, on_close=on_close)[0] == _run(official, exit_len=3, on_close=on_close)[0]


def test_close_order_after_the_last_bar_never_fills():
    fills, _ = _run(bt, exit_len=len(OPENS))
    assert [f for f in fills if not f[0]] == []


def test_close_order_on_invalid_next_bar_is_dropped_like_market():
    volumes = [100., 100., 100., 0., 100., 100.]
    fills, _ = _run(bt, exit_len=3, frame=_frame(volumes))
    assert [f for f in fills if not f[0]] == []


@pytest.mark.parametrize('exectype', [bt.Order.Historical, 99])
def test_unimplemented_exectypes_raise_instead_of_becoming_market(exectype):
    with pytest.raises(NotImplementedError, match='not supported'):
        _run(bt, exit_len=2, exectype=exectype)
