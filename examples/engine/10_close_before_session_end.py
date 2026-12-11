"""Close the position 5 minutes before the session ends and stay flat until the market is back.

Off by default: ``close_before_end_minutes = 0``. Needs sessions on the feed, e.g.
``store.getdata(bar_type, calendar=bt.SessionTable([(0, '09:00', '17:00')], tz='Asia/Tokyo'))``
or the sessions the adapter reports. A halted/closed instrument also blocks new entries, with or
without the option; ``notify_data`` is optional and only observes the state.
"""
from tradelearn import engine as bt


class CloseBeforeEnd(bt.SessionGuardStrategy):
    params = (('close_before_end_minutes', 5), ('fast', 10), ('slow', 30))

    def __init__(self):
        self.fast = bt.talib.SMA(self.data.close, timeperiod=self.p.fast)
        self.slow = bt.talib.SMA(self.data.close, timeperiod=self.p.slow)

    def notify_data(self, data, status, *args, **kwargs):
        super().notify_data(data, status, *args, **kwargs)
        print(data._getstatusname(status), kwargs.get('action'), kwargs.get('next_open'))

    def next(self):
        if self.position or not self.entries_allowed():
            return
        if self.fast[0] > self.slow[0]:
            self.buy(size=1)
