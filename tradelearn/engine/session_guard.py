"""Flatten before the session closes and open nothing until the market is back.

Base class for strategies that must not carry a position through a close. It is off until
``close_before_end_minutes`` is set above zero, so inheriting it changes nothing by default::

    class MyStrategy(bt.SessionGuardStrategy):
        params = (('close_before_end_minutes', 5),)

* ``close_before_end_minutes`` minutes before the real session end (``add_timer(SESSION_END)``, so the
  feed needs adapter sessions: ``bt.SessionTable`` or ``sessionstart/sessionend``) every open order of the
  data is cancelled and the position is closed.
* From then until ``SESSION_START`` or the adapter's MARKETOPEN, ``buy``/``sell`` that would open or add
  exposure return ``None`` (reducing orders still go through). The same refusal applies whenever the
  adapter reports the instrument closed, halted or pre-open, even when the minutes option is off.
* In-flight orders are handled after every ``next``/``notify_order``: an entry that fills after the
  close signal is closed again, a close that is rejected is retried (``close_retry_limit`` times) and
  nothing is sent while the market is not tradable (it is sent on reopen only if still guarded).
Override ``notify_order``/``next`` freely; no ``super()`` call is needed.
"""
from datetime import timedelta
from functools import wraps

from tradelearn.engine.order import Order
from tradelearn.engine.strategy import Strategy
from tradelearn.engine.timer import SESSION_END, SESSION_START


def _reconciled(function):
    @wraps(function)
    def wrapper(self, *args, **kwargs):
        try:
            return function(self, *args, **kwargs)
        finally:
            self._guard_reconcile()
    wrapper._guard_wrapped = True
    return wrapper


class SessionGuardStrategy(Strategy):
    params = (('close_before_end_minutes', 0), ('close_retry_limit', 5))
    guard_auto_flatten = True   # False: the strategy flattens itself when ``flatten_requested()`` is true

    def _guard_minutes(self):
        """Minutes before the session end; override when the value is not a strategy param."""
        return self.p.close_before_end_minutes

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        for name in ('next', 'notify_order'):
            function = vars(cls).get(name)
            if callable(function) and not getattr(function, '_guard_wrapped', False):
                setattr(cls, name, _reconciled(function))

    def _guard_state(self):
        state = self.__dict__.get('_guard')
        if state is None:
            state = self.__dict__['_guard'] = dict(engaged=set(), closed_seen=set(), orders={}, attempts={})
        return state

    # --- timers -----------------------------------------------------------------------------
    def start(self):
        super().start()
        minutes = self._guard_minutes()
        if minutes < 0:
            raise ValueError('close_before_end_minutes must not be negative')
        if minutes:
            for data in self.datas:
                self.add_timer(SESSION_END, offset=-timedelta(minutes=minutes), tzdata=data, guard='end', guard_data=data._name)
                self.add_timer(SESSION_START, tzdata=data, guard='start', guard_data=data._name)

    def notify_timer(self, timer, when, *args, **kwargs):
        guard = kwargs.get('guard')
        if guard is None:
            return super().notify_timer(timer, when, *args, **kwargs)
        data = self.getdatabyname(kwargs['guard_data'])
        state = self._guard_state()
        if guard == 'end':
            state['engaged'].add(data)
            state['attempts'][data] = 0
            self._guard_reconcile()
        else:
            state['engaged'].discard(data)
            state['closed_seen'].discard(data)

    def notify_data(self, data, status, *args, **kwargs):
        state = self._guard_state()
        if status == data.MARKETOPEN:
            if data in state['closed_seen']:
                state['closed_seen'].discard(data)
                state['engaged'].discard(data)
        else:
            state['closed_seen'].add(data)
        return super().notify_data(data, status, *args, **kwargs)

    # --- entry refusal ----------------------------------------------------------------------
    def entries_allowed(self, data=None):
        data = self._resolve_data(data)
        return data.market_open and data not in self._guard_state()['engaged']

    def flatten_requested(self, data=None):
        """True from ``close_before_end_minutes`` before the session end until the market is back."""
        return self._resolve_data(data) in self._guard_state()['engaged']

    def _reduces(self, data, isbuy):
        size = self.getposition(data).size
        return (isbuy and size < 0) or (not isbuy and size > 0)

    def buy(self, data=None, size=None, **kwargs):
        resolved = self._resolve_data(data)
        if not self.entries_allowed(resolved) and not self._reduces(resolved, True):
            return None
        return super().buy(data=data, size=size, **kwargs)

    def sell(self, data=None, size=None, **kwargs):
        resolved = self._resolve_data(data)
        if not self.entries_allowed(resolved) and not self._reduces(resolved, False):
            return None
        return super().sell(data=data, size=size, **kwargs)

    # --- flattening -------------------------------------------------------------------------
    def _guard_reconcile(self):
        state = self.__dict__.get('_guard')
        if not state or not state['engaged'] or not self.guard_auto_flatten:
            return
        for data in list(state['engaged']):
            if not data.market_open:
                continue  # nothing can be sent now; the guard stays engaged until reopen/session start
            mine = state['orders'].get(data)
            if mine is not None and mine.alive():
                continue
            size = self.getposition(data).size
            if not size:
                self._guard_cancel(data, state)
                continue
            if state['attempts'].get(data, 0) >= self.p.close_retry_limit:
                continue
            self._guard_cancel(data, state)
            state['attempts'][data] = state['attempts'].get(data, 0) + 1
            state['orders'][data] = self.close(data=data)

    def _guard_cancel(self, data, state):
        keep = state['orders'].get(data)
        for order in self.broker.get_orders_open():
            if order.data is data and order is not keep:
                try:
                    self.cancel(order)
                except ValueError:
                    pass  # not yet known natively (still in flight): it is closed after it fills, retried at the next callback
