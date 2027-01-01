"""Instrument trading state in the backtrader ``notify_data`` vocabulary.

The adapter pushes the native ``InstrumentStatus``; this module only maps its
action and flags onto four data-status constants. No adapter or broker facts
are produced here and nothing is inferred from bar timing.

==============  ===============================================  =======================
Constant        Native ``MarketStatusAction`` (flags win)        ``is_trading``/``is_quoting``
==============  ===============================================  =======================
MARKETOPEN      TRADING                                          trades
PREOPEN         PRE_OPEN, PRE_CROSS, QUOTING                     quotes but does not trade
MARKETHALT      HALT, PAUSE, SUSPEND                             not trading, interruption
MARKETCLOSED    CLOSE, POST_CLOSE, NOT_AVAILABLE_FOR_TRADING     not trading, session over
==============  ===============================================  =======================

NONE, CROSS, ROTATION, NEW_PRICE_INDICATION, PRE_CLOSE and
SHORT_SELL_RESTRICTION_CHANGE do not decide whether the instrument trades: the
previous status stays and ``notify_data`` is not called (the change is still
logged as an ``instrument_status`` event). The tables below are the same ones
Monitor uses, so the strategy and the monitoring gauges agree.
"""
from datetime import datetime, timezone

# Values continue backtrader's DataBase status numbering (CONNECTED..UNKNOWN = 0..7).
(CONNECTED, DISCONNECTED, CONNBROKEN, DELAYED, LIVE, NOTSUBSCRIBED, NOTSUPPORTED_TF, UNKNOWN,
 PREOPEN, MARKETOPEN, MARKETHALT, MARKETCLOSED) = range(12)

STATUS_NAMES = ('CONNECTED', 'DISCONNECTED', 'CONNBROKEN', 'DELAYED', 'LIVE', 'NOTSUBSCRIBED',
                'NOTSUPPORTED_TF', 'UNKNOWN', 'PREOPEN', 'MARKETOPEN', 'MARKETHALT', 'MARKETCLOSED')

_TRADES = {'TRADING': True, 'CLOSE': False, 'POST_CLOSE': False, 'HALT': False, 'PAUSE': False,
           'SUSPEND': False, 'NOT_AVAILABLE_FOR_TRADING': False, 'PRE_OPEN': False,
           'PRE_CROSS': False}
_QUOTES = {'TRADING': True, 'QUOTING': True, 'PRE_OPEN': True, 'CLOSE': False, 'POST_CLOSE': False,
           'HALT': False, 'PAUSE': False, 'SUSPEND': False, 'NOT_AVAILABLE_FOR_TRADING': False}
_HALTS = frozenset({'HALT', 'PAUSE', 'SUSPEND'})


def instrument_state(action, is_trading=None, is_quoting=None):
    """(trading, quoting); explicit flags first, the action's own meaning second, else None."""
    if is_trading is None:
        is_trading = _TRADES.get(action)
    if is_quoting is None:
        is_quoting = _QUOTES.get(action)
    return is_trading, is_quoting


def status_of(action, is_trading=None, is_quoting=None):
    """Data status constant of one native status record, or None when it does not decide."""
    trading, quoting = instrument_state(action, is_trading, is_quoting)
    if trading is True:
        return MARKETOPEN
    if trading is None:
        return None
    if action in _HALTS:
        return MARKETHALT
    if quoting is True:
        return PREOPEN
    return MARKETCLOSED


def status_name(status):
    """Name of a market-status code, or ``UNKNOWN`` when the code is not recognised."""
    known = isinstance(status, int) and 0 <= status < len(STATUS_NAMES)
    return STATUS_NAMES[status] if known else 'UNKNOWN'


def tradable(status):
    """Entries are possible; an unreported (None) state is not a reason to refuse."""
    return status is None or status == MARKETOPEN


def next_open_datetime(ns):
    """Naive UTC datetime of an epoch-ns open time (the engine's clock domain), or None."""
    if ns is None:
        return None
    return datetime.fromtimestamp(ns / 1e9, tz=timezone.utc).replace(tzinfo=None)


class MarketStatusMixin:
    """backtrader's DataBase status constants plus the instrument trading state of a data feed."""
    (CONNECTED, DISCONNECTED, CONNBROKEN, DELAYED, LIVE, NOTSUBSCRIBED, NOTSUPPORTED_TF, UNKNOWN,
     PREOPEN, MARKETOPEN, MARKETHALT, MARKETCLOSED) = range(12)
    _NOTIFNAMES = list(STATUS_NAMES)
    marketstatus = None   # latest decided trading state, None until the adapter reports one
    nextopen = None       # naive UTC datetime of the next open when the adapter knows it

    @classmethod
    def _getstatusname(cls, status):
        return cls._NOTIFNAMES[status]

    @property
    def market_open(self):
        """False while the adapter reports the instrument as closed, halted or only quoting."""
        return tradable(self.marketstatus)
