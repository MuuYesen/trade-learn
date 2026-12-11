"""One delivery path of a native InstrumentStatus to a strategy runtime (public hosts and private adapters)."""


def deliver_instrument_status(frontend, feed, status, status_fields=None):
    """Update ``feed.marketstatus/nextopen`` and call ``notify_data``; True when the strategy was notified.

    ``frontend`` is the strategy runtime (``invoke_business``), ``feed`` its feed of the status' instrument and
    ``status_fields(instrument_id)`` the adapter's optional supplier of ``next_open_ns``. Records older than the last
    applied one and actions that do not decide tradability are ignored."""
    from leafquant_monitor.status import status_fields as fields_of
    from tradelearn.core.market_status import next_open_datetime, status_of
    fields = fields_of(status, status_fields)
    if fields['ts_event'] < getattr(feed, '_marketstatus_ts', 0):
        return False
    decided = status_of(fields['action'], fields.get('is_trading'), fields.get('is_quoting'))
    if decided is None:
        return False
    feed._marketstatus_ts = fields['ts_event']
    next_open = next_open_datetime(fields.get('next_open_ns'))
    if decided == feed.marketstatus and next_open == feed.nextopen:
        return False
    feed.marketstatus, feed.nextopen = decided, next_open
    frontend.invoke_business('notify_data', feed, decided, action=fields['action'], ts_event_ns=fields['ts_event'],
                             next_open=next_open, reason=fields.get('reason'))
    return True
