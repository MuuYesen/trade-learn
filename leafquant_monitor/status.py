"""``instrument_status`` log event fields of a native InstrumentStatus (names as in Nautilus)."""


def status_fields(status, extra=None):
    """Fields of the ``instrument_status`` log event (same names as the native InstrumentStatus)."""
    def text(value):
        return None if value is None else str(value)
    action = getattr(status.action, 'name', None) or str(status.action)
    fields = dict(instrument_id=str(status.instrument_id), action=action,
                  ts_event=int(status.ts_event), ts_init=int(status.ts_init))
    for name in ('reason', 'trading_event'):
        value = text(getattr(status, name, None))
        if value:
            fields[name] = value[:200]
    for name in ('is_trading', 'is_quoting', 'is_short_sell_restricted'):
        value = getattr(status, name, None)
        if isinstance(value, bool):
            fields[name] = value
    # The native record has no next-open field: the adapter's status feed supplies it (``extra(instrument_id)``).
    supplied = extra(status.instrument_id) if extra is not None else None
    next_open = (supplied or {}).get('next_open_ns', getattr(status, 'next_open_ns', None))
    if type(next_open) is int and next_open > fields['ts_event']:
        fields['next_open_ns'] = next_open
    return fields
