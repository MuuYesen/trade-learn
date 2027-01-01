"""Registry facts that follow from the exchange calendar and the instruments: never asked from the user, never guessed.

* ``timezone``: the calendar's own time zone, else ``UTC`` (an explicit declaration overrides it);
* ``market``: the country of the calendar's time zone (the system zone table), or ``CRYPTO`` when every instrument is a
  crypto asset and there is no calendar; omitted otherwise;
* ``trading_calendar``: ``trading_days`` with an exchange calendar, ``24x7`` when every instrument is a crypto asset;
* ``log_lead_seconds`` / ``log_tail_seconds``: with an exchange calendar, logs are due from five minutes after the
  open to the close unless declared otherwise (without these the platform raises no "no logs" alert at all).
"""
from __future__ import annotations

from pathlib import Path


def _country_of(zone):
    from importlib import resources
    try:
        text = (resources.files('tzdata') / 'zoneinfo' / 'zone.tab').read_text(encoding='utf-8')
    except (ModuleNotFoundError, FileNotFoundError):
        system = Path('/usr/share/zoneinfo/zone.tab')
        if not system.is_file():
            return None
        text = system.read_text(encoding='utf-8')
    for line in text.splitlines():
        parts = line.split('\t')
        if not line.startswith('#') and len(parts) >= 3 and parts[2] == zone:
            return parts[0]
    return None


def all_crypto(instruments):
    return bool(instruments) and all('CRYPTO' in str(getattr(item, 'asset_class', '')).upper() for item in instruments)


def derived_registry_fields(calendar, instruments):
    if calendar is None:
        fields = {'timezone': 'UTC'}
        if all_crypto(instruments):
            fields.update(market='CRYPTO', trading_calendar='24x7')
        return fields
    import exchange_calendars
    zone = str(exchange_calendars.get_calendar(calendar).tz)
    fields = {'timezone': zone, 'trading_calendar': 'trading_days', 'log_lead_seconds': -300, 'log_tail_seconds': 0}
    country = _country_of(zone)
    if country is not None:
        fields['market'] = country
    return fields
