"""Adapter-declared trading sessions as a calendar provider for ``add_timer(SESSION_START/END)``.

``SessionTable`` answers backtrader's ``schedule(day, tz)`` with the real session that contains or
follows ``day`` (naive UTC, the engine's clock domain), and declares ``authoritative_sessions`` so
``SESSION_START/SESSION_END`` timers fire at that session's own start/end instead of the feed's single
``sessionstart/sessionend`` time of day. Several sessions per day (breaks) are separate sessions.
"""
from datetime import datetime, time, timedelta, timezone


class SessionTable:
    authoritative_sessions = True

    def __init__(self, sessions, tz='UTC', closed_dates=()):
        """``sessions``: iterable of (weekday 0=Mon..6, start, end) with ``'HH:MM'``/``time`` values in ``tz``.
        ``end`` of ``'24:00'`` means midnight; an end not after the start runs into the next day."""
        from zoneinfo import ZoneInfo
        self._zone = ZoneInfo(tz) if isinstance(tz, str) else tz
        self._closed = frozenset(closed_dates)
        self._weekly = []
        for weekday, start, end in sessions:
            if not 0 <= weekday <= 6:
                raise ValueError('session weekday must be 0..6')
            self._weekly.append((weekday, self._time(start), self._time(end)))
        if not self._weekly:
            raise ValueError('at least one session is required')

    @staticmethod
    def _time(value):
        if isinstance(value, time):
            return value
        hour, minute = (int(part) for part in str(value).split(':')[:2])
        if (hour, minute) == (24, 0):
            return None  # midnight at the end of the day
        return time(hour, minute)

    def _utc(self, day, clock):
        local = datetime.combine(day, clock or time.min, tzinfo=self._zone)
        if clock is None:
            local += timedelta(days=1)
        return local.astimezone(timezone.utc).replace(tzinfo=None)

    def sessions_on(self, day):
        if day in self._closed:
            return []
        result = []
        for weekday, start, end in self._weekly:
            if weekday == day.weekday():
                begin = self._utc(day, start)
                finish = self._utc(day, end)
                if end is not None and finish <= begin:
                    finish = self._utc(day + timedelta(days=1), end)
                result.append((begin, finish))
        return sorted(result)

    def schedule(self, day, tz=None):
        """First session ending at or after ``day`` (naive UTC)."""
        base = day.date() - timedelta(days=1)
        for offset in range(0, 15):
            for begin, finish in self.sessions_on(base + timedelta(days=offset)):
                if finish >= day:
                    return begin, finish
        raise ValueError('no trading session within two weeks')


class SessionWindowCalendar:
    """Calendar over an adapter's live ``session_window()``: ``(start_ns, end_ns)`` of the current or next session, or None.

    The window is asked again whenever a schedule is needed, so holidays and schedule changes the adapter learns later
    are followed. ``authoritative_sessions`` makes SESSION_START/SESSION_END timers use it."""
    authoritative_sessions = True

    def __init__(self, window):
        if not callable(window):
            raise TypeError('window must be callable')
        self._window = window

    def schedule(self, day, tz=None):
        """An unknown window or a missing bound means "no boundary known": the session then extends ten years
        from ``day`` so SESSION_END timers stay quiet instead of failing the run."""
        value = self._window() or (None, None)
        start, end = (None if ns is None else datetime.fromtimestamp(ns / 1e9, tz=timezone.utc).replace(tzinfo=None)
                      for ns in value)
        return (day if start is None else start), (day + timedelta(days=3650) if end is None else end)
