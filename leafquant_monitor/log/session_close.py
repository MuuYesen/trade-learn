"""Run a strategy's read-only close observation within its exchange session window.

On time: within ``window`` after the session close. Late: no receipt exists and the next
session has not opened yet; the sample is taken with backoff and is marked ``late`` so it
is never presented as an on-time close (spec: 通用交易日志规范 #late-close-sample-20261216). Generic: any Nautilus adapter, calendar from run_start.calendar..
"""
from dataclasses import dataclass
from datetime import date, datetime, timedelta
import os
from pathlib import Path

LATE_BACKOFF_FIRST = timedelta(seconds=30)
LATE_BACKOFF_MAX = timedelta(minutes=15)


@dataclass(frozen=True)
class CloseSession:
    calendar: str
    day: date
    previous_day: date
    close_at: datetime
    next_close_at: datetime
    late: bool = False
    next_open_at: datetime | None = None


class SessionClose:
    def __init__(self, calendar, state_dir, *, window=timedelta(minutes=15)):
        import exchange_calendars

        if not timedelta(0) < window <= timedelta(hours=1):
            raise ValueError("invalid close observation window")
        self.calendar = exchange_calendars.get_calendar(calendar)
        self.state_dir = Path(state_dir)
        self.window = window
        self._late = {}

    def _latest_closed(self, now):
        today = now.astimezone(self.calendar.tz).date().isoformat()
        if self.calendar.is_session(today):
            label = today
            if self.calendar.session_close(label).to_pydatetime() > now:
                label = self.calendar.previous_session(label).date().isoformat()
        else:
            label = self.calendar.date_to_session(today, direction="previous").date().isoformat()
        return label

    def poll(self, now, observe):
        """Call observe(session) when due.

        A failed on-time observation is retried in-window. After the window, the latest
        closed session without a receipt is sampled as ``late`` (with backoff) until the
        next session opens. A restart starts with an empty backoff, so it samples at once.
        """
        if now.utcoffset() is None:
            raise ValueError("an aware clock is required")
        label = self._latest_closed(now)
        close_at = self.calendar.session_close(label).to_pydatetime()
        receipt = self.state_dir / f"close-{self.calendar.name}-{label}.recorded"
        if receipt.exists():
            return False
        next_label = self.calendar.next_session(label)
        next_open_at = self.calendar.session_open(next_label).to_pydatetime()
        late = now >= close_at + self.window
        if late and now >= next_open_at:
            return False
        if late:
            attempts, not_before = self._late.get(label, (0, now))
            if now < not_before:
                return False
        session = CloseSession(
            self.calendar.name, date.fromisoformat(label), self.calendar.previous_session(label).date(),
            close_at, self.calendar.session_close(next_label).to_pydatetime(), late, next_open_at)
        try:
            recorded = observe(session)
        except Exception:
            self._backoff(label, now, late)
            raise
        if not recorded:
            self._backoff(label, now, late)
            return False
        self.state_dir.mkdir(parents=True, exist_ok=True)
        with receipt.open("w", encoding="utf-8") as stream:
            stream.write(now.isoformat() + ("\tlate\n" if late else "\n"))
            stream.flush()
            os.fsync(stream.fileno())
        self._late.pop(label, None)
        return True

    def _backoff(self, label, now, late):
        if not late:
            return
        attempts = self._late.get(label, (0, now))[0] + 1
        delay = min(LATE_BACKOFF_FIRST * 2 ** (attempts - 1), LATE_BACKOFF_MAX)
        self._late[label] = (attempts, now + delay)


def session_close_payload(session, *, account, trade_date=None, pnl=None, benchmark=None, snapshot_seq=None):
    """The ``session_close`` record payload for one observed session.

    ``account`` carries the closing account scalars and its currency (``ccy``), self-contained so readers never
    infer them from another record. A late sample never carries native daily PnL (its reset clock is not the close's).
    """
    if "ccy" not in account:
        raise ValueError("session_close.account requires ccy")
    payload = {
        "calendar": session.calendar, "trade_date": (trade_date or session.day).isoformat(),
        "previous_day": session.previous_day.isoformat(),
        "close_ts_ns": int(session.close_at.timestamp()) * 10**9,
        "valid_until_ts_ns": (int(session.next_close_at.timestamp()) + 15 * 60) * 10**9,
        "account": dict(account),
    }
    if session.late:
        payload["late_sample"] = True
    elif pnl is not None:
        payload["pnl"] = dict(pnl)
    if benchmark is not None:
        payload["benchmark"] = dict(benchmark)
    if snapshot_seq is not None:
        payload["snapshot_seq"] = snapshot_seq
    return payload
