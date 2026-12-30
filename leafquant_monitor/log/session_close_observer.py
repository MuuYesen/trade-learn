"""Close observation of a resident strategy node: when the exchange session (``run_start.calendar``) closes, write one
self-contained ``session_close`` from the official cache (account scalars) and, when a benchmark instrument is
declared, the benchmark's official daily close obtained through the standard bar request.

Pure logic over callables, so it is testable without a node: the strategy supplies the account snapshot, the benchmark
lookup and the emit function. Timing follows the legacy rules (spec #late-close-sample-20261216): on time within 15
minutes after the close, late samples with back-off until the next session opens, ``late_sample`` marked, no native PnL
on a late sample. An eligible account close is emitted immediately; a later benchmark is a revision.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path

from .session_close import SessionClose, session_close_payload


def benchmark_window(day, now):
    """The ``(start, end)`` of the daily-bar request for the session ``day`` (ISO date) when the clock reads ``now``.

    Nautilus refuses a window that ends after now ("end was > now"), so the end is the close day + 2 days clipped to
    ``now`` (floored to the microsecond). The start is moved back so the span is a whole number of days (at least
    three, covering the close day -2 days): the IB adapter splits any other span into a days request plus a
    sub-day *seconds* request, which IB rejects for 1-day bars and which can drop the answer."""
    moment = datetime.fromisoformat(day).replace(tzinfo=timezone.utc)
    end = min(moment + timedelta(days=2), now)
    span = end - (moment - timedelta(days=2))
    days = -(-span // timedelta(days=1))
    return end - timedelta(days=days), end


class SessionCloseObserver:
    def __init__(self, calendar, state_dir, *, emit, account_scalars, benchmark_close=None, request_benchmark=None,
                 clock=lambda: datetime.now(timezone.utc)):
        """``account_scalars() -> (dict with ccy, ts_ns) | None`` reads the account of the official cache;
        ``benchmark_close(day) -> dict | None`` returns an already received benchmark close of a session day and
        ``request_benchmark(day)`` asks for it (asynchronously) — both None when no benchmark is declared."""
        self._scheduler = SessionClose(calendar, Path(state_dir))
        self.timezone = self._scheduler.calendar.tz
        self._emit, self._account, self._clock = emit, account_scalars, clock
        self._benchmark, self._request = benchmark_close, request_benchmark
        self.seq = None
        self._dir = Path(state_dir)
        self._restored = False
        self._tracked = {}   # trade_date -> dict(payload, rev, written benchmark, session, last request time)

    def poll(self, now=None):
        """Call from the node's timer (every ~30 s); returns True when a close was written."""
        self._now = now or self._clock()
        self._restore()
        written = self._scheduler.poll(self._now, self._observe)
        self._supplement()
        return written

    # rev is monotonic per (calendar, trade_date) across process runs: the last one written is kept on disk, so a new run
    # continues after it (it never restarts at 0 and is never outranked by an older run's higher rev).
    def _rev_path(self, day):
        return self._dir / f'rev-{self._scheduler.calendar.name}-{day}.json'

    def _persist(self, day, item):
        path = self._rev_path(day)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix('.tmp')
        with tmp.open('w', encoding='utf-8') as stream:
            json.dump(dict(rev=item['rev'], payload=item['payload'], written=item['written'], ts=item['ts'],
                           deadline=item['deadline'].isoformat()), stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)

    def _restore(self):
        if self._restored:
            return
        self._restored = True
        prefix = f'rev-{self._scheduler.calendar.name}-'
        for path in sorted(self._dir.glob(prefix + '*.json')) if self._dir.is_dir() else []:
            try:
                saved = json.loads(path.read_text(encoding='utf-8'))
                day = path.stem[len(prefix):]
                deadline = datetime.fromisoformat(saved['deadline'])
            except (ValueError, KeyError, OSError):
                continue
            if self._benchmark is not None and self._now < deadline:   # still refining after a restart
                self._tracked[day] = dict(payload=saved['payload'], rev=saved['rev'], written=saved['written'],
                                          ts=saved['ts'], deadline=deadline, attempts=0,
                                          requested=self._now - timedelta(seconds=self.REREQUEST))   # ask at once

    def _observe(self, session):
        close_ns = int(session.close_at.timestamp()) * 10**9
        expiry_ns = (int(session.next_open_at.timestamp()) * 10**9 if session.late else close_ns + 15 * 60 * 10**9)
        account = self._account()
        if account is None:
            return False
        scalars, account_ns = account
        now_ns = int(self._now.timestamp() * 1e9)
        if not close_ns <= account_ns <= now_ns < expiry_ns:
            return False  # the account was not observed after the close (or the window passed): wait for a fresh state
        benchmark = None
        if self._benchmark is not None:
            benchmark = self._benchmark(session.day.isoformat())
        payload = session_close_payload(session, account=scalars, benchmark=benchmark, snapshot_seq=self.seq)
        previous = self._rev_path(payload['trade_date'])
        rev = 0
        if previous.exists():  # a close of this day was already written (a crash before the receipt): continue after it
            try:
                rev = json.loads(previous.read_text(encoding='utf-8'))['rev'] + 1
            except (ValueError, KeyError, OSError):
                rev = 0
        if rev:
            payload = dict(payload, rev=rev)
        self._emit('session_close', payload, ts=account_ns)
        if self._benchmark is not None or rev:
            requested = self._now if benchmark is not None else self._now - timedelta(seconds=self.REREQUEST)
            item = dict(payload={k: v for k, v in payload.items() if k != 'rev'}, rev=rev, written=benchmark,
                        ts=account_ns, requested=requested, deadline=session.next_open_at, attempts=0)
            self._tracked[payload['trade_date']] = item
            self._persist(payload['trade_date'], item)
        return True

    REREQUEST = 30 * 60
    # While the benchmark is still missing the daily bar is asked for again soon: the first answer right after the close can be
    # empty (the venue has not published the day's bar yet), and a process that stops minutes later must not leave the day
    # without it. Once it is written, later revisions of the final bar are looked for every REREQUEST seconds.
    EARLY_RETRY = (30, 60, 120, 300, 600)

    def _retry_after(self, item):
        if item['written'] is not None:
            return self.REREQUEST
        attempts = item.get('attempts', 0)
        return self.EARLY_RETRY[attempts - 1] if 0 < attempts <= len(self.EARLY_RETRY) else self.REREQUEST

    def _supplement(self):
        """A benchmark that arrives (or is revised by the final daily bar) after the close is written as a full copy of
        the close with a higher ``rev``; readers take the greatest. Stops at the next session open."""
        for day, item in list(self._tracked.items()):
            if self._now >= item['deadline']:
                del self._tracked[day]
                self._rev_path(day).unlink(missing_ok=True)
                continue
            current = self._benchmark(day)
            if current is not None and current != item['written']:
                item['rev'] += 1
                item['written'] = current
                self._emit('session_close', dict(item['payload'], benchmark=dict(current), rev=item['rev']), ts=item['ts'])
                self._persist(day, item)
            if (self._now - item['requested']).total_seconds() >= self._retry_after(item):
                item['requested'] = self._now
                item['attempts'] = item.get('attempts', 0) + 1
                self._request(day)
