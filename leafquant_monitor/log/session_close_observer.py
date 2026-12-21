"""Close observation of a resident strategy node: when the exchange session (``run_start.calendar``) closes, write one
self-contained ``session_close`` from the official cache (account scalars) and, when a benchmark instrument is
declared, the benchmark's official daily close obtained through the standard bar request.

Pure logic over callables, so it is testable without a node: the strategy supplies the account snapshot, the benchmark
lookup and the emit function. Timing follows the legacy rules (spec #late-close-sample-20261216): on time within 15
minutes after the close, late samples with back-off until the next session opens, ``late_sample`` marked, no native PnL
on a late sample, and an on-time close is not sealed without the declared benchmark while the window is open.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path

from .session_close import SessionClose, session_close_payload


def benchmark_window(day, now):
    """The ``(start, end)`` of the daily-bar request for the session ``day`` (ISO date) when the clock reads ``now``.

    The window is the close day +-2 days; Nautilus refuses a window that ends after now ("end was > now"), which a
    close day of today or yesterday would produce, so the end is clipped to ``now`` (floored to the microsecond)."""
    moment = datetime.fromisoformat(day).replace(tzinfo=timezone.utc)
    return moment - timedelta(days=2), min(moment + timedelta(days=2), now)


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
                                          ts=saved['ts'], requested=self._now, deadline=deadline)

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
            if benchmark is None:
                self._request(session.day.isoformat())
                if not session.late:
                    return False  # an on-time close is not sealed without its declared benchmark while in the window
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
            item = dict(payload={k: v for k, v in payload.items() if k != 'rev'}, rev=rev, written=benchmark,
                        ts=account_ns, requested=self._now, deadline=session.next_open_at)
            self._tracked[payload['trade_date']] = item
            self._persist(payload['trade_date'], item)
        return True

    REREQUEST = 30 * 60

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
            if (self._now - item['requested']).total_seconds() >= self.REREQUEST:
                item['requested'] = self._now
                self._request(day)
