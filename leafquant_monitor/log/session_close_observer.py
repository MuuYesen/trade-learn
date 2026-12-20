"""Close observation of a resident strategy node: when the exchange session (``run_start.calendar``) closes, write one
self-contained ``session_close`` from the official cache (account scalars) and, when a benchmark instrument is
declared, the benchmark's official daily close obtained through the standard bar request.

Pure logic over callables, so it is testable without a node: the strategy supplies the account snapshot, the benchmark
lookup and the emit function. Timing follows the legacy rules (spec #late-close-sample-20261216): on time within 15
minutes after the close, late samples with back-off until the next session opens, ``late_sample`` marked, no native PnL
on a late sample, and an on-time close is not sealed without the declared benchmark while the window is open.
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from .session_close import SessionClose, session_close_payload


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
        self._tracked = {}   # trade_date -> dict(payload, rev, written benchmark, session, last request time)

    def poll(self, now=None):
        """Call from the node's timer (every ~30 s); returns True when a close was written."""
        self._now = now or self._clock()
        written = self._scheduler.poll(self._now, self._observe)
        self._supplement()
        return written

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
        self._emit('session_close', payload, ts=account_ns)
        if self._benchmark is not None:
            # The benchmark's daily bar is final only some time after the close: keep refining until the next open.
            self._tracked[payload['trade_date']] = dict(payload=payload, rev=0, written=benchmark, ts=account_ns,
                                                         requested=self._now, deadline=session.next_open_at)
        return True

    REREQUEST = 30 * 60

    def _supplement(self):
        """A benchmark that arrives (or is revised by the final daily bar) after the close is written as a full copy of
        the close with a higher ``rev``; readers take the greatest. Stops at the next session open."""
        for day, item in list(self._tracked.items()):
            if self._now >= item['deadline']:
                del self._tracked[day]
                continue
            current = self._benchmark(day)
            if current is not None and current != item['written']:
                item['rev'] += 1
                item['written'] = current
                self._emit('session_close', dict(item['payload'], benchmark=dict(current), rev=item['rev']), ts=item['ts'])
            if (self._now - item['requested']).total_seconds() >= self.REREQUEST:
                item['requested'] = self._now
                self._request(day)
