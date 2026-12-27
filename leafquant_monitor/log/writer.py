"""Writer core of the trading log format: envelope sequencing and periodic ``run_start`` rewrite.

The logger (``TradeLogger``) owns durability, recovery and transport; this class only turns facts into lines:
one ``seq`` counter per run, ``run_start`` first and rewritten every hour or 50,000 records (whichever comes first;
not tied to recorder segments), ``null`` keys never written, every line validated by the format file's decoder rules
in tests (not on the hot path).
"""
from __future__ import annotations

import time

from .decode import Record
from .emit import dumps, envelope

REWRITE_SECONDS = 3600
REWRITE_RECORDS = 50_000


class LogWriter:
    def __init__(self, run, identity, append, *, clock=time.time_ns, rewrite_seconds=REWRITE_SECONDS,
                 rewrite_records=REWRITE_RECORDS, on_record=None):
        """``identity`` is the ``run_start`` payload (source, strategy_id, account_id, trade_learn, nautilus,
        clock_domain, framework ids, instruments...). ``append(line) -> bool`` is the recorder's append."""
        self.run, self._identity, self._append, self._clock = run, dict(identity), append, clock
        self._rewrite_ns = int(rewrite_seconds * 1_000_000_000)
        self._rewrite_records = rewrite_records
        self._on_record = on_record
        self.seq = 0
        self._last_start_ns = None
        self._since_start = 0
        self._segment = 0

    def _write(self, kind, payload, obs, *, ts=None, mono=None, ext=None):
        self.seq += 1
        env = envelope(self.run, self.seq, kind, obs, payload, ts=ts, mono=mono, ext=ext)
        line = dumps(env)
        if not self._append(line):
            raise RuntimeError('monitor record was not accepted')
        if self._on_record is not None:
            self._on_record(Record(
                kind=kind,
                run=self.run,
                seq=self.seq,
                obs=obs,
                ts=ts,
                mono=mono,
                payload=env['p'],
                ext=env.get('ext') or {},
                identity={} if kind == 'run_start' else dict(self._identity),
            ))
        return line

    def _run_start(self, obs):
        self._segment += 1
        payload = dict(self._identity)
        if self._segment > 1:
            payload['segment'] = self._segment
        self._write('run_start', payload, obs)
        self._last_start_ns, self._since_start = obs, 0

    def update_identity(self, **changes):
        """New facts about the run (e.g. an instrument's metadata): written with the next run_start."""
        self._identity.update({k: v for k, v in changes.items() if v is not None})
        self._last_start_ns = None  # forces a rewrite before the next record

    def emit(self, kind, payload, *, obs=None, ts=None, mono=None, ext=None):
        """Write one record; ``run_start`` is written before the first record and rewritten when due."""
        obs = self._clock() if obs is None else obs
        if (self._last_start_ns is None or obs - self._last_start_ns >= self._rewrite_ns
                or self._since_start >= self._rewrite_records):
            self._run_start(obs)
        line = self._write(kind, payload, obs, ts=ts, mono=mono, ext=ext)
        self._since_start += 1
        return line
