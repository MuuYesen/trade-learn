"""Every execution the log has counted, kept for good: an 8 byte fingerprint and the quantity in a small on-disk index.
A fill found here was counted and is never counted again; one not found is real, however old. Memory holds only what
has not been written yet (the last minute); everything else is looked up on disk, one indexed read per fill."""
from __future__ import annotations

import hashlib
import os
import sqlite3
from pathlib import Path

FILE = 'trade-marks.sqlite'


def mark(instrument_id, client_order_id, trade_id, side, void_of=None):
    """The identity of one fill, or with ``void_of`` (the event id) of one correction that took quantity back from it.
    A venue may number trades again (a restarted simulator), so the order is part of it; the two sides of a self-trade
    share a trade id, so the side is too. A correction or void names the same order, so it finds its fill."""
    parts = [str(instrument_id), str(client_order_id), str(trade_id), 'S' if str(side).endswith('SELL') else 'B']
    if void_of is not None:
        parts.append(str(void_of))
    digest = hashlib.blake2b('\0'.join(parts).encode(), digest_size=8).digest()
    return int.from_bytes(digest, 'big', signed=True)


class TradeMarks:
    """``get``/``add`` belong to the framework thread, ``write`` to the state writer thread; ``forget`` (framework thread)
    drops from memory what a finished ``write`` put on disk. Write-ahead journalling: a lookup never waits for a write."""

    def __init__(self, state_dir):
        self.path = Path(state_dir) / FILE
        self._pending = {}  # fingerprint -> quantity, not yet on disk
        self._db = None     # opened once there is an index to read: at start, or after the first write
        if not self.path.exists():
            return
        try:
            self._db = self._connect()
            self._db.execute('SELECT quantity FROM fills WHERE mark=0').fetchone()
        except sqlite3.DatabaseError as error:
            raise ValueError(f'saved log state {self.path} is unreadable. Recover: stop the strategy, move that file '
                             'away and start again; a fill the venue reports again after its record has aged out may '
                             'then be counted twice') from error

    def _connect(self):
        db = sqlite3.connect(self.path, check_same_thread=False)
        os.chmod(self.path, 0o600)
        db.execute('PRAGMA journal_mode=WAL')
        db.execute('PRAGMA synchronous=FULL')
        return db

    def get(self, value):
        """The recorded quantity (a string, may be None) of a counted fill, or ``False`` when never counted."""
        if value in self._pending:
            return self._pending[value]
        if self._db is None:
            return False
        row = self._db.execute('SELECT quantity FROM fills WHERE mark=?', (value,)).fetchone()
        return False if row is None else row[0]

    def __contains__(self, value):
        return self.get(value) is not False

    def add(self, value, quantity=None):
        if value not in self:
            self._pending[value] = None if quantity is None else str(quantity)

    def pending(self):
        return dict(self._pending)

    def write(self, batch):
        if not batch:
            return
        db = self._connect()
        try:
            with db:
                db.execute('CREATE TABLE IF NOT EXISTS fills(mark INTEGER PRIMARY KEY, quantity TEXT)')
                db.executemany('INSERT OR IGNORE INTO fills VALUES(?,?)', batch.items())
        finally:
            db.close()

    def forget(self, batch):
        if batch and self._db is None:
            self._db = self._connect()
        for value in batch:
            self._pending.pop(value, None)

    def close(self):
        if self._db is not None:
            self._db.close()
