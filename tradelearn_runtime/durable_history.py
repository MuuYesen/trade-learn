"""Durable spill store for terminal execution evidence; acknowledgement precedes eviction.

A record leaves process memory only after `put` returned, i.e. after its SQLite
transaction committed with synchronous=FULL. Write failures and the byte budget
never drop evidence: callers keep the record hot and report the degraded state.
One process owns a store (exclusive lock); the identity row rejects reuse by
another account/strategy binding.
"""

import functools
import json
import os
import sqlite3
import threading
import time
from pathlib import Path


def _locked(method):
    """Serialize use of the single SQLite connection across threads."""

    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        with self._mutex:
            return method(self, *args, **kwargs)

    return wrapper


class DurabilityUnavailable(RuntimeError):
    """The record was not acknowledged; the caller must keep it in memory."""


class DurableHistory:
    def __init__(self, path, *, identity, max_bytes=64 * 1024 * 1024, legacy_written_ns=None):
        if type(identity) is not str or not identity:
            raise ValueError("explicit durable history identity required")
        if type(max_bytes) is not int or max_bytes <= 0:
            raise ValueError("positive durable history byte budget required")
        self.path = Path(path).resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.max_bytes = max_bytes
        self._closed = False
        self._mutex = threading.RLock()
        fd = os.open(str(self.path) + ".lock", os.O_CREAT | os.O_RDWR, 0o600)
        self._lock = os.fdopen(fd, "r+b")
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(self._lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(self._lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self._lock.close()
            raise RuntimeError("durable history already owned") from None
        try:
            self._db = sqlite3.connect(self.path, timeout=10, isolation_level=None, check_same_thread=False)
            self._db.execute("PRAGMA synchronous=FULL")
            self._require_schema()
            with self._tx():
                self._db.execute("CREATE TABLE IF NOT EXISTS metadata(key TEXT PRIMARY KEY,value TEXT NOT NULL)")
                row = self._db.execute("SELECT value FROM metadata WHERE key='identity'").fetchone()
                if row and row[0] != identity:
                    raise ValueError("durable history identity mismatch")
                self._db.execute("INSERT OR IGNORE INTO metadata VALUES('identity',?)", (identity,))
                self._db.execute(
                    "CREATE TABLE IF NOT EXISTS records(ns TEXT NOT NULL,key TEXT NOT NULL,seq INTEGER NOT NULL,"
                    "value TEXT NOT NULL,ts INTEGER NOT NULL DEFAULT 0,PRIMARY KEY(ns,key))")
                if "ts" not in [row[1] for row in self._db.execute("PRAGMA table_info(records)")]:
                    # Rows written before expiry existed have no write time. The caller states the time they are
                    # assumed to have been written (default: now, a full fresh window).
                    self._db.execute("ALTER TABLE records ADD COLUMN ts INTEGER NOT NULL DEFAULT 0")
                    self._db.execute("UPDATE records SET ts=?",
                                     (time.time_ns() if legacy_written_ns is None else int(legacy_written_ns),))
                self._db.execute("CREATE INDEX IF NOT EXISTS records_seq ON records(ns,seq)")
                self._db.execute("CREATE INDEX IF NOT EXISTS records_ts ON records(ns,ts)")
                self._db.execute(
                    "CREATE TABLE IF NOT EXISTS aliases(ns TEXT NOT NULL,alias TEXT NOT NULL,key TEXT NOT NULL,"
                    "PRIMARY KEY(ns,alias))")
                self._db.execute("CREATE INDEX IF NOT EXISTS aliases_key ON aliases(ns,key)")
            # Enforce the configured main-file limit in SQLite, including B-tree
            # pages for keys, aliases and indexes. SQLite keeps an oversized
            # existing file readable; the payload precheck still refuses new writes.
            page_size = self._db.execute("PRAGMA page_size").fetchone()[0]
            max_pages = max(1, self.max_bytes // page_size)
            self._db.execute(f"PRAGMA max_page_count={max_pages}").fetchone()
            self._seq = self._db.execute("SELECT COALESCE(MAX(seq),0) FROM records").fetchone()[0]
        except BaseException:
            self.close()
            raise

    _SCHEMA = {
        "records": ["ns", "key", "seq", "value", "ts"],
        "aliases": ["ns", "alias", "key"],
        "metadata": ["key", "value"],
    }

    def _require_schema(self):
        """Refuse a file whose tables are not exactly ours instead of misreading it later."""
        for table, columns in self._SCHEMA.items():
            found = [row[1] for row in self._db.execute(f"PRAGMA table_info({table})")]
            if table == "records" and found == columns[:-1]:
                continue  # pre-expiry layout; __init__ adds the column
            if found and found != columns:
                raise ValueError(f"durable history schema mismatch in {table}")

    def _tx(self):
        db = self._db

        class _T:
            def __enter__(self):
                db.execute("BEGIN IMMEDIATE")

            def __exit__(self, kind, value, tb):
                if kind is None:
                    try:
                        db.execute("COMMIT")
                        return False
                    except BaseException:
                        if db.in_transaction:
                            db.execute("ROLLBACK")
                        raise
                if db.in_transaction:
                    db.execute("ROLLBACK")
                return False

        return _T()

    def _check(self):
        if self._closed:
            raise RuntimeError("durable history closed")

    @_locked
    def size_bytes(self):
        self._check()
        pages, free, size = (self._db.execute(f"PRAGMA {name}").fetchone()[0]
                             for name in ("page_count", "freelist_count", "page_size"))
        # Freed pages are reused by later inserts, so they do not count against the budget.
        return (pages - free) * size

    def put(self, ns, key, value, *, aliases=()):
        """Commit one record and its aliases; return only after acknowledgement."""
        self.put_many([(ns, key, value, aliases)])

    @_locked
    def put_many(self, records, *, delete=()):
        """Commit inserts/replaces and optional deletes in one transaction."""
        self._check()
        delete = [(ns, str(key)) for ns, key in delete]
        if not records and not delete:
            return
        rows = [(ns, str(key), json.dumps(value, separators=(",", ":"), allow_nan=False), tuple(aliases))
                for ns, key, value, aliases in records]
        if rows and self.size_bytes() + sum(len(text) for _, _, text, _ in rows) * 2 > self.max_bytes:
            raise DurabilityUnavailable("durable history byte budget reached")
        seq = self._seq
        now = time.time_ns()
        try:
            with self._tx():
                for ns, key in delete:
                    self._db.execute("DELETE FROM records WHERE ns=? AND key=?", (ns, key))
                for ns, key, text, aliases in rows:
                    seq += 1
                    self._db.execute("INSERT OR REPLACE INTO records VALUES(?,?,?,?,?)", (ns, key, seq, text, now))
                    for alias_ns, alias in aliases:
                        self._db.execute("INSERT OR REPLACE INTO aliases VALUES(?,?,?)", (alias_ns, str(alias), key))
        except sqlite3.Error as error:
            reason = getattr(error, "sqlite_errorname", None) or type(error).__name__
            raise DurabilityUnavailable(reason) from None
        self._seq = seq

    @_locked
    def get(self, ns, key):
        self._check()
        row = self._db.execute("SELECT value FROM records WHERE ns=? AND key=?", (ns, str(key))).fetchone()
        return None if row is None else json.loads(row[0])

    @_locked
    def contains(self, ns, key):
        self._check()
        return self._db.execute("SELECT 1 FROM records WHERE ns=? AND key=?", (ns, str(key))).fetchone() is not None

    @_locked
    def resolve(self, ns, alias):
        self._check()
        row = self._db.execute("SELECT key FROM aliases WHERE ns=? AND alias=?", (ns, str(alias))).fetchone()
        return None if row is None else row[0]

    @_locked
    def count(self, ns):
        self._check()
        return self._db.execute("SELECT COUNT(*) FROM records WHERE ns=?", (ns,)).fetchone()[0]

    def _page(self, ns, after, limit, columns):
        with self._mutex:
            self._check()
            return self._db.execute(
                f"SELECT {columns},seq FROM records WHERE ns=? AND seq>? ORDER BY seq LIMIT ?", (ns, after, limit)
            ).fetchall()

    def items(self, ns, page=256):
        """Acknowledged records in acknowledgement order, one page in memory at a time."""
        last = 0
        while True:
            rows = self._page(ns, last, page, "key,value")
            if not rows:
                return
            for key, text, _ in rows:
                yield key, json.loads(text)
            last = rows[-1][2]

    def seq_keys(self, ns, page=1024):
        """Acknowledged keys in acknowledgement order without decoding payloads."""
        last = 0
        while True:
            rows = self._page(ns, last, page, "key")
            if not rows:
                return
            for key, seq in rows:
                yield key, seq
            last = rows[-1][1]

    @_locked
    def delete(self, ns, keys, *, alias_namespaces=()):
        self._check()
        with self._tx():
            for key in keys:
                self._db.execute("DELETE FROM records WHERE ns=? AND key=?", (ns, str(key)))
                for alias_ns in alias_namespaces:
                    self._db.execute("DELETE FROM aliases WHERE ns=? AND key=?", (alias_ns, str(key)))

    @_locked
    def expire(self, ns, older_than_ns, *, limit=1000, alias_namespaces=(), except_in=None):
        """Delete up to ``limit`` records of ``ns`` last written before ``older_than_ns``; return their keys.

        Keys that also exist in namespace ``except_in`` are kept (for example orders still marked pending).
        """
        self._check()
        guard = "" if except_in is None else " AND key NOT IN (SELECT key FROM records WHERE ns=?)"
        params = (ns, older_than_ns) + (() if except_in is None else (except_in,)) + (limit,)
        keys = [k for (k,) in self._db.execute(
            f"SELECT key FROM records WHERE ns=? AND ts<?{guard} ORDER BY ts LIMIT ?", params)]
        if keys:
            self.delete(ns, keys, alias_namespaces=alias_namespaces)
        return keys

    @_locked
    def reclaim(self):
        """Return space freed by ``expire``/``delete`` to the filesystem."""
        self._check()
        from .sqlite_space import reclaim

        return reclaim(self._db)

    @_locked
    def oldest(self, ns, limit):
        self._check()
        return [k for (k,) in self._db.execute("SELECT key FROM records WHERE ns=? ORDER BY seq LIMIT ?", (ns, limit))]

    @_locked
    def reset(self, namespaces):
        self._check()
        with self._tx():
            for ns in namespaces:
                self._db.execute("DELETE FROM records WHERE ns=?", (ns,))
                self._db.execute("DELETE FROM aliases WHERE ns=?", (ns,))

    @_locked
    def close(self):
        if getattr(self, "_db", None) is not None:
            try:
                self._db.close()
            finally:
                self._db = None
        self._closed = True
        lock = getattr(self, "_lock", None)
        if lock is not None and not lock.closed:
            lock.close()
