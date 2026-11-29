"""Durable spill store for terminal execution evidence; acknowledgement precedes eviction.

A record leaves process memory only after `put` returned, i.e. after its SQLite
transaction committed with synchronous=FULL. Write failures and the byte budget
never drop evidence: callers keep the record hot and report the degraded state.
One process owns a store (exclusive lock); the identity row rejects reuse by
another account/strategy binding.
"""

import json
import os
import sqlite3
from pathlib import Path


class DurabilityUnavailable(RuntimeError):
    """The record was not acknowledged; the caller must keep it in memory."""


class DurableHistory:
    def __init__(self, path, *, identity, max_bytes=64 * 1024 * 1024):
        if type(identity) is not str or not identity:
            raise ValueError("explicit durable history identity required")
        if type(max_bytes) is not int or max_bytes <= 0:
            raise ValueError("positive durable history byte budget required")
        self.path = Path(path).resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.max_bytes = max_bytes
        self._closed = False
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
            self._db = sqlite3.connect(self.path, timeout=10, isolation_level=None)
            self._db.execute("PRAGMA synchronous=FULL")
            with self._tx():
                self._db.execute("CREATE TABLE IF NOT EXISTS metadata(key TEXT PRIMARY KEY,value TEXT NOT NULL)")
                row = self._db.execute("SELECT value FROM metadata WHERE key='identity'").fetchone()
                if row and row[0] != identity:
                    raise ValueError("durable history identity mismatch")
                self._db.execute("INSERT OR IGNORE INTO metadata VALUES('identity',?)", (identity,))
                self._db.execute(
                    "CREATE TABLE IF NOT EXISTS records(ns TEXT NOT NULL,key TEXT NOT NULL,seq INTEGER NOT NULL,"
                    "value TEXT NOT NULL,PRIMARY KEY(ns,key))")
                self._db.execute("CREATE INDEX IF NOT EXISTS records_seq ON records(ns,seq)")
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

    def size_bytes(self):
        self._check()
        pages, size = (self._db.execute(f"PRAGMA {name}").fetchone()[0] for name in ("page_count", "page_size"))
        return pages * size

    def put(self, ns, key, value, *, aliases=()):
        """Commit one record and its aliases; return only after acknowledgement."""
        self.put_many([(ns, key, value, aliases)])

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
        try:
            with self._tx():
                for ns, key in delete:
                    self._db.execute("DELETE FROM records WHERE ns=? AND key=?", (ns, key))
                for ns, key, text, aliases in rows:
                    seq += 1
                    self._db.execute("INSERT OR REPLACE INTO records VALUES(?,?,?,?)", (ns, key, seq, text))
                    for alias_ns, alias in aliases:
                        self._db.execute("INSERT OR REPLACE INTO aliases VALUES(?,?,?)", (alias_ns, str(alias), key))
        except sqlite3.Error as error:
            reason = getattr(error, "sqlite_errorname", None) or type(error).__name__
            raise DurabilityUnavailable(reason) from None
        self._seq = seq

    def get(self, ns, key):
        self._check()
        row = self._db.execute("SELECT value FROM records WHERE ns=? AND key=?", (ns, str(key))).fetchone()
        return None if row is None else json.loads(row[0])

    def contains(self, ns, key):
        self._check()
        return self._db.execute("SELECT 1 FROM records WHERE ns=? AND key=?", (ns, str(key))).fetchone() is not None

    def resolve(self, ns, alias):
        self._check()
        row = self._db.execute("SELECT key FROM aliases WHERE ns=? AND alias=?", (ns, str(alias))).fetchone()
        return None if row is None else row[0]

    def count(self, ns):
        self._check()
        return self._db.execute("SELECT COUNT(*) FROM records WHERE ns=?", (ns,)).fetchone()[0]

    def items(self, ns):
        """Acknowledged records in acknowledgement order."""
        self._check()
        for key, text in self._db.execute("SELECT key,value FROM records WHERE ns=? ORDER BY seq", (ns,)).fetchall():
            yield key, json.loads(text)

    def seq_keys(self, ns):
        """Acknowledged keys in acknowledgement order without decoding payloads."""
        self._check()
        for key, seq in self._db.execute("SELECT key,seq FROM records WHERE ns=? ORDER BY seq", (ns,)):
            yield key, seq

    def delete(self, ns, keys, *, alias_namespaces=()):
        self._check()
        with self._tx():
            for key in keys:
                self._db.execute("DELETE FROM records WHERE ns=? AND key=?", (ns, str(key)))
                for alias_ns in alias_namespaces:
                    self._db.execute("DELETE FROM aliases WHERE ns=? AND key=?", (alias_ns, str(key)))

    def oldest(self, ns, limit):
        self._check()
        return [k for (k,) in self._db.execute("SELECT key FROM records WHERE ns=? ORDER BY seq LIMIT ?", (ns, limit))]

    def reset(self, namespaces):
        self._check()
        with self._tx():
            for ns in namespaces:
                self._db.execute("DELETE FROM records WHERE ns=?", (ns,))
                self._db.execute("DELETE FROM aliases WHERE ns=?", (ns,))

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
