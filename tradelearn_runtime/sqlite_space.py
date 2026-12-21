"""Give deleted SQLite pages back to the filesystem.

SQLite never shrinks a file by itself: rows removed by a retention sweep only join the free list, so a
state database keeps its high-water size forever. ``reclaim`` returns that space once enough of the file is
free. A database created without ``auto_vacuum`` is converted by one ``VACUUM`` the first time it has a
worthwhile amount of free space; afterwards every sweep releases pages incrementally and cheaply.
"""
from __future__ import annotations

INCREMENTAL = 2
MIN_FREE_BYTES = 8 * 1024 * 1024
MIN_FREE_RATIO = 0.2
STEP_PAGES = 4096


def _pragma(db, name):
    return db.execute(f"PRAGMA {name}").fetchone()[0]


def free_bytes(db):
    return _pragma(db, "freelist_count") * _pragma(db, "page_size")


def reclaim(db, *, min_free_bytes=MIN_FREE_BYTES, min_free_ratio=MIN_FREE_RATIO, step_pages=STEP_PAGES):
    """Release free pages; return the number of bytes returned to the filesystem (0 when nothing was worth doing).

    The connection must not be inside a transaction. Failures are not raised: space reclamation is
    housekeeping and must never take the owning writer down.
    """
    try:
        if db.in_transaction:
            return 0
        page_size = _pragma(db, "page_size")
        free = _pragma(db, "freelist_count")
        total = _pragma(db, "page_count")
        if free * page_size < min_free_bytes or free < total * min_free_ratio:
            return 0
        if _pragma(db, "auto_vacuum") != INCREMENTAL:
            db.execute(f"PRAGMA auto_vacuum={INCREMENTAL}")
            db.execute("VACUUM")
            return (free - _pragma(db, "freelist_count")) * page_size
        released = 0
        while _pragma(db, "freelist_count") > 0:
            before = _pragma(db, "freelist_count")
            db.execute(f"PRAGMA incremental_vacuum({step_pages})").fetchall()
            after = _pragma(db, "freelist_count")
            released += (before - after) * page_size
            if after >= before:
                break
        return released
    except Exception:  # Space reclamation is housekeeping; count it and keep the database as it was.
        from leafquant_monitor._diagnostics import PROCESS
        PROCESS.report('sqlite_space_reclaim_failed')
        return 0
