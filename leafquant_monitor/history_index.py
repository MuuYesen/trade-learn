"""Optional hot monitor indexes with acknowledged spill to record-bound snapshots.

Facts are written only through the recorder. The spill index stores record_id plus the
exact dedupe snapshot that was admitted with that record, so callbacks never scan segments.
"""
from __future__ import annotations

import json
import marshal
import math
import time
import zlib
from collections import OrderedDict
from collections.abc import MutableMapping
from itertools import islice
from pathlib import Path


class IndexEntryMissing(RuntimeError):
    """A cold index key exists but its durable snapshot cannot be read."""


def _json_ready(value):
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(k): _json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    raise TypeError(f"index snapshot cannot serialize {type(value).__name__}")


class BoundedPackedHistory(MutableMapping):
    def __init__(self, settings, *, namespace, hot_limit, batch, max_bytes):
        if type(hot_limit) is not int or hot_limit < 1 or type(batch) is not int or batch < 1:
            raise ValueError("positive hot limit and spill batch required")
        self.settings = settings
        self.namespace = namespace
        self.hot_limit = hot_limit
        self.batch = batch
        self.max_bytes = max_bytes
        self._hot = OrderedDict()
        # Cold keys live only in the durable store. Memory holds an integer count
        # and the (hot-bounded) set of hot keys whose older snapshot is still cold.
        self._cold_count = 0
        self._shadow = set()
        self._hydrated = False
        self.error = None
        self._store = None
        self._identity = (
            f"monitor-index:{settings.source}:{settings.strategy_id}:{settings.account_id}:{namespace}"
        )
        self._index_path = Path(settings.state_dir) / f"monitor-index-{namespace}.sqlite"
        self._retention_ns = int(getattr(settings, "history_retention_seconds", 0) or 0) * 1_000_000_000
        self._next_sweep = 0.0

    LEGACY_GRACE_NS = 7 * 86_400 * 1_000_000_000

    def _legacy_written_ns(self):
        """Identities written before expiry existed have no write time: let them retire within a week of the
        upgrade instead of keeping a second full window of them."""
        if not self._retention_ns:
            return None
        return time.time_ns() - max(self._retention_ns - self.LEGACY_GRACE_NS, 0)

    def _open_store(self):
        if self._store is None:
            from tradelearn_runtime.durable_history import DurableHistory

            self._store = DurableHistory(str(self._index_path), identity=self._identity, max_bytes=self.max_bytes,
                                         legacy_written_ns=self._legacy_written_ns())
        return self._store

    def close(self):
        store = self._store
        if store is not None:
            store.close()
            self._store = None

    def _hydrate_cold_keys(self):
        if self._hydrated:
            return
        self._hydrated = True
        if not self._index_path.is_file():
            return
        self._cold_count = self._open_store().count(self.namespace)

    def _in_store(self, key):
        if self._store is None and not self._index_path.is_file():
            return False
        return self._open_store().contains(self.namespace, key)

    def acknowledge(self, key, record_id, *, accepted=None):
        if type(record_id) is not str or not record_id:
            raise ValueError("durable monitor index requires record_id")
        if key not in self._hot:
            return
        blob, _ = self._hot[key]
        self._hot[key] = (blob, (record_id, accepted))

    SWEEP_INTERVAL_S = 60.0
    SWEEP_BATCH = 1000

    def expire(self, now_ns=None):
        """Drop cold identities older than the retention window and give the pages back.

        The window equals the raw-log retention, so an expired identity can no longer be replayed from any
        durable source; the index stays a sliding window instead of growing for the life of the strategy.
        """
        if not self._retention_ns or (self._store is None and not self._index_path.is_file()):
            return 0
        self._hydrate_cold_keys()
        cutoff = (time.time_ns() if now_ns is None else now_ns) - self._retention_ns
        store = self._open_store()
        removed = 0
        while True:
            keys = store.expire(self.namespace, cutoff, limit=self.SWEEP_BATCH)
            removed += len(keys)
            for key in keys:
                self._shadow.discard(key)
            self._cold_count -= len(keys)
            if len(keys) < self.SWEEP_BATCH:
                break
        if removed:
            store.reclaim()
        return removed

    def _sweep_due(self):
        if not self._retention_ns:
            return False
        now = time.monotonic()
        if now < self._next_sweep:
            return False
        self._next_sweep = now + self.SWEEP_INTERVAL_S
        return True

    def maybe_spill(self, durable=None):
        if self._sweep_due():
            self.expire()
        excess = len(self._hot) - self.hot_limit
        if excess < self.batch:
            return
        watermark = durable() if durable is not None else -1
        pending = ((key, blob, proof[0]) for key, (blob, proof) in self._hot.items()
                   if proof is not None and (proof[1] is None or proof[1] <= watermark))
        chosen = list(islice(pending, excess))
        if len(chosen) < self.batch:
            return
        records = []
        for key, blob, record_id in chosen:
            value = marshal.loads(zlib.decompress(blob))
            records.append((self.namespace, key, dict(record_id=record_id, fields=_json_ready(value)), ()))
        from tradelearn_runtime.durable_history import DurabilityUnavailable

        try:
            try:
                self._open_store().put_many(records)
            except DurabilityUnavailable:
                if len(records) <= self.batch:
                    raise
                # A large backlog may exceed the budget as a whole; drain it one batch at a time.
                chosen, records = chosen[:self.batch], records[:self.batch]
                self._open_store().put_many(records)
        except DurabilityUnavailable as error:
            if self.error is None:
                import logging

                logging.getLogger(__name__).warning(
                    "HISTORY_INDEX_SPILL_DEGRADED (%s); retaining in memory; index=%s",
                    error, self.namespace,
                )
            self.error = str(error)
            return
        self.error = None
        for key, _, _ in chosen:
            self._hot.pop(key, None)
            if key in self._shadow:
                self._shadow.discard(key)
            else:
                self._cold_count += 1

    def _cold(self, key):
        if self._store is None and not self._index_path.is_file():
            raise KeyError(key)
        row = self._open_store().get(self.namespace, key)
        if row is None:
            raise KeyError(key)
        if "fields" not in row:
            raise IndexEntryMissing(f"monitor index missing snapshot for {key!r}")
        return dict(row["fields"])

    def __getitem__(self, key):
        if key in self._hot:
            return marshal.loads(zlib.decompress(self._hot[key][0]))
        return self._cold(key)

    def __setitem__(self, key, value):
        blob = zlib.compress(marshal.dumps(value), 1)
        self._hydrate_cold_keys()
        # The hot value shadows the last acknowledged snapshot until its own
        # durable write commits. A restart can still find the previous snapshot.
        if key not in self._hot and self._in_store(key):
            self._shadow.add(key)
        self._hot[key] = (blob, None)
        self._hot.move_to_end(key)

    def __delitem__(self, key):
        self._hydrate_cold_keys()
        cold = self._in_store(key)
        if key not in self._hot and not cold:
            raise KeyError(key)
        if cold:
            self._open_store().delete(self.namespace, [key])
            self._cold_count -= 1
        self._shadow.discard(key)
        self._hot.pop(key, None)

    def __contains__(self, key):
        return key in self._hot or self._in_store(key)

    def get(self, key, default=None):
        try:
            return self[key]
        except KeyError:
            return default

    def __iter__(self):
        self._hydrate_cold_keys()
        yield from list(self._hot)
        if self._store is not None or self._index_path.is_file():
            # Streamed in acknowledgement order, one page of keys at a time.
            for key, _ in self._open_store().seq_keys(self.namespace):
                if key not in self._hot:
                    yield key

    def __len__(self):
        self._hydrate_cold_keys()
        return len(self._hot) + self._cold_count - len(self._shadow)

    def move_to_end(self, key):
        if key in self._hot:
            self._hot.move_to_end(key)


def make_packed_history(settings, namespace):
    """Plain packed history unless history_hot_limit is explicitly positive."""
    from .logger import _PackedHistory

    if settings.history_hot_limit <= 0:
        return _PackedHistory()
    return BoundedPackedHistory(
        settings,
        namespace=namespace,
        hot_limit=settings.history_hot_limit,
        batch=settings.history_spill_batch,
        max_bytes=settings.history_index_max_bytes,
    )
