"""Optional hot monitor indexes with acknowledged spill to record-bound snapshots.

Facts are written only through the recorder. The spill index stores record_id plus the
exact dedupe snapshot that was admitted with that record, so callbacks never scan segments.
"""
from __future__ import annotations

import json
import marshal
import math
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
        self._cold_keys = set()
        self._hydrated = False
        self.error = None
        self._store = None
        self._identity = (
            f"monitor-index:{settings.source}:{settings.strategy_id}:{settings.account_id}:{namespace}"
        )
        self._index_path = Path(settings.state_dir) / f"monitor-index-{namespace}.sqlite"

    def _open_store(self):
        if self._store is None:
            from tradelearn_runtime.durable_history import DurableHistory

            self._store = DurableHistory(str(self._index_path), identity=self._identity, max_bytes=self.max_bytes)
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
        store = self._open_store()
        self._cold_keys = {key for key, _ in store.seq_keys(self.namespace)}

    def acknowledge(self, key, record_id, *, accepted=None):
        if type(record_id) is not str or not record_id:
            raise ValueError("durable monitor index requires record_id")
        if key not in self._hot:
            return
        blob, _ = self._hot[key]
        self._hot[key] = (blob, (record_id, accepted))

    def maybe_spill(self, durable=None):
        if self.error is not None:
            return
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
            self._open_store().put_many(records)
        except DurabilityUnavailable as error:
            self.error = str(error)
            import logging

            logging.getLogger(__name__).warning(
                "Monitor history index spill unavailable (%s); retaining in memory; index=%s",
                self.error, self.namespace,
            )
            return
        for key, _, _ in chosen:
            self._hot.pop(key, None)
            self._cold_keys.add(key)

    def _cold(self, key):
        if key not in self._cold_keys:
            raise KeyError(key)
        row = self._open_store().get(self.namespace, key)
        if row is None or "fields" not in row:
            raise IndexEntryMissing(f"monitor index missing snapshot for {key!r}")
        return dict(row["fields"])

    def __getitem__(self, key):
        if key in self._hot:
            return marshal.loads(zlib.decompress(self._hot[key][0]))
        self._hydrate_cold_keys()
        return self._cold(key)

    def __setitem__(self, key, value):
        blob = zlib.compress(marshal.dumps(value), 1)
        self._hydrate_cold_keys()
        # The hot value shadows the last acknowledged snapshot until its own
        # durable write commits. A restart can still find the previous snapshot.
        self._cold_keys.discard(key)
        self._hot[key] = (blob, None)
        self._hot.move_to_end(key)

    def __delitem__(self, key):
        if key in self._hot:
            if self._store is not None and self._store.contains(self.namespace, key):
                self._store.delete(self.namespace, [key])
            del self._hot[key]
            return
        self._hydrate_cold_keys()
        if key not in self._cold_keys:
            raise KeyError(key)
        self._open_store().delete(self.namespace, [key])
        self._cold_keys.discard(key)

    def __contains__(self, key):
        if key in self._hot:
            return True
        if self._index_path.is_file():
            self._hydrate_cold_keys()
            return key in self._cold_keys
        return False

    def get(self, key, default=None):
        try:
            return self[key]
        except KeyError:
            return default
        except IndexEntryMissing:
            raise

    def __iter__(self):
        self._hydrate_cold_keys()
        yield from self._hot
        for key in sorted(self._cold_keys):
            if key not in self._hot:
                yield key

    def __len__(self):
        self._hydrate_cold_keys()
        return len(self._hot) + len(self._cold_keys)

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
