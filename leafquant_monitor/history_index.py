"""Hot monitor indexes with spill to durable record_id pointers (facts stay in segments)."""
from __future__ import annotations

import json
import marshal
import sqlite3
import zlib
from collections import OrderedDict
from collections.abc import MutableMapping
from pathlib import Path


def load_fact_by_record_id(state_dir, record_id):
    """Resolve one durable fact from segments, then compact recovery.sqlite."""
    from .codec import decode_fact

    segments = Path(state_dir) / "segments"
    if segments.is_dir():
        for path in sorted(segments.glob("*.log")):
            with path.open("rb") as stream:
                for raw in stream:
                    if not raw.endswith(b"\n"):
                        continue
                    if len(raw) > 96 * 1024:
                        raise ValueError("corrupt durable segment line")
                    fact = decode_fact(json.loads(raw))
                    if fact.get("record_id") == record_id:
                        return fact
    recovery = Path(state_dir) / "recovery.sqlite"
    if recovery.is_file():
        db = sqlite3.connect(recovery)
        try:
            row = db.execute("SELECT body FROM facts WHERE record_id=?", (record_id,)).fetchone()
        finally:
            db.close()
        if row is not None:
            from .recovery import RecoveryIndex

            return RecoveryIndex._unpack(json.loads(row[0]))
    raise KeyError(record_id)


def order_reference_from_fact(fact):
    fields = fact["fields"]
    reference = fields["reference"]
    return dict(
        reference,
        reference_id=fields["reference_id"],
        reference_revision=fields["reference_revision"],
        origin_run_id=fields["origin_run_id"],
    )


def fill_event_from_fact(fact):
    return dict(fact["fields"])


class BoundedPackedHistory(MutableMapping):
    """Packed hot rows plus acknowledged spill to record_id index; values reload from segments."""

    def __init__(self, settings, *, namespace, hot_limit, batch, max_bytes, unpack_fact):
        if type(hot_limit) is not int or hot_limit < 1 or type(batch) is not int or batch < 1:
            raise ValueError("positive hot limit and spill batch required")
        self.settings = settings
        self.namespace = namespace
        self.hot_limit = hot_limit
        self.batch = batch
        self.max_bytes = max_bytes
        self._unpack = unpack_fact
        self._hot = OrderedDict()
        self.error = None
        self._store = None
        self._identity = (
            f"monitor-index:{settings.source}:{settings.strategy_id}:{settings.account_id}:{namespace}"
        )

    def _open_store(self):
        if self._store is None:
            from tradelearn_runtime.durable_history import DurableHistory

            path = Path(self.settings.state_dir) / f"monitor-index-{self.namespace}.sqlite"
            self._store = DurableHistory(str(path), identity=self._identity, max_bytes=self.max_bytes)
        return self._store

    def acknowledge(self, key, record_id):
        if type(record_id) is not str or not record_id:
            raise ValueError("durable monitor index requires record_id")
        if key not in self._hot:
            return
        blob, _ = self._hot[key]
        self._hot[key] = (blob, record_id)

    def maybe_spill(self):
        if self.error is not None:
            return
        excess = len(self._hot) - self.hot_limit
        if excess < self.batch:
            return
        pending = [(key, record_id) for key, (_, record_id) in self._hot.items() if record_id]
        if len(pending) < self.batch:
            return
        chosen = pending[:excess]
        records = [(self.namespace, key, dict(record_id=record_id), ()) for key, record_id in chosen]
        from tradelearn_runtime.durable_history import DurabilityUnavailable

        try:
            self._open_store().put_many(records)
        except DurabilityUnavailable as error:
            self.error = str(error)
            import logging

            logging.getLogger(__name__).warning(
                "Monitor history index spill unavailable (%s); retaining in memory", self.error)
            return
        for key, _ in chosen:
            self._hot.pop(key, None)

    def _cold(self, key):
        store = self._open_store()
        row = store.get(self.namespace, key)
        if row is None:
            raise KeyError(key)
        fact = load_fact_by_record_id(self.settings.state_dir, row["record_id"])
        return self._unpack(fact)

    def __getitem__(self, key):
        if key in self._hot:
            return marshal.loads(zlib.decompress(self._hot[key][0]))
        return self._cold(key)

    def __setitem__(self, key, value):
        self._hot[key] = (zlib.compress(marshal.dumps(value), 1), None)
        self._hot.move_to_end(key)
        if self._store is not None and self._store.contains(self.namespace, key):
            self._store.delete(self.namespace, [key])
        self.maybe_spill()

    def __delitem__(self, key):
        if key in self._hot:
            del self._hot[key]
            return
        if self._store is None or not self._store.contains(self.namespace, key):
            raise KeyError(key)
        self._store.delete(self.namespace, [key])

    def __contains__(self, key):
        return key in self._hot or (self._store is not None and self._store.contains(self.namespace, key))

    def get(self, key, default=None):
        try:
            return self[key]
        except KeyError:
            return default

    def __iter__(self):
        store = self._store
        if store is None:
            yield from self._hot
            return
        for key in self._hot:
            yield key
        for key, _ in store.seq_keys(self.namespace):
            if key not in self._hot:
                yield key

    def __len__(self):
        store = self._store
        spilled = 0 if store is None else sum(
            1 for key, _ in store.seq_keys(self.namespace) if key not in self._hot)
        return len(self._hot) + spilled

    def move_to_end(self, key):
        if key in self._hot:
            self._hot.move_to_end(key)

    def popitem(self, last=True):
        if self._hot:
            key, (blob, _) = self._hot.popitem(last=last)
            return key, marshal.loads(zlib.decompress(blob))
        raise KeyError("pop from empty history")