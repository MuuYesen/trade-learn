"""Bounded local degradation diagnostics for the optional log pipeline."""

from collections import Counter
import logging
from threading import Lock


class LogDiagnostics:
    def __init__(self):
        self._counts = Counter()
        self._lock = Lock()

    def report(self, reason):
        with self._lock:
            self._counts[reason] += 1
            first = self._counts[reason] == 1
        if first:
            try:
                logging.getLogger(__name__).warning('TradeLearn log degraded reason=%s', reason)
            except Exception:  # silent-except: Logging handlers cannot disrupt trading; the local counter was retained.
                return

    def counts(self):
        with self._lock:
            return dict(self._counts)


# Process-wide counter for degradations raised outside a logger/sender instance.
PROCESS = LogDiagnostics()
