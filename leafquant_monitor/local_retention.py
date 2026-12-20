"""Local-only log retention: logging must never stop a strategy, so a full local budget rolls instead of failing.

Without a sender nobody confirms receipt, so the oldest *sealed* segments are the only thing that can be dropped
(their restart facts are preserved into the recovery index first). With a sender, unconfirmed segments are never
deleted by this module; it only warns once (the receipt semantics of the sender stay as they are).
"""
from __future__ import annotations

import logging
import os
from pathlib import Path

HIGH = 0.85   # start rolling above this share of the byte budget
LOW = 0.70    # and roll down to this share
HARD = 0.95   # while sending is pending (binding being retried) rolling waits until this share
_LOG = logging.getLogger(__name__)


def _stem(name):
    return name.split('.', 1)[0]


def usage(directory):
    return sum(entry.stat().st_size for entry in os.scandir(directory) if entry.is_file())


def sealed_stems(directory):
    """Segment stems that are complete: a ``.log`` with neither an open ``.window`` marker nor a ``.pending`` file."""
    names = [entry.name for entry in os.scandir(directory) if entry.is_file()]
    open_stems = {_stem(n) for n in names if n.endswith(('.window', '.pending'))}
    logs = [n for n in names if n.endswith('.log') and _stem(n) not in open_stems]
    return sorted((_stem(n) for n in logs), key=lambda s: (os.stat(Path(directory) / f'{s}.log').st_mtime, s))


def prune_oldest_sealed(directory, budget_bytes, *, preserve=None, high=HIGH):
    """Delete the oldest sealed segments (all files of the stem) until usage is under ``LOW`` of the budget.
    Returns ``(segments_removed, bytes_freed)``; does nothing below ``high`` (``HIGH`` unless the caller defers)."""
    directory = Path(directory)
    total = usage(directory)
    if total < high * budget_bytes:
        return 0, 0
    removed = freed = 0
    for stem in sealed_stems(directory):
        if total < LOW * budget_bytes:
            break
        files = [entry for entry in os.scandir(directory) if entry.is_file() and _stem(entry.name) == stem]
        if preserve is not None:
            try:
                preserve(directory / f'{stem}.log')
            except Exception as error:  # restart facts of a rolled-away segment are best effort in local mode
                _LOG.warning('local log roll: restart facts of %s were not preserved (%s)', stem, type(error).__name__)
        size = sum(f.stat().st_size for f in files)
        for f in files:
            try:
                os.unlink(f.path)
            except FileNotFoundError:
                pass
        total -= size
        freed += size
        removed += 1
    return removed, freed
