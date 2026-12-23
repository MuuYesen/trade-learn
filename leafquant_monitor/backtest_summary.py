"""Backtest summary: one sealed log file per run (``run_start`` + at most 366 daily ``session_close`` + ``lifecycle closed``).

Written only when called explicitly; nothing is uploaded unless a sender is attached to the state directory by the
caller. The file goes through the existing recorder and sealed-file chain (anchor ``source_schema`` =
``backtest-summary.v1``, every chunk ``archive_only``), never per-trade rows. Layout and limits:
``run_start`` (run_type/history_start/history_end/bar_interval_ns), one ``session_close`` per trading day
(``account={equity, ccy}``, ``pnl={net_pnl}``), a final ``lifecycle`` ``closed`` with ``reason='completed'``; no timed
``run_start`` rewrite; the whole file must fit one chunk (<= 256 KiB).
"""
from __future__ import annotations

import json
from datetime import date
from decimal import Decimal, InvalidOperation
from pathlib import Path

MAX_DAYS = 366
MAX_FILE_BYTES = 256 * 1024
_EPOCH_NS = 1_600_000_000_000_000_000
_NEVER = 10**12  # run_start rewrite thresholds that cannot be reached by one summary


def _decimal_text(value, where):
    try:
        number = Decimal(str(value))
    except (InvalidOperation, ValueError) as error:
        raise ValueError(f"{where} must be a decimal number") from error
    if not number.is_finite():
        raise ValueError(f"{where} must be finite")
    return format(number, "f")


def _check_rows(rows, history_start, history_end):
    start, end = date.fromisoformat(history_start), date.fromisoformat(history_end)
    if not start <= end or (end - start).days + 1 > MAX_DAYS:
        raise ValueError("history_start..history_end must be ordered and at most 366 days")
    if not 1 <= len(rows) <= MAX_DAYS:
        raise ValueError("1..366 daily rows required")
    seen, out = set(), []
    for row in rows:
        day = date.fromisoformat(row["trade_date"])
        if not start <= day <= end or row["trade_date"] in seen:
            raise ValueError("trade_date outside the history or repeated")
        seen.add(row["trade_date"])
        close_ts_ns = row["close_ts_ns"]
        if type(close_ts_ns) is not int or close_ts_ns < _EPOCH_NS:
            raise ValueError("close_ts_ns must be native UTC nanoseconds")
        out.append((row["trade_date"], close_ts_ns, _decimal_text(row["net_pnl"], "net_pnl"),
                    _decimal_text(row["equity"], "equity")))
    out.sort(key=lambda item: item[0])
    if any(a[1] >= b[1] for a, b in zip(out, out[1:])):
        raise ValueError("close_ts_ns must increase with trade_date")
    return out


def write(rows, state_dir, *, calendar, ccy, history_start, history_end, bar_interval_ns, source, strategy_id,
          account_id, recorder=None):
    """Write the summary of one finished backtest into ``state_dir``/segments and seal it; returns a small receipt.

    ``rows``: dicts ``trade_date`` (YYYY-MM-DD), ``close_ts_ns`` (native close time), ``net_pnl`` and ``equity``
    (decimal numbers/strings). Raises ValueError for anything out of contract before a byte is written.
    """
    import tradelearn
    from tradelearn.core.observation_clock import CLOCK_DOMAIN

    from .log.declared import check_registry_fields
    from .log.writer import LogWriter

    days = _check_rows(rows, history_start, history_end)
    try:
        import nautilus_trader
        nautilus = nautilus_trader.__version__
    except ImportError:
        nautilus = "unknown"
    identity = dict(source=source, strategy_id=strategy_id, account_id=account_id, trade_learn=tradelearn.__version__,
                    nautilus=nautilus, clock_domain=CLOCK_DOMAIN, calendar=calendar, run_type="backtest",
                    history_start=history_start, history_end=history_end, bar_interval_ns=bar_interval_ns)
    if not isinstance(calendar, str) or not calendar or not isinstance(ccy, str) or not ccy:
        raise ValueError("calendar (exchange calendar id) and ccy are required")
    check_registry_fields(identity)
    if recorder is None:
        from tradelearn._rust import Recorder
        recorder = Recorder(str(Path(state_dir) / "segments"), 1024, MAX_FILE_BYTES, 64 * 1024 * 1024,
                            archive_window_seconds=300, source_schema="backtest-summary.v1")
    run_id = json.loads(recorder.status())["run_id"]
    lines = []

    def collect(line):
        lines.append(line.decode() if isinstance(line, bytes) else line)
        return True

    writer = LogWriter(run_id, identity, collect, rewrite_seconds=_NEVER, rewrite_records=_NEVER)
    for trade_date, close_ts_ns, net_pnl, equity in days:
        writer.emit("session_close", dict(calendar=calendar, close_ts_ns=close_ts_ns, trade_date=trade_date,
                                           account=dict(equity=equity, ccy=ccy), pnl=dict(net_pnl=net_pnl)),
                    obs=close_ts_ns)
    writer.emit("lifecycle", dict(phase="closed", reason="completed"), obs=days[-1][1])
    total = sum(len(line.encode()) + 1 for line in lines)
    if total > MAX_FILE_BYTES:
        raise ValueError(f"summary of {total} bytes exceeds the {MAX_FILE_BYTES} byte single-chunk limit")
    for line in lines:
        if not recorder.append(line):
            raise RuntimeError("summary record was not accepted by the recorder")
    closed = json.loads(recorder.close())
    if closed.get("error"):
        raise RuntimeError(f"summary was not durably written: {closed['error']}")
    return dict(run=run_id, days=len(days), records=len(lines), bytes=total)
