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
import re
from datetime import date
from decimal import Decimal, InvalidOperation
from pathlib import Path

MAX_DAYS = 366
MAX_RECORDS = MAX_DAYS + 2
MAX_FILE_BYTES = 256 * 1024
_MONEY = re.compile(r"-?[0-9]+(?:\.[0-9]+)?")
_CURRENCY = re.compile(r"[A-Z][A-Z0-9]{2,11}")
_RUN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}")
_EPOCH_NS = 1_600_000_000_000_000_000
_NEVER = 10**12  # run_start rewrite thresholds that cannot be reached by one summary


class InvalidBacktestSummary(ValueError):
    """A stable rejection reason (``args[0]``) without customer payload data."""


def _day(value):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value):
        raise InvalidBacktestSummary("backtest_invalid_historical_date")
    try:
        return date.fromisoformat(value)
    except ValueError:
        raise InvalidBacktestSummary("backtest_invalid_historical_date") from None


def _money(value):
    if not isinstance(value, str) or len(value) > 40 or not _MONEY.fullmatch(value):
        raise InvalidBacktestSummary("backtest_invalid_day_amount")
    return value


def read_summary(content):
    """The one whole-file validator of a backtest summary (``content``: the file's bytes). Lines go through the one
    ``Decoder``; the file must be exactly one ``run_start`` (run_type=backtest), one ``session_close`` for **every**
    trading day of the calendar inside ``history_start..history_end`` with the calendar's own close time, and a final
    ``lifecycle`` closed/completed; at most 366 days / 368 records / 256 KiB. Returns the facts of the file, including
    the declared ``source``/``strategy_id``/``account_id`` (the platform compares them with its trusted binding).
    Raises ``InvalidBacktestSummary`` with a stable reason."""
    from .log import Decoder, InvalidRecord

    if len(content) > MAX_FILE_BYTES or not content.endswith(b"\n"):
        raise InvalidBacktestSummary("backtest_invalid_file_size_or_end")
    lines = content.splitlines()
    if len(lines) > MAX_RECORDS:
        raise InvalidBacktestSummary("backtest_historical_window_too_long")
    if len(lines) < 3:
        raise InvalidBacktestSummary("backtest_incomplete_file")
    decoder = Decoder()
    try:
        records = [decoder.feed(line) for line in lines]
        if None in records:  # a retired kind has no place in a summary
            raise InvalidRecord("retired kind")
    except (InvalidRecord, UnicodeError, ValueError, RecursionError):
        raise InvalidBacktestSummary("backtest_invalid_record") from None
    if any(row.seq != seq for seq, row in enumerate(records, 1)):
        raise InvalidBacktestSummary("backtest_invalid_record")
    run_id = records[0].run
    if not _RUN_ID.fullmatch(run_id) or any(row.run != run_id for row in records):
        raise InvalidBacktestSummary("backtest_run_identity_conflict")
    header, end = records[0], records[-1]
    label = header.payload
    if header.kind != "run_start" or label.get("run_type") != "backtest":
        raise InvalidBacktestSummary("backtest_missing_run_start")
    first, last = _day(label.get("history_start")), _day(label.get("history_end"))
    if last < first:
        raise InvalidBacktestSummary("backtest_invalid_historical_date")
    if (last - first).days >= MAX_DAYS:
        raise InvalidBacktestSummary("backtest_historical_window_too_long")
    interval = label.get("bar_interval_ns")
    if type(interval) is not int or not 0 < interval < 2**63:
        raise InvalidBacktestSummary("backtest_invalid_bar_interval")
    if end.kind != "lifecycle" or end.payload != {"phase": "closed", "reason": "completed"}:
        raise InvalidBacktestSummary("backtest_not_completed")
    days, currency, calendar, previous_day, previous_close = {}, None, None, None, 0
    for record in records[1:-1]:
        if record.kind != "session_close":
            raise InvalidBacktestSummary("backtest_unexpected_record")
        block = record.payload
        if set(block) != {"calendar", "close_ts_ns", "trade_date", "pnl", "account"}:
            raise InvalidBacktestSummary("backtest_invalid_session_close")
        trade_day = _day(block["trade_date"])
        if not first <= trade_day <= last or (previous_day is not None and trade_day <= previous_day):
            raise InvalidBacktestSummary("backtest_unordered_or_outside_day")
        close = block["close_ts_ns"]
        if type(close) is not int or not previous_close < close < 2**63:
            raise InvalidBacktestSummary("backtest_invalid_session_close")
        account, pnl = block["account"], block["pnl"]
        if (not isinstance(account, dict) or set(account) != {"ccy", "equity"}
                or not isinstance(pnl, dict) or set(pnl) != {"net_pnl"}):
            raise InvalidBacktestSummary("backtest_invalid_session_close")
        unit, system = account["ccy"], block["calendar"]
        if (not isinstance(unit, str) or not _CURRENCY.fullmatch(unit)
                or not isinstance(system, str) or not 0 < len(system) <= 64 or system != label.get("calendar")
                or (currency is not None and (unit != currency or system != calendar))):
            raise InvalidBacktestSummary("backtest_currency_or_calendar_conflict")
        currency, calendar = unit, system
        previous_day, previous_close = trade_day, close
        days[trade_day.strftime("%Y%m%d")] = dict(net_pnl=_money(pnl["net_pnl"]), equity=_money(account["equity"]),
                                                  close_ts_ns=close)
    try:
        import exchange_calendars
        schedule = exchange_calendars.get_calendar(calendar)
        expected = {session.strftime("%Y%m%d"): schedule.session_close(session).value
                    for session in schedule.sessions_in_range(first.isoformat(), last.isoformat())}
    except Exception:  # unknown calendar id or a range outside the calendar's bounds
        raise InvalidBacktestSummary("backtest_invalid_calendar_window") from None
    if set(days) != set(expected) or any(days[day]["close_ts_ns"] != stamp for day, stamp in expected.items()):
        raise InvalidBacktestSummary("backtest_incomplete_or_invalid_session_closes")
    return dict(run_id=header.run, source=label.get("source"), strategy_id=label.get("strategy_id"),
                account_id=label.get("account_id"), history_start=first.isoformat(), history_end=last.isoformat(),
                bar_interval_ns=interval, days=days, calendar=calendar, currency=currency)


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
    read_summary(("\n".join(lines) + "\n").encode())  # the one validator: a file the platform would reject is never written
    for line in lines:
        if not recorder.append(line):
            raise RuntimeError("summary record was not accepted by the recorder")
    closed = json.loads(recorder.close())
    if closed.get("error"):
        raise RuntimeError(f"summary was not durably written: {closed['error']}")
    return dict(run=run_id, days=len(days), records=len(lines), bytes=total)
