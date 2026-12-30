"""Account and period figures shared by every consumer: rates, leverage, turnover, drawdown
episodes, monthly returns and holding concentration.

Standard library only. ``Decimal`` inputs give ``Decimal`` results and floats stay floats. A
figure whose inputs are unknown or whose denominator is not positive is ``None``, never zero.
"""

from datetime import date, datetime


def rate_bps(amount, notional):
    """Fee, rebate or cost amount over traded notional in basis points."""
    if amount is None or notional is None:
        return None
    try:
        return amount * 10000 / notional if notional > 0 else None
    except (TypeError, ArithmeticError):
        return None


def gross_leverage(exposure, equity):
    """Gross exposure over equity; a negative exposure or a non-positive equity is unknown."""
    if exposure is None or equity is None:
        return None
    try:
        return exposure / equity if equity > 0 and exposure >= 0 else None
    except (TypeError, ArithmeticError):
        return None


def traded_notional_ratio(amount, equity):
    """Traded notional (both sides) over equity."""
    if amount is None or equity is None:
        return None
    try:
        return amount / equity if equity > 0 else None
    except (TypeError, ArithmeticError):
        return None


def one_way_turnover(amount, equity):
    """One-way turnover: half the traded notional over equity."""
    if amount is None:
        return None
    try:
        return traded_notional_ratio(amount / 2, equity)
    except (TypeError, ArithmeticError):
        return None


def _day(stamp):
    """Calendar day of a ``YYYY-MM-DD...`` string, date or datetime; ``None`` for other labels."""
    if isinstance(stamp, str):
        return date.fromisoformat(stamp[:10])
    if isinstance(stamp, datetime):
        return stamp.date()
    return stamp if isinstance(stamp, date) else None


def _days_between(first, last):
    first, last = _day(first), _day(last)
    return None if first is None or last is None else (last - first).days


def drawdown_episodes(dates, drawdowns, top=None):
    """Drawdown episodes of a series of drawdowns (``<= 0``, zero at a high), deepest first.

    Each is ``{start, trough, recovered, depth, duration_days, recovery_days}``: ``start`` is the
    high before the fall, ``recovered`` the first day back at it (``None`` while still below).
    Days are calendar days (``None`` for labels that are not dates); an unrecovered episode lasts
    to the last day with a value. Days
    whose drawdown is ``None`` are skipped. Dates are returned as given. Episodes of equal depth
    keep their order in time; ``top`` keeps only that many.
    """
    episodes, peak, current, last = [], None, None, None
    for stamp, value in zip(dates, drawdowns, strict=True):
        if value is None:
            continue
        last = stamp
        if value >= 0:
            if current:
                current["recovered"] = stamp
                episodes.append(current)
                current = None
            peak = stamp
        elif current is None:
            current = dict(start=stamp if peak is None else peak, trough=stamp, depth=value)
        elif value < current["depth"]:
            current.update(trough=stamp, depth=value)
    if current:
        current["recovered"] = None
        episodes.append(current)
    rows = []
    for episode in episodes:
        recovered = episode["recovered"]
        stop = last if recovered is None else recovered
        rows.append(
            dict(
                start=episode["start"],
                trough=episode["trough"],
                recovered=recovered,
                depth=episode["depth"],
                duration_days=_days_between(episode["start"], stop),
                recovery_days=None
                if recovered is None
                else _days_between(episode["trough"], recovered),
            )
        )
    rows.sort(key=lambda row: row["depth"])
    return rows if top is None else rows[:top]


def monthly_returns(dates, returns):
    """Compounded returns by calendar month: ``[{year, months, total}]``, one row per year.

    ``months`` has twelve entries. ``None`` returns are skipped; a month without any return is
    ``None``. ``total`` compounds the year's days. Dates as in :func:`drawdown_episodes`.
    """
    nav = {}
    for stamp, value in zip(dates, returns, strict=True):
        if value is None:
            continue
        day = _day(stamp)
        key = (day.year, day.month)
        nav[key] = nav.get(key, 1.0) * (1 + value)
    rows = []
    for year in sorted({year for year, _ in nav}):
        total = 1.0
        for month in range(1, 13):
            total *= nav.get((year, month), 1.0)
        months = [
            nav[(year, month)] - 1 if (year, month) in nav else None for month in range(1, 13)
        ]
        rows.append(dict(year=year, months=months, total=total - 1))
    return rows


def concentration(weights):
    """Concentration of holding weights (market value over equity, signs ignored).

    ``{count, top5, top10, hhi, max_single, coverage}``: ``count`` is the number of holdings,
    ``top5``/``top10`` the sum of the largest absolute weights, ``hhi`` the sum of their squares.
    Holdings without a weight are left out and disclosed as ``coverage={n, of}``; with holdings
    but no weight at all every figure is ``None``. No holdings is zero everywhere.
    """
    values = [None if weight is None else abs(weight) for weight in weights]
    known = sorted((value for value in values if value is not None), reverse=True)
    if values and not known:
        return dict(
            count=len(values), top5=None, top10=None, hhi=None, max_single=None, coverage=None
        )
    return dict(
        count=len(values),
        top5=sum(known[:5]),
        top10=sum(known[:10]),
        hhi=sum(value * value for value in known),
        max_single=known[0] if known else 0,
        coverage=dict(n=len(known), of=len(values)) if len(known) < len(values) else None,
    )
