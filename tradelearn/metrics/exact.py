"""Exact (type-preserving) trade statistics from realised PnL values or their composed totals.

Unlike :mod:`tradelearn.metrics.trade`, which works on float pandas series, these functions keep
``Decimal`` inputs as ``Decimal`` so committed accounting values never change type or lose digits;
floats and ints stay floats. Standard library only. An undefined ratio (empty group, zero
denominator) is ``None``, never zero.
"""

from decimal import Decimal


def _finite(value):
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        raise ValueError("PnL values must be finite numbers")
    if isinstance(value, Decimal):
        finite = value.is_finite()  # also covers quiet and signalling NaN without comparing them
    else:
        finite = isinstance(value, int) or value - value == 0  # inf and nan give nan here
    if not finite:
        raise ValueError("PnL values must be finite numbers")
    return value


def _divide(numerator, denominator):
    if numerator is None or denominator is None or denominator == 0:
        return None
    if isinstance(numerator, Decimal) or isinstance(denominator, Decimal):
        return Decimal(numerator) / Decimal(denominator)
    return numerator / denominator


def pnl_totals(pnls):
    """Counts and signed sums of closed-trade PnL: closed, wins, losses, flat, positive_pnl,
    negative_pnl.

    ``negative_pnl`` is the absolute loss total. Zero-PnL trades count in ``closed`` (and ``flat``).
    """
    values = [_finite(v) for v in pnls]
    zero = Decimal(0) if any(isinstance(v, Decimal) for v in values) else 0.0
    wins = [v for v in values if v > 0]
    losses = [v for v in values if v < 0]
    return dict(
        closed=len(values),
        wins=len(wins),
        losses=len(losses),
        flat=len(values) - len(wins) - len(losses),
        positive_pnl=sum(wins, zero),
        negative_pnl=zero - sum(losses, zero),
    )


def win_rate_from_counts(wins, total, *, as_decimal=False):
    """Winning count over all counted trades (zero-PnL trades stay in ``total``); ``Decimal`` when
    asked."""
    if not total:
        return None
    return Decimal(wins) / Decimal(total) if as_decimal else _divide(wins, total)


def daily_win_rate(daily_returns):
    """Share of up days among the days that moved: up / (up + down), as a float; zero-return days stay out of
    the denominator and ``None`` is returned when no day moved. For a daily return series, not the round-trip
    rate of :func:`win_rate_from_counts`, whose total keeps zero-PnL trades."""
    up = down = 0
    for value in daily_returns:
        if value is None or value != value:  # a missing day is not a day that moved
            continue
        if value > 0:
            up += 1
        elif value < 0:
            down += 1
    return None if not up + down else up / (up + down)


def payoff_ratio_from_totals(positive_pnl, wins, negative_pnl, losses):
    """Average win over average absolute loss; needs both groups."""
    if not wins or not losses:
        return None
    return _divide(_divide(positive_pnl, wins), _divide(negative_pnl, losses))


def profit_factor_from_totals(positive_pnl, negative_pnl):
    """Gross profit over absolute gross loss; a zero loss total is undefined."""
    return _divide(positive_pnl, negative_pnl)


def quantile_exact(values, q):
    """Linear-interpolated quantile (``q`` in [0, 1]); keeps the input numeric type, ``None`` when
    empty."""
    ordered = sorted(values)
    if not ordered:
        return None
    if len(ordered) == 1:
        return ordered[0]
    if isinstance(ordered[0], Decimal):
        q = Decimal(str(q))  # a float fraction cannot multiply a Decimal
    position = (len(ordered) - 1) * q
    low = int(position)
    if low + 1 >= len(ordered):
        return ordered[-1]
    return ordered[low] + (ordered[low + 1] - ordered[low]) * (position - low)
