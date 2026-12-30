"""Account-scoped order limits shared by the simulated and native brokers."""

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, fields, replace
from decimal import ROUND_DOWN, Decimal, InvalidOperation


@dataclass(frozen=True)
class RiskLimits:
    """Single-layer account risk configuration."""

    max_position: Decimal | None = None
    max_weight: Decimal | None = None
    max_gross_exposure: Decimal | None = None
    max_daily_loss: Decimal | None = None
    max_orders_per_day: int | None = None
    quote_max_age_ms: int | None = None
    max_spread_ticks: Decimal | None = None
    max_order_rate: str | None = None
    max_notional_per_order: Decimal | None = None
    max_drawdown: Decimal | None = None

    def __post_init__(self):
        for field in fields(self):
            name = field.name
            value = getattr(self, name)
            if value is None:
                continue
            if name == 'max_order_rate':
                if not isinstance(value, str) or re.fullmatch(r'[1-9][0-9]*/s', value) is None:
                    raise ValueError('max_order_rate must be a positive rate such as "5/s"')
                if len(value) > 21 or int(value[:-2]) > 2**63 - 1:
                    raise ValueError('max_order_rate is out of range')
            elif name in {'max_orders_per_day', 'quote_max_age_ms'}:
                if type(value) is not int or value < 0:
                    raise ValueError(f'{name} must be a non-negative integer')
            else:
                if isinstance(value, (bool, dict, list, tuple, set)):
                    raise ValueError(f'{name} must be a finite non-negative number')
                try:
                    amount = Decimal(str(value))
                except InvalidOperation as error:
                    raise ValueError(f'{name} must be a finite non-negative number') from error
                if not amount.is_finite() or amount < 0:
                    raise ValueError(f'{name} must be a finite non-negative number')
                if name == 'max_notional_per_order' and not amount:
                    raise ValueError('max_notional_per_order must be positive')
                if name == 'max_drawdown' and not 0 < amount < 1:
                    raise ValueError('max_drawdown must be a fraction between 0 and 1')
                object.__setattr__(self, name, amount)

    @property
    def observes_equity(self):
        """Return True when a rule needs the equity clock and external cash flows."""
        return self.max_daily_loss is not None or self.max_drawdown is not None

    def native_options(self, instruments):
        """Map rate and per-order notional limits to Nautilus RiskEngine fields."""
        options = {}
        if self.max_order_rate is not None:
            options['max_order_submit_rate'] = self.max_order_rate[:-2] + '/00:00:01'
        if self.max_notional_per_order is not None:
            options['max_notional_per_order'] = {
                str(instrument): str(self.max_notional_per_order) for instrument in instruments
            }
        return options


_UNSET = object()


class _RiskBroker(ABC):
    """Expose one configuration entry point on each built-in account broker."""

    _risk_limits = RiskLimits()
    _risk_started = False

    @abstractmethod
    def _validate_risk_startup(self, owner):
        """Validate the configured risk limits and required capabilities before strategy startup."""

    def setrisk(
        self, *, max_position=_UNSET, max_weight=_UNSET, max_gross_exposure=_UNSET,
        max_daily_loss=_UNSET, max_orders_per_day=_UNSET, quote_max_age_ms=_UNSET,
        max_spread_ticks=_UNSET, max_order_rate=_UNSET, max_notional_per_order=_UNSET,
        max_drawdown=_UNSET,
    ):
        """Override the project defaults for this broker before the run starts.

        Omitted arguments keep their defaults. Pass None to remove a limit.
        """
        if self._risk_started:
            raise RuntimeError('setrisk must be called before the broker starts')
        arguments = locals()
        updates = {
            field.name: arguments[field.name]
            for field in fields(RiskLimits) if arguments[field.name] is not _UNSET
        }
        overrides = {**getattr(self, '_risk_overrides', {}), **updates}
        self._risk_limits = replace(self._risk_limits, **updates)
        self._risk_overrides = overrides

    def _load_risk_limits(self, project_dir):
        """Merge project YAML defaults beneath explicit broker overrides."""
        from tradelearn.core.config import load_config

        defaults = load_config(project_dir=project_dir, include_user=False).risk
        self._risk_limits = replace(defaults, **getattr(self, '_risk_overrides', {}))

    def _order_risk(self):
        """Return the lazily initialized per-broker OrderRisk state."""
        state = getattr(self, '_order_risk_state', None)
        if state is None:
            self._order_risk_state = state = OrderRisk(self._risk_limits)
        return state


@dataclass(frozen=True)
class Exposure:
    """Position and resting-order quantities for one instrument."""

    position: Decimal
    buy_pending: Decimal = Decimal(0)
    sell_pending: Decimal = Decimal(0)
    mark_in_account_currency: Decimal | None = None

    def maximum(self, delta=Decimal(0)):
        """Return worst-case absolute position after pending orders and delta."""
        return max(
            abs(self.position + self.buy_pending + max(delta, 0)),
            abs(self.position - self.sell_pending + min(delta, 0)),
        )

    def is_reduction(self, delta):
        """Return True when delta strictly reduces the current net position."""
        pending = self.sell_pending if self.position > 0 else self.buy_pending
        return self.position * delta < 0 and abs(delta) + pending <= abs(self.position)


def _format_limit_value(value):
    """Format a risk actual or limit value cleanly for log output."""
    if value is None:
        return '未知'
    if isinstance(value, Decimal):
        if value == 0:
            return '0'
        return format(value.normalize(), 'f')
    return str(value)


@dataclass(frozen=True)
class RiskResult:
    """Result of one TradeLearn pre-submission order risk check."""

    checks: tuple
    blocked: str | None
    transition: tuple[str, str] | None

    @property
    def passed(self):
        """Return True when no rule blocked the order."""
        return self.blocked is None

    @property
    def reason(self):
        """Return actuals and thresholds (all checks on pass, blocking rule on fail)."""
        if not self.checks and self.passed:
            return '未设本地限额'
        return '、'.join(
            f"{name} {_format_limit_value(actual)} / "
            f"{_format_limit_value(limit) if limit is not None else '不限'}"
            for name, actual, limit in self.checks
            if self.blocked is None or self.blocked == name
        )


class OrderRisk:
    """Owner-thread state for one account and one exchange-independent policy."""

    def __init__(self, limits):
        self.limits = limits
        self.day = None
        self.baseline = None
        self.orders = 0
        self.reducing = False
        self.cash_flow = Decimal(0)
        self.last_drawdown = None
        self.peak = None
        self.dd_engaged = False
        self.state_store = None
        self._persisted_ns = None

    def bind(self, state_store):
        """Restore persisted Tokyo-day risk state from state_store."""
        self.state_store = state_store
        if state_store is None:
            return
        saved = state_store.read_risk_state()
        if saved is not None:
            self.day, baseline, self.orders, self.reducing, cash_flow, peak, self.dd_engaged = saved
            self.baseline = decimal_fact(baseline)
            self.cash_flow = Decimal(cash_flow)
            self.peak = decimal_fact(peak)

    def _persist(self):
        """Persist current Tokyo-day risk counters if a state_store is bound."""
        if self.state_store is not None:
            self.state_store.write_risk_state(
                (self.day, str(self.baseline) if self.baseline is not None else None,
                 self.orders, self.reducing, str(self.cash_flow),
                 str(self.peak) if self.peak is not None else None, self.dd_engaged),
            )

    def add_cash_flow(self, amount):
        """Adjust external cash flows (deposits/withdrawals) for daily loss and drawdown peak."""
        self.cash_flow += amount
        if self.peak is not None:
            self.peak = max(Decimal(0), self.peak + amount)
        self._persist()

    def reset_drawdown(self, equity):
        """Release the drawdown breaker and restart the peak from the current equity."""
        if self.limits.max_drawdown is None:
            raise ValueError('max_drawdown is not configured')
        if equity is None:
            raise ValueError('reset_drawdown requires a current equity observation')
        self.peak, self.dd_engaged = equity, False
        self._persist()
        return ('released', '人工重置')

    def reserve_order(self):
        """Increment admitted daily order count after local checks pass."""
        self.orders += 1
        self._persist()

    def observe(self, *, now_ns, equity):
        """Update Tokyo-day baseline, loss, peak, drawdown, and reducing-mode transitions."""
        # Fixed JST day boundary. Japan does not observe daylight saving time.
        day = (now_ns // 1_000_000_000 + 9 * 3600) // 86400
        prior = self.day, self.baseline, self.reducing, self.dd_engaged
        transition = None
        if self.day is not None and day < self.day:
            raise ValueError('risk clock moved to an earlier Tokyo day')
        if day != self.day:
            if self.reducing and not self.dd_engaged:
                transition = ('released', '正常')
            self.day, self.baseline, self.orders, self.reducing = day, equity, 0, False
            self.cash_flow = Decimal(0)
        if self.baseline is None and equity is not None:
            self.baseline = equity
        loss = None
        if equity is not None and self.baseline is not None:
            loss = max(Decimal(0), self.baseline + self.cash_flow - equity)
        limit = self.limits.max_daily_loss
        if limit is not None and loss is not None and loss >= limit and not self.reducing:
            self.reducing = True
            if not self.dd_engaged:
                transition = ('engaged', '只减仓')
        peak_moved = False
        self.last_drawdown = None
        if equity is not None and self.limits.max_drawdown is not None:
            if self.peak is None or equity > self.peak:
                self.peak, peak_moved = equity, True
            if self.peak > 0:
                self.last_drawdown = max(Decimal(0), (self.peak - equity) / self.peak)
            if (self.last_drawdown is not None and self.last_drawdown >= self.limits.max_drawdown
                    and not self.dd_engaged):
                self.dd_engaged = True
                transition = ('engaged', '总回撤熔断')
        changed = prior != (self.day, self.baseline, self.reducing, self.dd_engaged)
        # New peaks are frequent; persist at most once a second. A crash loses at most 1s.
        if changed or (peak_moved and (
                self._persisted_ns is None or now_ns - self._persisted_ns >= 1_000_000_000)):
            self._persist()
            self._persisted_ns = now_ns
        return loss, transition

    def _reported_drawdown(self):
        """Return the last drawdown truncated to six decimals for logs, or None when unobserved."""
        return None if self.last_drawdown is None else self.last_drawdown.quantize(
            Decimal('0.000001'), rounding=ROUND_DOWN)

    def check(self, *, now_ns, instrument, delta, exposures, equity, quote_age_ms, spread_ticks,
              strategy_check=None):
        """Evaluate configured local risk rules for one candidate order."""
        limits = self.limits
        loss, transition = self.observe(now_ns=now_ns, equity=equity)
        exposure = exposures.get(instrument)
        reduction = exposure is not None and exposure.is_reduction(delta)
        position = exposure.maximum(delta) if exposure is not None else None
        notional = position * exposure.mark_in_account_currency if (
            position is not None and exposure.mark_in_account_currency is not None
        ) else None
        weight = None
        if notional is not None and equity is not None and equity > 0:
            weight = notional / equity
        gross = None
        if exposures and equity is not None and equity > 0:
            gross_value = Decimal(0)
            for name, value in exposures.items():
                projected = value.maximum(delta if name == instrument else Decimal(0))
                if not projected:
                    continue
                if value.mark_in_account_currency is None:
                    break
                gross_value += projected * value.mark_in_account_currency
            else:
                gross = gross_value / equity
        candidates = (
            ('持仓', position, limits.max_position),
            ('权重', weight, limits.max_weight),
            ('敞口', gross, limits.max_gross_exposure),
            ('日内亏损', loss, limits.max_daily_loss),
            ('总回撤', self._reported_drawdown(), limits.max_drawdown),
            ('今日笔数', self.orders + 1, limits.max_orders_per_day),
            ('报价毫秒', quote_age_ms, limits.quote_max_age_ms),
            ('点差跳', spread_ticks, limits.max_spread_ticks),
        )
        checks = tuple(item for item in candidates if item[2] is not None)
        failed = strategy_check[0] if strategy_check is not None else None
        if strategy_check is not None:
            checks += (strategy_check,)
        for name, actual, limit in checks:
            if failed is not None:
                break
            if name == '日内亏损':
                violates = (self.reducing or loss is None) and not reduction
            elif name == '总回撤':
                violates = (self.dd_engaged or actual is None) and not reduction
            elif name in {'持仓', '权重', '敞口'}:
                violates = not reduction and (actual is None or actual > limit)
            else:
                violates = actual is None or actual > limit
            if violates:
                failed = name
        return RiskResult(checks, failed, transition)


def decimal_fact(value):
    """Parse value into a finite Decimal, or return None."""
    if value is None:
        return None
    try:
        value = Decimal(str(value))
    except InvalidOperation:
        return None
    return value if value.is_finite() else None


def order_exposures(instruments, orders, *, symbol_of):
    """Combine position exposures with active open orders per symbol."""
    exposures = dict(instruments)
    for order in orders:
        if getattr(order, '_pending_transmit', False) or order.parent is not None:
            continue
        symbol = symbol_of(order.data)
        if symbol not in exposures:
            continue
        exposure = exposures[symbol]
        filled = abs(Decimal(str(order.executed.size)))
        remaining = max(Decimal(0), abs(Decimal(str(order.size))) - filled)
        if order.isbuy():
            exposures[symbol] = replace(exposure, buy_pending=exposure.buy_pending + remaining)
        else:
            exposures[symbol] = replace(exposure, sell_pending=exposure.sell_pending + remaining)
    return exposures


def quote_metrics(quote, now_ns):
    """Compute quote age in ms and spread in ticks from a BBO dict."""
    if quote is None:
        return None, None
    bid, ask, tick = (decimal_fact(quote.get(name)) for name in ('bid', 'ask', 'tick'))
    if bid is None or ask is None or bid <= 0 or ask < bid:
        return None, None
    visible_ns = quote.get('ts_init')
    event_ns = quote.get('ts_event')
    age = (
        Decimal(now_ns - visible_ns) / 1_000_000
        if type(visible_ns) is int and 0 < visible_ns <= now_ns
        and type(event_ns) is int and 0 < event_ns <= now_ns else None
    )
    spread = (ask - bid) / tick if tick is not None and tick > 0 else None
    return age, spread


def record_risk(logger, result, client_order_id, *, instrument_id=None, trace_id=None, now_ns=None):
    """Emit lifecycle risk_state transition (if any) and one risk_check record.

    The record carries its instrument: otherwise a multi-instrument run cannot tell
    which order a check belongs to.
    """
    if logger is None:
        return
    if result.transition is not None:
        state, reason = result.transition
        logger.log_lifecycle('risk_state', state=state, reason=reason, observed_ts_ns=now_ns)
    logger.risk_check(
        trace_id=trace_id, passed=result.passed, reason=result.reason, observed_ts_ns=now_ns,
        fields={'client_order_id': str(client_order_id), 'rule': result.blocked,
                **({'instrument_id': str(instrument_id)} if instrument_id is not None else {}),
                'checks': [
                    {'rule': rule, 'actual': actual, 'limit': limit}
                    for rule, actual, limit in result.checks
                ]},
    )
