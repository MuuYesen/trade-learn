"""The one implementation of the three notification delays (决策 / 应答 / 成交), shared by the local rendering,
``tradelearn logs`` and the Monitor/Batcher (definitions: 指标与计算口径 #用户确认通知三项延迟共用提交起点 and #tl-notification-latency).

All three share one start: the order's ``order_intent.decision_mono_ns`` (the TL ``submit_order`` entry, or the SDK submit
entry for SDK-origin orders); ``delay = (end_mono - start_mono) / 1e6`` ms on the single monotonic clock of the run.

* 决策  = market callback entry -> start (only for ``timing_origin=tl_callback_entry`` with a recorded ``causal_market``);
* 应答  = start -> the first ``order_accepted`` / ``order_rejected`` of the order (exactly one response event);
* 成交  = start -> the first receipt that contains the actual deal: the TL ``order_notify`` listing the trade (and whose
  cumulative quantity agrees with the listed trades), else the ``order_filled`` record itself; per deal.

Nothing is guessed: a value that cannot be computed is ``None`` with a reason in ``why`` (clock domain not declared or
different, end before start, missing evidence). ``legacy_unspecified`` runs (converted legacy data) never subtract.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation

from .decode import Record

UNDECLARED_DOMAIN = 'legacy_unspecified'
TIMING_ORIGINS = ('tl_callback_entry', 'sdk_submit_call')


def declared_timing_profile(origin, cutover_ns):
    """The ``run_start.timing_profile`` a strategy declares (both values or neither); invalid input is refused."""
    if origin is None and cutover_ns is None:
        return None
    if origin not in TIMING_ORIGINS or type(cutover_ns) is not int or not 0 < cutover_ns <= 2**63 - 1:
        raise ValueError('timing declaration needs origin tl_callback_entry|sdk_submit_call and a positive native '
                         'cutover_ns (both or neither)')
    return dict(origin=origin, cutover_ns=cutover_ns)
RESPONSE_KINDS = ('order_accepted', 'order_rejected')


@dataclass
class OrderTiming:
    run: str
    client_order_id: str
    start_mono: int
    origin: str
    market_mono: int | None = None
    domain: str | None = None
    responses: list = field(default_factory=list)        # [(event_id, mono)]
    fills: dict = field(default_factory=dict)            # trade_id -> (qty Decimal|None, mono)
    receipts: list = field(default_factory=list)         # [(mono, trade_ids, cumulative Decimal|None)]

    def _domain_problem(self):
        if self.domain in (None, UNDECLARED_DOMAIN):
            return '时钟域未声明，不相减'
        return None

    @staticmethod
    def _ms(end, start):
        return (end - start) / 1_000_000

    def decision(self):
        problem = self._domain_problem()
        if problem:
            return None, problem
        if self.origin != 'tl_callback_entry' or self.market_mono is None:
            return None, '无行情入口时钟'
        if self.market_mono > self.start_mono:
            return None, '行情入口晚于提交起点'
        return self._ms(self.start_mono, self.market_mono), None

    def response(self):
        problem = self._domain_problem()
        if problem:
            return None, problem
        if not self.responses:
            return None, '无应答事件'
        if len({event_id for event_id, _ in self.responses}) > 1:
            return None, '多条应答记录'
        mono = self.responses[0][1]
        if mono < self.start_mono:
            return None, '应答早于提交起点'
        return self._ms(mono, self.start_mono), None

    def fill(self, trade_id):
        problem = self._domain_problem()
        if problem:
            return None, problem
        known = self.fills.get(trade_id)
        if known is None:
            return None, '无该成交'
        candidates = []
        for mono, trades, cumulative in self.receipts:
            if trade_id not in trades or any(t not in self.fills for t in trades):
                continue
            quantities = [self.fills[t][0] for t in trades]
            if cumulative is not None and (None in quantities or sum(quantities, Decimal(0)) != cumulative):
                continue  # the receipt does not add up to the listed deals: not evidence of this deal
            candidates.append(mono)
        endpoint = min(candidates) if candidates else known[1]
        if endpoint < self.start_mono:
            return None, '成交早于提交起点'
        return self._ms(endpoint, self.start_mono), None


class TimingIndex:
    """Feed decoded records of a stream (any order within a run); ask per order or per fill."""

    def __init__(self):
        self._orders: dict = {}
        self._pending: dict = {}   # (run, cid) -> events seen before their order_intent
        self._domain: dict = {}

    def feed(self, record: Record):
        run, p = record.run, record.payload
        if record.kind == 'run_start':
            self._domain[run] = p.get('clock_domain')
            return
        cid = p.get('client_order_id')
        if cid is None:
            return
        key = (run, cid)
        if record.kind == 'order_intent':
            order = OrderTiming(run, cid, p['decision_mono_ns'], p['timing_origin'],
                                market_mono=(p.get('causal_market') or {}).get('observed_mono_ns'),
                                domain=record.identity.get('clock_domain', self._domain.get(run)))
            self._orders[key] = order
            for late in self._pending.pop(key, []):
                self._apply(order, late)
            return
        order = self._orders.get(key)
        if order is None:
            if record.kind in RESPONSE_KINDS + ('order_filled', 'order_notify') and record.mono is not None:
                self._pending.setdefault(key, []).append(record)
            return
        self._apply(order, record)

    @staticmethod
    def _apply(order, record):
        p = record.payload
        if record.mono is None:
            return
        if record.kind in RESPONSE_KINDS:
            order.responses.append((p.get('event_id'), record.mono))
        elif record.kind == 'order_filled' and p.get('trade_id'):
            try:
                quantity = Decimal(p['last_qty'])
            except (InvalidOperation, TypeError, ValueError):
                quantity = None
            order.fills.setdefault(p['trade_id'], (quantity, record.mono))
        elif record.kind == 'order_notify' and p.get('trade_ids'):
            try:
                cumulative = Decimal(p['cumulative_filled_qty']) if p.get('cumulative_filled_qty') else None
            except (InvalidOperation, TypeError, ValueError):
                cumulative = None
            if p.get('status') in ('3', '4', 'PARTIALLY_FILLED', 'FILLED'):
                order.receipts.append((record.mono, list(p['trade_ids']), None if cumulative is None else abs(cumulative)))

    def order(self, run, client_order_id):
        return self._orders.get((run, client_order_id))

    def for_fill(self, record: Record):
        """The ``timing`` dict ``render_record`` takes for one ``order_filled``: values in ms (None = not computable)
        and ``why`` with the reason of each missing value."""
        order = self.order(record.run, record.payload.get('client_order_id'))
        if order is None:
            return {'why': {'decision_ms': '无下单意图', 'response_ms': '无下单意图', 'reported_ms': '无下单意图'}}
        out, why = {}, {}
        for name, (value, reason) in (('decision_ms', order.decision()), ('response_ms', order.response()),
                                      ('reported_ms', order.fill(record.payload.get('trade_id')))):
            out[name] = value
            if reason:
                why[name] = reason
        out['why'] = why
        return out
