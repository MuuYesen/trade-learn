"""TradeLearn engine order frontend; execution and economics stay in Nautilus.

Order objects below are notification projections, not an independent matching
or position engine. A submit exception leaves an unresolved intent and is never
converted into a broker rejection.
"""
from itertools import count
from contextlib import contextmanager
from threading import get_ident
import logging
import math
import time
from decimal import Decimal
import uuid
from tradelearn.backtest.models import Order
from tradelearn.backtest.order_observation import current_submission, signal_fields
from tradelearn.core.broker_contracts import OrderRequest
from tradelearn.core.retention import ORDER_RETENTION_SECONDS
from tradelearn.core.execution_algo import (
    EXECUTION_CONTROL_KEYS, TWAP_ALGORITHM_ID, ExecutionBroker, resolve_order_execution,
)
from tradelearn.core.local_risk import (
    RiskLimits, _RiskBroker, decimal_fact, order_exposures, quote_metrics, record_risk,
)
from .risk_inputs import REQUIRED_RISK_GATEWAY_METHODS


def _valid_expiry_ns(valid, owner):
    """Preserve TL's inclusive UTC-second deadline; NA expires at its next second."""
    import datetime, numbers
    import pandas as pd
    if isinstance(valid, bool):
        raise ValueError('valid must be an absolute date or a finite relative duration')
    if isinstance(valid, (datetime.timedelta,numbers.Real)):
        if isinstance(valid,numbers.Real) and not math.isfinite(float(valid)):
            raise ValueError('finite relative valid seconds required')
        try:
            line=owner.data.datetime  # Primary strategy clock, never the ordered secondary feed.
            method=getattr(line,'datetime',None)
            base=method(0) if callable(method) else line[0]
        except (AttributeError,IndexError,KeyError) as error:
            raise ValueError('relative order.valid requires a primary submission timestamp') from error
        base=(pd.Timestamp(base,unit='s',tz='UTC') if isinstance(base,numbers.Real) else pd.Timestamp(base))
        deadline=base+(valid if isinstance(valid,datetime.timedelta) else datetime.timedelta(seconds=float(valid)))
    elif isinstance(valid,(datetime.datetime,datetime.date)):
        deadline=pd.Timestamp(valid)
    else:
        raise ValueError('valid must be date, datetime, timedelta or relative seconds')
    if pd.isna(deadline):
        raise ValueError('finite order.valid deadline required')
    deadline=deadline.tz_localize('UTC') if deadline.tzinfo is None else deadline.tz_convert('UTC')
    value=(int(deadline.timestamp())+1)*1_000_000_000
    if not 0 < value <= 2**64-1:
        raise ValueError('order.valid exceeds native nanosecond expiry representation')
    return value


class _ClosedGateway:
    def __getattr__(self, name):
        raise RuntimeError('native execution host has closed')


class NautilusBroker(_RiskBroker, ExecutionBroker):
    _order_control_keys = frozenset({
        'client_oid', 'tif', 'valid', 'reduce_only', 'position_id', 'pricelimit',
        'trailamount', 'trailpercent', 'parent', 'oco', 'transmit', 'info', 'post_only',
        'display_qty', 'trigger_type', 'emulation_trigger', 'exec_algorithm_id',
        'exec_algorithm_params', *EXECUTION_CONTROL_KEYS,
    })

    def __init__(self, gateway):
        self.gateway = gateway
        self._refs = count(1)
        self._orders = {}
        self._active_orders = {}
        self._owners = {}
        self._seen = {}
        self._void_event_payloads = {}
        self._closed_ns = {}         # client order id -> when it was first seen closed
        self._held = set()           # (position id, opening order id) of the positions not yet reported closed
        self._next_expiry_ns = 0
        self._unresolved = set()
        self._recovery_blocks = set()
        self._history_spill = None
        self._monitoring = False
        self._risk_validated = False
        self._thread = get_ident()
        self.storage = None
        from tradelearn.engine.comminfo import CommInfoBase
        # BT sizing policy, not native execution fees or an account ledger.
        self.comminfo = {None: CommInfoBase()}

    def bind_gateway(self, gateway):
        """Bind once on the native callback thread, before Runtime construction."""
        if hasattr(self, 'runtime'):
            raise RuntimeError('broker projection cannot be reused across runtimes')
        self.gateway = gateway
        self._thread = get_ident()

    def enable_history_spill(self, path, *, identity, hot_terminal=256, batch=32, max_bytes=64 * 1024 * 1024):
        """Opt in before the first order: acknowledged spill of terminal history."""
        self._check_thread()
        if self._history_spill is not None:
            raise ValueError("history spill already enabled")
        from .broker_history import enable
        return enable(self, path, identity=identity, hot_terminal=hot_terminal, batch=batch, max_bytes=max_bytes)

    def close_history_spill(self):
        """Flush every terminal order to the durable history and close it; the one shutdown call of the history spill.

        Raises ``RuntimeError`` if the history is in error (nothing is silently dropped) and always closes the
        store. Idempotent: no spill, or already closed, does nothing."""
        self._check_thread()
        spill = self._history_spill
        if spill is None or getattr(spill.store, "_closed", False):
            return
        from .broker_history import flush_terminal
        try:
            flush_terminal(self)
            if spill.error:
                raise RuntimeError(f"broker history did not durably flush: {spill.error.split(':')[0]}")
        finally:
            spill.store.close()

    def history_spill_health(self):
        """Read-only state for monitors: memory is bounded unless `degraded`."""
        spill = self._history_spill
        if spill is None:
            return dict(state="disabled")
        return dict(state="degraded" if spill.error else "ok", error_class=(spill.error or "").split(":")[0] or None)

    def _hot_orders(self):
        # Pending-transmit and active orders are never spilled.
        return getattr(self._orders, 'hot', self._orders)

    def bind_runtime(self, runtime):
        self.runtime = runtime

    def _release_gateway(self, owner):
        """Retire only this native owner after stop; never revive a closed route."""
        self._check_mutation()
        if self.gateway is owner:
            self.gateway = _ClosedGateway()

    def _notify(self,owner,order):
        oid=order.info['client_oid']
        if order.alive():
            self._active_orders[oid]=order
            self._closed_ns.pop(oid,None)
        else:
            self._active_orders.pop(oid,None)
            self._closed_ns.setdefault(oid,time.time_ns())
        self.runtime.step_broker(order,kind='order',owner=owner)
        components = getattr(self.runtime,'_cerebro_components',None)
        if components is not None:components.order(order)

    _supports_order_owner = True

    def _used_before(self, oid):
        used = getattr(self.gateway, 'used_client_oid', None)
        return used is not None and used(oid)

    def hold(self, position_id, opening_order_id):
        """A position is open: keep the order that opened it until the position is reported closed."""
        oid = str(opening_order_id)
        self._held.add((str(position_id), oid))
        if self._history_spill is not None and oid in self._orders:
            self._orders.promote(oid)
            self._owners.promote(oid)

    def release(self, position_id, opening_order_id):
        self._held.discard((str(position_id), str(opening_order_id)))

    def _kept(self):
        """Orders that stay however long closed: unresolved ones, those behind a held position and every member of a
        parent/OCO group of which one still works or is held."""
        hot = self._hot_orders()
        keep = set(self._unresolved) | set(self._recovery_blocks) | {oid for _, oid in self._held}
        groups = {getattr(order, '_group_root', None) for oid, order in list(hot.items())
                  if order.alive() or getattr(order, '_pending_transmit', False) or oid in keep} - {None}
        return keep | {oid for oid, order in list(hot.items()) if getattr(order, '_group_root', None) in groups}

    def expire_orders(self, now_ns=None):
        """Forget orders closed for ORDER_RETENTION_SECONDS, at most once a minute (live only; a backtest keeps all).
        Kept however old: open orders and ``_kept``. Their client order IDs stay used for good (the intent journal)."""
        now_ns = time.time_ns() if now_ns is None else now_ns
        if now_ns < self._next_expiry_ns:
            return
        self._next_expiry_ns = now_ns + 60 * 10**9
        cutoff = now_ns - ORDER_RETENTION_SECONDS * 10**9
        aged = {oid for oid, closed_ns in self._closed_ns.items() if closed_ns < cutoff}
        if not aged:
            return
        hot = self._hot_orders()
        dropped = aged - self._kept()
        for oid in dropped:
            del self._closed_ns[oid]
            hot.pop(oid, None)
            getattr(self._owners, 'hot', self._owners).pop(oid, None)
            getattr(self._orders, 'hot_seq', {}).pop(oid, None)
        for history in (getattr(self._seen, 'hot', self._seen), self._void_event_payloads):
            for key in [key for key in history if key[0] in dropped]:
                del history[key]

    def get_orders_open(self, safe=False, *, owner=None):
        self._check_thread()
        orders = [order for oid, order in self._active_orders.items()
                  if order.alive() and (owner is None or self._owners.get(oid) is owner)]
        if safe:
            orders = [order.clone() for order in orders]
        return tuple(orders) if owner is not None else orders

    def get_orders_history(self):
        """Orders this run sent. Live keeps the open ones and those closed within the last 3 days
        (``ORDER_RETENTION_SECONDS``), plus linked orders and those behind a held position; a backtest keeps all."""
        self._check_thread()
        return list(self._orders.values())

    def bind(self, owner):
        self.owner = owner

    def _check_thread(self):
        if get_ident() != self._thread:
            raise RuntimeError('broker projection belongs to Nautilus callback thread')

    def _check_mutation(self):
        from tradelearn.core.strategy_events import assert_observer_allows_mutation
        assert_observer_allows_mutation()
        self._check_thread()

    def _submit(self, owner, data, side, size, price=None, exectype=None, **kwargs):
        self._check_mutation()
        if self._unresolved or self._recovery_blocks:
            raise RuntimeError('unresolved submission blocks new orders until reconciliation')
        unsupported = kwargs.keys() - self._order_control_keys
        if unsupported:
            raise ValueError(f'unsupported live order controls: {sorted(unsupported)}')
        info = dict(kwargs.pop('info', {}))
        if any(key in info for key in ('client_oid', 'submission_state', 'native_status', 'native_evidence', 'native_event')):
            raise ValueError('reserved native order metadata cannot be supplied')
        parent, oco = kwargs.pop('parent', None), kwargs.pop('oco', None)
        transmit = kwargs.pop('transmit', True)
        if type(transmit) is not bool:
            raise TypeError('transmit must be boolean')
        grouped = parent is not None or oco is not None or not transmit
        if grouped and not all(callable(getattr(self.gateway, name, None))
                               for name in ('validate_group', 'submit_group')):
            raise ValueError('native gateway has no linked-order capability')
        if grouped:
            self.gateway.validate_group([])  # reject known unsupported sources before staging
        exectype = Order.Market if exectype is None else exectype
        execution = resolve_order_execution(
            self._execution_default, kwargs, standalone_market=exectype == Order.Market and not grouped)
        if execution is not None:
            kwargs['exec_algorithm_id'] = TWAP_ALGORITHM_ID
            kwargs['exec_algorithm_params'] = execution.native_params()
        if exectype not in (Order.Market, Order.Limit, Order.Stop, Order.StopLimit, Order.StopTrail, Order.StopTrailLimit):
            raise ValueError('unsupported live order type')
        if side not in (Order.Buy,Order.Sell) or not math.isfinite(float(size)) or float(size)<=0:
            raise ValueError('positive finite size and explicit side required')
        trail_amount, trail_percent = kwargs.pop('trailamount', None), kwargs.pop('trailpercent', None)
        if exectype in (Order.StopTrail, Order.StopTrailLimit):
            if trail_amount is None and trail_percent is None:
                raise ValueError('trailing amount or percent required')
            for value in (trail_amount, trail_percent):
                if value is not None and (not math.isfinite(float(value)) or float(value) <= 0):
                    raise ValueError('positive finite trailing offset required')
            if price is None:
                price = float(data.close[0])
        elif trail_amount is not None or trail_percent is not None:
            raise ValueError('trailing offsets require a trailing order')
        if exectype in (Order.Limit, Order.Stop, Order.StopLimit, Order.StopTrail, Order.StopTrailLimit) and (price is None or not math.isfinite(float(price)) or float(price)<=0):
            raise ValueError('positive finite limit/trigger price required')
        pricelimit = kwargs.pop('pricelimit', None)
        if exectype == Order.StopTrailLimit and pricelimit is None:
            pricelimit = price
        if exectype in (Order.StopLimit, Order.StopTrailLimit):
            if pricelimit is None or not math.isfinite(float(pricelimit)) or float(pricelimit) <= 0:
                raise ValueError('positive finite stop-limit execution price required')
        elif pricelimit is not None:
            raise ValueError('pricelimit requires StopLimit or StopTrailLimit')
        if exectype == Order.Market and price is not None:
            raise ValueError('market order cannot contain a limit price')
        tif_value, valid_value = kwargs.pop('tif', None), kwargs.pop('valid', None)
        bt_validity = bool(getattr(owner, '_bt_minperiods', False))
        effective_valid = valid_value
        if bt_validity and (exectype == Order.Market or valid_value == 0):
            # This is fixed BT Market/zero behavior, not a synthetic GTD order.
            effective_valid = None
        if tif_value is not None and effective_valid is not None:
            raise ValueError('tif and valid are mutually exclusive')
        expire_time_ns = None
        if effective_valid is not None and not isinstance(effective_valid,str):
            if exectype == Order.Market:
                raise ValueError('Market order cannot express native GTD expiry')
            deadline = effective_valid
            if bt_validity:
                from tradelearn.backtest.clock import num2date
                deadline = num2date(effective_valid)
            expire_time_ns = _valid_expiry_ns(deadline,owner)
            raise NotImplementedError('native GTD expiry boundary is not qualified on pinned NA; explicit deadlines are not admitted')
        else:
            tif = str(tif_value if tif_value is not None else (effective_valid if effective_valid is not None else 'gtc')).lower()
            if tif not in ('day','gtc','ioc','fok'):
                raise ValueError('unsupported live time-in-force')
        given = kwargs.pop('client_oid',None)
        oid = given or str(uuid.uuid4())
        # A generated ID is new by construction; only one the caller chose can have been used before.
        if oid in self._orders or (given and self._used_before(oid)) or self.gateway.lookup_order(oid) is not None:
            raise ValueError('client order ID reuse requires reconciliation, not resubmission')
        request = OrderRequest(getattr(data,'_symbol',data._name),'buy' if side==Order.Buy else 'sell',float(size),
                               {Order.Market:'market',Order.Limit:'limit',Order.Stop:'stop',Order.StopLimit:'stop_limit',Order.StopTrail:'stop_trail',Order.StopTrailLimit:'stop_trail_limit'}[exectype],
                               limit_price=pricelimit if exectype in (Order.StopLimit,Order.StopTrailLimit) else (price if exectype==Order.Limit else None),
                               stop_price=price if exectype in (Order.Stop,Order.StopLimit,Order.StopTrail,Order.StopTrailLimit) else None,
                               tif=tif,client_oid=oid,
                               trail_amount=trail_amount,trail_percent=trail_percent,expire_time_ns=expire_time_ns)
        if callable(getattr(self.gateway,'validate',None)):
            self.gateway.validate(request,**kwargs)
        order = Order._from_request(next(self._refs),request,data=data)
        order._initialize_clock(owner)
        order.info.update(info)
        order.valid = valid_value
        order._tl_decision = None
        if self._monitoring or self._has_risk_limits():
            if not self._risk_validated:
                self._validate_risk_startup(owner)
        if grouped:
            order._tl_submission = current_submission(owner)
            if self._monitoring:
                order._tl_decision = owner.monitor_logger.take_tl_entry()
            return self._stage_group(owner, order, request, dict(kwargs), parent, oco, transmit)
        if not self._admit_order(owner, order, request, current_submission(owner)):
            return order
        order.status = Order.Submitted
        order.info['submission_state']='SUBMITTED'
        self._orders[oid] = order
        self._owners[oid] = owner
        self._notify(owner,order)
        try:
            self.gateway.submit(request,**kwargs)
        except Exception as exc:
            order.info['submission_state']='UNKNOWN'
            order.info['error_category']=type(exc).__name__
            self._unresolved.add(oid)
            # Returning the unresolved handle preserves engine pending quantities.
            # The next submit is blocked until a real terminal/reconciled report.
            self._notify(owner,order)
            return order
        return order

    def _has_risk_limits(self):
        return self._risk_limits != RiskLimits()

    def _validate_risk_gateway(self):
        if not (self._has_risk_limits() or self._monitoring):
            return
        missing = [
            name for name in REQUIRED_RISK_GATEWAY_METHODS
            if not callable(getattr(self.gateway, name, None))
        ]
        if missing:
            raise RuntimeError(
                f"gateway {type(self.gateway).__name__} 缺少风控必需接口: {', '.join(missing)}"
            )

    def _validate_risk_startup(self, owner):
        self._validate_risk_gateway()
        if self._has_risk_limits() and not self._monitoring:
            raise ValueError('setrisk requires the local order log')
        if self._monitoring and (not hasattr(owner, 'monitor_logger') or owner.monitor_logger is None):
            raise RuntimeError('live monitoring requires monitor_logger on strategy')
        self._risk_validated = True

    def reset_drawdown(self, owner=None):
        """Release the max_drawdown breaker and restart the peak from the current equity."""
        self._check_mutation()
        owner = owner or getattr(self, 'owner', None)
        account = self.gateway._risk_account()
        equity = None if account.get('stale') else decimal_fact(account.get('equity'))
        now_ns = self.gateway.native_now_ns()
        state, reason = self._order_risk().reset_drawdown(equity)
        logger = getattr(owner, 'monitor_logger', None) if self._monitoring else None
        if logger is not None:
            logger.log_lifecycle(
                'risk_state', state=state, reason=reason, observed_ts_ns=now_ns,
            )

    def _observe_risk_day(self, now_ns, account):
        risk = self._order_risk()
        if not risk.limits.observes_equity:
            return
        equity = None if account.get('stale') else decimal_fact(account.get('equity'))
        _, transition = risk.observe(now_ns=now_ns, equity=equity)
        if transition is not None:
            state, reason = transition
            logger = getattr(getattr(self, 'owner', None), 'monitor_logger', None) if self._monitoring else None
            if logger is not None:
                logger.log_lifecycle(
                    'risk_state', state=state, reason=reason, observed_ts_ns=now_ns,
                )

    def _admit_order(self, owner, order, request, details):
        risk_enabled = self._has_risk_limits()
        if not self._monitoring and not risk_enabled:
            return True
        if not self._risk_validated:
            self._validate_risk_startup(owner)
        now_ns = self.gateway.native_now_ns()
        quote = self.gateway._risk_quote(request.symbol)
        quote_age, spread = quote_metrics(quote, now_ns)
        account = self.gateway._risk_account()
        equity = None if account.get('stale') else decimal_fact(account.get('equity'))
        exposures = order_exposures(
            self.gateway._risk_exposures(account.get('currency')),
            self.get_orders_open(),
            symbol_of=lambda data: getattr(data, '_symbol', data._name),
        )
        strategy_check = self.gateway._risk_preflight(request)
        risk = self._order_risk()
        result = risk.check(
            now_ns=now_ns, instrument=request.symbol, delta=Decimal(str(order.size)),
            exposures=exposures, equity=equity, quote_age_ms=quote_age, spread_ticks=spread,
            strategy_check=strategy_check,
        )
        logger = owner.monitor_logger if self._monitoring else None
        if not result.passed:
            if logger is not None:
                logger.take_tl_entry()
            record_risk(logger, result, request.client_oid, instrument_id=request.symbol, now_ns=now_ns)
            order.status = Order.Rejected
            order.info.update(submission_state='REJECTED', risk_reason=result.reason)
            self._orders[request.client_oid] = order
            self._owners[request.client_oid] = owner
            self._notify(owner, order)
            self.gateway._risk_rejected()
            return False

        risk.reserve_order()
        if logger is not None:
            fields = signal_fields(
                details, order, client_order_id=request.client_oid, instrument_id=request.symbol,
            ) if details is not None else None
            logger._stage_tl_order(
                request.client_oid, fields, quote, result,
                decision=order._tl_decision, is_child=(order.parent is not None),
            )
        return True

    def _stage_group(self, owner, order, request, controls, parent, oco, transmit):
        """Buffer only untransmitted intents in the existing projection, never manage fills."""
        root = request.client_oid
        for peer in (parent, oco):
            if peer is None:
                continue
            cid = peer.info.get('client_oid')
            if (self._orders.get(cid) is not peer or self._owners.get(cid) is not owner
                    or not getattr(peer, '_pending_transmit', False) or not peer.alive()
                    or peer.data is not order.data):
                raise ValueError('parent/OCO peer must be this owner/data pending native transmission')
            peer_root = peer._group_root
            if root != request.client_oid and root != peer_root:
                raise ValueError('cannot merge unrelated pending groups')
            root = peer_root
        order.parent, order.oco, order.transmit = parent, oco, transmit
        order._group_root = root
        order._pending_transmit = True
        order._native_request, order._native_controls = request, controls
        orders = [value for value in self._hot_orders().values()
                  if getattr(value, '_pending_transmit', False) and value._group_root == root]
        orders.append(order)
        entries = [dict(request=value._native_request, controls=value._native_controls,
            parent=value.parent.info['client_oid'] if value.parent is not None else None,
            oco=value.oco.info['client_oid'] if value.oco is not None else None) for value in orders]
        if transmit:
            self.gateway.validate_group(entries)  # the complete group is checked before any send
        self._orders[request.client_oid] = order
        self._owners[request.client_oid] = owner
        if not transmit:
            self._notify(owner,order)
            return order
        risk = self._order_risk()
        prior_orders = risk.orders
        for value in orders:
            if not self._admit_order(owner, value, value._native_request, value._tl_submission):
                risk.orders = prior_orders
                risk._persist()
                for peer in orders:
                    if peer is not value:
                        if self._monitoring:
                            owner.monitor_logger._take_tl_order(peer.info['client_oid'], discard=True)
                            owner.monitor_logger._take_order_reference(peer.info['client_oid'])
                        if peer.alive():
                            self.cancel(peer)
                return order
            value.status = Order.Submitted
            value.info['submission_state'] = 'SUBMITTED'
        for value in orders:
            if any(not candidate.alive() for candidate in orders):
                break
            self._notify(owner,value)
        if any(not value.alive() for value in orders):
            risk.orders = prior_orders
            risk._persist()
            if self._monitoring:
                logger = owner.monitor_logger
                for value in orders:
                    logger._take_tl_order(value.info['client_oid'], discard=True)
                    logger._take_order_reference(value.info['client_oid'])
            return order  # a synchronous cancellation before native admission stays local
        for value in orders:
            value._pending_transmit = False
        try:
            self.gateway.submit_group(entries)
        except Exception as error:
            for value in orders:
                value.info.update(submission_state='UNKNOWN',error_category=type(error).__name__)
                self._unresolved.add(value.info['client_oid'])
                self._notify(owner,value)
        return order

    def apply(self, client_oid, *, status, filled_qty, avg_price=None, event_id=None, commission=None, native_ts_ns=None, native_evidence=None, total_qty=None, native_event=None, native_correction=None):
        self._check_mutation()
        if client_oid not in self._orders:
            if self._used_before(client_oid):
                logging.getLogger(__name__).warning('late %s for order %s ignored: it finished long ago', status, client_oid)
                return False
            raise RuntimeError('strategy order event lacks recovered frontend intent')
        correction=None
        raw_correction=None
        initial_payload=(status,filled_qty,avg_price,commission,total_qty,
            tuple(sorted(native_event.items())) if native_event is not None else None)
        if native_correction is not None:
            from .order_corrections import native_void_evidence,native_void_payload
            if not isinstance(native_correction,tuple) or len(native_correction) not in (2,3):
                raise ValueError('native correction requires actual order/event pair')
            raw_correction=native_void_payload(native_correction[1])
            correction_key=(client_oid,event_id)
            if correction_key in self._void_event_payloads:
                if (self._void_event_payloads[correction_key]!=raw_correction or
                        (correction_key in self._seen and self._seen[correction_key][:-1]!=initial_payload)):
                    raise ValueError('conflicting native correction replay')
                return False
            correction=native_void_evidence(native_correction)
            if (correction['client_oid']!=client_oid or correction['event_id']!=event_id or
                    correction['native_status']!=status or float(correction['filled_qty'])!=float(filled_qty) or
                    correction['avg_price']!=(float(avg_price) if avg_price is not None else None) or correction['commission']!=commission or
                    correction['native_ts_ns']!=native_ts_ns or not isinstance(native_event,dict) or
                    native_event.get('type')!='OrderFillVoided' or native_event.get('event_id')!=event_id or
                    native_event.get('ts_event')!=native_ts_ns):
                raise ValueError('native correction differs from projected snapshot')
        payload=(status,filled_qty,avg_price,commission,total_qty,
                 tuple(sorted(native_event.items())) if native_event is not None else None,
                 tuple(sorted(correction.items())) if correction is not None else None)
        key=(client_oid,event_id) if event_id is not None else (client_oid,payload)
        if key in self._seen:
            if self._seen[key] != payload:
                raise ValueError('conflicting native event replay requires reconciliation')
            return False
        order=self._orders[client_oid];owner=self._owners[client_oid]
        mapping={'INITIALIZED':Order.Created,'EMULATED':Order.Submitted,'RELEASED':Order.Submitted,
                 'SUBMITTED':Order.Submitted,'ACCEPTED':Order.Accepted,
                 'PARTIALLY_FILLED':Order.Partial,'FILLED':Order.Completed,'CANCELED':Order.Canceled,
                 'EXPIRED':Order.Expired,'REJECTED':Order.Rejected,'DENIED':Order.Rejected,'VOIDED':Order.Canceled}
        if status in ('TRIGGERED','PENDING_CANCEL','PENDING_UPDATE'):
            mapping[status] = Order.Partial if float(filled_qty) > 0 else Order.Accepted
        if status not in mapping:
            raise ValueError(f'unsupported native order status: {status}')
        qty=float(filled_qty)
        old=abs(order.executed.size)
        old_total=abs(order.size)
        new_total=old_total if total_qty is None else float(total_qty)
        if not math.isfinite(new_total) or new_total <= 0 or new_total < old:
            raise ValueError('invalid native total quantity revision')
        if correction is not None and (float(correction['total_qty'])!=new_total or new_total!=old_total or qty>old):
            raise ValueError('native correction changed total size or increased fills')
        if not math.isfinite(qty) or (qty<old and correction is None) or qty<0 or qty>new_total:
            raise ValueError('nonmonotonic cumulative fill')
        if not order.alive() and correction is None and (mapping[status] != order.status or qty != old or new_total != old_total):
            raise ValueError('conflicting terminal replay requires reconciliation')
        if qty and (avg_price is None or not math.isfinite(float(avg_price))):
            raise ValueError('filled order requires authoritative average price')
        was_alive=order.alive()
        terminal=mapping[status] in (Order.Completed,Order.Canceled,Order.Expired,Order.Rejected)
        if status=='FILLED' and qty!=new_total:
            raise ValueError('full fill requires full cumulative quantity')
        if self._history_spill is not None:
            self._orders.promote(client_oid)
            self._owners.promote(client_oid)
        delta=qty-old
        sign=1 if order.isbuy() else -1
        order.size=sign*new_total
        order.status=mapping[status]
        order.executed.size=sign*qty
        order.executed.remsize=order.size-order.executed.size
        if delta > 0 and native_ts_ns is not None:
            order._set_execution_clock(int(native_ts_ns), unit="ns")
        order.executed.price=float(avg_price) if qty else math.nan
        order.executed.value=qty*float(avg_price) if qty else 0
        order.executed.comm=float(commission) if commission is not None else math.nan
        order.info['submission_state']=status
        order.info['native_status']=status
        order.info['native_evidence']=native_evidence
        if correction is not None:order.info['native_correction']=dict(correction)
        if native_event is not None:
            order.info['native_event'] = dict(native_event)
            order.info['reason'] = native_event.get('reason')
        if native_ts_ns is not None:order.info['native_ts_ns']=int(native_ts_ns)
        # Match the frontend's pending delta without applying synthetic fills.
        old_remaining=(old_total-old) if was_alive else 0.
        new_remaining=(new_total-qty) if not terminal else 0.
        owner._pending_size[order.data]=owner._pending_size.get(order.data,0)+sign*(new_remaining-old_remaining)
        self._seen[key]=payload
        if raw_correction is not None:self._void_event_payloads[key]=raw_correction
        self._unresolved.discard(client_oid)
        if self._history_spill is not None:
            from .broker_history import ORDERS, clear_recovery_pending, refresh_acknowledged, spill_terminal

            if self._history_spill.store.contains(ORDERS, client_oid):
                if not terminal:
                    self._recovery_blocks.add(client_oid)
                refresh_acknowledged(self, client_oid)
            elif terminal and client_oid in self._recovery_blocks:
                clear_recovery_pending(self, client_oid)
            self._notify(owner,order)
            spill_terminal(self)
        else:
            if terminal:
                self._recovery_blocks.discard(client_oid)
            self._notify(owner,order)
        return True

    def restore_projection(self,request,data,native=None):
        self._check_mutation()
        oid = request.client_oid
        hot = getattr(self._orders, 'hot', None)
        if hot is not None:
            if oid in hot and oid not in self._recovery_blocks:
                return self._orders[oid]
        elif oid in self._orders:
            return self._orders[oid]
        native=native if native is not None else self.gateway.lookup_order(request.client_oid)
        if native is None:raise RuntimeError('recovery has no authoritative native order')
        if not callable(getattr(self.gateway,'validate_recovery',None)):
            raise RuntimeError('gateway has no qualified native recovery mapping')
        self.gateway.validate_recovery(request,native)
        return self.restore(request,data,native)

    def restore(self,request,data,native):
        self._check_mutation()
        oid=request.client_oid
        hot = getattr(self._orders, 'hot', None)
        if hot is not None:
            if oid in hot:
                raise ValueError('duplicate recovery projection')
            if oid in self._orders:
                self._orders._references.pop(oid, None)
        elif oid in self._orders:
            raise ValueError('duplicate recovery projection')
        order=Order._from_request(next(self._refs),request,data=data)
        order._initialize_clock(self.owner)
        order.status=Order.Submitted
        self._orders[oid]=order;self._owners[oid]=self.owner
        sign=1 if order.isbuy() else -1
        self.owner._pending_size[data]=self.owner._pending_size.get(data,0)+sign*abs(order.size)
        status=native.status.name
        from .order_fees import cumulative_native_commission
        from .notification_evidence import native_event_evidence
        projector=getattr(self.gateway,'_spawn_projection',None)
        projection=projector(native) if callable(projector) else None
        from .order_corrections import native_void_payload,native_void_evidence,retained_native_voids
        from nautilus_trader.model import OrderFillVoided
        history=getattr(self.gateway,'_retained_native_voids',None)
        voids=history(native) if callable(history) else retained_native_voids(native)
        for event_id,raw in voids.items():self._void_event_payloads[(oid,event_id)]=raw
        if type(native.last_event) is OrderFillVoided:
            order.info['native_correction']=native_void_evidence((native,native.last_event))
        if projection is not None:
            if projection.pop('client_oid')!=oid:raise ValueError('native recovery primary differs from request')
            self.apply(oid,**projection,event_id='recovery:'+str(native.last_event.event_id),
                       native_ts_ns=int(native.ts_last),native_event=native_event_evidence(native.last_event))
        else:
            self.apply(oid,status=status,filled_qty=float(native.filled_qty.as_double()),
                       avg_price=native.avg_px,event_id='recovery:'+str(native.last_event.event_id),
                       commission=cumulative_native_commission(native),
                       native_ts_ns=int(native.ts_last),total_qty=float(native.quantity.as_double()),
                       native_event=native_event_evidence(native.last_event))
        if order.alive():
            from .broker_history import note_recovery_pending
            note_recovery_pending(self, oid, durable=True)
        return order

    def lookup_order(self, client_oid):
        self._check_thread()
        return self._orders.get(client_oid) or self.gateway.lookup_order(client_oid)

    def cancel(self, order):
        self._check_mutation()
        oid=order if isinstance(order,str) else order.info['client_oid']
        staged = self._orders.get(oid)
        finished = staged if staged is not None else (None if isinstance(order,str) else order)
        if finished is not None and not finished.alive():
            return  # cancelling a finished order does nothing, however long ago it finished
        if (staged is None and isinstance(order,str) and self._used_before(oid)
                and self.gateway.lookup_order(oid) is None):
            logging.getLogger(__name__).warning('cancel of %s ignored: no open order has that id', oid)
            return
        if staged is not None and getattr(staged, '_pending_transmit', False):
            group = [value for value in self._hot_orders().values()
                     if getattr(value, '_pending_transmit', False)
                     and value._group_root == staged._group_root and value.alive()]
            for value in group:
                value._pending_transmit = False
                value.info['cancelled_before_transmit'] = True
                self.apply(value.info['client_oid'],status='CANCELED',filled_qty=0)
            return
        self.gateway.cancel(oid)

    def _close_position(self, owner, data, *, size=None, **kwargs):
        self._check_mutation()
        controls = getattr(self.gateway, 'close_controls', None)
        if not callable(controls):
            return NotImplemented  # Existing private typed-close policy owns its route.
        if kwargs.get('reduce_only', True) is not True:
            raise ValueError('close cannot disable reduce-only protection')
        route = controls(getattr(data,'_symbol',data._name), position_id=kwargs.pop('position_id', None))
        if route is None:return None
        maximum = float(route['size'])
        quantity = maximum if not size else float(size)
        if isinstance(size, bool) or not math.isfinite(quantity) or not 0 < quantity <= maximum:
            raise ValueError('close size must be positive and cannot exceed the owned position')
        kwargs.update(position_id=route['position_id'],reduce_only=True)
        # BT close delegates to the public side method. Preserve user overrides,
        # Engine validity normalization and the common intent observation seam.
        public_submit = getattr(owner, 'buy' if route['side']=='buy' else 'sell', None)
        if callable(public_submit):
            return public_submit(data=data, size=quantity, **kwargs)
        submit = getattr(owner,'_submit_order',None)
        if callable(submit):
            return submit(Order.Buy if route['side']=='buy' else Order.Sell,
                          data=data,size=quantity,**kwargs)
        return self._submit(owner,data,Order.Buy if route['side']=='buy' else Order.Sell,
                            quantity,**kwargs)

    @property
    def positions(self):
        self._check_thread()
        return {data:self.getposition(data) for data in self.owner.datas}

    def getposition(self, data):
        self._check_thread()
        return self.gateway.position(getattr(data,'_symbol',data._name))

    def getinstrument(self, data):
        """Read the existing execution host's instrument facts for a bound feed."""
        self._check_thread()
        getter = getattr(self.gateway, "instrument_facts", None)
        if not callable(getter):
            raise ValueError("native instrument facts are unavailable")
        return getter(getattr(data, "_symbol", data._name))

    def getcommissioninfo(self, data):
        """Return the BT sizing policy; fills retain their native reported fees."""
        self._check_thread()
        return self.comminfo.get(getattr(data, '_name', None), self.comminfo[None])

    def addcommissioninfo(self, comminfo, name=None):
        self._check_mutation()
        self.comminfo[name] = comminfo

    def setspread(self, *, points):
        """Spread simulation is available on the historical broker."""
        raise NotImplementedError("setspread is available only for historical backtests")

    def setstopout(self, *, level=0.5):
        """Stop-out is a historical account model; a live venue liquidates by its own rules."""
        raise NotImplementedError("setstopout is available only for historical backtests")

    def set_shortcash(self, shortcash):
        """Short-sale cash accounting is a historical model; the live venue decides it."""
        raise NotImplementedError("set_shortcash is available only for historical backtests")

    def set_filler(self, filler):
        """Bar-volume limits are a historical matching model; live fills are native."""
        raise NotImplementedError("set_filler is available only for historical backtests")

    def setcommission(self, commission=0.0, margin=None, mult=1.0, commtype=None,
                      percabs=True, stocklike=False, interest=0.0,
                      interest_long=False, leverage=1.0, automargin=False, name=None,
                      margin_init=None, margin_maint=None, swap_long=None, swap_short=None):
        """Configure the ordinary BT sizing estimate, never overwrite venue fees."""
        if (interest or interest_long
                or any(value is not None for value in (margin_init, margin_maint, swap_long, swap_short))):
            raise NotImplementedError(
                "interest, margin_init, margin_maint, swap_long and swap_short are available only "
                "for historical backtests; the live venue owns margin and financing")
        from tradelearn.engine.comminfo import CommInfoBase
        self.addcommissioninfo(CommInfoBase(commission=commission, margin=margin,
            mult=mult, commtype=commtype, percabs=percabs, stocklike=stocklike,
            leverage=leverage, automargin=automargin), name)

    @contextmanager
    def _account_observation_scope(self):
        """Share one read only within a component observation, never across bars."""
        self._check_thread()
        depth=getattr(self,'_account_observation_depth',0)
        if depth==0:self._account_observation_values=None
        self._account_observation_depth=depth+1
        try:yield
        finally:
            self._account_observation_depth-=1
            if self._account_observation_depth==0:self._account_observation_values=None

    def _account_values(self):
        if not getattr(self,'_account_observation_depth',0):return self.gateway.account()
        if self._account_observation_values is None:
            self._account_observation_values=dict(self.gateway.account())
        return self._account_observation_values

    def _money(self, name):
        self._check_thread()
        value=self._account_values().get(name)
        if isinstance(value, bool) or value is None or not math.isfinite(float(value)):
            raise ValueError(f'account {name} unavailable')
        return float(value)

    def log_rebalance(self, batch_id, phase, **facts):
        """Write a ``rebalance_batch`` record through the host's trading logger (no-op without monitoring)."""
        logger = getattr(self.gateway, 'logger', None)
        if logger is not None:
            logger.log_rebalance(batch_id, phase, **facts)

    def now_ns(self):
        """Current UTC ns of the native clock (same domain as order events and quote ``ts_init``)."""
        self._check_thread()
        return self.gateway.native_now_ns()

    def quote_executable(self, data, max_age_ns):
        """True when the latest quote of ``data`` is usable for pricing now: present, ``bid > 0``, ``ask >= bid``,
        not older than ``max_age_ns`` (native clock vs quote ``ts_init``) and the instrument is not closed or halted
        (a feed with no status stays usable). The strategy keeps its own pricing and venue-specific pauses."""
        self._check_thread()
        quote = self.getquote(data)
        if quote is None or not (quote['bid'] > 0 and quote['ask'] >= quote['bid']):
            return False
        if self.gateway.native_now_ns() - quote['ts_init'] > max_age_ns:
            return False
        from tradelearn.core.market_status import MARKETCLOSED, MARKETHALT
        return getattr(data, 'marketstatus', None) not in (MARKETCLOSED, MARKETHALT)

    def getpositions(self, data, owned_only=True):
        """Open native positions of ``data``'s instrument as ``[(position_id, 'LONG'|'SHORT', quantity)]`` (a
        hedging account can hold several). ``getposition`` stays the netted single position."""
        self._check_thread()
        return self.gateway.native_positions(getattr(data, '_symbol', None) or getattr(data, '_name', None) or data,
                                             owned_only)

    def log_lifecycle(self, phase, **facts):
        """Write a run-level lifecycle fact (``startup_flatten``/``fatal_stop`` with state engaged|released and an
        optional reason) through the host's trading logger; a no-op without monitoring."""
        logger = getattr(self.gateway, 'logger', None)
        if logger is not None:
            logger.log_lifecycle(phase, **facts)

    def getquote(self, data):
        """Latest bid/ask/mid of a quote-subscribed instrument (``Store.subscribe_quotes``); None before the first."""
        self._check_thread()
        key = getattr(data, '_symbol', None) or getattr(data, '_name', None) or data
        return self.gateway.native_quote(key)

    def get_account_clock(self):
        """``{'ts_event','ts_init'}`` of the latest AccountState (None if the account source has no clock), so a
        strategy can tell the account was updated after an execution."""
        self._check_thread()
        values = self._account_values()
        if 'account_ts_init' not in values:
            return None
        return {'ts_event': values.get('account_ts_event'), 'ts_init': values['account_ts_init']}

    account_clock = property(get_account_clock)

    def getaccount(self):
        """The full authoritative account snapshot (cash, equity, margins, clock) as a plain dict copy."""
        self._check_thread()
        return dict(self._account_values())

    def getcash(self): return self._money('cash')
    get_cash=getcash
    def getvalue(self, datas=None, mkt=False, lever=False):
        self._check_thread()
        # BT routes explicit empty containers through _get_value, which
        # ignores mkt. None alone selects the cached market-only component.
        if datas is not None and not datas:mkt=False
        if not datas and not (mkt or lever):return self._money('equity')
        selected=list(datas) if datas else None
        requests=None
        if selected is not None:
            owner=getattr(self,'owner',None)
            if owner is None:raise RuntimeError('native broker has no running strategy')
            if any(not any(data is owned for owned in owner.datas) for data in selected):
                raise ValueError('selected Data does not belong to this strategy')
            requests=[]
            for data in selected:
                commission=self.getcommissioninfo(data)
                if not commission.stocklike or commission.get_leverage()!=1.:
                    raise ValueError('native cash subset requires unleveraged stocklike valuation')
                price=float(data.close[0])
                if not math.isfinite(price) or price<=0:
                    raise ValueError('selected Data price must be finite and positive')
                requests.append((getattr(data,'_symbol',data._name),price))
        source=getattr(self.gateway,'cash_valuation',None)
        if not callable(source):raise ValueError('authoritative native cash valuation source required')
        cash,values=source(requests)
        if ((requests is not None and len(values)!=len(requests)) or
                isinstance(cash,bool) or not math.isfinite(float(cash)) or
                any(isinstance(value,bool) or not math.isfinite(float(value)) for value in values)):
            raise ValueError('complete finite native cash subset observation required')
        if selected is None:
            # Cash is unleveraged: mkt selects the actual native asset/equity
            # component; lever has no effect on this qualified account model.
            return math.fsum(map(float,values)) if mkt else math.fsum([float(cash),*map(float,values)])
        # Fixed BT returns raw asset value for one Data; multiple selected
        # entries include cash and preserve explicit duplicate entries.
        return float(values[0]) if len(selected)==1 else math.fsum([float(cash),*map(float,values)])
    get_value=getvalue

    @staticmethod
    def _fund_source(snapshot):
        """Read optional source facts, never derive units from account equity."""
        fields = ('fundmode', 'fundvalue', 'fundshares')
        if not any(name in snapshot for name in fields):
            return None
        if not all(name in snapshot for name in fields):
            raise ValueError('complete authoritative account fund facts required')
        if type(snapshot['fundmode']) is not bool:
            raise ValueError('account fundmode must be a boolean')
        values = []
        for name in ('cash', 'equity', 'fundvalue', 'fundshares'):
            value = snapshot.get(name)
            if isinstance(value, bool) or value is None or not math.isfinite(float(value)):
                raise ValueError(f'authoritative account fund {name} unavailable')
            values.append(float(value))
        if values[-1] < 0:
            raise ValueError('authoritative account fundshares cannot be negative')
        return tuple(values)

    def _fund_notification_facts(self):
        self._check_thread()
        return self._fund_source(self._account_values())

    def get_fundmode(self):
        self._check_thread()
        # Absent fund mode selects ordinary equity analysis, not invented NAV.
        if getattr(self.gateway, '_account_provider', ...) is None:
            return False
        snapshot = self._account_values()
        facts = self._fund_source(snapshot)
        return snapshot['fundmode'] if facts is not None else False

    fundmode = property(get_fundmode)

    def get_fundvalue(self):
        facts = self._fund_notification_facts()
        if facts is None:
            raise ValueError('authoritative account fund facts unavailable')
        return facts[2]

    fundvalue = property(get_fundvalue)

    def get_fundshares(self):
        facts = self._fund_notification_facts()
        if facts is None:
            raise ValueError('authoritative account fund facts unavailable')
        return facts[3]

    fundshares = property(get_fundshares)
