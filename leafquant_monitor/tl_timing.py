"""Raw TL callback boundaries; no durations, execution facts or retained market objects."""
from collections.abc import Mapping
from tradelearn.core.observation_clock import CLOCK_DOMAIN


def _intent_details(details):
    from .tradelearn import _intent_details as convert
    return convert(details)

ORIGIN = 'TL_CALLBACK_ENTRY_V1'


def _point(event):
    if any(type(v) is not int or v <= 0 for v in (event.observed_mono_ns, event.observed_ts_ns)):
        return None
    return dict(observed_mono_ns=event.observed_mono_ns, observed_ts_ns=event.observed_ts_ns)


def _order(event):
    value = event.details.get('order')
    if value is None:
        args = event.details.get('args', ())
        value = args[0] if args else None
    return value if isinstance(value, Mapping) else {}


class TLBoundaryTiming:
    def __init__(self, logger):
        self.logger = logger
        self.clock_domain = CLOCK_DOMAIN

    def observe(self, event):
        if event.name == 'intent.submit_order' and event.phase == 'before':
            # The TL entry clock of this decision, stashed for the order_intent written just before the order reaches
            # Nautilus (the client order id exists only then). Taken once by the strategy's submit.
            point = _point(event)
            parent = event.callback_context or {}
            market = None
            ingress = parent.get('market_entry_clock')
            if (parent.get('callback') in {'business.next', 'business.prenext'} and
                    isinstance(ingress, (tuple, list)) and len(ingress) == 2):
                market = dict(callback=parent.get('market_callback'),
                    observed_mono_ns=ingress[0], observed_ts_ns=ingress[1],
                    symbol=parent.get('symbol'), sequence=parent.get('sequence'),
                    ts_event_ns=parent.get('ts_event_ns'), business_callback=parent['callback'],
                    business_callback_mono_ns=parent.get('observed_mono_ns'),
                    business_callback_ts_ns=parent.get('observed_ts_ns'))
            self.logger._pending_tl_entry = None if point is None else dict(
                point, market_callback_entry=market, details=_intent_details(event.details))
        elif event.name == 'business.notify_order' and event.phase == 'before':
            self._notify(event, _point(event))
        # Successful market callbacks establish scope but write no per-tick log.
        # No per-CID cache or pending submission stack is retained by this observer.

    def _notify(self, event, point):
        if point is None:
            return
        order = _order(event)
        info = order.get('info') or {}
        cid = info.get('client_oid') or order.get('client_oid')
        if not isinstance(cid, str) or not cid:
            return  # Never guess a CID from a local ref or a similar order.
        evidence = info.get('native_evidence')
        fields = dict(client_order_id=cid, instrument_id=info.get('symbol'),
                      status=None if order.get('status') is None else str(order.get('status')),
                      cumulative_filled_qty=(order.get('executed') or {}).get('size'),
                      trade_ids=list(evidence.get('trade_ids', ())) if isinstance(evidence, Mapping) else None)
        self.logger.record('order_notify', fields, observed_ts_ns=point['observed_ts_ns'],
                           observed_mono_ns=point['observed_mono_ns'])
