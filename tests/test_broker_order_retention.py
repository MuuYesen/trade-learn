"""The live broker forgets orders closed for the retention time; never open, linked or position-holding ones."""
from types import SimpleNamespace

from tradelearn.core.retention import ORDER_RETENTION_SECONDS
from tradelearn_runtime.broker import NautilusBroker

DAY = 86400 * 10**9


class Order:
    def __init__(self, oid, alive=False, group=None):
        self.info, self._alive = dict(client_oid=oid), alive
        if group:
            self._group_root = group

    def alive(self):
        return self._alive


def broker(*orders):
    result = NautilusBroker(SimpleNamespace())
    result.runtime = SimpleNamespace(step_broker=lambda *a, **k: None)
    for order in orders:
        oid = order.info['client_oid']
        result._orders[oid] = order
        result._owners[oid] = object()
        result._seen[(oid, 'e1')] = ()
        result._notify(None, order)
    return result


def test_only_old_closed_orders_leave_and_their_replay_keys_with_them():
    b = broker(Order('done'), Order('working', alive=True), Order('parent', group='G'), Order('child', alive=True, group='G'),
               Order('old-group', group='H'), Order('old-group-2', group='H'), Order('opened-position'), Order('unknown'))
    b._unresolved.add('unknown')
    now = max(b._closed_ns.values())
    b.expire_orders(lambda: ['opened-position'], now + DAY)
    assert len(b._orders) == 8
    b.expire_orders(lambda: ['opened-position'], now + 4 * DAY)
    kept = {'working', 'parent', 'child', 'opened-position', 'unknown'}
    assert set(b._orders) == set(b._owners) == {key[0] for key in b._seen} == kept
    assert [o.info['client_oid'] for o in b.get_orders_history()] == ['working', 'parent', 'child', 'opened-position', 'unknown']


def test_volume_never_fails_and_memory_returns():
    b = broker(*[Order(f'o{n}') for n in range(5000)])
    b.expire_orders(lambda: [], max(b._closed_ns.values()) + ORDER_RETENTION_SECONDS * 10**9 + 10**9)
    assert not b._orders and not b._seen and not b._closed_ns


def test_cancelling_a_forgotten_order_by_its_id_is_ignored():
    def refuse(_):
        raise ValueError('cancel requires this strategy/account native order')

    b = broker(Order('done'))
    b.gateway = SimpleNamespace(cancel=refuse, lookup_order=lambda oid: None)
    b.expire_orders(lambda: [], max(b._closed_ns.values()) + 4 * DAY)
    assert b.cancel('done') is None
