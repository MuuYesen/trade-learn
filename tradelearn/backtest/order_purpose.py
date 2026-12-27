"""Order intent metadata shared by strategy facades."""

from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from math import isfinite
import weakref

_TARGET = ContextVar("tradelearn_order_target", default=None)
_REPLACEMENT = ContextVar("tradelearn_order_replacement", default=None)
# Lineage lives beside the order so the user-visible ``order.info`` stays untouched.
_RETAINED = {}


def _active(variable, owner):
    scope = variable.get()
    return scope[1] if scope is not None and scope[0] is owner and scope[2] else None


@contextmanager
def _scope(variable, owner, value):
    scope = [owner, value, True]
    token = variable.set(scope)
    try:
        yield
    finally:
        scope[2] = False
        variable.reset(token)


@contextmanager
def target_order_scope(owner, kind, target):
    """Keep the outer public target when target helpers call one another."""
    if _active(_TARGET, owner) is not None:
        yield
    else:
        with _scope(_TARGET, owner, {"type": kind, "value": float(target)}):
            yield


def target_order(kind):
    """Bind an order_target method's target to nested submissions."""

    def decorate(method):
        @wraps(method)
        def wrapped(self, data=None, target=0, *args, **kwargs):
            with target_order_scope(self, kind, target):
                return method(self, data, target, *args, **kwargs)

        return wrapped

    return decorate


def _lookup_order(owner, client_oid):
    lookup = getattr(owner.broker, "lookup_order", None)
    if callable(lookup):
        return lookup(client_oid)
    history = getattr(owner.broker, "get_orders_history", None)
    if callable(history):
        return next(
            (order for order in reversed(history()) if order.info.get("client_oid") == client_oid),
            None,
        )
    return None


@contextmanager
def replacement_order(owner, order):
    """Bind the old order while the caller submits a replacement with a fresh ID."""
    if isinstance(order, str):
        order = _lookup_order(owner, order)
    if _retained(order) is None:
        raise ValueError("replacement requires an order or client_oid with retained intent")
    with _scope(_REPLACEMENT, owner, order):
        yield


def _retained(order):
    return None if order is None else _RETAINED.get(id(order))


def _identifiers(order):
    result = {"ref": order.ref} if hasattr(order, "ref") else {}
    client_oid = getattr(order, "info", {}).get("client_oid")
    if client_oid is not None:
        result["client_oid"] = client_oid
    return result


def submission_details(owner, data, controls, signed_size):
    """Capture signed position and the intent inherited by this submission."""
    replacement = _active(_REPLACEMENT, owner)
    if replacement is None and controls.get("client_oid"):
        candidate = _lookup_order(owner, controls["client_oid"])
        if _retained(candidate) is not None:
            replacement = candidate
    parent = controls.get("parent")
    parent_context = _retained(parent)
    replacement_context = _retained(replacement)
    target = _active(_TARGET, owner)
    # An existing order relationship takes precedence over the surrounding call.
    intent = (
        parent_context
        or replacement_context
        or {"purpose": "rebalance" if target is not None else "trade", "target": target}
    )
    pre_position = None
    if callable(getattr(owner.broker, "getposition", None)):
        try:
            size = float(owner.getposition(data).size)
            if isfinite(size):
                pre_position = size
        except Exception:  # silent-except: pre_position stays null in the recorded order details, which is the visible degraded state
            # An optional context read must not change whether an order can be sent.
            pass
    details = dict(intent, pre_position=pre_position)
    if (target is not None and target["type"] in {"value", "percent", "weight"}
            and parent is None and replacement is None and not getattr(owner, "_bt_minperiods", False)):
        details["target_pending_size"] = owner._target_pending_size(data)
    details["target_position"] = (
        pre_position + signed_size
        if pre_position is not None and intent["purpose"] == "rebalance"
        else None
    )
    if parent is not None:
        details["parent_order"] = _identifiers(parent)
    if replacement is not None:
        details["replaces"] = _identifiers(replacement)
    return details


def retain_order_intent(order, details):
    """Retain only lineage data for later bracket and replacement submissions."""
    key = id(order)
    if key not in _RETAINED:
        try:
            weakref.finalize(order, _RETAINED.pop, key, None)
        except TypeError:
            return
    _RETAINED[key] = {name: details[name] for name in ("purpose", "target")}


def cancellation_details(order):
    """Attach available intent to the cancellation observation."""
    return dict(_retained(order) or {}, order=order)
