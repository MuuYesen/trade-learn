"""Python TWAP execution algorithm registered on the official Nautilus node.

The class only drives Nautilus' own ``ExecutionAlgorithm`` hooks. Slice quantities,
offsets and denial rules come from :func:`tradelearn.core.execution_algo.plan_twap`,
the single implementation also used by the backtest slice table. Nautilus keeps owning
spawning, order state, restoration of refused slices and the risk engine.
"""

from __future__ import annotations

from decimal import Decimal
from typing import Any, Protocol

from nautilus_trader.model import ClientOrderId, ExecAlgorithmId, OrderType, Quantity
from nautilus_trader.trading import ExecutionAlgorithm, ExecutionAlgorithmConfig

from tradelearn.core.execution_algo import QuantitySpec, TwapPlanError, parse_twap_params, plan_twap

__all__ = ["TWAP_ALGORITHM_ID", "ChildIntentSink", "TlTwapAlgorithm", "create_twap_algorithm"]

TWAP_ALGORITHM_ID = "TWAP"


class ChildIntentSink(Protocol):
    """Receives each release before it is handed to Nautilus' risk engine."""

    def before_submit(self, child: Any, primary: Any, *, seq: int, offset_ns: int) -> None: ...


def _decimal(value: Any) -> Decimal:
    return Decimal(str(value))


def quantity_spec(instrument: Any) -> QuantitySpec:
    """Quantity facts of a Nautilus instrument, read exactly as the native algorithm reads them."""
    minimum = instrument.min_quantity
    return QuantitySpec(
        size_precision=int(instrument.size_precision),
        size_increment=_decimal(instrument.size_increment),
        min_quantity=None if minimum is None else _decimal(minimum),
    )


class TlTwapAlgorithm(ExecutionAlgorithm):
    """TWAP with native ``TwapAlgorithm`` semantics (rc7 ``twap.rs``)."""

    def __init__(self, config: ExecutionAlgorithmConfig | None = None):
        super().__init__(config or ExecutionAlgorithmConfig(exec_algorithm_id=TWAP_ALGORITHM_ID))
        self._intent_sink: ChildIntentSink | None = None
        # primary client order id -> (remaining slices as (seq, offset_ns, Quantity), interval_ns)
        self._plans: dict[str, tuple[list[tuple[int, int, Quantity]], int]] = {}

    def set_intent_sink(self, sink: ChildIntentSink | None) -> None:
        """Bind the host's intent writer (the pyo3 base class takes no extra constructor arguments)."""
        self._intent_sink = sink

    # -- hooks -------------------------------------------------------------------------------------

    def on_order(self, order: Any) -> None:
        primary_id = str(order.client_order_id)
        if primary_id in self._plans:
            raise RuntimeError(f"Order {primary_id} already being executed")
        if order.order_type != OrderType.MARKET:
            self.deny_order(order, f"UNSUPPORTED_ORDER_TYPE: {order.order_type}")
            return
        instrument = self.cache.instrument(order.instrument_id)
        if instrument is None:
            self.deny_order(order, f"INSTRUMENT_NOT_FOUND: {order.instrument_id}")
            return
        try:
            horizon, interval = parse_twap_params(order.exec_algorithm_params)
            plan = plan_twap(
                _decimal(order.quantity), horizon, interval, quantity_spec(instrument),
                now_ns=self.clock.timestamp_ns(),
            )
        except TwapPlanError as error:
            self.deny_order(order, f"VALIDATION_FAILED: {error.detail}")
            return
        precision = int(instrument.size_precision)
        if len(plan.slices) == 1:  # whole order: native submits the primary untouched
            self._release(order, order, 0, 0, whole=True)
            return
        slices = [(s.seq, s.offset_ns, Quantity.from_str(f"{s.qty:.{precision}f}")) for s in plan.slices]
        self._plans[primary_id] = (slices, plan.interval_ns)
        self._release_next(order)
        self.clock.set_timer_ns(primary_id, plan.interval_ns)

    def on_time_event(self, event: Any) -> None:
        primary_id = str(event.name)
        primary = self.cache.order(ClientOrderId(primary_id))
        if primary is None or primary.is_closed:
            self._finish(primary_id)
            return
        if primary_id not in self._plans:
            return
        self._release_next(primary)

    def on_stop(self) -> None:
        self.clock.cancel_timers()

    def on_resume(self) -> None:
        for primary_id, (slices, interval_ns) in list(self._plans.items()):
            primary = self.cache.order(ClientOrderId(primary_id))
            if primary is None or primary.is_closed or not slices:
                self._finish(primary_id)
                continue
            self.clock.set_timer_ns(primary_id, interval_ns)

    def on_reset(self) -> None:
        self._plans.clear()

    # -- internals ---------------------------------------------------------------------------------

    def _finish(self, primary_id: str) -> None:
        if primary_id in self.clock.timer_names():
            self.clock.cancel_timer(primary_id)
        self._plans.pop(primary_id, None)

    def _release_next(self, primary: Any) -> None:
        primary_id = str(primary.client_order_id)
        slices, _ = self._plans[primary_id]
        seq, offset_ns, quantity = slices.pop(0)
        if not slices:  # last slice is the primary itself, already reduced to what is left
            self._finish(primary_id)
            self._release(self.cache.order(primary.client_order_id) or primary, primary, seq, offset_ns, whole=False)
            return
        child = self.spawn_market(
            primary, quantity, primary.time_in_force, primary.is_reduce_only, primary.tags,
        )
        self._release(child, primary, seq, offset_ns, whole=False)

    def _release(self, order: Any, primary: Any, seq: int, offset_ns: int, *, whole: bool) -> None:
        if self._intent_sink is not None and not whole and order.client_order_id != primary.client_order_id:
            self._intent_sink.before_submit(order, primary, seq=seq, offset_ns=offset_ns)
        position_id = self.cache.position_id(primary.client_order_id)
        client_id = self.cache.client_id(primary.client_order_id)
        self.submit_order(order, position_id, client_id)


def create_twap_algorithm(*, intent_sink: ChildIntentSink | None = None) -> TlTwapAlgorithm:
    """Algorithm registered by the Store under the fixed ``TWAP`` id."""
    algorithm = TlTwapAlgorithm(ExecutionAlgorithmConfig(exec_algorithm_id=ExecAlgorithmId(TWAP_ALGORITHM_ID)))
    algorithm.set_intent_sink(intent_sink)
    return algorithm
