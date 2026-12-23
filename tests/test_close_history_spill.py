"""NautilusBroker.close_history_spill: the single shutdown call of the durable terminal-order history."""
import pytest

from tradelearn_runtime.broker_history import ORDERS

from tests.test_broker_history_spill import runtime, trade


def test_close_flushes_terminal_orders_closes_the_store_and_is_idempotent(tmp_path):
    r, broker = runtime(tmp_path, hot_terminal=256, batch=32)
    trade(r, broker, 3)
    store = broker._history_spill.store
    broker.close_history_spill()
    assert store._closed is True
    broker.close_history_spill()  # second call: nothing to do, no error


def test_without_a_spill_close_does_nothing():
    r, broker = runtime(directory=None)
    assert broker._history_spill is None
    broker.close_history_spill()


def test_a_history_in_error_raises_and_the_store_is_still_closed(tmp_path):
    r, broker = runtime(tmp_path, hot_terminal=256, batch=32)
    trade(r, broker, 1)
    spill = broker._history_spill
    spill.error = "DurabilityUnavailable: injected"
    with pytest.raises(RuntimeError, match="did not durably flush: DurabilityUnavailable"):
        broker.close_history_spill()
    assert spill.store._closed is True


def test_the_flushed_orders_survive_a_reopen(tmp_path):
    r, broker = runtime(tmp_path, hot_terminal=256, batch=32)
    trade(r, broker, 2)
    assert list(broker._history_spill.store.seq_keys(ORDERS)) == []  # nothing is durable before the flush (hot window)
    broker.close_history_spill()
    r2, broker2 = runtime(tmp_path, hot_terminal=256, batch=32)
    assert len(list(broker2._history_spill.store.seq_keys(ORDERS))) == 2
    broker2.close_history_spill()
