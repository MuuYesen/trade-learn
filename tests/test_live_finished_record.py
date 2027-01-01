"""``stopped``/``finished`` is written only when the program ends its own run: not on a signal, not on an error."""
import asyncio
import os
import signal
from types import SimpleNamespace as NS

import pytest

pytest.importorskip("nautilus_trader")

from tradelearn_runtime.store import NautilusStore


async def _drained():
    return None


def run(during, handler=None):
    written = []
    store = NS(_close_adapter=None)
    store._host = None
    host = NS(frontend=None, drain=_drained,
              logger=NS(log_lifecycle=lambda phase, reason=None: written.append((phase, reason)), finish_delivery=lambda: None),
              _release_runtime_owner=lambda: None)

    async def run_async():
        during(store)
        await asyncio.sleep(0)

    store._make_host = lambda engine: host
    store._build_node = lambda: NS(handle=lambda: NS(stop=lambda: None), add_strategy=lambda s: None,
                                   run_async=run_async, dispose=lambda: None)
    store.register_exec_algorithms = lambda node: None
    store.stop = lambda reason=None: NautilusStore.stop(store, reason)
    store._record_finished = lambda: NautilusStore._record_finished(store)
    store._record_stop = lambda error: None
    previous = signal.signal(signal.SIGTERM, handler) if handler else None
    try:
        asyncio.run(NautilusStore._run_native(store, NS()))
    finally:
        if handler:
            signal.signal(signal.SIGTERM, previous)
    return written


def test_a_program_that_stops_its_own_run_is_finished():
    assert run(lambda store: store.stop()) == [("stopped", "finished")]


def test_a_node_that_ends_without_being_asked_is_not_finished():
    assert run(lambda store: None) == []


@pytest.mark.skipif(os.name == "nt", reason="POSIX signals")
def test_a_handled_sigterm_is_not_finished_and_the_handler_still_runs():
    received = []

    def during(store):
        os.kill(os.getpid(), signal.SIGTERM)
        store.stop()

    assert run(during, handler=lambda number, frame: received.append(number)) == []
    assert received == [signal.SIGTERM]


@pytest.mark.skipif(os.name == "nt", reason="POSIX signals")
def test_ctrl_c_is_not_finished():
    def during(store):
        os.kill(os.getpid(), signal.SIGINT)
        store.stop()

    with pytest.raises(KeyboardInterrupt):
        run(during)


def test_an_error_is_not_finished():
    def during(store):
        store.stop()
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        run(during)
