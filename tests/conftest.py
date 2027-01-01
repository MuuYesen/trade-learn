"""Suite-wide hygiene for unsendable native (PyO3) objects."""
import gc

import pytest


@pytest.fixture(autouse=True)
def _collect_native_garbage_on_the_owner_thread():
    """Native Nautilus objects left in reference cycles by a finished test are freed whenever the cyclic GC next
    runs, which may be a worker thread of a later test ("... is unsendable, but is being dropped on another thread",
    surfaced as an unraisable-exception failure in an unrelated test). Collect them here, on the main thread, so a
    test never inherits its predecessor's garbage."""
    yield
    gc.collect()


@pytest.fixture(autouse=True)
def _fixture_venues_without_a_descriptor_name_their_own_source(monkeypatch, request):
    """The Store takes its log source from the adapter descriptor and refuses an account without one (7.2). The
    suite's Nautilus fixtures run on a venue that has no descriptor (BINANCE); in the tests only, such an account
    names its source after its venue so those tests need not declare one. Described accounts are never touched."""
    if request.module.__name__.endswith(('test_store_default_source', 'test_store_main_source')):
        yield  # those modules test the real descriptor lookup
        return
    try:
        from tradelearn_runtime.store import NautilusStore
    except (ImportError, RuntimeError):  # no Nautilus in this environment (the bridge refuses to import)
        yield
        return
    original = NautilusStore._descriptor_source

    def source(self):
        try:
            return original(self)
        except ValueError:
            return self.account_id.split('-', 1)[0]

    monkeypatch.setattr(NautilusStore, '_descriptor_source', source)
    yield


@pytest.fixture(autouse=True)
def _strategy_id_locks_are_private_to_each_test(monkeypatch, tmp_path_factory):
    """The class-name strategy-ID lock is one machine-wide directory in production (that is what makes a second
    same-name start refuse). Tests name their strategy classes alike, so under -n auto, or beside another session
    on the same machine, they would take each other's locks: give every test its own lock directory."""
    try:
        from tradelearn_runtime.store import NautilusStore
    except (ImportError, RuntimeError):  # no nautilus extra or Python < 3.13: nothing can take a lock
        yield
        return
    monkeypatch.setattr(NautilusStore, "_strategy_id_lock_dir", str(tmp_path_factory.mktemp("strategy-id-locks")))
    yield
