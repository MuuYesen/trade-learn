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
