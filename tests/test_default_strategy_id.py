"""No strategy ID configured: the platform strategy ID is the strategy class name; two live runs of one class refuse."""
import json

import pytest

pytest.importorskip("nautilus_trader")

from tests.test_default_local_log import _run


def _run_start(logs):
    for path in sorted(p for p in logs.rglob("*") if p.is_file()):
        for line in path.read_text(errors="ignore").splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if row.get("kind") == "run_start":
                return row["p"]
    raise AssertionError("no run_start written")


def test_undeclared_id_is_the_class_name(tmp_path, monkeypatch):
    start = _run_start(_run(tmp_path, monkeypatch, strategy_name="SampleMomentum"))
    assert start["strategy_id"] == "SampleMomentum"
    assert start["framework_strategy_id"] == "SampleMomentum-001"


def test_declared_id_wins_and_declares_intervals(tmp_path, monkeypatch):
    start = _run_start(_run(tmp_path, monkeypatch, monitor={
        "strategy_id": "MT5ICSECOND-001", "decision_interval_ns": 1_000_000_000, "expected_order_interval_seconds": 3600}))
    assert start["strategy_id"] == "MT5ICSECOND-001"
    assert start["decision_interval_ns"] == 1_000_000_000
    assert start["expected_order_interval_seconds"] == 3600


def test_a_second_live_run_of_one_class_without_an_id_is_refused(tmp_path, monkeypatch):
    import fcntl
    import os
    from pathlib import Path
    directory = Path(os.environ["TRADELEARN_STRATEGY_ID_LOCK_DIR"])  # the suite's per-test lock directory
    directory.mkdir(exist_ok=True)
    with open(directory / "Twin.lock", "w") as held:  # another process running class Twin
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(ValueError, match="同类多实例请设置策略 ID"):
            _run(tmp_path, monkeypatch, strategy_name="Twin")
        (tmp_path / "b").mkdir()
        _run(tmp_path / "b", monkeypatch, strategy_name="Twin", monitor={"strategy_id": "Twin-B"})  # an explicit ID is fine
    _run(tmp_path, monkeypatch, strategy_name="Twin")  # the first run ended: the name is free again


def test_explicit_strategy_config_is_untouched(tmp_path, monkeypatch):
    from nautilus_trader.config import StrategyConfig
    from nautilus_trader.model import StrategyId
    start = _run_start(_run(tmp_path, monkeypatch, strategy_name="Anything",
                            store_kwargs={"strategy_config": StrategyConfig(strategy_id=StrategyId("MT5ICSECOND-001"))}))
    assert start["strategy_id"] == start["framework_strategy_id"] == "MT5ICSECOND-001"


def _claimant(name):
    from tradelearn_runtime.store import NautilusStore
    store = NautilusStore.__new__(NautilusStore)
    store._default_strategy_id = name
    return store


def test_the_lock_is_machine_wide_by_default_and_same_name_still_refuses(tmp_path, monkeypatch):
    """Unset, the lock directory is the one machine-wide location; the suite's per-test override must not change that
    semantic: a second claim of one name refuses, a different name does not, and release frees the name."""
    import tempfile

    monkeypatch.delenv("TRADELEARN_STRATEGY_ID_LOCK_DIR")
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path))
    first, second, other = _claimant("Dup"), _claimant("Dup"), _claimant("Other")
    first._claim_default_strategy_id()
    assert (tmp_path / "tradelearn-strategy-ids" / "Dup.lock").exists()
    with pytest.raises(ValueError, match="already running here"):
        second._claim_default_strategy_id()
    other._claim_default_strategy_id()
    first._strategy_id_lock.close()
    second._claim_default_strategy_id()
    for store in (second, other):
        store._strategy_id_lock.close()


def test_the_lock_directory_can_be_moved_for_isolation(tmp_path, monkeypatch):
    monkeypatch.setenv("TRADELEARN_STRATEGY_ID_LOCK_DIR", str(tmp_path / "private"))
    store = _claimant("Moved")
    store._claim_default_strategy_id()
    assert (tmp_path / "private" / "Moved.lock").exists()
    store._strategy_id_lock.close()
