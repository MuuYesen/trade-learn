"""No strategy ID configured: the platform strategy ID is the strategy class name; two live runs of one class on one account refuse."""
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
            if isinstance(row, dict) and row.get("kind") == "run_start":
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
    from tradelearn_runtime.store import NautilusStore
    directory = Path(NautilusStore._strategy_id_lock_dir)  # the suite's per-test lock directory
    directory.mkdir(exist_ok=True)
    with open(directory / _lock_name("Twin"), "w") as held:  # another process running class Twin on the same account
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(ValueError, match="改一个不同的类名"):
            _run(tmp_path, monkeypatch, strategy_name="Twin")
        (tmp_path / "b").mkdir()
        _run(tmp_path / "b", monkeypatch, strategy_name="Twin", monitor={"strategy_id": "Twin-B"})  # an explicit ID is fine
    _run(tmp_path, monkeypatch, strategy_name="Twin")  # the first run ended: the name is free again


def _lock_name(sid, account="BINANCE-001"):
    from hashlib import sha256
    return f"{sid}.{sha256(account.encode()).hexdigest()[:8]}.lock"


def test_explicit_strategy_config_is_untouched(tmp_path, monkeypatch):
    from nautilus_trader.config import StrategyConfig
    from nautilus_trader.model import StrategyId
    start = _run_start(_run(tmp_path, monkeypatch, strategy_name="Anything",
                            store_kwargs={"strategy_config": StrategyConfig(strategy_id=StrategyId("MT5ICSECOND-001"))}))
    assert start["strategy_id"] == start["framework_strategy_id"] == "MT5ICSECOND-001"


def _claimant(name, account="BINANCE-001"):
    from tradelearn_runtime.store import NautilusStore
    store = NautilusStore.__new__(NautilusStore)
    store._default_strategy_id = name
    store.account_id = account
    return store


def test_the_lock_is_machine_wide_by_default_and_same_name_still_refuses(tmp_path, monkeypatch):
    """Unset, the lock directory is the one machine-wide location; the suite's per-test override must not change that
    semantic: a second claim of one name refuses, a different name does not, and release frees the name."""
    import tempfile

    from tradelearn_runtime.store import NautilusStore
    monkeypatch.setattr(NautilusStore, "_strategy_id_lock_dir", None)
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path))
    first, second, other = _claimant("Dup"), _claimant("Dup"), _claimant("Other")
    first._claim_default_strategy_id()
    assert (tmp_path / "tradelearn-strategy-ids" / _lock_name("Dup")).exists()
    elsewhere = _claimant("Dup", "BINANCE-002")
    elsewhere._claim_default_strategy_id()                      # the same class on another account is free
    elsewhere._strategy_id_lock.close()
    with pytest.raises(ValueError, match="already running on account"):
        second._claim_default_strategy_id()
    other._claim_default_strategy_id()
    first._strategy_id_lock.close()
    second._claim_default_strategy_id()
    for store in (second, other):
        store._strategy_id_lock.close()


def test_the_lock_directory_can_be_moved_for_isolation(tmp_path, monkeypatch):
    from tradelearn_runtime.store import NautilusStore
    monkeypatch.setattr(NautilusStore, "_strategy_id_lock_dir", str(tmp_path / "private"))
    store = _claimant("Moved")
    store._claim_default_strategy_id()
    assert (tmp_path / "private" / _lock_name("Moved")).exists()
    store._strategy_id_lock.close()


def test_a_class_named_in_another_script_gets_a_stable_ascii_id_and_keeps_its_name_as_display_name(tmp_path, monkeypatch):
    from hashlib import sha256
    expected = "S-" + sha256("双均线策略".encode()).hexdigest()[:8]
    for folder in ("first", "second"):                        # every start, every state directory: the same ID
        (tmp_path / folder).mkdir()
        start = _run_start(_run(tmp_path / folder, monkeypatch, strategy_name="双均线策略"))
        assert (start["strategy_id"], start["framework_strategy_id"]) == (expected, expected + "-001")
        assert start["display_name"] == "双均线策略"
    (tmp_path / "named").mkdir()
    start = _run_start(_run(tmp_path / "named", monkeypatch, strategy_name="双均线策略", monitor={"display_name": "我的均线"}))
    assert (start["strategy_id"], start["display_name"]) == (expected, "我的均线")
    (tmp_path / "own").mkdir()
    start = _run_start(_run(tmp_path / "own", monkeypatch, strategy_name="双均线策略", monitor={"strategy_id": "my-ma"}))
    assert start["strategy_id"] == "my-ma"


def test_an_ascii_class_name_keeps_exactly_its_id_and_gains_no_display_name(tmp_path, monkeypatch):
    for name in ("SampleMomentum", "Sample_Momentum2", "IC"):
        (tmp_path / name).mkdir()
        start = _run_start(_run(tmp_path / name, monkeypatch, strategy_name=name))
        assert (start["strategy_id"], start["framework_strategy_id"]) == (name, name + "-001")
        assert "display_name" not in start


def test_two_live_runs_of_one_non_ascii_class_are_refused_like_any_other(tmp_path, monkeypatch):
    import fcntl
    import os
    from hashlib import sha256
    from pathlib import Path
    from tradelearn_runtime.store import NautilusStore
    directory = Path(NautilusStore._strategy_id_lock_dir)
    directory.mkdir(exist_ok=True)
    with open(directory / _lock_name("S-" + sha256("动量".encode()).hexdigest()[:8]), "w") as held:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(ValueError, match="改一个不同的类名"):
            _run(tmp_path, monkeypatch, strategy_name="动量")


def test_sending_without_a_time_zone_is_refused_at_start_and_local_logging_is_not(tmp_path, monkeypatch):
    credentials = {"access_key_id": "a", "secret_access_key": "b"}
    with pytest.raises(ValueError, match="timezone"):
        _run(tmp_path, monkeypatch, monitor={"credentials": credentials, "display_name": "我的策略"})
    (tmp_path / "local").mkdir()
    _run(tmp_path / "local", monkeypatch, monitor={"display_name": "我的策略"})   # nothing is sent: no time zone needed



def test_sending_trading_days_without_a_calendar_is_refused_with_how_to_write_it(tmp_path, monkeypatch):
    credentials = {"access_key_id": "a", "secret_access_key": "b"}
    with pytest.raises(ValueError, match='"calendar": "XNYS"'):
        _run(tmp_path, monkeypatch, monitor={"credentials": credentials, "timezone": "America/New_York",
                                             "trading_calendar": "trading_days"})


def test_a_strategy_config_without_an_id_keeps_its_settings_and_takes_the_class_name(tmp_path, monkeypatch):
    from nautilus_trader.config import StrategyConfig
    from nautilus_trader.model import OmsType
    kept = []
    start = _run_start(_run(tmp_path, monkeypatch, strategy_name="Hedger", keep=kept,
                            store_kwargs={"strategy_config": StrategyConfig(oms_type=OmsType.NETTING)}))
    assert start["strategy_id"] == "Hedger" and start["framework_strategy_id"] == "Hedger-001"
    assert kept[0].strategy_config.oms_type == OmsType.NETTING
