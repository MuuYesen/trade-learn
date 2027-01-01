"""The default local-log directory is written down once: the writer (NautilusStore) and the reader (`tradelearn logs`) share it."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LITERAL = ".tradelearn/nautilus"


def test_default_log_dir_is_one_constant_shared_by_store_and_logs_cli() -> None:
    from leafquant_monitor.log import cli
    from leafquant_monitor.log.root import DEFAULT_STATE_DIR

    assert DEFAULT_STATE_DIR == LITERAL
    assert cli.DEFAULT_ROOT == Path(DEFAULT_STATE_DIR)
    # the runtime needs Python 3.13+, so read its source instead of importing it
    store = (ROOT / "tradelearn_runtime/store.py").read_text(encoding="utf-8")
    assert "from leafquant_monitor.log.root import DEFAULT_STATE_DIR" in store
    assert "state_dir or DEFAULT_STATE_DIR" in store


def test_no_other_source_file_repeats_the_default_log_dir() -> None:
    offenders = []
    for package in ("tradelearn", "tradelearn_runtime", "leafquant_monitor"):
        for path in (ROOT / package).rglob("*.py"):
            if path.name == "root.py" and path.parent.name == "log":
                continue
            if LITERAL in path.read_text(encoding="utf-8"):
                offenders.append(path.relative_to(ROOT).as_posix())
    assert not offenders, offenders
