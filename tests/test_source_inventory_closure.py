"""The reader image carries only the closure of source_inventory: every module the decoder or contract imports must be in it."""
import importlib
import json
import shutil
import subprocess
import sys

from leafquant_monitor import source_inventory

RUN_START = {"run": "r1", "seq": 1, "kind": "run_start", "obs": 1797670100000000000,
             "p": {"source": "TESTSRC", "strategy_id": "s", "account_id": "a", "trade_learn": "0.5.6",
                   "nautilus": "2.0.0rc7", "clock_domain": "POSIX_MONOTONIC", "market": "CRYPTO"}}


def test_closure_imports_all_modules_and_decodes_run_start(tmp_path):
    """run_start validation imports ``log.declared`` lazily; source_file_contract resolves storage formats."""
    for name, path in source_inventory.transport_sources().items():
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    code = (
        "import importlib, json, sys; "
        "import leafquant_monitor; "
        "[importlib.import_module(m) for m in ("
        "'leafquant_monitor.sqs_transport', 'leafquant_monitor.source_file_contract', "
        "'leafquant_monitor.source_file_sender', 'leafquant_monitor.archive_receipt_client', "
        "'leafquant_monitor.filesystem', 'leafquant_monitor.log', "
        "'leafquant_monitor.log.decode', 'leafquant_monitor.log.declared', "
        "'leafquant_monitor.log.render', 'leafquant_monitor.log.timing')]; "
        "from leafquant_monitor.log import Decoder; "
        "from leafquant_monitor.source_file_contract import storage_content_kind; "
        "assert storage_content_kind('jsonl') == 'log_jsonl'; "
        "print(Decoder().feed(sys.stdin.read()).kind)"
    )
    result = subprocess.run([sys.executable, "-c", code], input=json.dumps(RUN_START), cwd=tmp_path,
                            env={"PYTHONPATH": str(tmp_path), "PATH": ""}, capture_output=True, text=True)
    assert result.returncode == 0 and result.stdout.strip() == "run_start", result.stderr[-500:]
