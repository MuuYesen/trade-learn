"""The reader image carries only the closure of source_inventory: every module the decoder imports must be in it."""
import json
import shutil
import subprocess
import sys

from leafquant_monitor import source_inventory

RUN_START = {"run": "r1", "seq": 1, "kind": "run_start", "obs": 1797670100000000000,
             "p": {"source": "TESTSRC", "strategy_id": "s", "account_id": "a", "trade_learn": "0.5.7",
                   "nautilus": "2.0.0rc7", "clock_domain": "POSIX_MONOTONIC", "market": "CRYPTO"}}


def test_a_decoder_built_from_the_closure_alone_decodes_a_run_start(tmp_path):
    """run_start validation imports ``log.declared`` lazily: a closure that misses it fails on the first run_start."""
    for name, path in source_inventory.transport_sources().items():
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    code = ("import json,sys; from leafquant_monitor.log import Decoder; "
            "print(Decoder().feed(sys.stdin.read()).kind)")
    result = subprocess.run([sys.executable, "-c", code], input=json.dumps(RUN_START), cwd=tmp_path,
                            env={"PYTHONPATH": str(tmp_path), "PATH": ""}, capture_output=True, text=True)
    assert result.returncode == 0 and result.stdout.strip() == "run_start", result.stderr[-500:]
