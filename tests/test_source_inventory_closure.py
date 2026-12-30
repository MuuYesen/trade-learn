"""The reader image carries only the closure of source_inventory: every internal import must be inside it."""
import ast
import json
import shutil
import subprocess
import sys

from leafquant_monitor import source_inventory

RUN_START = {"run": "r1", "seq": 1, "kind": "run_start", "obs": 1797670100000000000,
             "p": {"source": "TESTSRC", "strategy_id": "s", "account_id": "a", "trade_learn": "0.5.7",
                   "nautilus": "2.0.0rc7", "clock_domain": "POSIX_MONOTONIC", "market": "CRYPTO"}}


def _package_of(name):
    return name.rsplit("/", 1)[0] if "/" in name else ""


def test_every_internal_import_of_the_closure_modules_is_inside_the_closure():
    """Static: parse each module (lazy imports inside functions too) and resolve its relative imports."""
    closure = source_inventory.transport_sources()
    for name, path in closure.items():
        if not name.endswith(".py"):
            continue
        package = _package_of(name)
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not (isinstance(node, ast.ImportFrom) and node.level):
                continue
            base = package.split("/")
            if node.level > 1:
                base = base[: len(base) - (node.level - 1)]
            target = "/".join(base + (node.module.split(".") if node.module else []))
            imported = [f"{target}/{alias.name}" for alias in node.names]
            assert (f"{target}.py" in closure or f"{target}/__init__.py" in closure
                    or any(f"{item}.py" in closure or f"{item}/__init__.py" in closure for item in imported)), (
                f"{name} imports {target} (line {node.lineno}) which is not in the closure")


def test_a_package_built_from_the_closure_alone_imports_decodes_and_reads_the_adapter_registry(tmp_path):
    """Runtime: only the closure files exist; import them all, decode a run_start, read the adapter registry."""
    closure = source_inventory.transport_sources()
    for name, path in closure.items():
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    # the image build exports the descriptors of adapters it does not install into adapters/extra
    exported = json.loads((tmp_path / "leafquant_monitor/adapters/official/ibkr.json").read_text())
    exported.update(name="xtra", venue="XTRA", source="XTRA")
    (tmp_path / "leafquant_monitor/adapters/extra").mkdir()
    (tmp_path / "leafquant_monitor/adapters/extra/xtra.json").write_text(json.dumps(exported))
    modules = [name[:-3].replace("/__init__", "").replace("/", ".") for name in closure
               if name.endswith(".py")]
    code = ("import importlib, json, sys\n"
            f"for module in {modules!r}:\n    importlib.import_module(module)\n"
            "from leafquant_monitor.log import Decoder\n"
            "from leafquant_monitor.log.reports import account_balance  # monitor_core imports it at module top\n"
            "from leafquant_monitor import adapters, source_file_contract\n"
            "kinds = (source_file_contract.storage_content_kind('jsonl'),\n"
            "         source_file_contract.storage_content_kind('ibkr_native_snapshot'),\n"
            "         source_file_contract.storage_content_kind('xtra_native_snapshot'))\n"
            "print(Decoder().feed(sys.stdin.read()).kind, len(adapters.registry()) >= 3, kinds)\n")
    result = subprocess.run([sys.executable, "-c", code], input=json.dumps(RUN_START), cwd=tmp_path,
                            env={"PYTHONPATH": str(tmp_path), "PATH": ""}, capture_output=True, text=True)
    assert result.returncode == 0 and result.stdout.strip() == "run_start True ('log_jsonl', 'json', 'json')", \
        result.stderr[-600:]
