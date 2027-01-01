"""Public distribution includes real component sources, not checkout forwards."""
from pathlib import Path
import ast
try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

ROOT = Path(__file__).resolve().parents[1]


def test_public_distribution_contains_logger_recorder_and_neutral_bridge():
    for relative in ('leafquant_monitor/logger.py', 'leafquant_monitor/tradelearn.py',
                     'tradelearn_runtime/broker.py', 'tradelearn_runtime/execution.py',
                     'leafquant_monitor/filesystem.py'):
        assert (ROOT / relative).is_file(), relative
        ast.parse((ROOT / relative).read_text())
    metadata = tomllib.loads((ROOT / 'pyproject.toml').read_text())
    assert 'nautilus' in metadata['project']['optional-dependencies']
    assert not any('nautilus' in dep.lower() for dep in metadata['project']['dependencies'])


def test_bridge_rejects_unsupported_python_without_importing_nautilus():
    import subprocess, sys
    code = "import sys; sys.version_info=(3,12,0); import tradelearn_runtime.execution"
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
    assert result.returncode != 0
    assert 'requires Python 3.13 or 3.14' in result.stderr


def test_bridge_missing_dependency_is_explicit():
    import subprocess, sys
    code = """import sys, importlib.abc
sys.version_info=(3,13,0)
class Block(importlib.abc.MetaPathFinder):
 def find_spec(self,name,path=None,target=None):
  if name=='nautilus_trader': raise ModuleNotFoundError(name=name)
sys.meta_path.insert(0,Block())
import tradelearn_runtime.execution
"""
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
    assert result.returncode != 0
    assert 'requires the verified trade-learn[nautilus] dependency' in result.stderr


def test_protocol_only_closure_contains_platform_io_without_native_dependency():
    from leafquant_monitor.source_inventory import transport_sources
    sources = transport_sources()
    # transport modules, the reader side (leafquant_monitor.log decode/declared/emit/execution/render/reports/timing and its
    # format.json) and the adapter descriptors (reader, schema, official descriptors) that source_file_contract reads
    assert len(sources) == 26 and "leafquant_monitor/log/format.json" in sources
    assert {"leafquant_monitor/log/reports.py", "leafquant_monitor/snapshots.py", "leafquant_monitor/_diagnostics.py"} <= set(sources)
    assert {"leafquant_monitor/log/declared.py", "leafquant_monitor/log/execution.py",
            "leafquant_monitor/adapters/__init__.py",
            "leafquant_monitor/adapters/descriptor.schema.json",
            "leafquant_monitor/adapters/official/ibkr.json"} <= set(sources)
    assert "leafquant_monitor/filesystem.py" in sources
    helper = ast.parse(sources["leafquant_monitor/filesystem.py"].read_text())
    assert not any(isinstance(n, ast.ImportFrom) and n.module
                   and n.module.startswith(("tradelearn", "nautilus_trader"))
                   for n in ast.walk(helper))
