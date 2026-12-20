"""The published closure must import on its own: a role image copies exactly these files and nothing else."""
import shutil
import subprocess
import sys

from leafquant_monitor.source_inventory import transport_sources


def test_closure_contains_the_log_package_and_its_format_file():
    names = set(transport_sources())
    assert "leafquant_monitor/log/__init__.py" in names and "leafquant_monitor/log/format.json" in names


def test_closure_imports_the_log_reader_in_isolation(tmp_path):
    for relative, original in transport_sources().items():
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(original, target)
    code = (f"import sys; sys.path.insert(0, {str(tmp_path)!r}); "
            "from leafquant_monitor.log import Decoder, decode_line, run_start_of, FORMAT; "
            "import leafquant_monitor.log.timing; assert FORMAT")
    subprocess.run([sys.executable, "-I", "-c", code], cwd=tmp_path, check=True)
