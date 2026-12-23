"""Installed distribution check: no source checkout and no account/network use."""

import importlib.util
import json
import subprocess
import sys
import tempfile
from importlib import metadata, resources
from pathlib import Path

import tradelearn
from leafquant_monitor import MonitorSettings, TradeLogger

pinned = json.loads(
    resources.files("tradelearn_runtime").joinpath("official_adapters.json").read_text()
)
assert pinned["nautilus_version"] == "2.0.0rc7"
assert len(pinned["adapters"]) == 19
examples_file = Path(__file__).resolve().parents[1] / "examples/live/examples.json"
store_adapters = {
    row["id"]
    for row in json.loads(examples_file.read_text(encoding="utf-8"))
    if "tl-store" in row["extras"]
}
# tl-store adapters are not official ones
assert not any(row["package"] in store_adapters for row in pinned["adapters"])

distribution = metadata.distribution("trade-learn")
license_files = [
    entry for entry in distribution.files or () if "THIRD_PARTY_LICENSES" in Path(str(entry)).parts
]
inventories = [entry for entry in license_files if Path(str(entry)).name == "inventory.json"]
assert len(inventories) == 1, "installed native dependency license inventory required"
inventory = json.loads(distribution.locate_file(inventories[0]).read_text())
for package in inventory["packages"]:
    for notice in package["included_notices"]:
        suffix = f"{package['name']}-{package['version']}/{notice}"
        assert any(str(entry).replace("\\", "/").endswith(suffix) for entry in license_files), (
            suffix
        )

assert importlib.util.find_spec("nautilus_trader") is None, "base environment must have no Nautilus"
assert importlib.util.find_spec("boto3") is None, "base environment must have no AWS SDK"
assert importlib.util.find_spec("botocore") is None, "base environment must have no AWS core"
with tempfile.TemporaryDirectory() as directory:
    if sys.platform == "win32":
        from leafquant_monitor.filesystem import _token_sids, check_private_directory

        user = _token_sids()[0]
        for args in (
            ["/reset"],
            ["/inheritance:r"],
            ["/grant:r", f"*{user}:(OI)(CI)F", "*S-1-5-18:(OI)(CI)F", "*S-1-5-32-544:(OI)(CI)F"],
        ):
            subprocess.run(["icacls", directory, *args], capture_output=True, check=True)
        check_private_directory(Path(directory))
    settings = MonitorSettings(
        "LOCAL", "installed-check", "synthetic", directory, account_source="framework"
    )
    logger = TradeLogger(settings)
    record_id = logger.record("heartbeat", {"expected_running": True})
    assert isinstance(record_id, str) and ":" in record_id
    assert logger.flush()["error"] is None
    assert logger.close()["error"] is None
    records = [
        json.loads(line)
        for path in (Path(directory) / "segments").glob("*.log")
        for line in path.read_text().splitlines()
    ]
    # The trading log format: run_start (identity) first, then the record itself.
    assert [r["kind"] for r in records] == ["run_start", "heartbeat"]
    assert records[0]["p"]["source"] == "LOCAL" and records[1]["p"]["expected_running"] is True
    recording = "passed"

# The adapter descriptors (schema + official descriptors) must be inside the installed wheel.
def _check_adapter_descriptors():
    from leafquant_monitor import adapters

    names = set(adapters.registry())
    assert {"ibkr", "bybit", "qmt"} <= names, "adapter descriptors missing from the wheel"


_check_adapter_descriptors()

print(
    json.dumps(
        {
            "tradelearn": tradelearn.__version__,
            "installed_root": str(Path(tradelearn.__file__).parent),
            "native_record_flush_close": recording,
            "nautilus_installed": False,
        }
    )
)
