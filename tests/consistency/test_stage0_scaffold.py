from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_golden_manifest_available_for_consistency_suite() -> None:
    manifest = json.loads((ROOT / "tests" / "golden" / "manifest.json").read_text())

    assert manifest["version"] == "0.1-alpha"
    assert len(manifest["datasets"]) * len(manifest["strategies"]) == 100

