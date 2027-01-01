import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("export_guide_examples", ROOT / "scripts" / "export_guide_examples.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_manifest_is_current_and_versions_come_from_the_tree():
    assert module.main(["--check"]) == 0
    manifest = module.build()
    import tomllib
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    assert manifest["trade_learn"] == project["version"] and manifest["release_state"] == "candidate"
    assert {e["id"] for e in manifest["examples"]} == {e["id"] for e in json.loads((ROOT / "examples/live/examples.json").read_text())}
    assert all(project["version"] in e["install"][0] for e in manifest["examples"])


def test_examples_pin_no_version_and_say_so_in_chinese():
    for example in module.build()["examples"]:
        text = example["text"]
        import ast
        import re
        assert "0.3.4" not in text and "0.2.1a8" not in text
        assert re.search(r"(trade-learn|tl-store)(\[[^\]]*\])?==", text) is None  # no trade-learn / tl-store pin
        assert "cerebro.run()" in text
        assert ast.get_docstring(ast.parse(text)) is None
        comments = [line for line in text.splitlines() if line.lstrip().startswith("#")]
        assert len(comments) <= 3
