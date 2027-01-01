"""Public live examples share one Store shape."""
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = {
    "ctrader": ROOT / "examples/live/ctrader_monitor.py",
    "mt5": ROOT / "examples/live/mt5_monitor.py",
    "ibkr": ROOT / "examples/live/ibkr_monitor.py",
}


def _text(name):
    return EXAMPLES[name].read_text(encoding="utf-8")


def _without_platform_lines(text):
    kept = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("SYMBOL = "):
            continue
        if stripped.startswith(("store = ", "adapter=", "credentials=",
                                '"access_token"', '"trade_token"')):
            continue
        if stripped in {")", "credentials={"}:
            continue
        if stripped == 'cerebro.addcalendar("XNYS")':
            continue
        kept.append(line)
    return "\n".join(kept) + "\n"


def test_examples_have_no_module_docstring_and_at_most_three_comment_lines():
    for name, path in EXAMPLES.items():
        text = path.read_text(encoding="utf-8")
        module = ast.parse(text)
        assert ast.get_docstring(module) is None, name
        comments = [line for line in text.splitlines() if line.lstrip().startswith("#")]
        assert len(comments) <= 3, (name, comments)
        assert all(len(line) - len(line.lstrip()) <= 120 for line in comments)


def test_the_three_examples_are_identical_except_symbol_store_and_ibkr_calendar():
    bodies = {name: _without_platform_lines(_text(name)) for name in EXAMPLES}
    assert bodies["ctrader"] == bodies["mt5"] == bodies["ibkr"]
    assert 'adapter="ctrader"' in _text("ctrader") and "credentials=" in _text("ctrader")
    assert 'adapter="mt5"' in _text("mt5") and "data_token" in _text("mt5")
    assert 'adapter="ibkr"' in _text("ibkr") and 'cerebro.addcalendar("XNYS")' in _text("ibkr")
    assert "practice" not in _text("ctrader") and "MT5StoreConfig" not in _text("mt5")
    assert "LiveNodeConfig" not in _text("ibkr")
    for name in EXAMPLES:
        assert "TimeFrame.Minutes" in _text(name)
        compile(_text(name), str(EXAMPLES[name]), "exec")
