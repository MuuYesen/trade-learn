"""The synthetic demo samples of the log format: the full-event run (largest file) and the short account-only run.
Tests take source/account/strategy facts from the sample itself, never from a hard-coded broker name."""
import json
from pathlib import Path

DIRECTORY = Path(__file__).resolve().parents[1] / "leafquant_monitor" / "log" / "samples" / "demo"
FILES = sorted(DIRECTORY.glob("*.jsonl"), key=lambda path: -path.stat().st_size)
FULL = FILES[0]    # the full-event run
SHORT = FILES[1]   # the short account-only run


def start(path=FULL):
    return json.loads(path.read_text().splitlines()[0])["p"]
