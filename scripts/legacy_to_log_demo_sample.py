"""Offline tool: convert a window of real legacy-format originals with the library converter
(paired demo samples).

Usage: legacy_to_log_demo_sample.py <legacy.jsonl> <out.jsonl> <run_suffix>
"""

import sys

from leafquant_monitor.log.convert import convert

if __name__ == "__main__":
    lines = [line for line in open(sys.argv[1]).read().splitlines() if line.strip()]
    open(sys.argv[2], "w").write("\n".join(convert(lines, run_suffix=sys.argv[3])) + "\n")
