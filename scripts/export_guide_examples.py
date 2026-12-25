"""Export the public live examples as one manifest the Sentinel guide consumes (nothing is typed by
hand).

The versions come from the tree being released: trade-learn from ``pyproject.toml`` ``[project]
version``, tl-store
from the ``tl-store`` extra pin. Every example's text is carried verbatim with its SHA-256, so the
consumer (the
Sentinel connection guide) can verify what it shows and install lines can never drift from the
release.

    python scripts/export_guide_examples.py [--out examples/live/guide-manifest.json] [--check]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import tomllib

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = tuple(
    (row["id"], row["title"], row["path"], row["extras"], row["notes"])
    for row in json.loads((ROOT / "examples/live/examples.json").read_text(encoding="utf-8"))
)  # the per-adapter entries live in the examples directory, not in this script


def build(root: Path = ROOT, release_state: str = "candidate") -> dict:
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    version = project["version"]
    pin = next(
        re.match(r"tl-store==([^;\s]+)", dep).group(1)
        for dep in project["optional-dependencies"]["tl-store"]
        if dep.startswith("tl-store==")
    )
    examples = []
    for ident, title, path, extras, notes in EXAMPLES:
        text = (root / path).read_text(encoding="utf-8")
        compile(text, path, "exec")
        distribution = [
            "trade-learn[{}]=={}".format(",".join(e for e in extras if "[" not in e), version)
        ]
        for extra in extras:
            if extra.startswith("tl-store["):
                distribution.append(f"{extra}=={pin}")
        examples.append(
            dict(
                id=ident,
                title=title,
                path=path,
                sha256=hashlib.sha256(text.encode()).hexdigest(),
                install=["pip install " + " ".join(f'"{d}"' for d in distribution)],
                verify="pip show trade-learn tl-store",
                notes=notes,
                text=text,
            )
        )
    return dict(release_state=release_state, trade_learn=version, tl_store=pin, examples=examples)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--out", type=Path, default=ROOT / "examples/live/guide-manifest.json")
    parser.add_argument(
        "--release-state",
        choices=("candidate", "published"),
        default="candidate",
        help="candidate until the version is on PyPI; "
        "the guide must not advertise a candidate install",
    )
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    text = (
        json.dumps(
            build(release_state=args.release_state), ensure_ascii=False, indent=2, sort_keys=True
        )
        + "\n"
    )
    if args.check:
        if not args.out.exists() or args.out.read_text(encoding="utf-8") != text:
            print(
                "guide-manifest.json is out of date; run scripts/export_guide_examples.py",
                file=sys.stderr,
            )
            return 1
        return 0
    args.out.write_text(text, encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
