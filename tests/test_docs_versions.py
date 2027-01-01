"""The install docs must not pin a release or a tl-store version: a pinned number is stale the day after the next release (README said 0.5.2 while the code was 0.6.0)."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = [*sorted(ROOT.glob("README*.md")), ROOT / "docs" / "quickstart.md"]
PINNED = re.compile(r"(?:trade-learn(?:\[[^\]]*\])?|tl-store)==\d")
STATIC_BADGE = re.compile(r"img\.shields\.io/badge/release-\d")


def test_install_docs_do_not_pin_a_release_or_a_store_version():
    offenders = []
    for path in DOCS:
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if PINNED.search(line) or STATIC_BADGE.search(line):
                offenders.append(f"{path.relative_to(ROOT)}:{number}: {line.strip()[:90]}")
    assert not offenders, "version pinned in the install docs (use the PyPI badge / unpinned commands):\n" + "\n".join(offenders)


def test_the_docs_really_are_covered():
    assert len(DOCS) >= 5 and all(path.is_file() for path in DOCS)
