"""Tests for removed legacy query import paths."""

import importlib.util
from pathlib import Path


def test_legacy_query_package_is_removed() -> None:
    """The old query facade (query.py, tec/MyTT) is gone; tradelearn.query is only the read-only QueryClient."""
    repo_root = Path(__file__).resolve().parents[3]
    package = repo_root / "tradelearn" / "query"

    assert not (package / "query.py").exists() and not (package / "tec").exists()
    assert sorted(p.name for p in package.glob("*.py")) == ["__init__.py", "_client.py"]
