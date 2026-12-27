"""Tests for removed legacy query import paths."""

from pathlib import Path


def test_legacy_query_package_is_removed() -> None:
    """The old query facade (query.py, tec/MyTT) is gone; only the QueryClient and its restricted views remain."""
    repo_root = Path(__file__).resolve().parents[3]
    package = repo_root / "tradelearn" / "query"

    assert not (package / "query.py").exists() and not (package / "tec").exists()
    names = sorted(p.name for p in package.glob("*.py"))
    assert names == ["__init__.py", "_client.py", "_restricted.py"]
