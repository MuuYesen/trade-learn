"""Market data contracts, adapters, and cache helpers."""

from tradelearn.data._contract import (
    REMOVED_ENTRIES,
    DataProvider,
    UnsupportedCapabilityError,
    UnsupportedOptionError,
    parse_date,
)
from tradelearn.data.cache import BarsCache, CacheEntry, CacheExpiredError, CacheMissError
from tradelearn.data.dataset import Dataset, open_dataset
from tradelearn.data.duckdb_backend import DuckDBBarsBackend
from tradelearn.data.explorer import DataExplorer
from tradelearn.data.providers import data_provider

__all__ = [
    "BarsCache",
    "CacheEntry",
    "CacheExpiredError",
    "CacheMissError",
    "DataExplorer",
    "DataProvider",
    "DuckDBBarsBackend",
    "UnsupportedCapabilityError",
    "UnsupportedOptionError",
    "data_provider",
    "parse_date",
]

__all__ += ["Dataset", "open_dataset"]


def __getattr__(name):
    """0.6.x entry names are gone (no aliases): say what to call now."""
    if name in REMOVED_ENTRIES:
        raise ImportError(f"tradelearn.data.{name} 在 0.7.0 已移除，请改用 {REMOVED_ENTRIES[name]}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
