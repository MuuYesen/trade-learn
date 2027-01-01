"""Market data contracts, adapters, and cache helpers."""

from tradelearn.data.cache import BarsCache, CacheEntry, CacheExpiredError, CacheMissError
from tradelearn.data.dataset import Dataset, open_dataset
from tradelearn.data.duckdb_backend import DuckDBBarsBackend
from tradelearn.data.explorer import DataExplorer
from tradelearn.data.providers import (
    DataProvider,
    ReferenceDataProvider,
    UnsupportedReferenceMarketError,
    market_data_provider,
    reference_data_provider,
)

__all__ = [
    "BarsCache",
    "CacheEntry",
    "CacheExpiredError",
    "CacheMissError",
    "DataExplorer",
    "DataProvider",
    "DuckDBBarsBackend",
    "ReferenceDataProvider",
    "market_data_provider",
    "UnsupportedReferenceMarketError",
    "reference_data_provider",
]

__all__ += ["Dataset", "open_dataset"]
