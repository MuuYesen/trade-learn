"""Market data contracts, adapters, and cache helpers."""

from tradelearn.data.cache import BarsCache, CacheEntry, CacheExpiredError, CacheMissError
from tradelearn.data.dataset import Dataset, open_dataset
from tradelearn.data.duckdb_backend import DuckDBBarsBackend
from tradelearn.data.explorer import DataExplorer
from tradelearn.data.providers import (
    DataProvider,
    ReferenceDataProvider,
    ReferenceDataUnavailableError,
    TdxProvider,
    TradingViewProvider,
    UnsupportedReferenceMarketError,
    reference_data_provider,
)
from tradelearn.data.sharadar import SharadarProvider
from tradelearn.data.tushare import TushareProvider

__all__ = [
    "BarsCache",
    "CacheEntry",
    "CacheExpiredError",
    "CacheMissError",
    "DataExplorer",
    "DataProvider",
    "DuckDBBarsBackend",
    "ReferenceDataProvider",
    "ReferenceDataUnavailableError",
    "SharadarProvider",
    "UnsupportedReferenceMarketError",
    "reference_data_provider",
    "TdxProvider",
    "TushareProvider",
    "TradingViewProvider",
]

__all__ += ["Dataset", "open_dataset"]
