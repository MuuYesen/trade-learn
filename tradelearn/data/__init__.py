"""Market data contracts, adapters, and cache helpers."""

from tradelearn.data.cache import BarsCache, CacheEntry, CacheExpiredError, CacheMissError
from tradelearn.data.dataset import Dataset, open_dataset
from tradelearn.data.duckdb_backend import DuckDBBarsBackend
from tradelearn.data.explorer import DataExplorer
from tradelearn.data.ibkr import IBKRDailyProvider
from tradelearn.data.providers import (
    DataProvider,
    ReferenceDataProvider,
    TdxProvider,
    TradingViewProvider,
    UnsupportedReferenceMarketError,
    market_data_provider,
    reference_data_provider,
)
from tradelearn.data.sharadar import SharadarProvider
from tradelearn.data.ssga import SSGASPYProvider
from tradelearn.data.tushare import TushareProvider

__all__ = [
    "BarsCache",
    "CacheEntry",
    "CacheExpiredError",
    "CacheMissError",
    "DataExplorer",
    "DataProvider",
    "DuckDBBarsBackend",
    "IBKRDailyProvider",
    "ReferenceDataProvider",
    "SSGASPYProvider",
    "market_data_provider",
    "SharadarProvider",
    "UnsupportedReferenceMarketError",
    "reference_data_provider",
    "TdxProvider",
    "TushareProvider",
    "TradingViewProvider",
]

__all__ += ["Dataset", "open_dataset"]
