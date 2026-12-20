"""Read-only client for the LeafQuant query API (signed ``leafquant.sts.v1`` connection)."""
from ._client import DEFAULT_ENDPOINT, QueryClient, QueryError

__all__ = ["DEFAULT_ENDPOINT", "QueryClient", "QueryError"]
