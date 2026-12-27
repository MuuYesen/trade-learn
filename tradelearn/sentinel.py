"""Read-only Sentinel query client (alias of ``tradelearn.query``; one implementation)."""

from tradelearn.query import DEFAULT_ENDPOINT, QueryClient, QueryError, QueryRejected, RestrictedQuery

__all__ = ["DEFAULT_ENDPOINT", "QueryClient", "QueryError", "QueryRejected", "RestrictedQuery"]
