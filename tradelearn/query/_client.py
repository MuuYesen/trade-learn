"""Query client: challenge, connect, describe, sql, records, files, download, metrics.

The client fixes its endpoint, recomputes the signed context from its own issuer and refuses to sign anything else.
Signing is the one STS GetCallerIdentity proof already used by ``leafquant_monitor`` (no second implementation);
the secret never leaves this process and is never part of a request.
"""
import hashlib
import http.client
import json
from urllib.parse import urlsplit

from leafquant_monitor._monitor_binding import _sign

DEFAULT_ENDPOINT = "https://sentinel.leafquant.com"
AUDIENCE = "leafquant-query"
_EXTRA = {"issuer", "audience", "nonce"}


class QueryError(RuntimeError):
    def __init__(self, status, code):
        super().__init__(f"query request failed: HTTP {status} {code or ''}".strip())
        self.status, self.code = status, code


def _deny():
    raise ValueError("Query credentials or challenge are not acceptable")


def expected_context(issuer, challenge_id, nonce):
    raw = json.dumps([issuer, AUDIENCE, challenge_id, nonce], separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def proof_for(credentials, envelope, issuer):
    """Sign only a challenge bound to this client's issuer and the query audience."""
    if not isinstance(envelope, dict) or not _EXTRA <= set(envelope):
        raise ValueError("Query challenge envelope required")
    if envelope["issuer"] != issuer or envelope["audience"] != AUDIENCE or not isinstance(envelope["nonce"], str):
        raise ValueError("Query challenge is not bound to this endpoint")
    base = {key: value for key, value in envelope.items() if key not in _EXTRA}
    headers = base.get("headers")
    if not isinstance(headers, dict) or headers.get("x-leafquant-context") != expected_context(
            issuer, base.get("challenge_id"), envelope["nonce"]):
        raise ValueError("Query challenge context mismatch")
    return _sign(credentials, base, _deny)


class QueryClient:
    """``QueryClient({"access_key_id": ..., "secret_access_key": ...})``, then ``connect()``."""

    def __init__(self, credentials, endpoint=DEFAULT_ENDPOINT, *, allow_custom_endpoint=False, timeout=10):
        parts = urlsplit(endpoint)
        loopback = parts.hostname in ("127.0.0.1", "localhost")
        if endpoint != DEFAULT_ENDPOINT and not allow_custom_endpoint:
            raise ValueError("Custom endpoint requires allow_custom_endpoint")
        if parts.path not in ("", "/") or parts.query or parts.username or parts.password or not parts.hostname \
                or not (parts.scheme == "https" or (parts.scheme == "http" and loopback)):
            raise ValueError("HTTPS endpoint required")
        self._parts, self._credentials, self._timeout = parts, credentials, timeout
        self.issuer = f"https://{parts.netloc}/oidc" if parts.scheme == "https" else None
        self.connection_id = None

    def _connection(self):
        kind = http.client.HTTPSConnection if self._parts.scheme == "https" else http.client.HTTPConnection
        return kind(self._parts.hostname, self._parts.port, timeout=self._timeout)

    def _post(self, route, value, connection=None):
        conn = self._connection()
        body = json.dumps(value, separators=(",", ":")).encode()
        headers = {"Content-Type": "application/json", "Content-Length": str(len(body))}
        if connection:
            headers["LeafQuant-Connection"] = connection
        try:
            conn.request("POST", "/api/query/v1/" + route, body=body, headers=headers)
            response = conn.getresponse()  # http.client never follows redirects.
            raw = response.read(8 * 1024 * 1024)
        finally:
            conn.close()
        result = json.loads(raw) if raw else None
        if response.status != 200:
            raise QueryError(response.status, (result or {}).get("error"))
        return result

    def connect(self, issuer=None):
        issuer = issuer or self.issuer
        envelope = self._post("challenge", {})
        issued = self._post("connect", {"proof": proof_for(self._credentials, envelope, issuer)})
        self.connection_id = issued["connection_id"]
        return issued

    def sql(self, statement, parameters=()):
        return self._post("sql", {"statement": statement, "parameters": list(parameters)}, self.connection_id)

    def describe(self):
        return self._post("describe", {}, self.connection_id)

    def metrics(self, endpoint, **params):
        return self._post("metrics", {"endpoint": endpoint, "params": params}, self.connection_id)

    def logs(self, **request):
        return self._post("logs", request, self.connection_id)

    def files(self, binding_id, day, **params):
        return self._post("files", {"binding_id": binding_id, "day": day, **params}, self.connection_id)

    def records(self, binding_id, file_key, *, offset=0, kinds=None, max_bytes=256 * 1024):
        """One page of complete log records (optionally only the given kinds); continue from `next_offset` until `complete`."""
        return self._post("records", {"binding_id": binding_id, "file_key": file_key, "offset": offset,
                                      **({"kinds": kinds} if kinds else {}), "max_bytes": max_bytes}, self.connection_id)

    def download(self, binding_id, file_key):
        """Return the complete original bytes; an aborted (incomplete) transfer raises."""
        conn = self._connection()
        body = json.dumps({"binding_id": binding_id, "file_key": file_key}).encode()
        try:
            conn.request("POST", "/api/query/v1/download", body=body, headers={
                "Content-Type": "application/json", "Content-Length": str(len(body)),
                "LeafQuant-Connection": self.connection_id})
            response = conn.getresponse()
            if response.status != 200:
                raw = response.read(65536)
                raise QueryError(response.status, (json.loads(raw) if raw else {}).get("error"))
            return response.read()  # http.client raises IncompleteRead on an aborted chunked body.
        finally:
            conn.close()
