"""Query client: challenge, connect, describe, sql, records, files, download, metrics.

The one client for ``lq-query``. Two ways to hold a connection:

* a customer program signs with its own credentials: ``QueryClient(credentials)`` then ``connect()``;
* a service acts for a logged-in session: ``QueryClient.delegated(connection_id, endpoint)`` takes the short-lived
  ``sentinel-session`` connection Sentinel issued (no secret, nothing to sign).

The client fixes its endpoint, recomputes the signed context from its own issuer and refuses to sign anything else.
Signing is the one STS GetCallerIdentity proof already used by ``leafquant_monitor`` (no second implementation);
the secret never leaves this process and is never part of a request.
"""
import hashlib
import http.client
import json
import re
from urllib.parse import urlsplit


DEFAULT_ENDPOINT = "https://sentinel.leafquant.com"
AUDIENCE = "leafquant-query"
_EXTRA = {"issuer", "audience", "nonce"}


MAX_RESPONSE_BYTES = 8 * 1024 * 1024
_CONNECTION_ID = re.compile(r"^[A-Za-z0-9._~+/=-]{1,512}$")


class QueryError(RuntimeError):
    """``detail`` is the service's parsed error body (e.g. ``expected`` for ``INVALID_DAY``), or ``{}``."""

    def __init__(self, status, code, detail=None):
        super().__init__(f"query request failed: HTTP {status} {code or ''}".strip())
        self.status, self.code, self.detail = status, code, detail if isinstance(detail, dict) else {}


def _deny():
    raise ValueError("Query credentials or challenge are not acceptable")


def _platform_time(response):
    from leafquant_monitor._monitor_binding import _server_time
    return _server_time(response) if hasattr(response, "getheader") else None


def expected_context(issuer, challenge_id, nonce):
    raw = json.dumps([issuer, AUDIENCE, challenge_id, nonce], separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def proof_for(credentials, envelope, issuer, at=None):
    """Sign only a challenge bound to this client's issuer and the query audience. ``at``: the platform's time of that
    challenge, so a wrong local clock cannot make the signature look expired."""
    if not isinstance(envelope, dict) or not _EXTRA <= set(envelope):
        raise ValueError("Query challenge envelope required")
    if envelope["issuer"] != issuer or envelope["audience"] != AUDIENCE or not isinstance(envelope["nonce"], str):
        raise ValueError("Query challenge is not bound to this endpoint")
    base = {key: value for key, value in envelope.items() if key not in _EXTRA}
    headers = base.get("headers")
    if not isinstance(headers, dict) or headers.get("x-leafquant-context") != expected_context(
            issuer, base.get("challenge_id"), envelope["nonce"]):
        raise ValueError("Query challenge context mismatch")
    from leafquant_monitor._monitor_binding import _sign  # Only signing needs it; a delegated connection never does.
    return _sign(credentials, base, _deny, at=at)


class QueryClient:
    """``QueryClient({"access_key_id": ..., "secret_access_key": ...})``, then ``connect()``; or ``QueryClient.delegated(...)``."""

    def __init__(self, credentials, endpoint=DEFAULT_ENDPOINT, *, allow_custom_endpoint=False, timeout=10,
                 max_response_bytes=MAX_RESPONSE_BYTES, _internal=False):
        parts = urlsplit(endpoint)
        loopback = parts.hostname in ("127.0.0.1", "localhost")
        if endpoint != DEFAULT_ENDPOINT and not allow_custom_endpoint:
            raise ValueError("Custom endpoint requires allow_custom_endpoint")
        if parts.path not in ("", "/") or parts.query or parts.fragment or parts.username or parts.password or not parts.hostname \
                or not (parts.scheme == "https" or (parts.scheme == "http" and (loopback or _internal))):
            raise ValueError("HTTPS endpoint required")
        self._parts, self._credentials, self._timeout = parts, credentials, timeout
        self._max_response = max_response_bytes
        self.issuer = f"https://{parts.netloc}/oidc" if parts.scheme == "https" else None
        self.connection_id = None
        self._answered_at = None  # the platform's clock from the last response
        self._issuer_used = None  # issuer of the last successful connect(), reused for one expiry reconnect

    @classmethod
    def delegated(cls, connection_id, endpoint=DEFAULT_ENDPOINT, *, internal=False, timeout=10,
                  max_response_bytes=MAX_RESPONSE_BYTES):
        """A client for a session-delegated connection: ``connection_id`` was issued by Sentinel for the logged-in
        customer (short-lived, no program secret), so it cannot ``connect()`` or refresh itself; ask Sentinel again
        when it expires. A custom ``endpoint`` is only for the service-to-service address; ``internal=True`` allows
        plain http there (the runtime network), never for a customer program."""
        if not isinstance(connection_id, str) or not _CONNECTION_ID.match(connection_id):
            raise ValueError("Delegated connection id is not acceptable")
        client = cls(None, endpoint, allow_custom_endpoint=endpoint != DEFAULT_ENDPOINT, timeout=timeout,
                     max_response_bytes=max_response_bytes, _internal=internal)
        client.connection_id = connection_id
        return client

    def _connection(self):
        kind = http.client.HTTPSConnection if self._parts.scheme == "https" else http.client.HTTPConnection
        return kind(self._parts.hostname, self._parts.port, timeout=self._timeout)

    def _post(self, route, value, connection=None, *, _retried=False):
        conn = self._connection()
        body = json.dumps(value, separators=(",", ":")).encode()
        headers = {"Content-Type": "application/json", "Content-Length": str(len(body))}
        if connection:
            headers["LeafQuant-Connection"] = connection
        try:
            conn.request("POST", "/api/query/v1/" + route, body=body, headers=headers)
            response = conn.getresponse()  # http.client never follows redirects.
            raw = response.read(self._max_response + 1)
            self._answered_at = _platform_time(response)
        finally:
            conn.close()
        if len(raw) > self._max_response:
            raise QueryError(response.status, "RESPONSE_TOO_LARGE")
        try:
            result = json.loads(raw) if raw else None
        except ValueError:
            raise QueryError(response.status, "INVALID_RESPONSE") from None
        if response.status != 200:
            detail = result if isinstance(result, dict) else {}
            error = QueryError(response.status, detail.get("error"), detail)
            if not _retried and self._should_reconnect(route, error):
                self.connect(self._issuer_used)
                return self._post(route, value, self.connection_id, _retried=True)
            raise error
        return result

    def _should_reconnect(self, route, error):
        """Signed clients reconnect once on an expired/missing connection; delegated clients never do."""
        if self._credentials is None or not self.connection_id or route in ("challenge", "connect"):
            return False
        return (error.status, error.code) in {(401, "CONNECTION_REQUIRED"), (403, "FORBIDDEN")}

    def connect(self, issuer=None):
        if self._credentials is None:
            raise ValueError("A delegated connection has no credentials; it cannot connect")
        issuer = issuer or self.issuer
        envelope = self._post("challenge", {})
        issued = self._post("connect", {"proof": proof_for(self._credentials, envelope, issuer,
                                                             self._answered_at)})
        self.connection_id = issued["connection_id"]
        self._issuer_used = issuer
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
        from ._restricted import parse_day

        return self._post("files", {"binding_id": binding_id, "day": parse_day(day), **params}, self.connection_id)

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
                "LeafQuant-Connection": self.connection_id or ""})
            response = conn.getresponse()
            if response.status != 200:
                raw = response.read(65536)
                detail = json.loads(raw) if raw else {}
                error = QueryError(response.status, detail.get("error") if isinstance(detail, dict) else None,
                                   detail if isinstance(detail, dict) else {})
                if self._should_reconnect("download", error):
                    self.connect(self._issuer_used)
                    return self._download_once(binding_id, file_key)
                raise error
            return response.read()  # http.client raises IncompleteRead on an aborted chunked body.
        finally:
            conn.close()

    def _download_once(self, binding_id, file_key):
        """Download after a reconnect; a second expiry is raised, not retried again."""
        conn = self._connection()
        body = json.dumps({"binding_id": binding_id, "file_key": file_key}).encode()
        try:
            conn.request("POST", "/api/query/v1/download", body=body, headers={
                "Content-Type": "application/json", "Content-Length": str(len(body)),
                "LeafQuant-Connection": self.connection_id or ""})
            response = conn.getresponse()
            if response.status != 200:
                raw = response.read(65536)
                detail = json.loads(raw) if raw else {}
                raise QueryError(response.status, detail.get("error") if isinstance(detail, dict) else None,
                                 detail if isinstance(detail, dict) else {})
            return response.read()
        finally:
            conn.close()
