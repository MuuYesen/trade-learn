import json

import pytest

from tradelearn import sentinel as sentinel_client
from tradelearn.query import QueryClient
from tradelearn.query import _client as client
from tradelearn.sentinel import (
    DEFAULT_ENDPOINT as SENTINEL_DEFAULT_ENDPOINT,
)
from tradelearn.sentinel import (
    QueryClient as SentinelQueryClient,
)
from tradelearn.sentinel import (
    QueryError as SentinelQueryError,
)

ISSUER = "https://sentinel.leafquant.com/oidc"


def envelope(**changes):
    nonce, challenge = "n" * 43, "00000000-0000-4000-8000-000000000001"
    value = {"protocol": "leafquant.sts.v1", "challenge_id": challenge, "expires_in": 60, "method": "POST",
             "url": "https://sts.ap-southeast-1.amazonaws.com/", "body": "Action=GetCallerIdentity&Version=2011-06-15",
             "region": "ap-southeast-1", "issuer": ISSUER, "audience": "leafquant-query", "nonce": nonce,
             "headers": {"host": "sts.ap-southeast-1.amazonaws.com",
                         "content-type": "application/x-www-form-urlencoded; charset=utf-8",
                         "x-leafquant-context": client.expected_context(ISSUER, challenge, nonce)}}
    value.update(changes)
    return value


CREDENTIALS = {"access_key_id": "AKIA" + "Q" * 16, "secret_access_key": "synthetic"}


def test_signs_only_a_challenge_bound_to_its_own_issuer():
    proof = client.proof_for(CREDENTIALS, envelope(), ISSUER)
    assert set(proof) == {"challenge_id", "headers"} and "authorization" in proof["headers"]
    for bad in (envelope(issuer="https://evil.example/oidc"), envelope(audience="vantage-collector"),
                envelope(nonce="other")):
        with pytest.raises(ValueError):
            client.proof_for(CREDENTIALS, bad, ISSUER)
    relayed = envelope()
    relayed["headers"] = {**relayed["headers"], "x-leafquant-context": "0" * 64}
    with pytest.raises(ValueError):
        client.proof_for(CREDENTIALS, relayed, ISSUER)


def test_endpoint_is_fixed_https():
    assert client.QueryClient(CREDENTIALS).issuer == ISSUER
    for endpoint in ("https://evil.example", "http://sentinel.leafquant.com"):
        with pytest.raises(ValueError):
            client.QueryClient(CREDENTIALS, endpoint)
    with pytest.raises(ValueError):
        client.QueryClient(CREDENTIALS, "http://example.com", allow_custom_endpoint=True)
    client.QueryClient(CREDENTIALS, "http://127.0.0.1:1", allow_custom_endpoint=True)


def test_sentinel_namespace_reexports_single_implementation():
    import tradelearn

    assert tradelearn.sentinel is sentinel_client
    assert SentinelQueryClient is QueryClient
    assert SentinelQueryError is client.QueryError
    assert SENTINEL_DEFAULT_ENDPOINT == client.DEFAULT_ENDPOINT


def test_connect_download_and_routes_against_a_loopback_server():
    import http.server
    import threading

    seen = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])) or b"{}")
            seen.append((self.path, self.headers.get("LeafQuant-Connection"), body))
            if self.path == "/api/query/v1/challenge":
                iss = f"https://127.0.0.1:{self.server.server_port}/oidc"
                base = envelope(issuer=iss)
                base["headers"] = {**base["headers"], "x-leafquant-context": client.expected_context(iss, base["challenge_id"], base["nonce"])}
                reply = base
            elif self.path == "/api/query/v1/connect":
                reply = {"connection_id": "c1", "expires_at": 1}
            elif self.path == "/api/query/v1/download":
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"raw-bytes")
                return
            else:
                reply = {"ok": self.path.rsplit("/", 1)[1]}
            data = json.dumps(reply).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        c = SentinelQueryClient(
            CREDENTIALS,
            f"http://127.0.0.1:{server.server_port}",
            allow_custom_endpoint=True,
        )
        issuer = f"https://127.0.0.1:{server.server_port}/oidc"
        assert c.connect(issuer) == {"connection_id": "c1", "expires_at": 1}
        assert c.describe() == {"ok": "describe"} and c.sql("select 1", [2]) == {"ok": "sql"}
        assert c.files("b", "20261218") == {"ok": "files"} and c.metrics("m", a=1) == {"ok": "metrics"}
        assert c.records("b", "k", kinds=["fill"]) == {"ok": "records"}
        assert c.download("b", "k") == b"raw-bytes"
        assert all(connection == "c1" for path, connection, _ in seen[2:])
        assert seen[3][2] == {"statement": "select 1", "parameters": [2]}
    finally:
        server.shutdown()
