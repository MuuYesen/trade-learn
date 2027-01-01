import json

import pytest

from tradelearn import sentinel as sentinel_client
from tradelearn.sentinel import QueryClient, QueryError, QueryRejected, RestrictedQuery
from tradelearn.sentinel import _client as client
from tradelearn.sentinel import (
    DEFAULT_ENDPOINT as SENTINEL_DEFAULT_ENDPOINT,
)
from tradelearn.sentinel import (
    QueryClient as SentinelQueryClient,
)
from tradelearn.sentinel import (
    QueryError as SentinelQueryError,
)
from tradelearn.sentinel import (
    RestrictedQuery as SentinelRestrictedQuery,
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
    assert SentinelRestrictedQuery is RestrictedQuery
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


def _serve(handler):
    import http.server
    import threading

    server = http.server.HTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_port}"


def _reply(handler, status, payload):
    data = json.dumps(payload).encode()
    handler.send_response(status)
    handler.send_header("Content-Length", str(len(data)))
    handler.end_headers()
    handler.wfile.write(data)


def test_delegated_connection_sends_the_session_connection_and_never_signs():
    import http.server

    seen = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])) or b"{}")
            seen.append((self.path, self.headers.get("LeafQuant-Connection"), body))
            _reply(self, 200, {"columns": ["a"], "rows": [[1]]})

    server, base = _serve(Handler)
    try:
        c = QueryClient.delegated("session-conn.1", base, internal=True)
        assert c.sql("select a from t", []) == {"columns": ["a"], "rows": [[1]]}
        c.describe()
        assert [s[:2] for s in seen] == [("/api/query/v1/sql", "session-conn.1"), ("/api/query/v1/describe", "session-conn.1")]
        with pytest.raises(ValueError, match="cannot connect"):
            c.connect()
    finally:
        server.shutdown()


def test_delegated_connection_endpoint_and_id_rules():
    assert QueryClient.delegated("abc").connection_id == "abc"  # default endpoint: the public https one
    for bad in ("", "a b", "x" * 513, None, "a\r\nHost: evil"):
        with pytest.raises(ValueError):
            QueryClient.delegated(bad)
    with pytest.raises(ValueError):  # plain http to a non-loopback host needs the explicit internal flag
        QueryClient.delegated("abc", "http://lq-query:8010")
    assert QueryClient.delegated("abc", "http://lq-query:8010", internal=True).connection_id == "abc"
    for bad in ("http://lq-query:8010/api", "http://u:p@lq-query:8010", "ftp://lq-query", "http://lq-query:8010/#x"):
        with pytest.raises(ValueError):
            QueryClient.delegated("abc", bad, internal=True)
    with pytest.raises(ValueError):  # a customer program client never gets the internal exception
        QueryClient(CREDENTIALS, "http://lq-query:8010", allow_custom_endpoint=True)


def test_errors_carry_the_service_detail_and_responses_are_size_capped():
    import http.server

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            if self.path.endswith("/sql"):
                _reply(self, 400, {"error": "INVALID_DAY", "expected": "YYYYMMDD"})
            else:
                _reply(self, 200, {"pad": "x" * 5000})

    server, base = _serve(Handler)
    try:
        c = QueryClient.delegated("abc", base, internal=True, max_response_bytes=1000)
        with pytest.raises(QueryError) as bad:
            c.sql("select 1", [])
        assert (bad.value.status, bad.value.code, bad.value.detail["expected"]) == (400, "INVALID_DAY", "YYYYMMDD")
        with pytest.raises(QueryError) as large:
            c.describe()
        assert large.value.code == "RESPONSE_TOO_LARGE"
    finally:
        server.shutdown()


class FakeService:
    """describe() + sql() the way lq-query answers them; records every statement."""

    def __init__(self, rows=None):
        self.calls, self.rows = [], rows or []

    def describe(self):
        return {"sources": [
            {"schema": "leafquant_batch", "relation": "results", "columns": ["binding_id", "data", "generation"]},
            {"schema": "leafquant_batch", "relation": "review_fills_v",
             "columns": ["binding_id", "day", "generation", "price", "quantity", "symbol", "tenant_id"],
             "definitions": {"price": "成交价", "day": "业务日"}, "undefined_columns": ["quantity", "symbol"]},
            {"schema": "leafquant_batch", "relation": "no_key_v", "columns": ["price"]},
        ]}

    def sql(self, statement, parameters):
        self.calls.append((statement, list(parameters)))
        return {"columns": ["price"], "rows": self.rows}


def restricted(service=None, **kwargs):
    return RestrictedQuery(service or FakeService(), "b1", "2", "2026-12-01", "20261207", **kwargs)


def test_restricted_views_hide_keys_skip_the_metadata_table_and_carry_definitions():
    views = restricted().views()
    assert list(views) == ["review_fills_v"]  # metadata table (unbounded jsonb) and key-less views are not offered
    assert views["review_fills_v"]["columns"] == ["day", "price", "quantity", "symbol"]
    assert views["review_fills_v"]["definitions"] == {"day": "业务日", "price": "成交价"}
    assert views["review_fills_v"]["undefined_columns"] == ["quantity", "symbol"]


def test_restricted_build_always_forces_binding_generation_and_range():
    sql, params = restricted().build({
        "view": "review_fills_v", "select": ["symbol", "SUM(quantity)", "count(*)"],
        "where": [["price", ">=", 1.5], ["symbol", "=", "BTCUSD"]], "group_by": ["symbol"],
        "order_by": ["sum(quantity) desc"], "limit": 10})
    assert sql == ("SELECT symbol, sum(quantity) AS sum_quantity, count(*) AS count_all FROM leafquant_batch.review_fills_v "
                   "WHERE binding_id = $1 AND generation = $2 AND day >= $3 AND day <= $4 AND price >= $5 AND symbol = $6 "
                   "GROUP BY symbol ORDER BY sum(quantity) DESC LIMIT 10")
    assert params == ["b1", "2", "20261201", "20261207", "1.5", "BTCUSD"]


@pytest.mark.parametrize("args", [
    {"view": "results", "select": ["data"]},                                    # unregistered / unbounded
    {"view": "no_key_v", "select": ["price"]},                                  # no binding_id/generation columns
    {"view": "review_fills_v", "select": ["binding_id"]},                       # key columns hidden
    {"view": "review_fills_v", "select": ["price"], "where": [["tenant_id", "=", "x"]]},
    {"view": "review_fills_v", "select": ["price"], "where": [["price", "like", "1"]]},
    {"view": "review_fills_v", "select": ["price; drop table x"]},
    {"view": "review_fills_v", "select": ["sum(*)"]},
    {"view": "review_fills_v", "select": ["price"], "where": [["price", "=", True]]},
    {"view": "review_fills_v", "select": ["price"], "limit": 201},
    {"view": "review_fills_v", "select": ["price"], "sql": "select 1"},
    {"view": "review_fills_v", "select": []},
    "select 1",
])
def test_restricted_build_rejects_anything_outside_the_structure(args):
    with pytest.raises(QueryRejected):
        restricted().build(args)


def test_restricted_run_caps_rows_and_characters():
    many = [[f"{i}" * 10] for i in range(300)]
    out = restricted(FakeService(many)).run({"view": "review_fills_v", "select": ["price"], "limit": 200})
    assert len(out["rows"]) == 200 and out["truncated"] is True
    out = restricted(FakeService(many), max_chars=100).run({"view": "review_fills_v", "select": ["price"]})
    assert 0 < len(out["rows"]) < 10 and out["truncated"] is True
    small = restricted(FakeService([[1], [2]])).run({"view": "review_fills_v", "select": ["price"]})
    assert small == {"columns": ["price"], "rows": [[1], [2]], "truncated": False}


def test_restricted_requires_a_binding_and_a_valid_ordered_range():
    for args in (("", "2", "20261201", "20261207"), ("b", "2", "2026/12/01", "20261207"), ("b", "2", "20261208", "20261207")):
        with pytest.raises(ValueError):
            RestrictedQuery(FakeService(), *args)


def test_restricted_query_runs_over_a_delegated_client_end_to_end():
    import http.server

    seen = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])) or b"{}")
            seen.append((self.path, self.headers.get("LeafQuant-Connection"), body))
            if self.path.endswith("/describe"):
                _reply(self, 200, FakeService().describe())
            else:
                _reply(self, 200, {"columns": ["price"], "rows": [["1.5"]]})

    server, base = _serve(Handler)
    try:
        c = SentinelQueryClient.delegated("sess.1", base, internal=True)
        out = SentinelRestrictedQuery(c, "b1", "2", "20261201", "20261207").run({"view": "review_fills_v", "select": ["price"]})
        assert out["rows"] == [["1.5"]]
        assert seen[-1][1] == "sess.1" and seen[-1][2]["parameters"][:2] == ["b1", "2"]
    finally:
        server.shutdown()


@pytest.mark.parametrize("skew", [240, -240])
def test_the_proof_is_signed_with_the_platforms_time_whatever_this_machine_says(skew):
    import datetime as dt
    import http.server
    import threading
    import time

    platform = time.time() + skew
    proofs = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def date_time_string(self, timestamp=None):  # the Date header of every response
            return super().date_time_string(platform)

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])) or b"{}")
            if self.path.endswith("challenge"):
                iss = f"https://127.0.0.1:{self.server.server_port}/oidc"
                reply = envelope(issuer=iss)
                reply["headers"] = {**reply["headers"], "x-leafquant-context":
                                    client.expected_context(iss, reply["challenge_id"], reply["nonce"])}
            else:
                proofs.append(body["proof"])
                reply = {"connection_id": "c1", "expires_at": 1}
            data = json.dumps(reply).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        c = QueryClient(CREDENTIALS, f"http://127.0.0.1:{server.server_port}", allow_custom_endpoint=True)
        c.connect(issuer=f"https://127.0.0.1:{server.server_port}/oidc")
    finally:
        server.shutdown()
    signed = dt.datetime.strptime(proofs[0]["headers"]["x-amz-date"], "%Y%m%dT%H%M%SZ").replace(tzinfo=dt.timezone.utc)
    assert abs(signed.timestamp() - platform) < 2


def test_files_and_restricted_query_share_one_day_parser():
    import datetime as dt

    from tradelearn.sentinel._restricted import parse_day

    assert parse_day("20261218") == parse_day("2026-12-18") == parse_day(dt.date(2026, 12, 18)) == "20261218"
    for bad in ("2026/12/18", "2026121", dt.datetime(2026, 12, 18), 20261218, None):
        with pytest.raises(ValueError, match="YYYYMMDD"):
            parse_day(bad)
    RestrictedQuery(FakeService(), "b1", "2", dt.date(2026, 12, 1), "2026-12-07")


def test_files_sends_yyyymmdd_for_both_string_forms_and_date():
    import datetime as dt
    import http.server

    seen = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])) or b"{}")
            seen.append(body)
            _reply(self, 200, {"ok": "files"})

    server, base = _serve(Handler)
    try:
        c = QueryClient.delegated("sess.1", base, internal=True)
        c.files("b", "20261218")
        c.files("b", "2026-12-18")
        c.files("b", dt.date(2026, 12, 18))
        assert [item["day"] for item in seen] == ["20261218", "20261218", "20261218"]
        with pytest.raises(ValueError, match="YYYYMMDD"):
            c.files("b", "2026/12/18")
    finally:
        server.shutdown()


def test_signed_client_reconnects_once_on_expired_connection_delegated_does_not():
    import http.server

    state = {"connects": 0, "forbid_once": True}

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])) or b"{}")
            if self.path.endswith("/challenge"):
                iss = f"https://127.0.0.1:{self.server.server_port}/oidc"
                reply = envelope(issuer=iss)
                reply["headers"] = {**reply["headers"], "x-leafquant-context":
                                    client.expected_context(iss, reply["challenge_id"], reply["nonce"])}
                _reply(self, 200, reply)
                return
            if self.path.endswith("/connect"):
                state["connects"] += 1
                _reply(self, 200, {"connection_id": f"c{state['connects']}", "expires_at": 1})
                return
            if state["forbid_once"]:
                state["forbid_once"] = False
                _reply(self, 403, {"error": "FORBIDDEN"})
                return
            _reply(self, 200, {"ok": self.headers.get("LeafQuant-Connection")})

    server, base = _serve(Handler)
    try:
        signed = QueryClient(CREDENTIALS, base, allow_custom_endpoint=True)
        issuer = f"https://127.0.0.1:{server.server_port}/oidc"
        signed.connect(issuer)
        assert signed.describe() == {"ok": "c2"} and state["connects"] == 2
        state["forbid_once"] = True
        delegated = QueryClient.delegated("session-conn.1", base, internal=True)
        with pytest.raises(QueryError) as denied:
            delegated.describe()
        assert (denied.value.status, denied.value.code) == (403, "FORBIDDEN")
        assert state["connects"] == 2
    finally:
        server.shutdown()
