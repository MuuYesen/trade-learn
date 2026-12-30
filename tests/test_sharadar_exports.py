import io
import zipfile

import pandas as pd
import pytest

from tradelearn.data import sharadar as sh

KEY = "SECRET-KEY-123"


def csv_zip(frame: pd.DataFrame, name="export.csv") -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(name, frame.to_csv(index=False))
    return buffer.getvalue()


class Response:
    def __init__(self, status=200, content=b"", headers=None):
        self.status_code, self.content, self.headers = status, content, headers or {}


class FakeHttp:
    """Bulk API returning a 302 to a pre-signed zip. ``zips`` maps route -> zip bytes."""

    LINK = "https://files.example/{route}.zip?sig=abc"

    def __init__(self, zips, first_status=302):
        self.zips, self.first_status, self.calls = zips, first_status, []

    def get(self, url, params=None, headers=None, timeout=None, allow_redirects=True):
        self.calls.append(
            {
                "url": url,
                "params": dict(params or {}),
                "headers": dict(headers or {}),
                "redirects": allow_redirects,
            }
        )
        if url.startswith("https://files.example/"):
            return Response(content=self.zips[url.split("/")[-1].split(".")[0]])
        route = url.rsplit("/", 1)[1]
        if self.first_status != 302:
            return Response(self.first_status, b"nope")
        return Response(302, headers={"Location": self.LINK.format(route=route)})


PRICES = pd.DataFrame(
    {
        "ticker": ["AAA", "AAA", "BRK.B"],
        "date": ["2026-01-02", "2026-01-05", "2026-01-02"],
        "open": [10.0, 11.0, 100.0],
        "high": [12.0, 12.0, 110.0],
        "low": [9.0, 10.0, 90.0],
        "close": [10.0, 11.0, 100.0],
        "volume": [1000, 2000, 300],
        "closeadj": [9.0, 11.0, 100.0],
        "closeunadj": [20.0, 22.0, 100.0],
        "lastupdated": ["2026-01-06"] * 3,
    }
)


def test_bulk_download_follows_302_without_key_and_masks():
    http = FakeHttp({"stocks": csv_zip(PRICES)})
    frame = sh.SharadarProvider(KEY, http=http).export_table("SEP", years=5)
    assert len(frame) == 3 and frame["close"].tolist() == ["10.0", "11.0", "100.0"]
    first, second = http.calls
    assert first["url"] == "https://api.sharadar.com/v1.0/data/stocks" and first["params"] == {
        "years": 5
    }
    assert first["headers"] == {"x-api-key": KEY} and first["redirects"] is False
    assert (
        second["url"].startswith("https://files.example/")
        and second["headers"] == {}
        and second["params"] == {}
    )


def test_http_errors_never_leak_key():
    with pytest.raises((ConnectionError, ValueError), match="HTTP 401"):
        sh.SharadarProvider(KEY, http=FakeHttp({}, first_status=401)).export_table("SEP")
    with pytest.raises((ConnectionError, ValueError), match="expected a 302"):
        sh.SharadarProvider(KEY, http=FakeHttp({}, first_status=200)).export_table("SEP")

    class Boom:
        def get(self, *a, **k):
            raise RuntimeError(f"connect with x-api-key {KEY} failed")

    with pytest.raises((ConnectionError, ValueError)) as err:
        sh.SharadarProvider(KEY, http=Boom()).export_table("SEP")
    assert KEY not in str(err.value)


def test_unknown_table_and_bad_zip():
    with pytest.raises(ValueError):
        sh.SharadarProvider(KEY, http=FakeHttp({})).export_table("NOPE")
    with pytest.raises((ConnectionError, ValueError), match="not a zip"):
        sh.SharadarProvider(KEY, http=FakeHttp({"stocks": b"not a zip"})).export_table("SEP")
    two = io.BytesIO()
    with zipfile.ZipFile(two, "w") as z:
        z.writestr("a.csv", "x\n1\n")
        z.writestr("b.csv", "x\n1\n")
    with pytest.raises((ConnectionError, ValueError), match="exactly one CSV"):
        sh.read_export_zip(two.getvalue())


def test_read_export_zip_filters_by_ticker_across_chunks(monkeypatch):
    monkeypatch.setattr(sh, "CHUNK_ROWS", 2)
    frame = pd.DataFrame({"ticker": ["A", "B", "C", "A", "B"], "close": ["1", "2", "3", "4", "5"]})
    out = sh.read_export_zip(csv_zip(frame), "SEP", keep_tickers={"A", "B"})
    assert out[["ticker", "close"]].values.tolist() == [
        ["A", "1"],
        ["B", "2"],
        ["A", "4"],
        ["B", "5"],
    ]


def test_fetch_all_cuts_tables_to_the_sp500_universe():
    sp = pd.DataFrame(
        {
            "date": ["2026-06-01"] * 3 + ["2025-01-01"],
            "action": ["current", "current", "removed", "historical"],
            "ticker": ["AAA", "BBB", "GONE", "OLD"],
        }
    )
    prices = pd.DataFrame(
        {
            "ticker": ["AAA", "ZZZ", "GONE"],
            "date": ["2026-01-02"] * 3,
            "open": [1.0] * 3,
            "high": [1.0] * 3,
            "low": [1.0] * 3,
            "close": [1.0] * 3,
            "volume": [1] * 3,
            "closeadj": [1.0] * 3,
        }
    )
    funds = prices.assign(
        ticker=["SPY", "QQQ", "SPY"], date=["2026-01-02", "2026-01-02", "2026-01-05"]
    )
    tickers = pd.DataFrame({"ticker": ["AAA", "ZZZ", "SPY"]})
    actions = pd.DataFrame(
        {"ticker": ["AAA", "ZZZ"], "action": ["split", "split"], "date": ["2026-01-02"] * 2}
    )
    http = FakeHttp(
        {
            "sp500": csv_zip(sp),
            "stocks": csv_zip(prices),
            "funds": csv_zip(funds),
            "tickers": csv_zip(tickers),
            "actions": csv_zip(actions),
        }
    )
    out = sh.SharadarProvider(KEY, http=http).fetch_all()
    assert list(out) == list(sh.TABLES) and len(out["SP500"]) == 4
    assert sorted(out["SEP"]["ticker"]) == ["AAA", "GONE"]  # ZZZ is not an S&P 500 name
    assert out["SFP"]["ticker"].tolist() == ["SPY", "SPY"]  # funds: benchmark only
    assert out["TICKERS"]["ticker"].tolist() == ["AAA", "SPY"] and out["ACTIONS"][
        "ticker"
    ].tolist() == ["AAA"]
    assert [c["headers"] for c in http.calls if "api.sharadar.com" in c["url"]] == [
        {"x-api-key": KEY}
    ] * 5


def test_fetch_daily_uses_small_queries_and_cuts_tickers_to_the_days_members():
    sp = pd.DataFrame(
        {"date": ["2026-12-23"] * 2, "action": ["current"] * 2, "ticker": ["AAA", "BBB"]}
    )
    fund = pd.DataFrame(
        {"ticker": ["SPY"] * 2, "date": ["2026-12-22", "2026-12-23"], "closeadj": [728.7, 734.44]}
    )
    tickers = pd.DataFrame(
        {"table": ["stocks"] * 3, "ticker": ["AAA", "BBB", "ZZZ"], "sector": ["Energy"] * 3}
    )
    prices = pd.DataFrame(
        {"ticker": ["AAA", "BBB"], "date": ["2026-12-23"] * 2, "closeadj": [10.0, 20.0]}
    )

    class Http(FakeHttp):
        def get(self, url, params=None, headers=None, timeout=None, allow_redirects=True):
            record = {"url": url, "params": dict(params or {}), "headers": dict(headers or {})}
            if "/data/sp500" in url and "years" not in (params or {}):
                self.calls.append(record)
                return Response(content=sp.to_csv(index=False).encode())
            if "/data/funds" in url:
                self.calls.append(record)
                return Response(content=fund.to_csv(index=False).encode())
            if "/data/stocks" in url and "years" not in (params or {}):
                self.calls.append(record)
                return Response(content=prices.to_csv(index=False).encode())
            return super().get(url, params, headers, timeout, allow_redirects)

    http = Http({"tickers": csv_zip(tickers)})
    out = sh.SharadarProvider(KEY, http=http).fetch_daily("2026-12-23", window_start="2024-11-01")
    assert sorted(out["TICKERS"]["ticker"]) == ["AAA", "BBB"] and out["SFP"][
        "closeadj"
    ].tolist() == ["728.7", "734.44"]
    assert out["SEP"]["ticker"].tolist() == ["AAA", "BBB"]
    sp_call, fund_call = http.calls[0], http.calls[1]
    sep_call = next(
        c
        for c in http.calls
        if c["url"].endswith("/data/stocks")
        and "years" not in c["params"]
        and "ticker" in c["params"]
    )
    assert sp_call["params"] == {
        "from": "2026-12-23",
        "to": "2026-12-23",
        "format": "csv",
        "limit": 10000,
    }
    assert fund_call["params"]["ticker"] == "SPY" and fund_call["params"]["from"] == "2026-12-09"
    assert sep_call["params"] == {
        "from": "2024-11-01",
        "to": "2026-12-23",
        "ticker": "AAA,BBB",
        "format": "csv",
        "limit": sh.BAR_ROW_LIMIT,
    }
    assert sp_call["headers"] == {"x-api-key": KEY} == sep_call["headers"]
    with pytest.raises(ValueError, match="window_start"):
        sh.SharadarProvider(KEY, http=http).fetch_daily("2026-12-23")


def test_ticker_batches_respect_the_api_limits():
    """API: at most 30 tickers and 200 characters per request."""
    tickers = [f"T{i:03d}" for i in range(65)] + ["LONGTICKER" * 2] * 12
    seen = []

    class Recorder(sh.SharadarProvider):
        def __init__(self):
            super().__init__(transport=self.query)

        def query(self, route, params):
            seen.append(params["ticker"])
            return pd.DataFrame({"ticker": params["ticker"].split(",")})

    out = Recorder()._query_batches("stocks", tickers, {"from": "a", "to": "b"}, sh.BAR_ROW_LIMIT)
    assert len(out) == len(tickers) and all(
        len(batch.split(",")) <= 30 and len(batch) <= 200 for batch in seen
    )
    assert len(seen) > 65 // 30


def test_fetch_daily_for_an_unpublished_day_returns_an_empty_members_table():
    class Empty(FakeHttp):
        def get(self, url, params=None, headers=None, timeout=None, allow_redirects=True):
            return Response(
                content=b"date,action,ticker\n" if "sp500" in url else b"ticker,date,closeadj\n"
            )

    out = sh.SharadarProvider(KEY, http=Empty({})).fetch_daily("2026-12-24")
    assert out["SP500"].empty and out["TICKERS"].empty and out["SEP"].empty


def test_a_batch_that_hits_the_row_limit_is_an_error_not_a_silently_cut_window(monkeypatch):
    monkeypatch.setattr(sh, "BAR_ROW_LIMIT", 3)

    provider = sh.SharadarProvider(
        transport=lambda route, params: pd.DataFrame({"ticker": ["A"] * 3})
    )

    with pytest.raises((ConnectionError, ValueError), match="row limit"):
        provider._query_batches("stocks", ["A", "B"], {"from": "a", "to": "b"}, sh.BAR_ROW_LIMIT)
