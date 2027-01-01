import pandas as pd
import pytest

import tradelearn.data as data
from tradelearn.data.sharadar import SharadarProvider


def transport(route, params):
    tickers = params.get("ticker", "").split(",")
    if route == "funds":
        return pd.DataFrame(
            [
                ["SPY", "2024-01-30", "490", "492", "488", "490", "10", "480"],
                ["SPY", "2024-01-31", "495", "496", "489", "491", "10", "485"],
            ],
            columns="ticker,date,open,high,low,close,volume,closeadj".split(","),
        )
    if route == "stocks":
        assert tickers == ["AAPL"]
        return pd.DataFrame(
            [
                ["AAPL", "2024-01-30", "10", "11", "9", "10", "100", "5"],
                ["AAPL", "2024-01-31", "10", "11", "9", "10", "200", "8"],
            ],
            columns="ticker,date,open,high,low,close,volume,closeadj".split(","),
        )
    if route == "sp500":
        return pd.DataFrame(
            [
                ["2024-01-31", "current", "AAPL"],
                ["2024-01-31", "current", "MSFT"],
                ["2024-01-30", "added", "MSFT"],
                ["2023-01-01", "removed", "OLD"],
            ],
            columns=["date", "action", "ticker"],
        )
    if route == "tickers":
        return pd.DataFrame(
            [["stocks", "AAPL", "Technology"]], columns=["table", "ticker", "sector"]
        )
    raise AssertionError(route)


def provider():
    return data.reference_data_provider("US", transport=transport)


def test_us_is_supported_and_jp_is_not():
    assert isinstance(provider(), SharadarProvider)
    with pytest.raises(data.UnsupportedReferenceMarketError):
        data.reference_data_provider("JP")


def test_index_close_is_adjusted_spy():
    close = provider().index_daily_close("SPY", "2024-01-01", "2024-01-31")
    assert list(close) == [480.0, 485.0] and close.index[0] == pd.Timestamp("2024-01-30")


def test_security_daily_none_and_post_adjust():
    p = provider()
    raw = p.security_daily("AAPL", "2024-01-01", "2024-01-31")
    assert raw.attrs["adjust"] == "none" and raw.iloc[0]["close"] == 10
    post = p.security_daily("AAPL", "2024-01-01", "2024-01-31", adjust="post")
    assert (
        post.iloc[0]["close"] == 5 and post.iloc[0]["open"] == 5 and post.iloc[0]["volume"] == 100
    )
    assert post.attrs["market"] == "US" and post.iloc[0]["amount"] == 100 * 10  # volume x unadjusted close
    with pytest.raises(ValueError):
        p.security_daily("AAPL", "2024-01-01", "2024-01-31", adjust="pre")


def test_industry_is_sharadar_sector():
    assert provider().security_industry("AAPL", "2024-01-31") == {
        "l1_code": "Technology",
        "l1_name": "Technology",
    }


def test_membership_before_added_event_excludes_member():
    members = provider().members_on("2024-01-29")
    assert members == {"AAPL"}


def test_truncated_or_duplicate_rows_rejected():
    def bad(route, params):
        frame = transport(route, params)
        return pd.concat([frame, frame.iloc[:1]])

    with pytest.raises(ValueError):
        data.reference_data_provider("US", transport=bad).security_daily(
            "AAPL", "2024-01-01", "2024-01-31"
        )


def test_prefetch_serves_many_tickers_in_batched_requests():
    calls = []

    def counting(route, params):
        calls.append((route, params.get("ticker", "").count(",") + 1))
        if route == "stocks" and "," in params.get("ticker", ""):
            return pd.DataFrame(
                [[t, d, "10", "11", "9", "10", "100", "5"] for t in params["ticker"].split(",")
                 for d in ("2024-01-30", "2024-01-31")],
                columns="ticker,date,open,high,low,close,volume,closeadj".split(","))
        if route == "tickers":
            return pd.DataFrame([["stocks", t, "Technology"] for t in params["ticker"].split(",")],
                                columns=["table", "ticker", "sector"])
        raise AssertionError((route, params))

    p = data.reference_data_provider("US", transport=counting)
    names = [f"T{i}" for i in range(130)]
    p.prefetch(names, "2024-01-01", "2024-01-31")
    before = len(calls)
    assert before == 10  # 5 batches of at most 30 tickers x (stocks, tickers)
    assert max(count for _, count in calls) <= 30
    for name in names:
        p.security_daily(name, "2024-01-01", "2024-01-31", adjust="post")
        assert p.security_industry(name, "2024-01-31")["l1_name"] == "Technology"
    assert len(calls) == before  # nothing re-requested


def test_prefetch_serves_a_narrower_window_than_it_loaded():
    def wide(route, params):
        if route == "stocks":
            return pd.DataFrame(
                [["AAPL", d, "10", "11", "9", "10", "100", "5"] for d in ("2024-01-02", "2024-01-30", "2024-01-31")],
                columns="ticker,date,open,high,low,close,volume,closeadj".split(","))
        return pd.DataFrame([["stocks", "AAPL", "Technology"]], columns=["table", "ticker", "sector"])

    p = data.reference_data_provider("US", transport=wide)
    p.prefetch(["AAPL"], "2024-01-01", "2024-01-31")
    bars = p.security_daily("AAPL", "2024-01-30", "2024-01-31")
    assert len(bars) == 2


def test_post_adjusted_bars_keep_the_ohlc_order_where_scaling_would_round_it_away():
    close, adjusted = 529.51, 486.722  # close * (adjusted / close) is one ulp below adjusted

    def rows(route, params):
        return pd.DataFrame(
            [["C", "2024-01-30", close, close, close, close, 10, adjusted]],
            columns="ticker,date,open,high,low,close,volume,closeadj".split(","),
        )

    bar = SharadarProvider(transport=rows).security_daily(
        "C", "2024-01-01", "2024-01-31", adjust="post"
    )
    assert bar.iloc[0][["open", "high", "low", "close"]].tolist() == [adjusted] * 4
