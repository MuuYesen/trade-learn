import pandas as pd
import pytest

import tradelearn.data as data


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
    if route == "daily" and "date" in params:
        rows = {
            "2024-01-31": [
                ["AAPL", "2024-01-31", "300", "9"],
                ["MSFT", "2024-01-31", "100", "5"],
                ["OLD", "2024-01-31", "50", "1"],
                ["ZZZ", "2024-01-31", "5", "1"],
            ],
            "2024-01-30": [
                ["AAPL", "2024-01-30", "290", "9"],
                ["MSFT", "2024-01-30", "90", "5"],
                ["OLD", "2024-01-30", "50", "1"],
            ],
        }
        return pd.DataFrame(
            rows.get(params["date"], []), columns=["ticker", "date", "marketcap", "pb"]
        )
    if route == "daily":
        return pd.DataFrame(
            [["AAPL", "2024-01-30", "290", "9"], ["AAPL", "2024-01-31", "300", "10"]],
            columns=["ticker", "date", "marketcap", "pb"],
        )
    if route == "tickers":
        return pd.DataFrame(
            [["stocks", "AAPL", "Technology"]], columns=["table", "ticker", "sector"]
        )
    raise AssertionError(route)


def provider():
    return data.reference_data_provider("US", transport=transport)


def test_us_is_supported_and_jp_is_not():
    assert isinstance(provider(), data.SharadarProvider)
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


def test_index_weights_are_marketcap_weighted_members_at_month_end():
    weights = provider().index_weights("SP500", "2024-01-01", "2024-01-31")
    assert set(weights.columns) == {"date", "symbol", "weight"}
    assert set(weights.date) == {pd.Timestamp("2024-01-31")}
    got = dict(zip(weights.symbol, weights.weight))
    assert got == pytest.approx({"AAPL": 0.75, "MSFT": 0.25})


def test_membership_before_added_event_excludes_member():
    members = provider().members_on("2024-01-29")
    assert members == {"AAPL"}


def test_daily_basic_units_and_turnover():
    basic = provider().daily_basic("AAPL", "2024-01-01", "2024-01-31")
    assert basic.loc["2024-01-31", "pb"] == 10
    assert basic.loc["2024-01-31", "total_mv"] == 300e6
    # volume 200 shares / (marketcap 300e6 / close 10 = 30e6 shares) in percent
    assert basic.loc["2024-01-31", "turnover_rate"] == pytest.approx(200 / 30e6 * 100)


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
        if route == "daily" and "," in params.get("ticker", ""):
            return pd.DataFrame(
                [[t, d, "300", "9"] for t in params["ticker"].split(",") for d in ("2024-01-30", "2024-01-31")],
                columns=["ticker", "date", "marketcap", "pb"])
        if route == "tickers":
            return pd.DataFrame([["stocks", t, "Technology"] for t in params["ticker"].split(",")],
                                columns=["table", "ticker", "sector"])
        raise AssertionError((route, params))

    p = data.reference_data_provider("US", transport=counting)
    names = [f"T{i}" for i in range(130)]
    p.prefetch(names, "2024-01-01", "2024-01-31")
    before = len(calls)
    assert before == 15  # 5 batches of at most 30 tickers x (stocks, daily, tickers)
    assert max(count for _, count in calls) <= 30
    for name in names:
        p.security_daily(name, "2024-01-01", "2024-01-31", adjust="post")
        p.daily_basic(name, "2024-01-01", "2024-01-31")
        assert p.security_industry(name, "2024-01-31")["l1_name"] == "Technology"
    assert len(calls) == before  # nothing re-requested


def test_prefetch_serves_a_narrower_window_than_it_loaded():
    def wide(route, params):
        if route == "stocks":
            return pd.DataFrame(
                [["AAPL", d, "10", "11", "9", "10", "100", "5"] for d in ("2024-01-02", "2024-01-30", "2024-01-31")],
                columns="ticker,date,open,high,low,close,volume,closeadj".split(","))
        if route == "daily":
            return pd.DataFrame([["AAPL", d, "300", "9"] for d in ("2024-01-02", "2024-01-30", "2024-01-31")],
                                columns=["ticker", "date", "marketcap", "pb"])
        return pd.DataFrame([["stocks", "AAPL", "Technology"]], columns=["table", "ticker", "sector"])

    p = data.reference_data_provider("US", transport=wide)
    p.prefetch(["AAPL"], "2024-01-01", "2024-01-31")
    bars = p.security_daily("AAPL", "2024-01-30", "2024-01-31")
    assert len(bars) == 2
    assert len(p.daily_basic("AAPL", "2024-01-30", "2024-01-31")) == 2
