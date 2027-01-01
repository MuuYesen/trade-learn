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
    return data.data_provider("sharadar", transport=transport)


def test_sharadar_is_selected_by_source_name_and_an_unknown_source_is_refused():
    assert isinstance(provider(), SharadarProvider)
    with pytest.raises(ValueError, match="不认识的数据源"):
        data.data_provider("jp")


def test_index_close_is_adjusted_spy():
    close = provider().index_daily_close("SPY", start="2024-01-01", end="2024-01-31")
    assert list(close) == [480.0, 485.0] and close.index[0] == pd.Timestamp("2024-01-30")


def test_history_ohlc_split_and_dividend_adjust_and_the_default_none_is_refused_with_the_way_to_write_it():
    p = provider()
    raw = p.history_ohlc("AAPL", start="2024-01-01", end="2024-01-31", adjust="split")
    assert raw.attrs["adjust"] == "split" and raw.iloc[0]["close"] == 10
    post = p.history_ohlc("AAPL", start="2024-01-01", end="2024-01-31", adjust="dividend")
    assert (
        post.iloc[0]["close"] == 5 and post.iloc[0]["open"] == 5 and post.iloc[0]["volume"] == 100
    )
    assert post.attrs["market"] == "US" and post.iloc[0]["amount"] == 100 * 10  # volume x unadjusted close
    with pytest.raises(data.UnsupportedOptionError, match='adjust="split"'):        # never a silent split-adjusted price under the default
        p.history_ohlc("AAPL", start="2024-01-01", end="2024-01-31")
    with pytest.raises(data.UnsupportedOptionError, match="没有未复权价"):
        p.history_ohlc("AAPL", start="2024-01-01", end="2024-01-31", adjust="none")
    with pytest.raises(data.UnsupportedOptionError, match="dividend"):                 # the old name of dividend
        p.history_ohlc("AAPL", start="2024-01-01", end="2024-01-31", adjust="post")
    with pytest.raises(data.UnsupportedOptionError):
        p.history_ohlc("AAPL", start="2024-01-01", end="2024-01-31", adjust="pre")


def test_industry_is_sharadar_sector():
    assert provider().security_industry("AAPL", as_of="2024-01-31") == {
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
        data.data_provider("sharadar", transport=bad).history_ohlc(
            "AAPL", start="2024-01-01", end="2024-01-31", adjust="split"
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

    p = data.data_provider("sharadar", transport=counting)
    names = [f"T{i}" for i in range(130)]
    p.prefetch(names, "2024-01-01", "2024-01-31")
    before = len(calls)
    assert before == 10  # 5 batches of at most 30 tickers x (stocks, tickers)
    assert max(count for _, count in calls) <= 30
    for name in names:
        p.history_ohlc(name, start="2024-01-01", end="2024-01-31", adjust="dividend")
        assert p.security_industry(name, as_of="2024-01-31")["l1_name"] == "Technology"
    assert len(calls) == before  # nothing re-requested


def test_prefetch_serves_a_narrower_window_than_it_loaded():
    def wide(route, params):
        if route == "stocks":
            return pd.DataFrame(
                [["AAPL", d, "10", "11", "9", "10", "100", "5"] for d in ("2024-01-02", "2024-01-30", "2024-01-31")],
                columns="ticker,date,open,high,low,close,volume,closeadj".split(","))
        return pd.DataFrame([["stocks", "AAPL", "Technology"]], columns=["table", "ticker", "sector"])

    p = data.data_provider("sharadar", transport=wide)
    p.prefetch(["AAPL"], "2024-01-01", "2024-01-31")
    bars = p.history_ohlc("AAPL", start="2024-01-30", end="2024-01-31", adjust="split")
    assert len(bars) == 2


def test_split_and_dividend_match_the_0_6_none_and_post_values_bit_for_bit():
    """0.6.x none was split-adjusted close; 0.6.x post scaled OHLC by closeadj/close. Same fixture, exact equality."""
    p = provider()
    split = p.history_ohlc("AAPL", start="2024-01-01", end="2024-01-31", adjust="split")
    dividend = p.history_ohlc("AAPL", start="2024-01-01", end="2024-01-31", adjust="dividend")
    # fixture: 2024-01-30 close=10 closeadj=5; 2024-01-31 close=10 closeadj=8
    old_none_close = [10.0, 10.0]
    old_post_close = [5.0, 8.0]
    old_post_open = [5.0, 8.0]  # open 10 * closeadj/close
    assert split["close"].tolist() == old_none_close
    assert split["open"].tolist() == [10.0, 10.0]
    assert dividend["close"].tolist() == old_post_close
    assert dividend["open"].tolist() == old_post_open
    assert dividend["high"].tolist() == [5.5, 8.8]
    assert dividend["low"].tolist() == [4.5, 7.2]
    pd.testing.assert_series_equal(split["close"], pd.Series(old_none_close, index=split.index, name="close"), check_exact=True)
    pd.testing.assert_series_equal(dividend["close"], pd.Series(old_post_close, index=dividend.index, name="close"), check_exact=True)


def test_post_adjusted_bars_keep_the_ohlc_order_where_scaling_would_round_it_away():
    close, adjusted = 529.51, 486.722  # close * (adjusted / close) is one ulp below adjusted

    def rows(route, params):
        return pd.DataFrame(
            [["C", "2024-01-30", close, close, close, close, 10, adjusted]],
            columns="ticker,date,open,high,low,close,volume,closeadj".split(","),
        )

    bar = SharadarProvider(transport=rows).history_ohlc(
        "C", start="2024-01-01", end="2024-01-31", adjust="dividend"
    )
    assert bar.iloc[0][["open", "high", "low", "close"]].tolist() == [adjusted] * 4
