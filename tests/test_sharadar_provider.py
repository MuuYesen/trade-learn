import pandas as pd
import pytest

import tradelearn.data as data
from tradelearn.data.providers import ReferenceDataUnavailableError


def transport(route, params):
    tickers = params["ticker"].split(",")
    if route == "funds":
        return pd.DataFrame(
            [["SPY", "2024-01-30", "490", "492", "488", "490", "10", "480"],
             ["SPY", "2024-01-31", "495", "496", "489", "491", "10", "485"]],
            columns="ticker,date,open,high,low,close,volume,closeadj".split(","))
    if route == "stocks":
        assert tickers == ["AAPL"]
        return pd.DataFrame(
            [["AAPL", "2024-01-30", "10", "11", "9", "10", "100", "5"],
             ["AAPL", "2024-01-31", "10", "11", "9", "10", "200", "8"]],
            columns="ticker,date,open,high,low,close,volume,closeadj".split(","))
    if route == "tickers":
        return pd.DataFrame([["stocks", "AAPL", "Technology"]], columns=["table", "ticker", "sector"])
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
    assert post.iloc[0]["close"] == 5 and post.iloc[0]["open"] == 5 and post.iloc[0]["volume"] == 100
    assert post.attrs["market"] == "US"
    with pytest.raises(ValueError):
        p.security_daily("AAPL", "2024-01-01", "2024-01-31", adjust="pre")


def test_industry_is_sharadar_sector():
    assert provider().security_industry("AAPL", "2024-01-31") == {
        "l1_code": "Technology", "l1_name": "Technology"}


def test_missing_sources_fail_loudly():
    p = provider()
    with pytest.raises(ReferenceDataUnavailableError):
        p.index_weights("SPY", "2024-01-01", "2024-01-31")
    with pytest.raises(ReferenceDataUnavailableError):
        p.daily_basic("AAPL", "2024-01-01", "2024-01-31")


def test_truncated_or_duplicate_rows_rejected():
    def bad(route, params):
        frame = transport(route, params)
        return pd.concat([frame, frame.iloc[:1]])
    with pytest.raises(ValueError):
        data.reference_data_provider("US", transport=bad).security_daily("AAPL", "2024-01-01", "2024-01-31")
