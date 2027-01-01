import pandas as pd
import pytest

import tradelearn.data as data


def test_old_entries_are_gone_and_a_missing_capability_names_what_the_source_has():
    with pytest.raises(ImportError, match="data_provider"):
        data.reference_data_provider
    with pytest.raises(ImportError, match="data_provider"):
        data.market_data_provider
    with pytest.raises(data.UnsupportedCapabilityError, match="Tushare 不提供 members_on"):
        data.data_provider("tushare").members_on("2024-01-31")
    with pytest.raises(AttributeError, match="history_ohlc"):
        data.data_provider("tushare").security_daily


def test_reference_data_uses_historical_industry_and_fractional_weights():
    calls = []

    def transport(api, params, fields):
        calls.append((api, params))
        rows = {
            "index_daily": [["000300.SH", "20240131", 3000]],
            "index_weight": [["000300.SH", "000001.SZ", "20240131", 25]],
            "index_member_all": (
                [["000001.SZ", "B", "新", "b2", "二", "b3", "三", "20240201", None]]
                if params.get("is_new") == "Y"
                else [["000001.SZ", "A", "旧", "a2", "二", "a3", "三", "20200101", "20240201"]]
            ),
            "daily_basic": [["000001.SZ", "20240131", 10, 2, 3, 4, 5, 1, 6, 7]],
            "daily": [["000001.SZ", "20240131", 10, 11, 9, 10, 2, 3]],
        }
        return pd.DataFrame(rows[api], columns=fields.split(","))

    provider = data.data_provider("tushare", transport=transport)
    args = dict(start="2024-01-01", end="2024-01-31")
    assert provider.index_daily_close("000300.SH", **args).iloc[0] == 3000
    assert provider.index_weights("000300.SH", **args).iloc[0]["weight"] == 0.25
    assert provider.security_industry("000001.SZ", as_of="2024-01-31")["l1_name"] == "旧"
    assert provider.security_industry("000001.SZ", as_of="2024-02-01")["l1_name"] == "新"
    assert provider.daily_basic("000001.SZ", **args).iloc[0]["total_mv"] == 6
    assert provider.history_ohlc("000001.SZ", **args).iloc[0]["volume"] == 200
    assert {p["is_new"] for name, p in calls if name == "index_member_all"} == {"Y", "N"}


def test_history_ohlc_with_an_explicit_range_reuses_bars_cache_with_exact_range(tmp_path):
    calls = []

    def transport(api, params, fields):
        calls.append((api, params["start_date"], params["end_date"]))
        return pd.DataFrame(
            [["000001.SZ", params["end_date"], 10, 11, 9, 10, 2, 3]],
            columns=fields.split(","),
        )

    cache = data.BarsCache(tmp_path)
    provider = data.data_provider("tushare", cache=cache, transport=transport)
    symbol = "000001.SZ"
    original = provider.history_ohlc(symbol, start="2024-01-01", end="2024-01-31")
    cached = provider.history_ohlc(symbol, start="2024-01-01", end="2024-01-31")
    pd.testing.assert_frame_equal(original, cached)
    assert cached.attrs == original.attrs
    provider.history_ohlc(symbol, start="2024-01-01", end="2024-02-01")
    assert [end for _, _, end in calls] == ["20240131", "20240201"]


def test_reference_rejects_conflicting_historical_industries():
    def transport(api, params, fields):
        status = params["is_new"]
        return pd.DataFrame(
            [["000001.SZ", status, status, "b2", "二", "b3", "三", "20100101", None]],
            columns=fields.split(","),
        )

    provider = data.data_provider("tushare", transport=transport)
    with pytest.raises(ValueError, match="Conflicting"):
        provider.security_industry("000001.SZ", as_of="2024-01-01")
