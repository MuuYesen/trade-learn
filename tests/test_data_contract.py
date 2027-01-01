"""0.7.0 data-layer contract: one signature, one date parser, one adjust vocabulary, old names fail with the new spelling."""
import datetime as dt
import inspect

import pandas as pd
import pytest

import tradelearn.data as data
from tradelearn.data._contract import CAPABILITIES, DataProvider
from tradelearn.data.bars import normalize_bars

SOURCES = {
    "tdx": {},
    "tradingview": {},
    "tushare": {"token": "x"},
    "sharadar": {"token": "x"},
    "ssga": {"cache_root": "/nonexistent-ssga"},
}
MATRIX = {
    "tdx": {"history_ohlc", "resolve"},
    "tradingview": {"history_ohlc", "history_window", "search", "resolve"},
    "tushare": {"history_ohlc", "search", "resolve", "index_daily_close", "index_weights", "security_industry", "daily_basic"},
    "sharadar": {"history_ohlc", "index_daily_close", "security_industry", "members_on"},
    "ssga": {"index_weights", "security_industry", "members_on"},
}
CALLS = {
    "history_ohlc": lambda p: p.history_ohlc("X"),
    "history_window": lambda p: p.history_window("X", "1D"),
    "search": lambda p: p.search("x"),
    "resolve": lambda p: p.resolve("X"),
    "index_daily_close": lambda p: p.index_daily_close("X", start="2024-01-01", end="2024-01-31"),
    "index_weights": lambda p: p.index_weights("X", start="2024-01-01", end="2024-01-31"),
    "security_industry": lambda p: p.security_industry("X", as_of="2024-01-31"),
    "daily_basic": lambda p: p.daily_basic("X", start="2024-01-01", end="2024-01-31"),
    "members_on": lambda p: p.members_on("2024-01-31"),
}
ADJUST_OK = {
    "tdx": ("none",),
    "tradingview": ("none", "split", "dividend"),
    "tushare": ("none", "pre", "post"),
    "sharadar": ("split", "dividend"),
}
ADJUST_HINTS = {
    ("tdx", "split"): "只提供不复权",
    ("tdx", "pre"): "只提供不复权",
    ("tradingview", "pre"): "A 股前后复权",
    ("tradingview", "splits"): "已改名为",
    ("tradingview", "dividends"): "已改名为",
    ("tushare", "split"): "海外数据源",
    ("tushare", "dividend"): "海外数据源",
    ("sharadar", "none"): 'adjust="split"',
    ("sharadar", "post"): "dividend",
    ("sharadar", "pre"): "没有 A 股式前复权",
}
OLD_METHODS = {
    "security_daily": "history_ohlc",
    "resolve_symbol": "resolve",
    "search_symbols": "search",
    "stocksearch": "search",
}
OLD_ENTRIES = (
    "market_data_provider",
    "reference_data_provider",
    "UnsupportedReferenceMarketError",
    "ReferenceDataProvider",
)


def signature(obj, name):
    return [
        (p.name, p.kind, p.default)
        for p in inspect.signature(getattr(obj, name)).parameters.values()
        if p.kind is not p.VAR_KEYWORD and p.name != "self"
    ]


def provider(source):
    return data.data_provider(source, **SOURCES[source])


@pytest.mark.parametrize("name", CAPABILITIES)
def test_every_source_has_the_same_signature_for_a_method(name):
    expected = signature(DataProvider, name)
    for source in SOURCES:
        assert signature(provider(source), name) == expected, f"{source}.{name}"


@pytest.mark.parametrize("source", SOURCES)
def test_support_matrix_and_chinese_errors(source):
    p = provider(source)
    assert set(p.capabilities()) == MATRIX[source]
    for name in set(CAPABILITIES) - MATRIX[source]:
        with pytest.raises(data.UnsupportedCapabilityError, match=f"不提供 {name}（可用："):
            CALLS[name](p)


@pytest.mark.parametrize("value", ["2024-01-31", "20240131", dt.date(2024, 1, 31), dt.datetime(2024, 1, 31), pd.Timestamp("2024-01-31")])
def test_parse_date_accepts(value):
    assert data.parse_date(value, "start").normalize() == pd.Timestamp("2024-01-31")


@pytest.mark.parametrize("value", ["2024/01/31", "31-01-2024", 20240131, None, True, ""])
def test_parse_date_refuses_with_one_message(value):
    with pytest.raises(ValueError, match="start 日期格式不支持"):
        data.parse_date(value, "start")


@pytest.mark.parametrize("source,option,value", [
    ("tdx", "exchange", "NASDAQ"),
    ("tushare", "exchange", "NASDAQ"),
    ("sharadar", "exchange", "NASDAQ"),
    ("tdx", "anchor", "2024-01-31"),
    ("tradingview", "anchor", "2024-01-31"),
    ("sharadar", "anchor", "2024-01-31"),
])
def test_foreign_exchange_and_anchor_fail_in_chinese(source, option, value):
    p = provider(source)
    kwargs = {option: value, "start": "2024-01-01", "end": "2024-01-31"}
    if source == "sharadar":
        kwargs["adjust"] = "split"
    with pytest.raises(data.UnsupportedOptionError, match=rf"不支持参数 {option}"):
        p.history_ohlc("X", **kwargs)


@pytest.mark.parametrize("source,adjust,hint", [(s, a, h) for (s, a), h in ADJUST_HINTS.items()])
def test_adjust_vocabulary_errors_name_what_to_write(source, adjust, hint):
    p = provider(source)
    kwargs = {"start": "2024-01-01", "end": "2024-01-31", "adjust": adjust}
    with pytest.raises(data.UnsupportedOptionError, match=hint):
        p.history_ohlc("X", **kwargs)


def test_sharadar_default_none_is_refused_with_the_copyable_split_form():
    with pytest.raises(data.UnsupportedOptionError, match='adjust="split"'):
        provider("sharadar").history_ohlc("AAPL", start="2024-01-01", end="2024-01-31")


@pytest.mark.parametrize("source", SOURCES)
@pytest.mark.parametrize("old,new", list(OLD_METHODS.items()))
def test_old_method_names_fail_and_name_the_new_one(source, old, new):
    with pytest.raises(AttributeError, match=new):
        getattr(provider(source), old)


@pytest.mark.parametrize("name", OLD_ENTRIES)
def test_old_entry_names_fail_and_name_the_new_one(name):
    with pytest.raises(ImportError, match="data_provider|DataProvider|UnsupportedCapabilityError"):
        getattr(data, name)
    from tradelearn.data import providers
    with pytest.raises(ImportError, match="data_provider|DataProvider|UnsupportedCapabilityError"):
        getattr(providers, name)


def test_old_keywords_fail_and_name_the_new_one():
    tv = provider("tradingview")
    with pytest.raises(data.UnsupportedOptionError, match="adjust"):
        tv.history_window("NASDAQ:AAPL", "1D", adjustment="splits")
    with pytest.raises(data.UnsupportedOptionError, match="as_of"):
        provider("sharadar").members_on("2024-01-31", day="2024-01-31")
    with pytest.raises(data.UnsupportedOptionError, match="as_of"):
        provider("ssga").members_on("2024-01-31", day="2024-01-31")
    with pytest.raises(data.UnsupportedOptionError, match="as_of"):
        provider("sharadar").security_industry("AAPL", as_of="2024-01-31", day="2024-01-31")


DATE_CALLS = [
    ("tdx", lambda p: p.history_ohlc("SZ:000001", start="2024/01/01", end="2024-01-31")),
    ("tradingview", lambda p: p.history_ohlc("NASDAQ:AAPL", start="2024/01/01", end="2024-01-31")),
    ("tushare", lambda p: p.history_ohlc("000001.SZ", start="2024/01/01", end="2024-01-31")),
    ("sharadar", lambda p: p.history_ohlc("AAPL", start="2024/01/01", end="2024-01-31", adjust="split")),
    ("tushare", lambda p: p.index_daily_close("000300.SH", start="2024/01/01", end="2024-01-31")),
    ("tushare", lambda p: p.index_weights("000300.SH", start="2024/01/01", end="2024-01-31")),
    ("tushare", lambda p: p.daily_basic("000001.SZ", start="2024/01/01", end="2024-01-31")),
    ("tushare", lambda p: p.security_industry("000001.SZ", as_of="2024/01/01")),
    ("sharadar", lambda p: p.index_daily_close("SPY", start="2024/01/01", end="2024-01-31")),
    ("sharadar", lambda p: p.security_industry("AAPL", as_of="2024/01/01")),
    ("sharadar", lambda p: p.members_on("2024/01/01")),
    ("ssga", lambda p: p.index_weights("SPY", start="2024/01/01", end="2024-01-31")),
    ("ssga", lambda p: p.security_industry("AAPL", as_of="2024/01/01")),
    ("ssga", lambda p: p.members_on("2024/01/01")),
    ("tradingview", lambda p: p.history_window("NASDAQ:AAPL", "1D", to="2024/01/01")),
]


@pytest.mark.parametrize("source,call", DATE_CALLS)
def test_every_date_entry_refuses_the_same_bad_form(source, call):
    with pytest.raises(ValueError, match="日期格式不支持"):
        call(provider(source))


def _fail_if_called(*_args, **_kwargs):
    raise AssertionError("invalid date must be refused before any I/O")


OFFLINE_DATE_CALLS = [
    ("tdx", {"client_factory": _fail_if_called},
     lambda p: p.history_ohlc("SZ:000001", start="2024/01/01", end="2024-01-31")),
    ("tradingview", {"client_factory": _fail_if_called},
     lambda p: p.history_ohlc("NASDAQ:AAPL", start="2024/01/01", end="2024-01-31")),
    ("tradingview", {"client_factory": _fail_if_called},
     lambda p: p.history_window("NASDAQ:AAPL", "1D", to="2024/01/01")),
    ("tushare", {"transport": _fail_if_called},
     lambda p: p.history_ohlc("000001.SZ", start="2024/01/01", end="2024-01-31")),
    ("tushare", {"transport": _fail_if_called},
     lambda p: p.index_daily_close("000300.SH", start="2024/01/01", end="2024-01-31")),
    ("tushare", {"transport": _fail_if_called},
     lambda p: p.index_weights("000300.SH", start="2024/01/01", end="2024-01-31")),
    ("tushare", {"transport": _fail_if_called},
     lambda p: p.daily_basic("000001.SZ", start="2024/01/01", end="2024-01-31")),
    ("tushare", {"transport": _fail_if_called},
     lambda p: p.security_industry("000001.SZ", as_of="2024/01/01")),
    ("sharadar", {"transport": _fail_if_called},
     lambda p: p.history_ohlc("AAPL", start="2024/01/01", end="2024-01-31", adjust="split")),
    ("sharadar", {"transport": _fail_if_called},
     lambda p: p.index_daily_close("SPY", start="2024/01/01", end="2024-01-31")),
    ("sharadar", {"transport": _fail_if_called},
     lambda p: p.security_industry("AAPL", as_of="2024/01/01")),
    ("sharadar", {"transport": _fail_if_called},
     lambda p: p.members_on("2024/01/01")),
    ("ssga", {"cache_root": "/nonexistent-ssga", "transport": _fail_if_called},
     lambda p: p.index_weights("SPY", start="2024/01/01", end="2024-01-31")),
    ("ssga", {"cache_root": "/nonexistent-ssga", "transport": _fail_if_called},
     lambda p: p.security_industry("AAPL", as_of="2024/01/01")),
    ("ssga", {"cache_root": "/nonexistent-ssga", "transport": _fail_if_called},
     lambda p: p.members_on("2024/01/01")),
]


@pytest.mark.parametrize("source,options,call", OFFLINE_DATE_CALLS)
def test_every_date_entry_refuses_a_bad_form_before_any_io(source, options, call):
    with pytest.raises(ValueError, match="日期格式不支持"):
        call(data.data_provider(source, **options))


def test_history_ohlc_start_end_are_keyword_only():
    with pytest.raises(TypeError):
        provider("tushare").history_ohlc("000001.SZ", "2024-01-01", "2024-01-31")


def test_normalize_bars_keeps_its_own_default_pre():
    raw = pd.DataFrame({
        "timestamp": ["2024-01-01"], "symbol": ["AAA"],
        "open": [1.0], "high": [2.0], "low": [1.0], "close": [2.0], "volume": [100.0],
    })
    bars = normalize_bars(raw, market="US", freq="1d", engine="test", source="fixture")
    assert bars.attrs["adjust"] == "pre"
    assert inspect.signature(normalize_bars).parameters["adjust"].default == "pre"
