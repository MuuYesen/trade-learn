"""Crowd mood example: mocked AssetFeed replies, no network and no real key."""

from __future__ import annotations

import io
import json
from importlib import import_module
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlsplit

import pandas as pd
import pytest

example = import_module("examples.engine.13_crowd_mood_feed")

# Seven days that end the day before yesterday, as a delayed series does.
LAST = pd.Timestamp.now(tz="UTC").normalize() - pd.Timedelta(days=2)
DAYS = pd.date_range(end=LAST, periods=7, freq="D")


def _mock_reply(monkeypatch, values):
    requests = []
    payload = {
        "success": True,
        "data": {
            "kind": "index",
            "series": [
                {"date": day.strftime("%Y-%m-%d"), "value": value}
                for day, value in zip(DAYS, values, strict=True)
            ],
        },
        "meta": None,
    }

    def urlopen(request, timeout):
        requests.append(request)
        return io.BytesIO(json.dumps(payload).encode())

    monkeypatch.setattr(example, "urlopen", urlopen)
    return requests


def _prices(index, close=None):
    close = close or [100.0 + step for step in range(len(index))]
    return pd.DataFrame(
        {
            "open": close,
            "high": close,
            "low": close,
            "close": close,
            "volume": [1000.0] * len(index),
        },
        index=index,
    )


def test_fetch_mood_asks_for_seven_days_and_keeps_null_as_nan(monkeypatch):
    requests = _mock_reply(monkeypatch, [61, 58, None, 55, 47, 52, None])

    mood = example.fetch_mood("crypto", "bitcoin", "test-key")

    [request] = requests
    url = urlsplit(request.full_url)
    assert url.netloc + url.path == "api.assetfeed.com/api/v2/get_chart_data"
    assert parse_qs(url.query) == {
        "class": ["crypto"],
        "identifier": ["bitcoin"],
        "kind": ["index"],
        "days": ["7"],
    }
    assert request.get_header("Authorization") == "Bearer test-key"
    assert list(mood.index) == list(DAYS)
    assert mood.isna().tolist() == [False, False, True, False, False, False, True]
    assert (mood.dropna() > 0).all()


def test_add_mood_never_reads_the_same_day():
    mood = pd.Series(range(10, 17), index=DAYS, dtype="float64")
    # Prices run up to today; the newest mood day is two days older.
    bars = _prices(pd.date_range(DAYS[0], periods=9, freq="D"))

    joined = example.add_mood(bars, mood)

    assert joined["mood"].iloc[:2].isna().all()
    assert joined["mood"].iloc[2:].tolist() == list(range(10, 17))
    with pytest.raises(ValueError):
        example.add_mood(bars, mood, lag_days=0)


def test_add_mood_accepts_naive_session_dates():
    mood = pd.Series(range(10, 17), index=DAYS, dtype="float64")
    bars = _prices(pd.DatetimeIndex([DAYS[4].tz_localize(None) + pd.Timedelta(hours=15)]))

    assert example.add_mood(bars, mood)["mood"].tolist() == [12.0]


@pytest.mark.parametrize(
    "moods,fills",
    [
        ([60, 60, 60, 60, 60, 60, 60], 1),  # bought once, held
        ([40, 40, 40, 40, 40, 40, 40], 0),  # never at the floor
        ([60, 60, None, None, 60, 60, 60], 1),  # no value: keep the position
        ([60, 60, None, 40, 40, 40, 40], 2),  # a low value closes it
        ([None] * 7, 0),
    ],
)
def test_strategy_on_seven_days(moods, fills):
    mood = pd.Series(moods, index=DAYS, dtype="float64")
    bars = example.add_mood(_prices(DAYS + pd.Timedelta(days=2)), mood)

    strategy = example.run_backtest(bars)

    assert len(strategy.stats.fills) == fills


def test_main_runs_end_to_end_with_mocked_sources(monkeypatch, capsys):
    requests = _mock_reply(monkeypatch, [60, 62, None, 64, 45, 44, 43])
    monkeypatch.setenv("ASSETFEED_API_KEY", "test-key")

    class Provider:
        def __init__(self, n_bars):
            pass

        def history_ohlc(self, symbol):
            days = pd.date_range(end=LAST + pd.Timedelta(days=2), periods=30, freq="D")
            index = pd.MultiIndex.from_product([days, [symbol]], names=["timestamp", "symbol"])
            return _prices(index)

    import tradelearn.data

    monkeypatch.setattr(tradelearn.data, "TradingViewProvider", Provider)

    example.main([])

    out = capsys.readouterr().out
    assert len(requests) == 1
    assert "Bars with a mood value: 6 of 7" in out
    assert "Final value:" in out


def test_main_stops_without_a_key(monkeypatch):
    monkeypatch.delenv("ASSETFEED_API_KEY", raising=False)

    with pytest.raises(SystemExit, match="ASSETFEED_API_KEY"):
        example.main([])


@pytest.mark.parametrize(
    "status,error,message",
    [
        (401, {"code": "invalid_api_key"}, "did not accept the key"),
        (429, {"code": "too_many_invalid_keys"}, "did not accept the key"),
        (429, {"code": "credits_exhausted"}, "no requests left"),
        (429, {"code": "insufficient_credits"}, "no requests left"),
        (429, {"code": "rate_limited"}, "Wait a minute"),
        (403, {"code": "tier_restricted"}, "Use --days 7"),
        (403, "account_blocked", "did not allow this account"),
        (422, {"code": "unavailable"}, "has no mood data for bitcoin"),
        (500, {"code": "server_error"}, "answered (HTTP 500)"),
    ],
)
def test_main_explains_a_refusal(monkeypatch, status, error, message):
    monkeypatch.setenv("ASSETFEED_API_KEY", "test-key")

    def urlopen(request, timeout):
        body = io.BytesIO(json.dumps({"success": False, "error": error}).encode())
        raise HTTPError(request.full_url, status, "refused", {}, body)

    monkeypatch.setattr(example, "urlopen", urlopen)

    with pytest.raises(SystemExit) as stopped:
        example.main([])

    assert message in str(stopped.value)
    assert "test-key" not in str(stopped.value)


def test_days_option_changes_the_request(monkeypatch):
    requests = _mock_reply(monkeypatch, [None] * 7)
    monkeypatch.setenv("ASSETFEED_API_KEY", "test-key")

    with pytest.raises(SystemExit, match="No mood values"):
        example.main(["--days", "30"])

    assert parse_qs(urlsplit(requests[0].full_url).query)["days"] == ["30"]


def test_unknown_days_value_stops_before_any_request(monkeypatch, capsys):
    requests = _mock_reply(monkeypatch, [60] * 7)
    monkeypatch.setenv("ASSETFEED_API_KEY", "test-key")

    with pytest.raises(SystemExit):
        example.main(["--days", "10"])

    assert "invalid choice" in capsys.readouterr().err
    assert requests == []
