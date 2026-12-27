"""Exercise optional bar economics through Engine and the native broker."""

import pandas as pd
import pytest

from tradelearn import engine as bt


def bars(prices=(100, 100, 100), **columns):
    return pd.DataFrame(
        {"open": [p - 1 for p in prices], "high": [p + 2 for p in prices],
         "low": [p - 2 for p in prices], "close": prices, "volume": 100, **columns},
        index=pd.date_range("2025-01-01", periods=len(prices), freq="D"),
    )


def test_instrument_projection_uses_existing_feed_metadata():
    frame = bars()
    frame.attrs["instrument_metadata"] = {
        "size_increment": 0.25, "min_quantity": 0.5, "max_quantity": 10,
        "settlement_currency": "USD",
    }
    data = bt.feeds.PandasData(dataname=frame)
    broker = bt.Cerebro().broker
    broker.bind_datas([data])
    metadata = broker.getinstrument(data)
    assert broker.getaccount()["currency"] == "USD"
    assert dict(metadata) == {
        "size_increment": 0.25, "min_quantity": 0.5, "max_quantity": 10,
        "settlement_currency": "USD", "multiplier": 1,
    }
    with pytest.raises(TypeError):
        metadata["min_quantity"] = 1
