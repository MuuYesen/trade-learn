"""``NautilusStore(adapter=..., account=..., demo=..., credentials=...)``: one shape for every venue."""
import pytest

pytest.importorskip("nautilus_trader")

from tradelearn import engine as bt

KEYS = dict(api_key="k" * 64, api_secret="s" * 64)
VENUES = {
    "ibkr": (dict(account="DU1234567", demo=True), "AAPL.NASDAQ", "AAPL.NASDAQ", "IB-DU1234567"),
    "binance": (dict(account="main", demo=True, credentials=KEYS), "BTCUSDT-PERP", "BTCUSDT-PERP.BINANCE",
                "BINANCE-main"),
    "bybit": (dict(account="main", demo=True, credentials=KEYS), "BTCUSDT-LINEAR", "BTCUSDT-LINEAR.BYBIT",
              "BYBIT-main"),
    "okx": (dict(account="main", demo=True, credentials=dict(KEYS, passphrase="p")), "BTC-USDT-SWAP",
            "BTC-USDT-SWAP.OKX", "OKX-main"),
}


def store(name, **override):
    return bt.stores.NautilusStore(adapter=name, **dict(VENUES[name][0], **override))


@pytest.mark.parametrize("name", list(VENUES))
def test_the_same_calls_assemble_an_official_node_without_connecting(name):
    _, symbol, instrument, account = VENUES[name]
    value = store(name)
    feed = value.getdata(dataname=symbol, timeframe=bt.TimeFrame.Minutes, compression=1, price="mid")
    assert str(feed.bar_type) == f"{instrument}-1-MINUTE-MID-INTERNAL"
    assert str(value.account_id) == account
    for key, item in value._prepare_feeds([feed.bar_type.instrument_id]).items():
        setattr(value, key, item)
    node = value._build_node()
    node.dispose()


@pytest.mark.parametrize("name,given,message", [
    ("ibkr", dict(demo=True), "ibkr 缺少参数 account"),
    ("ibkr", dict(account="DU1"), "要写明参数 demo"),
    ("ibkr", dict(account="U1234567", demo=True), "与账户号"),
    ("binance", dict(account="a", testnet=True), "已改名为 demo"),
    ("ibkr", dict(account="DU1", practice=True), "已改名为 demo"),
    ("binance", dict(account="a", demo=True, api_key="k"), "写在 credentials 里"),
    ("binance", dict(account="a", demo=True, credentials={"api_key": "k"}), "credentials 要写成"),
    ("okx", dict(account="a", demo=True, credentials=KEYS), "passphrase"),
])
def test_a_mistake_names_the_venue_and_the_parameter(name, given, message):
    with pytest.raises(ValueError, match=message):
        bt.stores.NautilusStore(adapter=name, **given)


@pytest.mark.parametrize("name,dataname", [("ibkr", "AAPL"), ("bybit", "BTCUSDT"), ("okx", "BTCUSDT")])
def test_an_identifier_that_does_not_say_which_instrument_is_refused(name, dataname):
    with pytest.raises(ValueError, match="标的要写"):
        store(name).getdata(dataname=dataname)


def test_binance_products_cannot_be_mixed_in_one_account():
    value = store("binance")
    ids = [value.getdata(dataname=name).bar_type.instrument_id for name in ("BTCUSDT", "ETHUSDT-PERP")]
    with pytest.raises(ValueError, match="不能混订"):
        value._prepare_feeds(ids)


def test_an_integer_account_is_the_same_account():
    assert str(store("binance", account=123).account_id) == "BINANCE-123"
