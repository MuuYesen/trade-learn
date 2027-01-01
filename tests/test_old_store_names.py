"""Old Store parameter names must fail with the new spelling, even before tl-store loads."""
import pytest

pytest.importorskip("nautilus_trader")

from tradelearn import engine as bt

CTRADER_CREDS = dict(client_id="c", client_secret="s", access_token="a", refresh_token="r")
MT5_CREDS = dict(data_token="d", trade_token="t")


@pytest.mark.parametrize("given,message", [
    (dict(account="12345678", practice=True, credentials=CTRADER_CREDS), "已改名为 demo"),
    (dict(account="12345678", demo=True, client_id="c"), "写在 credentials 里"),
])
def test_ctrader_old_names_name_the_new_spelling(given, message):
    with pytest.raises(ValueError, match=message):
        bt.stores.NautilusStore(adapter="ctrader", **given)


@pytest.mark.parametrize("given,message", [
    (dict(account="12345678", practice=True, credentials=MT5_CREDS), "已改名为 demo"),
    (dict(account="12345678", demo=True, data_token="d"), "写在 credentials 里"),
    (dict(account="12345678", demo=True, server="Demo", credentials=MT5_CREDS), "account_server"),
])
def test_mt5_old_names_name_the_new_spelling(given, message):
    with pytest.raises(ValueError, match=message):
        bt.stores.NautilusStore(adapter="mt5", **given)
