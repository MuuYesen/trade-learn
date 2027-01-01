"""7.2: the default log source comes from the adapter descriptor, never from the account id text."""
import pytest

from leafquant_monitor import adapters


def test_account_id_finds_its_descriptor_by_the_template_prefix():
    assert adapters.find_by_account_id("IB-DU123")["source"] == "IBKR"
    assert adapters.find_by_account_id("BYBIT-UNIFIED-001")["name"] == "bybit"
    with pytest.raises(KeyError):
        adapters.find_by_account_id("NOSUCH-1")

def test_ibkr_account_gets_the_descriptor_source_not_the_account_prefix():
    pytest.importorskip("nautilus_trader")
    from tradelearn_runtime.store import NautilusStore
    value = NautilusStore.__new__(NautilusStore)
    value.account_id = "IB-DU123"
    value.exec_factories = {"IB": _factory("nautilus_trader.adapters.interactive_brokers")}
    assert value._descriptor_source() == "IBKR"


def test_an_adapter_without_a_descriptor_is_its_own_source():
    pytest.importorskip("nautilus_trader")
    from tradelearn_runtime.store import NautilusStore
    value = NautilusStore.__new__(NautilusStore)
    value.account_id = "WHATEVER-1"                       # never read from the account id text
    value.exec_factories = {"BINANCE": _factory("nautilus_trader.adapters.binance")}
    assert value._descriptor_source() == "BINANCE"


def _factory(module):
    return type("Factory", (), {"__module__": module})()
