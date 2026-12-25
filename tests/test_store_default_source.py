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
    assert value._descriptor_source() == "IBKR"


def test_account_without_descriptor_must_declare_its_source():
    pytest.importorskip("nautilus_trader")
    from tradelearn_runtime.store import NautilusStore
    value = NautilusStore.__new__(NautilusStore)
    value.account_id = "NOSUCH-1"
    with pytest.raises(ValueError, match="declare its log source"):
        value._descriptor_source()
