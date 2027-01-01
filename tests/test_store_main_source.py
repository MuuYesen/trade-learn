"""A factory written in the user's script must not become log source __MAIN__."""
import pytest

pytest.importorskip("nautilus_trader")

from tradelearn_runtime.store import NautilusStore


class _Factory:
    pass


def test_a_script_defined_adapter_factory_requires_an_explicit_monitor_source():
    _Factory.__module__ = "__main__"
    store = NautilusStore.__new__(NautilusStore)
    store.exec_factories = {"CUSTOM": _Factory()}
    with pytest.raises(ValueError, match='monitor=\\{"source"'):
        store._descriptor_source()


def test_an_official_adapter_module_still_names_its_own_source():
    store = NautilusStore.__new__(NautilusStore)

    class BinanceFactory:
        pass

    BinanceFactory.__module__ = "nautilus_trader.adapters.binance"
    store.exec_factories = {"BINANCE": BinanceFactory()}
    assert store._descriptor_source() == "BINANCE"
