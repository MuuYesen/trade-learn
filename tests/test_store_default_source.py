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


@pytest.mark.parametrize("module,expected", [("tl_store.ctrader.factories", "CTRADER"),
                                             ("tl_store.mt5.factories", "MT5")])
def test_adapters_sharing_one_distribution_keep_their_own_source(monkeypatch, module, expected):
    pytest.importorskip("nautilus_trader")
    from tradelearn_runtime.store import NautilusStore
    registry = {name: {"name": name, "source": source, "distribution": {"package": "tl-store"}}
                for name, source in (("ctrader", "CTRADER"), ("mt5", "MT5"))}
    monkeypatch.setattr(adapters, "registry", lambda: registry)
    value = NautilusStore.__new__(NautilusStore)
    value.account_id = "X-1"
    value.exec_factories = {"X": _factory(module)}
    assert value._descriptor_source() == expected


def test_a_store_data_feed_calendar_is_the_run_calendar():
    pytest.importorskip("nautilus_trader")
    pytest.importorskip("exchange_calendars")
    from types import SimpleNamespace
    from tradelearn_runtime.bar_views import feed_context
    from tradelearn_runtime.store import NautilusStore
    value = NautilusStore.__new__(NautilusStore)
    data = SimpleNamespace(_view_context=feed_context({"calendar": "XNYS"}))     # what store.getdata() builds
    engine = SimpleNamespace(_calendar_name=None, datas=[data])
    assert value._declared_calendar_id(engine) == "XNYS"
    engine._calendar_name = "XTKS"
    with pytest.raises(ValueError, match="one exchange calendar per run"):
        value._declared_calendar_id(engine)


def _factory(module):
    return type("Factory", (), {"__module__": module})()
