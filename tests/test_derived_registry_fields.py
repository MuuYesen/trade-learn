"""The registry facts the two deployed strategies wrote by hand are now derived, field for field."""
from types import SimpleNamespace as NS

import pytest

pytest.importorskip("exchange_calendars")
pytest.importorskip("nautilus_trader")

from leafquant_monitor.log.derived import derived_registry_fields
from leafquant_monitor.strategy import TradeLogStrategy


def test_a_us_equity_strategy_with_its_calendar_gets_what_it_declared_before():
    assert derived_registry_fields("XNYS", [NS(asset_class="AssetClass.EQUITY")]) == dict(
        timezone="America/New_York", market="US", trading_calendar="trading_days",
        log_lead_seconds=-300, log_tail_seconds=0)
    assert derived_registry_fields("XTKS", [])["market"] == "JP"


def test_a_crypto_asset_without_a_calendar_is_crypto_24x7_and_its_declared_time_zone_wins():
    derived = derived_registry_fields(None, [NS(asset_class="AssetClass.CRYPTOCURRENCY")])
    assert dict(derived, timezone="Asia/Tokyo") == dict(timezone="Asia/Tokyo", market="CRYPTO", trading_calendar="24x7")


def test_what_cannot_be_derived_is_not_written():
    assert derived_registry_fields(None, [NS(asset_class="AssetClass.FX")]) == {"timezone": "UTC"}
    assert derived_registry_fields(None, []) == {"timezone": "UTC"}


@pytest.mark.parametrize("declared,lead,tail", [({}, -300, 0), (dict(log_lead_seconds=1500, log_tail_seconds=900), 1500, 900),
                                                (dict(log_lead_seconds=600), 600, 0), (dict(log_tail_seconds=60), -300, 60)])
def test_run_start_states_the_log_window_and_a_declaration_wins(declared, lead, tail):
    written = {}
    strategy = NS(logger=NS(settings=NS(declarations=dict(calendar="XNYS", **declared), sender_config=None),
                            writer=NS(update_identity=lambda **f: written.update(f))),
                  _monitor_instruments=lambda: [NS(asset_class="AssetClass.EQUITY")])
    TradeLogStrategy._declare_registry_fields(strategy)
    assert (written["log_lead_seconds"], written["log_tail_seconds"]) == (lead, tail)


def test_without_a_calendar_no_log_window_is_written():
    assert not {"log_lead_seconds", "log_tail_seconds"} & set(derived_registry_fields(None, []))
