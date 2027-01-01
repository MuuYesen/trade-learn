"""The registry facts the two deployed strategies wrote by hand are now derived, field for field."""
from types import SimpleNamespace as NS

import pytest

pytest.importorskip("exchange_calendars")

from leafquant_monitor.log.derived import derived_registry_fields


def test_a_us_equity_strategy_with_its_calendar_gets_what_it_declared_before():
    assert derived_registry_fields("XNYS", [NS(asset_class="AssetClass.EQUITY")]) == dict(
        timezone="America/New_York", market="US", trading_calendar="trading_days")
    assert derived_registry_fields("XTKS", [])["market"] == "JP"


def test_a_crypto_asset_without_a_calendar_is_crypto_24x7_and_its_declared_time_zone_wins():
    derived = derived_registry_fields(None, [NS(asset_class="AssetClass.CRYPTOCURRENCY")])
    assert dict(derived, timezone="Asia/Tokyo") == dict(timezone="Asia/Tokyo", market="CRYPTO", trading_calendar="24x7")


def test_what_cannot_be_derived_is_not_written():
    assert derived_registry_fields(None, [NS(asset_class="AssetClass.FX")]) == {"timezone": "UTC"}
    assert derived_registry_fields(None, []) == {"timezone": "UTC"}
