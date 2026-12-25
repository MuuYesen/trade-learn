"""7.1: run(monitor={...}) declares the registry facts display_name, timezone, market and trading_calendar."""
import pytest

from leafquant_monitor.log.declared import RUN_KEYS, check_registry_fields


def test_run_keys_are_the_registry_facts_and_the_two_interval_declarations():
    assert RUN_KEYS == ("display_name", "timezone", "market", "trading_calendar", "decision_interval_ns",
                        "expected_order_interval_seconds")
    check_registry_fields(dict(display_name="SP500", timezone="America/New_York", market="US",
                               trading_calendar="trading_days"))
    with pytest.raises(ValueError):
        check_registry_fields(dict(market="EU"))
