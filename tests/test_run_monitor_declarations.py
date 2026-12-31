"""7.1: run(monitor={...}) declares the registry facts display_name, timezone, market and trading_calendar."""
import pytest

from leafquant_monitor.log.declared import RUN_KEYS, check_registry_fields


def test_run_keys_are_the_registry_facts_and_the_two_interval_declarations():
    assert RUN_KEYS == ("display_name", "timezone", "market", "trading_calendar", "decision_interval_ns",
                        "expected_order_interval_seconds", "log_lead_seconds", "log_tail_seconds")
    check_registry_fields(dict(display_name="SP500", timezone="America/New_York", market="US",
                               trading_calendar="trading_days"))
    with pytest.raises(ValueError):
        check_registry_fields(dict(market="us"))


def test_any_market_code_and_the_session_log_times_are_declarations():
    for market in ("US", "JP", "HK"):
        check_registry_fields(dict(market=market))
    check_registry_fields(dict(log_lead_seconds=1500, log_tail_seconds=900))
    check_registry_fields(dict(log_lead_seconds=-600, log_tail_seconds=0))  # a grace after the open
    for bad in (dict(log_lead_seconds=3601), dict(log_tail_seconds=-1), dict(log_lead_seconds=1.5), dict(market="U")):
        with pytest.raises(ValueError):
            check_registry_fields(bad)
