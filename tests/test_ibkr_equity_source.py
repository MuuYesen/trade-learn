"""IBKR may put a cash fallback in total; only matching NetLiquidation qualifies it as equity."""
import json
from types import SimpleNamespace as NS

import pytest

pytest.importorskip("nautilus_trader")

from nautilus_trader.core import UUID4
from nautilus_trader.model import AccountBalance, AccountId, AccountState, AccountType, Currency, Money

from leafquant_monitor.log import Decoder
from leafquant_monitor.logger import MonitorSettings, TradeLogger
from leafquant_monitor.strategy import TradeLogStrategy
from tests.test_log_format_logger import Recorder
from tests.windows_private_directory import make_private_test_directory
from tradelearn_runtime.account_state import NativeAccountProvider
from tradelearn_runtime.broker import NautilusBroker

ACCOUNT = AccountId("IB-TEST")
USD = Currency.from_str("USD")
TS = 1_797_000_000_000_000_000


def _state(total, net_liquidation, *, offset=0, other_currency=False, reported=True):
    balances = [AccountBalance(Money(total, USD), Money(total - 100, USD), Money(100, USD))]
    if other_currency:
        eur = Currency.from_str("EUR")
        balances.append(AccountBalance(Money(1, eur), Money(0, eur), Money(1, eur)))
    info = {"TotalCashValue": "100.00", "SettledCash": "100.00"}
    if net_liquidation is not None:
        info["NetLiquidation"] = net_liquidation
    return AccountState(ACCOUNT, AccountType.MARGIN, balances, [], reported, UUID4(), TS + offset, TS + offset, USD, info)


@pytest.mark.parametrize("cause, raw_equity", [
    ("summary_ended_without_equity", None),
    ("stream_ended_after_cash", None),
    ("account_updates_equity_disagrees_with_summary_total", "1000.00"),
])
def test_cold_start_waits_for_verified_equity_before_sizing(cause, raw_equity):
    account = NS(last_event=_state(100, raw_equity), base_currency=USD)
    cache = NS(account=lambda _: account)
    provider = NativeAccountProvider(ACCOUNT)
    broker = NautilusBroker.__new__(NautilusBroker)
    broker._check_thread = lambda: None
    broker._account_values = lambda: provider(cache)
    assert broker.getaccount()["equity"] is None, cause
    assert broker.account_clock is None
    with pytest.raises(ValueError, match="account equity unavailable"):
        broker.getvalue()

    account.last_event = _state(1000, "1000.00", offset=1)
    assert broker.getvalue() == 1000.0
    assert broker.account_clock["ts_event"] == TS + 1


def test_refresh_and_reconnect_keep_only_last_verified_equity_and_accept_real_loss():
    account = NS(last_event=_state(1000, "1000.00"), base_currency=USD)
    cache = NS(account=lambda _: account)
    provider = NativeAccountProvider(ACCOUNT)

    assert provider(cache)["equity"] == 1000.0
    for offset, raw_equity in [(1, None), (2, "1000.00")]:
        account.last_event = _state(100, raw_equity, offset=offset)
        stale = provider(cache)
        assert stale["equity"] == 1000.0 and stale["stale"]
        assert "account_ts_event" not in stale and "source_observed_utc_ns" not in stale

    account.last_event = _state(500, "500.00", offset=3)
    current = provider(cache)
    assert current["equity"] == 500.0 and not current.get("stale")
    assert current["account_ts_event"] == TS + 3


@pytest.mark.parametrize("raw_equity, other_currency, reported", [
    ("NaN", False, True),
    ("infinity", False, True),
    ("not reported", False, True),
    ("1000.00", True, True),
    ("1000.00", False, False),
])
def test_unusable_currency_or_equity_tag_does_not_qualify(raw_equity, other_currency, reported):
    account = NS(last_event=_state(1000, raw_equity, other_currency=other_currency, reported=reported),
                 base_currency=USD)
    assert NativeAccountProvider(ACCOUNT)(NS(account=lambda _: account))["equity"] is None


@pytest.mark.parametrize("source", ["IBKR", "CUSTOM"])
def test_snapshot_and_close_omit_unverified_equity_without_changing_valid_bytes(tmp_path, source):
    make_private_test_directory(tmp_path)
    recorder = Recorder()
    settings = MonitorSettings(source, "synth", str(ACCOUNT), str(tmp_path), framework_account_id=str(ACCOUNT),
                               framework_strategy_id="SYNTH-001")
    logger = TradeLogger(settings, recorder=recorder, console=False)
    account = NS(last_event=_state(1000, "1000.004"))
    cache = NS(account=lambda _: account, orders=lambda **_: [], orders_open=lambda **_: [], positions_open=lambda **_: [])
    host = NS(logger=logger, _monitor_cache=cache)
    decoder = Decoder()

    assert logger.sample_account(cache, observed_ts_ns=TS + 2)
    closing, _ = TradeLogStrategy._close_account_scalars(host)
    cash = b',"cash_balance":"100.00"'
    assert json.dumps(closing, separators=(",", ":")).encode() == (
        b'{"equity":"1000.00","margin_used":"900.00","available_margin":"100.00","ccy":"USD"' + cash + b'}'
    )
    for offset, evidence in [(1, None), (2, "1000.00")]:
        account.last_event = _state(100, evidence, offset=offset)
        assert logger.sample_account(cache, observed_ts_ns=TS + 10 + offset)
        assert TradeLogStrategy._close_account_scalars(host) is None
    snaps = [record for raw in recorder.lines if (record := decoder.feed(raw)).kind == "account_snapshot"]
    assert json.dumps(snaps[0].ext["account"], separators=(",", ":")).encode() == (
        b'{"equity":"1000.00","margin_used":"900.00","available_margin":"100.00","unrealized_pnl":"0",'
        b'"balance":"1000.00"' + cash + b'}'
    )
    for snap in snaps[1:]:
        expected = {"margin_used": "0.00", "available_margin": "100.00", "unrealized_pnl": "0"}
        expected["cash_balance"] = "100.00"
        assert snap.ext["account"] == expected
        assert "info" not in snap.payload["state"]
    logger.close()
