"""The logger writes the trading log format: intents before submission, snapshots only on change, run_start first."""
import json
from types import SimpleNamespace as NS

import pytest

pytest.importorskip("nautilus_trader")

from nautilus_trader.core import UUID4
from nautilus_trader.model import (AccountBalance, AccountId, AccountState, AccountType, Currency, Money)

from leafquant_monitor.log import Decoder
from leafquant_monitor.logger import MonitorSettings, TradeLogger
from tests.log_events import order_filled
from tests.windows_private_directory import make_private_test_directory


class Recorder:
    def __init__(self):
        self.lines = []

    def append(self, raw):
        self.lines.append(raw)
        return True

    def status(self):
        return json.dumps(dict(run_id="r1", accepted=len(self.lines), durable=len(self.lines), error=None))

    flush = close = status


def _logger(tmp_path, source="TESTSRC", account_id="TESTSRC-123"):
    make_private_test_directory(tmp_path)
    recorder = Recorder()
    settings = MonitorSettings(source, "ic-test", "123", str(tmp_path), framework_strategy_id="IC-001",
                               framework_account_id=account_id)
    return TradeLogger(settings, recorder=recorder), recorder


def _account_state(equity="1000.00", ts=1_797_000_000_000_000_000):
    usd = Currency.from_str("USD")
    balance = AccountBalance(Money.from_str(f"{equity} USD"), Money.from_str("0.00 USD"), Money.from_str(f"{equity} USD"))
    return AccountState(AccountId("TESTSRC-123"), AccountType.MARGIN, [balance], [], True, UUID4(), ts, ts, usd,
                        {"NetLiquidation": equity})


def _cache(state):
    account = NS(last_event=state)
    return NS(account=lambda _id: account, positions_open=lambda **_: [], orders_open=lambda **_: [], orders=lambda **_: [])


def test_every_written_line_decodes_run_start_first_and_orders_carry_the_official_body(tmp_path):
    logger, recorder = _logger(tmp_path)
    logger.record_event("order_filled", order_filled("C1", "T1"))
    decoder = Decoder()
    records = [decoder.feed(line) for line in recorder.lines]
    assert [r.kind for r in records] == ["run_start", "order_filled"]
    assert records[0].payload["source"] == "TESTSRC" and records[0].payload["framework_account_id"] == "TESTSRC-123"
    fill = records[1]
    assert fill.payload["type"] == "OrderFilled" and fill.payload["trade_id"] == "T1" and fill.payload["last_px"] == "100.25"
    assert fill.mono is not None and fill.identity["strategy_id"] == "ic-test"
    logger.close()


def test_account_snapshot_is_written_on_change_and_by_heartbeat_only(tmp_path):
    logger, recorder = _logger(tmp_path)
    cache, t0 = _cache(_account_state()), 1_797_000_100_000_000_000
    assert logger.sample_account(cache, observed_ts_ns=t0)
    assert logger.sample_account(cache, observed_ts_ns=t0 + 10 * 10**9) is None       # unchanged, inside 60 s
    assert logger.sample_account(cache, observed_ts_ns=t0 + 61 * 10**9)               # heartbeat
    changed = _cache(_account_state("1001.00", ts=1_797_000_100_000_000_001))
    assert logger.sample_account(changed, observed_ts_ns=t0 + 62 * 10**9)             # new account state
    decoder = Decoder()
    snaps = [r for r in map(decoder.feed, recorder.lines) if r.kind == "account_snapshot"]
    assert len(snaps) == 3 and snaps[0].payload["open_orders"] == {"complete": True, "reports": []}
    assert snaps[0].payload["state"]["balances"][0]["currency"] == "USD"
    logger.close()


def test_fact_kinds_without_a_mapping_are_refused_not_dropped(tmp_path):
    logger, _ = _logger(tmp_path)
    with pytest.raises(ValueError, match="no trading-log mapping"):
        logger.record("account_observation", {})
    assert logger.record_event("position_opened", NS()) is None  # no official serialisation: not recorded
    logger.close()


def test_order_intent_precedes_events_and_carries_reference_and_clocks(tmp_path):
    logger, recorder = _logger(tmp_path)
    logger.bind_order("C1", "trace1", reference=dict(instrument_id="BTCUSD.TESTVENUE", side="BUY", price="100.25",
        price_currency="USD", quantity_unit="BTC", source_ts_ns=1_797_000_000_000_000_000,
        source_reference="strategy_consumed_quote_at_submit"))
    request = dict(client_order_id="C1", instrument_id="BTCUSD.TESTVENUE", side="BUY", quantity="0.01",
                   submit_mono_ns=500, submit_utc_ns=1_797_000_000_100_000_000)
    logger.log_order_intent(request, dispatch=dict(nautilus_api_entry_mono_ns=520,
                            nautilus_api_entry_utc_ns=1_797_000_000_100_000_100),
                            decision=dict(observed_mono_ns=480, observed_ts_ns=1_797_000_000_090_000_000,
                                          market_callback_entry=None), details={"purpose": "entry"})
    logger.record_event("order_filled", order_filled("C1", "T1"))
    decoder = Decoder()
    records = [decoder.feed(line) for line in recorder.lines]
    kinds = [r.kind for r in records]
    assert kinds.index("order_intent") < kinds.index("order_filled")
    intent = next(r for r in records if r.kind == "order_intent").payload
    assert intent["timing_origin"] == "tl_callback_entry" and intent["decision_mono_ns"] == 480
    assert intent["submit_mono_ns"] == 520 and intent["quote"]["price"] == "100.25" and intent["details"] == {"purpose": "entry"}
    fill = next(r for r in records if r.kind == "order_filled")
    assert fill.ext["order_reference"]["price"] == "100.25"
    logger.close()


def test_startup_flatten_is_a_lifecycle_phase_and_its_orders_are_traceable(tmp_path):
    """restart -> startup flatten -> the closing fill is traceable through the standard order flow."""
    logger, recorder = _logger(tmp_path)
    logger.log_lifecycle("startup_flatten", state="engaged", reason="inherited position")
    logger.log_order_intent(dict(client_order_id="FLAT-1", instrument_id="BTCUSD.TESTVENUE", side="SELL", quantity="0.01",
                                 submit_mono_ns=10, submit_utc_ns=1_797_000_000_000_000_000),
                            dispatch=dict(nautilus_api_entry_mono_ns=12, nautilus_api_entry_utc_ns=1_797_000_000_000_000_100))
    logger.record_event("order_filled", order_filled("FLAT-1", "T-FLAT"))
    logger.log_fill_detail(trade_id="T-FLAT", client_order_id="FLAT-1", instrument_id="BTCUSD.TESTVENUE",
                           realized=dict(status="complete", position_effect="CLOSE", amount="-0.19", ccy="USD"))
    logger.log_lifecycle("startup_flatten", state="released")
    decoder = Decoder()
    records = [decoder.feed(line) for line in recorder.lines]
    assert [r.kind for r in records if r.kind != "run_start"] == [
        "lifecycle", "order_intent", "order_filled", "fill_detail", "lifecycle"]
    phases = [(r.payload["phase"], r.payload.get("state")) for r in records if r.kind == "lifecycle"]
    assert phases == [("startup_flatten", "engaged"), ("startup_flatten", "released")]
    ids = {r.payload.get("client_order_id") for r in records if r.kind in ("order_intent", "order_filled", "fill_detail")}
    assert ids == {"FLAT-1"}
    logger.close()


def test_unrealized_and_cash_balance_come_from_the_cache_marks_and_are_absent_without_a_mark(tmp_path):
    from decimal import Decimal
    from nautilus_trader.model import Currency, Money, Price

    class Instrument:
        def notional_value(self, quantity, price):
            return Money(Decimal(str(quantity)) * Decimal(str(price)), Currency.from_str("USD"))

        def make_price(self, value):
            return Price.from_str(f"{value:.2f}")

    position = _position()
    position.unrealized_pnl = lambda price: Money(Decimal("-0.19"), Currency.from_str("USD"))
    for mark, expected in ((Price.from_str("47100.00"), {"unrealized_pnl": "-0.19", "balance": "1000.19"}),
                           (None, {})):
        logger, recorder = _logger(tmp_path, source="IBKR")
        cache = NS(account=lambda _id: NS(last_event=_account_state()), positions_open=lambda **_: [position],
                   orders_open=lambda **_: [], orders=lambda **_: [], instrument=lambda _id: Instrument(), price=lambda _id, kind, m=mark: m)
        assert logger.sample_account(cache, observed_ts_ns=1_797_000_100_000_000_000)
        snap = next(r for r in map(Decoder().feed, recorder.lines) if r.kind == "account_snapshot")
        account = snap.ext["account"]
        assert account["equity"] == "1000.00" and account["available_margin"] == "1000.00"
        assert {k: account.get(k) for k in expected} == expected
        assert set(account) - {"equity", "margin_used", "available_margin"} == set(expected)
        logger.close()
        tmp_path = tmp_path / "again"


def _position(instrument="BTCUSD.TESTVENUE", qty="0.01"):
    from nautilus_trader.model import InstrumentId, PositionId, PositionSide, Quantity
    return NS(instrument_id=InstrumentId.from_str(instrument), side=PositionSide.LONG, quantity=Quantity.from_str(qty),
              ts_last=1_797_000_000_000_000_000, id=PositionId("P1"), avg_px_open=47000.0)


def test_without_adapter_facts_exposure_is_valued_at_the_open_price_from_the_cache(tmp_path):
    from decimal import Decimal
    from nautilus_trader.model import Currency, Money, Price

    class Instrument:
        def notional_value(self, quantity, price):
            return Money(Decimal(str(quantity)) * Decimal(str(price)), Currency.from_str("USD"))

        def make_price(self, value):
            return Price.from_str(f"{value:.2f}")

    logger, recorder = _logger(tmp_path)
    cache = NS(account=lambda _id: NS(last_event=_account_state()), positions_open=lambda **_: [_position()],
               orders_open=lambda **_: [], orders=lambda **_: [], instrument=lambda _id: Instrument(),
               price=lambda _id, kind: None)
    assert logger.sample_account(cache, observed_ts_ns=1_797_000_100_000_000_000)
    snap = next(r for r in map(Decoder().feed, recorder.lines) if r.kind == "account_snapshot")
    assert snap.ext["gross_exposure"]["method"] == "open_price" and "basis" not in snap.ext["gross_exposure"]
    assert snap.ext["gross_exposure"]["value"].startswith("470")  # 0.01 x 47000, no mark needed
    assert snap.ext["positions"]["BTCUSD.TESTVENUE"]["valuation"]["method"] == "open_price"
    logger.close()


def test_a_position_without_an_open_price_leaves_the_valuation_out_not_guessed(tmp_path):
    logger, recorder = _logger(tmp_path)
    cache = NS(account=lambda _id: NS(last_event=_account_state()), positions_open=lambda **_: [_position()],
               orders_open=lambda **_: [], orders=lambda **_: [], instrument=lambda _id: None, price=lambda _id, kind: None)
    assert logger.sample_account(cache, observed_ts_ns=1_797_000_100_000_000_000)
    snap = next(r for r in map(Decoder().feed, recorder.lines) if r.kind == "account_snapshot")
    assert "gross_exposure" not in snap.ext and "positions" not in snap.ext
    logger.close()


def test_an_empty_account_state_is_never_written_and_market_health_may_lack_session_flags(tmp_path):
    logger, recorder = _logger(tmp_path)
    usd = __import__("nautilus_trader.model", fromlist=["Currency"]).Currency.from_str("USD")
    empty = AccountState(AccountId("TESTSRC-123"), AccountType.MARGIN, [], [], True, UUID4(), 1_797_000_000_000_000_000,
                         1_797_000_000_000_000_000, usd)
    assert logger.sample_account(_cache(empty), observed_ts_ns=1_797_000_100_000_000_000) is None
    logger.record("market_health", {"instrument_id": "BTCUSD.TESTVENUE", "session_active": None,
                                    "subscription_expected": None, "last_callback_ts_ns": None})
    decoder = Decoder()
    kinds = [decoder.feed(line).kind for line in recorder.lines]
    assert "account_snapshot" not in kinds and "market_health" in kinds
    logger.close()


def test_market_health_is_written_on_change_plus_a_60s_heartbeat():
    from types import SimpleNamespace
    from leafquant_monitor.strategy import TradeLogStrategy as S
    rows = []
    fake = SimpleNamespace(
        _monitor_market={"A.X": dict(kind="quote", observed_ts_ns=0, source_ts_ns=0)},
        _monitor_expected_market={"A.X": (True, True)},
        logger=SimpleNamespace(settings=SimpleNamespace(heartbeat_seconds=10),
                               record=lambda kind, fields, **kw: rows.append(fields)),
        MARKET_HEALTH_HEARTBEAT_NS=S.MARKET_HEALTH_HEARTBEAT_NS)
    second = 1_000_000_000
    for tick in range(0, 200, 10):  # 200 s of 10 s ticks, callbacks keep arriving
        fake._monitor_market["A.X"]["observed_ts_ns"] = tick * second
        S._market_summary(fake, tick * second)
    assert len(rows) <= 4  # first + 60/120/180 s heartbeats
    fake._monitor_expected_market["A.X"] = (False, True)  # session flips: written at once
    S._market_summary(fake, 200 * second)
    assert len(rows) >= 2 and rows[-1]["session_active"] is False


def test_rebalance_batch_records_decode_render_and_terminals_need_outcome(tmp_path):
    from leafquant_monitor.log import InvalidRecord, render_record
    logger, recorder = _logger(tmp_path)
    logger.log_rebalance("B1", "started", targets_count=3, reason="signal", targets={"A": "0.05", "B": "0.045", "C": "0.05"})
    logger.log_rebalance("B1", "selling", orders=["C-1", "C-2"])
    logger.log_rebalance("B1", "completed", outcome_id="O-1", status="partial")
    decoder = Decoder()
    records = [decoder.feed(line) for line in recorder.lines]
    batch = [r for r in records if r.kind == "rebalance_batch"]
    assert [r.payload["phase"] for r in batch] == ["started", "selling", "completed"]
    assert batch[0].payload["targets"] == {"A": "0.05", "B": "0.045", "C": "0.05"}   # 计划权重原值随 started 写入
    assert batch[1].payload["orders"] == ["C-1", "C-2"] and batch[2].payload["status"] == "partial"
    assert render_record(batch[0]).text.split()[1] == "调仓批次" and "\n" not in render_record(batch[0]).text
    with pytest.raises(InvalidRecord, match="outcome_id"):
        logger.log_rebalance("B2", "aborted", status="failed", reason="gateway down")
        decoder.feed(recorder.lines[-1])
    with pytest.raises(InvalidRecord, match="phase"):
        logger.log_rebalance("B3", "paused")
        decoder.feed(recorder.lines[-1])


def test_the_adapter_private_info_of_the_account_state_is_never_logged(tmp_path):
    usd = Currency.from_str("USD")
    balance = AccountBalance(Money.from_str("1000.00 USD"), Money.from_str("0.00 USD"), Money.from_str("1000.00 USD"))
    state = AccountState(AccountId("TESTSRC-123"), AccountType.MARGIN, [balance], [], True, UUID4(),
                         1_797_000_000_000_000_000, 1_797_000_000_000_000_000, usd,
                         {"vendor_funds": {"raw": {"balance": "1"}}, "vendor_raw_snapshot": {"x": 1}})
    logger, recorder = _logger(tmp_path)
    assert logger.sample_account(_cache(state), observed_ts_ns=1_797_000_100_000_000_000)
    snap = next(r for r in map(Decoder().feed, recorder.lines) if r.kind == "account_snapshot")
    assert "info" not in snap.payload["state"] and "vendor_" not in json.dumps(snap.payload)
    logger.close()


def test_an_ibkr_shaped_state_without_base_currency_still_writes_ext_account(tmp_path):
    """IBKR AccountState (cash account in USD, no base currency, open position, no mark): equity/margin_used/
    available_margin come from the standard AccountBalance backed by NetLiquidation; unrealized/balance stay absent."""
    usd = Currency.from_str("USD")
    balance = AccountBalance(Money.from_str("1006609.47 USD"), Money.from_str("1344.99 USD"),
                             Money.from_str("1005264.48 USD"))
    ts = 1_797_000_000_000_000_000
    state = AccountState(AccountId("TESTSRC-123"), AccountType.MARGIN, [balance], [], True, UUID4(), ts, ts, None,
                         {"NetLiquidation": "1006609.47"})
    logger, recorder = _logger(tmp_path, source="IBKR")
    cache = NS(account=lambda _id: NS(last_event=state), positions_open=lambda **_: [_position()],
               orders_open=lambda **_: [], orders=lambda **_: [], instrument=lambda _id: None, price=lambda _id, kind: None)
    assert logger.sample_account(cache, observed_ts_ns=1_797_000_100_000_000_000)
    snap = next(r for r in map(Decoder().feed, recorder.lines) if r.kind == "account_snapshot")
    assert snap.ext["account"] == dict(equity="1006609.47", margin_used="1344.99", available_margin="1005264.48")
    assert snap.payload["positions"]["complete"] and len(snap.payload["positions"]["reports"]) == 1
    assert "gross_exposure" not in snap.ext and "positions" not in snap.ext
    logger.close()


def test_snapshot_fingerprint_ignores_what_quotes_derive_but_not_real_changes():
    from leafquant_monitor.logger import TradeLogger
    state = {"balances": [{"currency": "USD", "total": "1000.00", "free": "800.00", "locked": "200.00"}], "ts_event": 1}
    reports = [{"instrument_id": "ALLE=STK.SMART", "quantity": "100", "report_id": "r1", "ts_init": 5}]

    def ext(unrealized, balance, mark, quantity_value="18376"):
        return {"account": {"equity": "1000.00", "margin_used": "200.00", "unrealized_pnl": unrealized, "balance": balance},
                "positions": {"ALLE=STK.SMART": {"market_value": quantity_value, "mark_price": mark,
                                                 "valuation": {"method": "open_price", "ts": 7}}},
                "gross_exposure": {"value": quantity_value, "ts": 7}}

    def key(state_=state, reports_=reports, ext_=None):
        return TradeLogger._snapshot_fingerprint(state_, reports_, [], ext_ or ext("1.0", "999.0", "183.80"), True)
    base = key()
    assert key(ext_=ext("2.5", "997.5", "183.95")) == base                                        # marks moved: same snapshot
    assert key(reports_=[{**reports[0], "report_id": "r9", "ts_init": 99}]) == base               # fresh ids/clocks: same
    assert key(state_={**state, "ts_event": 2}) != base                                           # the venue pushed a new state
    assert key(reports_=[{**reports[0], "quantity": "159"}]) != base                              # a position changed
    assert key(ext_=ext("1.0", "999.0", "183.80", "99999")) != base                               # open-price valuation changed
    assert TradeLogger._snapshot_fingerprint(state, reports, [{"client_order_id": "C1"}], ext("1.0", "999.0", "183.80"), True) != base


def test_the_adapter_descriptors_are_read_once_however_many_snapshots_are_taken(tmp_path, monkeypatch):
    from leafquant_monitor import adapters
    calls, real = [], adapters.registry
    monkeypatch.setattr(adapters, "registry", lambda: calls.append(1) or real())
    logger, recorder = _logger(tmp_path)
    cache, t0 = _cache(_account_state()), 1_797_000_100_000_000_000
    for n in range(50):
        assert logger.sample_account(cache, observed_ts_ns=t0 + n, force=True)
    assert len(calls) == 1
    logger.close()


@pytest.mark.parametrize("source,facts", [("IBKR", {"cash_balance": "52450.46", "accrued_interest": "100.55"}),
                                          ("BYBIT", {})])
def test_the_session_close_account_carries_the_same_venue_facts_as_the_snapshot_of_that_state(tmp_path, monkeypatch,
                                                                                             source, facts):
    from leafquant_monitor import adapters
    from leafquant_monitor.strategy import TradeLogStrategy

    reads, find = [], adapters.account_descriptor
    monkeypatch.setattr(adapters, "account_descriptor", lambda name, account: reads.append(name) or find(name, account))
    usd = Currency.from_str("USD")
    balance = AccountBalance(Money.from_str("1000.00 USD"), Money.from_str("0.00 USD"), Money.from_str("1000.00 USD"))
    state = AccountState(AccountId("TESTSRC-123"), AccountType.MARGIN, [balance], [], True, UUID4(),
                         1_797_000_000_000_000_000, 1_797_000_000_000_000_000, usd,
                         {"AccruedCash": "100.55", "TotalCashValue": "52450.46", "NetLiquidation": "1000.00"})
    make_private_test_directory(tmp_path)
    recorder = Recorder()
    logger = TradeLogger(MonitorSettings(source, "ic-test", "123", str(tmp_path), framework_strategy_id="IC-001",
                                         framework_account_id="TESTSRC-123"), recorder=recorder)
    cache = _cache(state)
    assert logger.sample_account(cache, observed_ts_ns=1_797_000_100_000_000_000)
    snapshot = next(r for r in map(Decoder().feed, recorder.lines) if r.kind == "account_snapshot").ext["account"]
    host = NS(logger=logger, _monitor_cache=cache)
    closing, _ = TradeLogStrategy._close_account_scalars(host)
    again, _ = TradeLogStrategy._close_account_scalars(host)
    assert closing == again and closing.pop("ccy") == "USD"
    keys = ("cash_balance", "accrued_interest")
    assert {k: v for k, v in closing.items() if k in keys} == facts == {k: v for k, v in snapshot.items() if k in keys}
    assert reads == [source]
    logger.close()


def test_used_margin_is_the_initial_margin_once_the_broker_facts_are_logged():
    from decimal import Decimal

    from leafquant_monitor.log.reports import used_margin

    state = dict(balances=[dict(currency="USD")], margins=[dict(initial="0.00", currency="USD")])
    assert used_margin(dict(margin_used="2752.69"), state) == Decimal("2752.69")  # older logs: as logged
    assert used_margin(dict(margin_used="2752.69", accrued_interest="2752.69", cash_balance="1"), state) == 0
    assert used_margin(dict(margin_used="2752.69", accrued_interest="2752.69", cash_balance="1"), {}) is None  # no entry: never subtract
    assert used_margin(dict(margin_used="5", accrued_interest="1"), state) == 5  # one fact alone: older record
    assert used_margin(dict(accrued_interest="1"), state) is None


@pytest.mark.parametrize("source", ["IBKR", "MT5", "CTRADER", "KABU"])
def test_existing_broker_account_bytes(tmp_path, source):
    from decimal import Decimal
    from nautilus_trader.model import Price
    from leafquant_monitor.strategy import TradeLogStrategy

    logger, recorder = _logger(tmp_path, source=source)
    cache = _cache(_account_state())
    position = _position()
    position.unrealized_pnl = lambda price: Money(Decimal("-0.19"), Currency.from_str("USD"))
    cache.positions_open = lambda **_: [position]
    cache.instrument = lambda _: None
    cache.price = lambda *_: Price.from_str("47001.00")
    assert logger.sample_account(cache, observed_ts_ns=1_797_000_100_000_000_000)
    snapshot = next(r for r in map(Decoder().feed, recorder.lines) if r.kind == "account_snapshot")
    assert json.dumps(snapshot.ext["account"], separators=(",", ":")).encode() == (
        b'{"equity":"1000.00","margin_used":"0.00","available_margin":"1000.00",'
        b'"unrealized_pnl":"-0.19","balance":"1000.19"}'
    )
    closing, _ = TradeLogStrategy._close_account_scalars(NS(logger=logger, _monitor_cache=cache))
    assert json.dumps(closing, separators=(",", ":")).encode() == (
        b'{"equity":"1000.00","margin_used":"0.00","available_margin":"1000.00","ccy":"USD"}'
    )
    logger.close()


def _wallet_position(instrument, account_id, side, quantity, entry):
    from nautilus_trader.model import (ClientOrderId, LiquiditySide, OrderFilled, OrderType, Position, PositionId,
                                       Price, Quantity, StrategyId, TradeId, TraderId, VenueOrderId)

    tag = side.name
    fill = OrderFilled(TraderId("TRADER-001"), StrategyId("EXTERNAL"), instrument.id, ClientOrderId(tag),
                       VenueOrderId(tag), account_id, TradeId(tag), side, OrderType.MARKET,
                       Quantity.from_str(quantity), Price.from_str(entry), instrument.quote_currency,
                       LiquiditySide.TAKER, UUID4(), 1, 1, True, PositionId(tag))
    return Position(instrument, fill)


@pytest.mark.parametrize("venue", ["BINANCE", "BYBIT", "OKX"])
def test_wallet_equity_uses_all_account_positions_and_preserves_missing_marks(tmp_path, venue):
    from nautilus_trader.model import OrderSide, Price, PriceType
    from nautilus_trader.testkit.providers import TestInstrumentProvider
    from leafquant_monitor.strategy import TradeLogStrategy
    from tradelearn_runtime.account_state import NativeAccountProvider

    account_id = AccountId(f"{venue}-TEST")
    instrument = TestInstrumentProvider.btcusdt_perp_binance()
    currency = instrument.settlement_currency
    balance = AccountBalance(Money(1000, currency), Money(200, currency), Money(800, currency))
    ts = 1_797_000_000_000_000_000
    state = AccountState(account_id, AccountType.MARGIN, [balance], [], True, UUID4(), ts, ts, currency)
    cache = _cache(state)
    cache.account(account_id).base_currency = currency
    positions = [_wallet_position(instrument, account_id, OrderSide.BUY, "2", "10000.0"),
                 _wallet_position(instrument, account_id, OrderSide.SELL, "1", "10000.0")]
    cache.positions_open = lambda *, account_id, strategy_id=None: [] if strategy_id else positions
    cache.instrument = lambda _: instrument
    cache.price = lambda _, kind: Price.from_str("10010.0" if kind == PriceType.MARK else "10001.0")
    logger, recorder = _logger(tmp_path, source="CUSTOM", account_id=str(account_id))
    provider = NativeAccountProvider(account_id)
    host = NS(logger=logger, _monitor_cache=cache)
    decoder = Decoder()

    for offset, expected_equity in [(1, "1010.00000000"), (2, None), (3, "1000.00000000")]:
        if offset == 2:
            cache.price = lambda *_: None
        if offset == 3:
            positions.clear()
        assert logger.sample_account(cache, observed_ts_ns=ts + offset)
        records, recorder.lines = recorder.lines, []
        account = next(r.ext["account"] for r in map(decoder.feed, records) if r.kind == "account_snapshot")
        closing, _ = TradeLogStrategy._close_account_scalars(host)
        assert account.get("equity") == closing.get("equity") == expected_equity
        assert account["balance"] == "1000.00000000"
        runtime = provider(cache)
        assert runtime["equity"] == (1010.0 if expected_equity is None else float(expected_equity))
        assert bool(runtime.get("equity_price_stale")) == (offset == 2)
        from tradelearn_runtime.execution import _RuntimeBridge
        risk = _RuntimeBridge._risk_account(NS(_account_provider=provider, account=lambda: runtime))
        assert risk["equity"] == (None if offset == 2 else runtime["equity"])
    logger.close()


def test_inverse_pnl_in_settlement_currency_and_multicurrency_wallet(tmp_path):
    from nautilus_trader.model import OrderSide, Price
    from nautilus_trader.testkit.providers import TestInstrumentProvider

    account_id = AccountId("BYBIT-TEST")
    instrument = TestInstrumentProvider.btcusd_bybit()
    btc = instrument.settlement_currency
    usd = Currency.from_str("USD")
    wallet = AccountBalance(Money(1, btc), Money(0, btc), Money(1, btc))
    other = AccountBalance(Money(20, usd), Money(0, usd), Money(20, usd))
    ts = 1_797_000_000_000_000_000
    logger, recorder = _logger(tmp_path, source="BYBIT", account_id=str(account_id))
    decoder = Decoder()
    position = _wallet_position(instrument, account_id, OrderSide.BUY, "100", "10000.0")
    for offset, balances, base, equity in (
        (1, [wallet], btc, "1.00500000"),
        (2, [wallet, other], btc, "1.00500000"),
        (3, [wallet, other], None, "1.00500000"),
        (4, [AccountBalance(Money(0, Currency.from_str("USDT")), Money(0, Currency.from_str("USDT")),
                            Money(0, Currency.from_str("USDT"))), wallet], None, "1.00500000"),
    ):
        state = AccountState(account_id, AccountType.MARGIN, balances, [], True, UUID4(), ts, ts, base)
        cache = _cache(state)
        cache.positions_open = lambda *, account_id, strategy_id=None: [] if strategy_id else [position]
        cache.instrument = lambda _: instrument
        cache.price = lambda *_: Price.from_str("20000.0")
        assert logger.sample_account(cache, observed_ts_ns=ts + offset)
        records, recorder.lines = recorder.lines, []
        snapshot = next(r for r in map(decoder.feed, records) if r.kind == "account_snapshot")
        account = snapshot.ext.get("account", {})
        assert account.get("equity") == equity
        assert account["currency"] == "BTC" and account["balance"] == "1.00000000"
        if other in balances:
            assert snapshot.ext["account_by_currency"]["USD"]["equity"] == "20.00"
    logger.close()


def test_wallet_spot_inventory_and_cross_currency_pnl():
    from nautilus_trader.model import OrderSide, Price
    from nautilus_trader.testkit.providers import TestInstrumentProvider
    from leafquant_monitor.log.reports import wallet_account_groups

    account_id = AccountId("BYBIT-TEST")
    spot = TestInstrumentProvider.btcusdt_binance()
    inverse = TestInstrumentProvider.btcusd_bybit()
    positions = [_wallet_position(spot, account_id, OrderSide.BUY, "0.1", "10000.0")]
    instruments = {spot.id: spot, inverse.id: inverse}
    cache = NS(instrument=instruments.get, positions_open=lambda **_: positions, price=lambda *_: None)
    state = dict(account_type="MARGIN",
                 balances=[dict(currency="USDT", total="1000", free="1000", locked="0")])
    assert wallet_account_groups(state, cache, account_id)[1]["USDT"]["equity"] == "1000"
    positions.append(_wallet_position(inverse, account_id, OrderSide.BUY, "100", "10000.0"))
    cache.price = lambda *_: Price.from_str("20000.0")
    primary, groups = wallet_account_groups(state, cache, account_id)
    assert primary is None and groups["USDT"]["equity"] == "1000"


def test_undeclared_total_does_not_publish_equity_or_balance(tmp_path, caplog, monkeypatch):
    from leafquant_monitor import _diagnostics
    from tradelearn_runtime.account_state import NativeAccountProvider

    monkeypatch.setattr(_diagnostics, "PROCESS", _diagnostics.LogDiagnostics())
    logger, recorder = _logger(tmp_path)
    assert logger.sample_account(_cache(_account_state()), observed_ts_ns=1_797_000_100_000_000_000)
    snapshot = next(r for r in map(Decoder().feed, recorder.lines) if r.kind == "account_snapshot")
    assert snapshot.ext["account"] == {"margin_used": "0.00", "available_margin": "1000.00"}
    provider = NativeAccountProvider("TESTSRC-123")
    assert provider(_cache(_account_state()))["equity"] == 1000.0
    assert caplog.text.count("account_total_undeclared") == 1
    logger.close()


@pytest.mark.parametrize("source,secondary", [("BINANCE", "BNB"), ("BYBIT", "BTC"), ("OKX", "BTC")])
def test_multicurrency_wallet_keeps_usdt_primary_and_values_additional_collateral(tmp_path, source, secondary):
    from nautilus_trader.model import OrderSide, Price
    from nautilus_trader.testkit.providers import TestInstrumentProvider
    from tradelearn_runtime.account_state import NativeAccountProvider

    account_id = AccountId(f"{source}-TEST")
    instrument = TestInstrumentProvider.btcusdt_perp_binance()
    usdt = instrument.settlement_currency
    alt = Currency.from_str(secondary)
    # Alternate collateral first, to verify the producer does not pick the first wallet.
    balances = [AccountBalance(Money(1, alt), Money(0, alt), Money(1, alt)),
                AccountBalance(Money(1000, usdt), Money(200, usdt), Money(800, usdt))]
    ts = 1_797_000_000_000_000_000
    state = AccountState(account_id, AccountType.MARGIN, balances, [], True, UUID4(), ts, ts, None)
    cache = _cache(state)
    position = _wallet_position(instrument, account_id, OrderSide.BUY, "2", "10000.0")
    cache.positions_open = lambda *, account_id, strategy_id=None: [] if strategy_id else [position]
    cache.instrument = lambda _: instrument
    cache.price = lambda *_: Price.from_str("10010.0")
    logger, recorder = _logger(tmp_path, source=source, account_id=str(account_id))
    assert logger.sample_account(cache, observed_ts_ns=ts + 1)
    snapshot = next(r for r in map(Decoder().feed, recorder.lines) if r.kind == "account_snapshot")
    groups = snapshot.ext["account_by_currency"]
    assert groups["USDT"]["equity"] == "1020.00000000"
    assert groups[secondary]["equity"] == groups[secondary]["balance"]
    assert groups[secondary]["unrealized_pnl"] == "0"
    assert snapshot.ext["account"] == dict(groups["USDT"], currency="USDT")
    assert "base_currency" not in snapshot.payload["state"]
    assert NativeAccountProvider(account_id)(cache)["equity"] == 1020.0

    cache.price = lambda *_: None
    assert logger.sample_account(cache, observed_ts_ns=ts + 2)
    snapshot = [r for r in map(Decoder().feed, recorder.lines) if r.kind == "account_snapshot"][-1]
    groups = snapshot.ext["account_by_currency"]
    assert "equity" not in groups["USDT"] and "equity" in groups[secondary]
    assert NativeAccountProvider(account_id)(cache)["equity"] is None  # No earlier mark in this provider.
    logger.close()


def test_bnb_only_wallet_has_its_own_equity_without_implying_usdt(tmp_path):
    account_id = AccountId("BINANCE-TEST")
    bnb = Currency.from_str("BNB")
    balance = AccountBalance(Money(0.01, bnb), Money(0, bnb), Money(0.01, bnb))
    ts = 1_797_000_000_000_000_000
    state = AccountState(account_id, AccountType.MARGIN, [balance], [], True, UUID4(), ts, ts, None)
    logger, recorder = _logger(tmp_path, source="BINANCE", account_id=str(account_id))
    assert logger.sample_account(_cache(state), observed_ts_ns=ts + 1)
    snapshot = next(r for r in map(Decoder().feed, recorder.lines) if r.kind == "account_snapshot")
    assert set(snapshot.ext["account_by_currency"]) == {"BNB"}
    assert snapshot.ext["account"]["currency"] == "BNB"
    assert snapshot.ext["account"]["equity"] == "0.01000000"
    logger.close()


def test_sandbox_with_custom_venue_uses_wallet_valuation():
    from nautilus_trader.model import OrderSide, Price
    from nautilus_trader.testkit.providers import TestInstrumentProvider
    from tradelearn_runtime.account_state import NativeAccountProvider

    account_id = AccountId("SIM-TEST")
    instrument = TestInstrumentProvider.btcusdt_perp_binance()
    usdt = instrument.settlement_currency
    balance = AccountBalance(Money(1000, usdt), Money(200, usdt), Money(800, usdt))
    state = AccountState(account_id, AccountType.MARGIN, [balance], [], True, UUID4(), 1, 1, usdt)
    cache = _cache(state)
    cache.positions_open = lambda **_: [_wallet_position(instrument, account_id, OrderSide.BUY, "2", "10000.0")]
    cache.instrument = lambda _: instrument
    cache.price = lambda *_: Price.from_str("10010.0")
    assert NativeAccountProvider(account_id, source="SANDBOX")(cache)["equity"] == 1020.0


@pytest.mark.parametrize("base_code", [None, "USDT"])
def test_cash_wallet_spot_conversion_does_not_publish_partial_primary_equity(tmp_path, base_code):
    from tradelearn.backtest.strategy import Strategy
    from tradelearn_runtime.account_state import NativeAccountProvider
    from tradelearn_runtime.broker import NautilusBroker

    account_id = AccountId("BINANCE-TEST")
    usdt, btc = Currency.from_str("USDT"), Currency.from_str("BTC")
    base = None if base_code is None else Currency.from_str(base_code)
    logger, recorder = _logger(tmp_path, source="BINANCE", account_id=str(account_id))
    provider = NativeAccountProvider(account_id)
    broker = NautilusBroker.__new__(NautilusBroker)
    broker._check_thread = lambda: None
    strategy = Strategy.__new__(Strategy)
    strategy.broker = broker
    strategy._resolve_data = lambda data: data
    sized_orders = []
    strategy.order_target_value = lambda **intent: sized_orders.append(intent)
    decoder = Decoder()
    ts = 1_797_000_000_000_000_000

    cases = [
        ({"USDT": 101000}, "USDT", 101000.0),                     # Before buying BTC.
        ({"USDT": 1000, "BTC": 1}, None, None),                  # Partial conversion.
        ({"USDT": 0, "BTC": 1}, None, None),                     # Full conversion, two native balance rows.
        ({"USDT": 102000, "BTC": 0}, base_code, 102000.0 if base_code else None),
        ({"USDT": 102000}, "USDT", 102000.0),                    # All BTC sold back and zero row dropped.
        ({"BTC": 1}, None if base_code else "BTC", None if base_code else 1.0),
    ]
    currencies = {"USDT": usdt, "BTC": btc}
    for offset, (wallets, expected_primary, expected_equity) in enumerate(cases):
        balances = [AccountBalance(Money(amount, currencies[code]), Money(0, currencies[code]),
                                   Money(amount, currencies[code])) for code, amount in wallets.items()]
        state = AccountState(account_id, AccountType.CASH, balances, [], True, UUID4(), ts, ts, base)
        cache = _cache(state)
        broker._account_values = lambda: provider(cache)
        assert logger.sample_account(cache, observed_ts_ns=ts + offset)
        records, recorder.lines = recorder.lines, []
        snapshot = next(r for r in map(decoder.feed, records) if r.kind == "account_snapshot")
        assert {code: float(group["equity"]) for code, group in snapshot.ext["account_by_currency"].items()} == wallets
        if expected_primary is None:
            assert "account" not in snapshot.ext
            count = len(sized_orders)
            with pytest.raises(ValueError, match="account equity unavailable"):
                strategy.order_target_percent(target=0.5)
            assert len(sized_orders) == count
        else:
            assert snapshot.ext["account"]["currency"] == expected_primary
            assert broker.getvalue() == expected_equity
            strategy.order_target_percent(target=0.5)
            assert sized_orders[-1]["target"] == expected_equity * 0.5
    logger.close()


def test_flat_multi_collateral_margin_wallet_has_groups_without_primary(tmp_path):
    account_id = AccountId("OKX-TEST")
    usdt, btc = Currency.from_str("USDT"), Currency.from_str("BTC")
    balances = [AccountBalance(Money(1000, usdt), Money(0, usdt), Money(1000, usdt)),
                AccountBalance(Money(1, btc), Money(0, btc), Money(1, btc))]
    ts = 1_797_000_000_000_000_000
    state = AccountState(account_id, AccountType.MARGIN, balances, [], True, UUID4(), ts, ts, usdt)
    logger, recorder = _logger(tmp_path, source="OKX", account_id=str(account_id))
    assert logger.sample_account(_cache(state), observed_ts_ns=ts + 1)
    snapshot = next(r for r in map(Decoder().feed, recorder.lines) if r.kind == "account_snapshot")
    assert "account" not in snapshot.ext
    assert set(snapshot.ext["account_by_currency"]) == {"USDT", "BTC"}
    logger.close()
