"""Instruments are registered in run_start before their first order (multiplier / is_inverse before any fill)."""
import json
from types import SimpleNamespace

import pytest

from leafquant_monitor.log.writer import LogWriter


class _Logger:
    """The slice of TradeLogger under test, bound to a real LogWriter."""

    def __init__(self, lines):
        from leafquant_monitor.logger import TradeLogger
        self._instruments = {}
        self.writer = LogWriter("run-1", dict(source="TESTSRC", strategy_id="s", account_id="a", trade_learn="0.5.5",
                                              nautilus="2.0.0rc7", clock_domain="POSIX_MONOTONIC"),
                                lambda line: lines.append(line) or True)
        self.register_instrument = lambda metadata: TradeLogger.register_instrument(self, metadata)


def _start_records(lines):
    return [json.loads(line) for line in lines if json.loads(line)["kind"] == "run_start"]


def test_an_instrument_is_in_run_start_before_the_first_record_after_registration():
    lines = []
    logger = _Logger(lines)
    logger.register_instrument(dict(id="XAUUSD.TESTVENUE", multiplier="100", is_inverse=False, quote_currency="USD"))
    logger.writer.emit("order_intent", dict(client_order_id="C1", instrument_id="XAUUSD.TESTVENUE", side="BUY",
                                            decision_mono_ns=1, submit_mono_ns=2, timing_origin="sdk_submit_call"),
                       obs=1797670154000000000)
    start = _start_records(lines)[0]["p"]
    assert start["instruments"] == [dict(id="XAUUSD.TESTVENUE", multiplier="100", is_inverse=False, quote_currency="USD")]
    assert json.loads(lines[0])["kind"] == "run_start"  # written before the order_intent that follows


def test_a_second_registration_of_the_same_instrument_changes_nothing_and_unknown_metadata_is_ignored():
    lines = []
    logger = _Logger(lines)
    logger.register_instrument(dict(id="BTCUSD.TESTVENUE", multiplier="1", is_inverse=False))
    logger.register_instrument(dict(id="BTCUSD.TESTVENUE", multiplier="2", is_inverse=True))
    logger.register_instrument(None)
    logger.register_instrument({})
    assert logger._instruments == {"BTCUSD.TESTVENUE": dict(id="BTCUSD.TESTVENUE", multiplier="1", is_inverse=False)}


def test_the_strategy_registers_the_instrument_of_an_order_before_writing_its_intent():
    pytest.importorskip("nautilus_trader")
    from leafquant_monitor.strategy import TradeLogStrategy
    seen = []
    logger = SimpleNamespace(register_instrument=lambda m: seen.append(("register", m)),
                             log_order_intent=lambda *a, **k: seen.append(("intent", None)),
                             _take_tl_order=lambda client_order_id, **kwargs: (None, None, None, None),
                             _take_order_reference=lambda client_order_id: None)
    fake = SimpleNamespace(
        logger=logger, _monitor_cache=None, _intent_request=lambda order, anchor: dict(client_order_id="C1"),
        _submit_touch_reference=lambda order: None,
        _instrument_metadata=lambda order: dict(id="XAUUSD.TESTVENUE", multiplier="100", is_inverse=False))
    TradeLogStrategy._write_intent(fake, SimpleNamespace(client_order_id="C1"), (1, 2), (3, 4))
    assert [step for step, _ in seen] == ["register", "intent"]
    assert seen[0][1]["multiplier"] == "100"


@pytest.mark.parametrize("public_type,base,expected", [
    ("Equity", None, "shares"), ("FuturesContract", None, "contracts"), ("OptionContract", "USD", "contracts"),
    ("Cfd", "BTC", "BTC"), ("CurrencyPair", "EUR", "EUR"), ("CryptoPerpetual", "ETH", "ETH"),
    ("Cfd", None, None), ("Commodity", None, None),
])
def test_quantity_unit_comes_from_the_standard_instrument_facts_or_is_absent(public_type, base, expected):
    from leafquant_monitor.log.declared import quantity_unit
    assert quantity_unit(public_type, base) == expected


@pytest.mark.parametrize("base,quote,expected", [("BTC", "USD", "BTC"), ("USD", "USD", None), ("EUR", "USD", "EUR")])
def test_a_base_currency_equal_to_the_quote_currency_names_no_unit(base, quote, expected):
    from leafquant_monitor.log.declared import quantity_unit
    assert quantity_unit("Cfd", base, quote) == expected


def test_instrument_facts_carry_the_price_step_and_the_lot(monkeypatch):
    nautilus = pytest.importorskip("nautilus_trader")  # noqa: F841
    from types import SimpleNamespace as NS
    from nautilus_trader import model as m
    from tradelearn_runtime import execution

    iid = m.InstrumentId.from_str("7203=STK.SMART")
    equity = m.Equity(iid, iid.symbol, m.Currency.from_str("JPY"), 0, m.Price.from_str("1"), 0, 0,
                      lot_size=m.Quantity.from_int(100))
    monkeypatch.setattr(execution._RuntimeBridge, "_read_cache", lambda host: NS(instrument=lambda _id: equity))
    owner = next(c for c in vars(execution).values() if isinstance(c, type) and "instrument_facts" in vars(c))
    facts = owner.instrument_facts(NS(_instrument_ids={"7203": iid}), "7203")
    assert (str(facts["price_increment"]), str(facts["lot_size"])) == ("1", "100")
