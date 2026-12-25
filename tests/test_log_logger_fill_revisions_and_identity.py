"""Logger-level fill revisions and event identity binding, on real Nautilus events (migrated from the platform repository
strategy_logging/test_client.py and rewritten for the trading log format)."""
import json
from dataclasses import replace

import pytest

pytest.importorskip("nautilus_trader")

from leafquant_monitor.log import Decoder
from leafquant_monitor.logger import MonitorSettings, TradeLogger
from tests.log_events import order_accepted, order_filled
from tests.windows_private_directory import make_private_test_directory


class _Recorder:
    def __init__(self, run="r1"):
        self.run, self.lines = run, []

    def append(self, raw):
        self.lines.append(raw)
        return True

    def status(self):
        return json.dumps(dict(run_id=self.run, accepted=len(self.lines), durable=len(self.lines), error=None))

    flush = close = status


def _logger(tmp_path, **identity):
    make_private_test_directory(tmp_path)
    settings = MonitorSettings("TESTSRC", "ic-test", "123", str(tmp_path), framework_strategy_id="IC-001",
                               framework_account_id="TESTSRC-123")
    settings = replace(settings, **identity) if identity else settings
    recorder = _Recorder()
    return TradeLogger(settings, recorder=recorder), recorder


def _records(recorder, kind):
    decoder = Decoder()
    return [r for r in (decoder.feed(line) for line in recorder.lines) if r.kind == kind]


def test_exact_decimal_text_and_event_identity_survive_the_log_line(tmp_path):
    logger, recorder = _logger(tmp_path)
    event = order_filled("C1", "T1", qty="0.000000000123", px="123456.123456789", venue_order_id="V1")
    logger.record_event("order_filled", event)
    [fill] = _records(recorder, "order_filled")
    assert fill.payload["last_qty"] == "0.000000000123" and fill.payload["last_px"] == "123456.123456789"
    assert fill.payload["trade_id"] == "T1" and fill.payload["event_id"] == str(event.event_id)
    assert fill.ts == event.ts_event and fill.mono is not None
    logger.close()


def test_a_restated_price_is_the_next_revision_and_points_at_its_parent(tmp_path):
    logger, recorder = _logger(tmp_path)
    first = order_filled("C1", "T1", px="100", venue_order_id="V1")
    second = order_filled("C1", "T1", px="101", venue_order_id="V1")
    third = order_filled("C1", "T1", px="102", venue_order_id="V1")
    for event in (first, second, third):
        logger.record_event("order_filled", event)
    one, two, three = (r.payload for r in _records(recorder, "order_filled"))
    assert one.get("revision", 0) == 0 and "correction_of" not in one
    assert (two["revision"], two["correction_kind"], two["correction_of"]) == (1, "price_restatement", str(first.event_id))
    assert (three["revision"], three["correction_of"]) == (2, str(second.event_id))
    logger.close()


def test_replaying_an_old_event_after_a_revision_is_not_a_new_correction(tmp_path):
    logger, recorder = _logger(tmp_path)
    first = order_filled("C1", "T1", px="100", venue_order_id="V1")
    logger.record_event("order_filled", first)
    logger.record_event("order_filled", order_filled("C1", "T1", px="101", venue_order_id="V1"))
    logger.record_event("order_filled", first)
    replay = _records(recorder, "order_filled")[-1].payload
    assert replay["event_id"] == str(first.event_id) and replay.get("revision", 0) == 0 and "correction_of" not in replay
    newest = order_filled("C1", "T1", px="102", venue_order_id="V1")
    logger.record_event("order_filled", newest)
    assert _records(recorder, "order_filled")[-1].payload["revision"] == 2
    logger.close()


def test_a_reused_trade_id_on_another_instrument_is_an_independent_execution(tmp_path):
    logger, recorder = _logger(tmp_path)
    btc = order_filled("btc-order", "same-native-id", instrument="BTCUSD.TESTVENUE", px="100", venue_order_id="V1")
    eth = order_filled("eth-order", "same-native-id", instrument="ETHUSD.TESTVENUE", px="200", venue_order_id="V2")
    logger.record_event("order_filled", btc)
    logger.record_event("order_filled", eth)
    first, second = (r.payload for r in _records(recorder, "order_filled"))
    assert first.get("revision", 0) == second.get("revision", 0) == 0
    logger.record_event("order_filled", order_filled("btc-order", "same-native-id", instrument="BTCUSD.TESTVENUE",
                                                     px="101", venue_order_id="V1"))
    assert _records(recorder, "order_filled")[-1].payload["correction_of"] == str(btc.event_id)
    logger.record_event("order_filled", eth)
    replay = _records(recorder, "order_filled")[-1].payload
    assert replay.get("revision", 0) == 0 and "correction_of" not in replay
    logger.close()


def test_explicit_actor_mapping_keeps_the_business_identity_and_the_raw_actor(tmp_path):
    logger, recorder = _logger(tmp_path)
    logger.record_event("order_accepted", order_accepted("C1", strategy="IC-001"))
    decoder = Decoder()
    records = [decoder.feed(line) for line in recorder.lines]
    assert records[0].payload["strategy_id"] == "ic-test" and records[0].payload["framework_strategy_id"] == "IC-001"
    assert [r.kind for r in records] == ["run_start", "order_accepted"]
    with pytest.raises(ValueError, match="identity"):
        logger.record_event("order_accepted", order_accepted("C2", strategy="Other-001"))
    logger.close()


def test_without_an_explicit_mapping_the_event_actor_must_equal_the_business_identity(tmp_path):
    make_private_test_directory(tmp_path)
    settings = MonitorSettings("TESTSRC", "ic-test", "TESTSRC-123", str(tmp_path))
    logger = TradeLogger(settings, recorder=_Recorder())
    with pytest.raises(ValueError, match="identity"):
        logger.record_event("order_accepted", order_accepted("C1", strategy="Other-001"))
    with pytest.raises(ValueError):
        MonitorSettings("TESTSRC", "ic-test", "123", str(tmp_path), framework_strategy_id="  actor")
    logger.close()


def test_the_account_binding_is_checked_and_an_extra_cannot_rewrite_the_validated_identity(tmp_path):
    logger, recorder = _logger(tmp_path)
    logger.record_event("order_accepted", order_accepted("C1"))
    with pytest.raises(ValueError, match="identity"):
        logger.record_event("order_accepted", order_accepted("C2", account="TESTSRC-999"))
    with pytest.raises(ValueError, match="identity"):
        logger.record_event("order_accepted", order_accepted("C3"), extra={"strategy_id": "Other-001"})
    with pytest.raises(ValueError, match="identity"):
        logger.record_event("order_accepted", order_accepted("C4"), extra={"framework_account_id": "TESTSRC-999"})
    with pytest.raises(ValueError):
        MonitorSettings("TESTSRC", "ic-test", "123", str(tmp_path), framework_account_id=" bad")
    logger.close()


def test_a_rejected_price_revision_does_not_poison_the_retry_or_the_correction_parent(tmp_path):
    logger, recorder = _logger(tmp_path)
    first = order_filled("C1", "T1", px="100", venue_order_id="V1")
    revised = order_filled("C1", "T1", px="101", venue_order_id="V1")
    logger.record_event("order_filled", first)
    append = recorder.append
    recorder.append = lambda raw: False
    with pytest.raises(RuntimeError):
        logger.record_event("order_filled", revised)
    assert str(revised.event_id) not in logger._fill_events
    assert next(iter(logger._fills.values()))["event_id"] == str(first.event_id)
    recorder.append = append
    logger.record_event("order_filled", revised)
    payload = _records(recorder, "order_filled")[-1].payload
    assert payload["revision"] == 1 and payload["correction_of"] == str(first.event_id)
    logger.close()


@pytest.mark.parametrize("extra", [dict(event_id="forged"), dict(trade_id="forged"), dict(revision=90),
                                   dict(quantity="2"), dict(execution_source_ts_ns=22), dict(trace_id="forged")])
def test_an_extra_cannot_rewrite_the_native_execution_or_its_revision(tmp_path, extra):
    logger, recorder = _logger(tmp_path)
    with pytest.raises(ValueError):
        logger.record_event("order_filled", order_filled("C1", "T1", venue_order_id="V1"), extra=extra)
    assert not _records(recorder, "order_filled")
    assert not logger._fill_events
    logger.close()
