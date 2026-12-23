"""run_start carries the registry declarations of the strategy; the decoder refuses invalid ones."""
import json

import pytest

from leafquant_monitor.log import Decoder
from leafquant_monitor.log.decode import InvalidRecord
from leafquant_monitor.log.declared import declared_registry_fields
from leafquant_monitor.log.writer import LogWriter

IDENTITY = dict(source="TESTSRC", strategy_id="s", account_id="a", trade_learn="0.5.5", nautilus="2.0.0rc7",
                clock_domain="POSIX_MONOTONIC")


def _start(**extra):
    lines = []
    writer = LogWriter("run-1", {**IDENTITY, **extra}, lambda line: lines.append(line) or True)
    writer.emit("lifecycle", dict(phase="started"), obs=1797670154000000000)
    return lines


def test_declared_fields_are_written_and_decode():
    fields = declared_registry_fields(display_name="IC BTC 1s", timezone="Asia/Tokyo", market="CRYPTO",
                                      default_purpose="trade", trading_calendar="24x7", daily_report_at="08:30", decision_interval_ns=1_000_000_000,
                                      long_only_targets=True)
    decoder = Decoder()
    records = [decoder.feed(line if isinstance(line, str) else line.decode()) for line in _start(**fields)]
    start = next(r for r in records if r.kind == "run_start")
    assert start.payload["market"] == "CRYPTO" and start.payload["trading_calendar"] == "24x7"
    assert start.payload["timezone"] == "Asia/Tokyo" and start.payload["daily_report_at"] == "08:30"
    assert start.payload["decision_interval_ns"] == 1_000_000_000 and start.payload["long_only_targets"] is True


def test_undeclared_fields_are_not_written_or_guessed():
    assert declared_registry_fields() == {}
    run_start = json.loads(_start()[0])["p"]
    assert not {"display_name", "timezone", "market", "default_purpose", "trading_calendar", "daily_report_at",
            "long_only_targets"} & set(run_start)


@pytest.mark.parametrize("bad", [dict(timezone="Not/AZone"), dict(market="EU"), dict(default_purpose="hold"),
                                 dict(trading_calendar="weekdays"), dict(daily_report_at="8:30"),
                                 dict(daily_report_at="24:00"), dict(display_name=" x"), dict(display_name="a\nb"), dict(decision_interval_ns=0),
                                 dict(decision_interval_ns=True), dict(decision_interval_ns=1.5),
                                 dict(long_only_targets="yes"), dict(long_only_targets=1)])
def test_invalid_declarations_are_refused_at_the_writer(bad):
    with pytest.raises(ValueError):
        declared_registry_fields(**bad)


@pytest.mark.parametrize("bad", [dict(market="EU"), dict(timezone="Not/AZone"), dict(daily_report_at="25:00"),
                                 dict(trading_calendar="weekdays"), dict(decision_interval_ns=-1)])
def test_decoder_refuses_an_invalid_run_start(bad):
    line = _start(**bad)[0]
    with pytest.raises(InvalidRecord, match="run_start"):
        Decoder().feed(line if isinstance(line, str) else line.decode())


def test_registry_fields_may_change_within_a_run_but_identity_may_not():
    decoder = Decoder()
    first = _start(display_name="old name")[0]
    second = _start(display_name="new name")[0]  # same run id, a presentation field changed: allowed
    decoder.feed(first if isinstance(first, str) else first.decode())
    other = json.loads(second)
    other["seq"] = 5
    decoder.feed(json.dumps(other))
    changed = json.loads(second)
    changed["seq"] = 9
    changed["p"]["account_id"] = "other"
    with pytest.raises(InvalidRecord, match="identity changed"):
        decoder.feed(json.dumps(changed))
