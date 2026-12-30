import json
from pathlib import Path

import pytest

from leafquant_monitor.log import Decoder, InvalidRecord, FORMAT, decode_line, run_start_of

SAMPLES = Path(__file__).resolve().parents[1] / "leafquant_monitor" / "log" / "samples" / "standard.jsonl"


def _lines():
    return SAMPLES.read_text().splitlines()


def test_standard_samples_decode_with_run_identity():
    decoder = Decoder()
    records = [decoder.feed(line) for line in _lines()]
    assert [r.kind for r in records][:2] == ["run_start", "bar"]
    assert records[3].identity["strategy_id"] == json.loads(_lines()[0])["p"]["strategy_id"]
    assert records[3].mono == 1460738341737968
    assert records[3].payload["last_px"] == "47110.44"


def test_every_kind_in_format_file_has_extra_policy():
    for kind, spec in FORMAT["kinds"].items():
        assert spec["extra"] in ("allow", "deny"), kind


def test_record_without_run_start_is_rejected():
    with pytest.raises(InvalidRecord, match="no run_start"):
        Decoder().feed(_lines()[1])


@pytest.mark.parametrize("mutate,match", [
    (lambda d: d.update(schema_version=1), "old-format"),
    (lambda d: d.update(extra=1), "unknown keys"),
    (lambda d: d["p"].update(c=None), "null keys"),
    (lambda d: d["p"].pop("c"), "required"),
    (lambda d: d["p"].update(zzz="1"), "unknown key"),
    (lambda d: d.update(obs=123), "expected ns"),
])
def test_format_violations_are_rejected(mutate, match):
    decoder = Decoder()
    decoder.feed(_lines()[0])
    bar = json.loads(_lines()[1])
    mutate(bar)
    with pytest.raises(InvalidRecord, match=match):
        decoder.feed(json.dumps(bar))


def test_nautilus_type_must_match_kind():
    decoder = Decoder()
    for line in _lines()[:2]:
        decoder.feed(line)
    fill = json.loads(_lines()[3])
    fill["p"]["type"] = "OrderSubmitted"
    with pytest.raises(InvalidRecord, match="is not OrderFilled"):
        decoder.feed(json.dumps(fill))


def test_run_start_repeats_per_segment_and_identity_must_not_change():
    decoder = Decoder()
    start = json.loads(_lines()[0])
    decoder.feed(json.dumps(start))
    again = dict(start, seq=7, p=dict(start["p"], segment=2))
    decoder.feed(json.dumps(again))
    changed = dict(start, seq=9, p=dict(start["p"], account_id="other"))
    with pytest.raises(InvalidRecord, match="identity changed"):
        decoder.feed(json.dumps(changed))


def test_ext_keys_are_closed_per_kind():
    decoder = Decoder()
    decoder.feed(_lines()[0])
    state = json.loads(_lines()[4])
    assert state["kind"] == "account_snapshot"
    state["ext"] = {"account": {"equity": "1"}}
    assert decoder.feed(json.dumps(state)).ext == {"account": {"equity": "1"}}
    state2 = dict(state, seq=50, ext={"mystery": 1})
    with pytest.raises(InvalidRecord, match="ext keys"):
        decoder.feed(json.dumps(state2))


def test_replay_duplicates_are_idempotent_and_conflicts_are_invalid():
    decoder = Decoder()
    lines = _lines()
    for line in lines[:3]:
        decoder.feed(line)
    again = decoder.feed(lines[2])
    assert again.duplicate is True and again.kind == "order_intent"
    changed = json.loads(lines[2])
    changed["p"]["side"] = "SELL"
    with pytest.raises(InvalidRecord, match="different content"):
        decoder.feed(json.dumps(changed))
    decoder.feed(lines[3])
    older = dict(json.loads(lines[5]), seq=3)  # seq 3 was seen with different content already
    with pytest.raises(InvalidRecord, match="different content"):
        decoder.feed(json.dumps(older))
    unseen_older = dict(json.loads(lines[5]), seq=2)  # unseen and older than the latest seen (4)
    with pytest.raises(InvalidRecord):
        Decoder().feed(lines[0])
        d2 = Decoder(); d2.feed(lines[0]); d2.feed(lines[3]); d2.feed(json.dumps(unseen_older))


def test_stateless_decode_and_run_start_lookup():
    lines = _lines()
    start = run_start_of("run0001", lines)
    assert start["strategy_id"] == json.loads(_lines()[0])["p"]["strategy_id"]
    record = decode_line(lines[3], start)
    assert record.identity is start and record.duplicate is False
    with pytest.raises(InvalidRecord, match="no run_start"):
        decode_line(lines[3], None)
    assert run_start_of("other", lines) is None


def test_account_snapshot_is_one_atomic_record():
    decoder = Decoder()
    decoder.feed(_lines()[0])
    snap = json.loads(_lines()[4])
    bad = dict(snap, seq=80, p={"state": snap["p"]["state"], "positions": {"reports": []},
                                "open_orders": {"complete": True, "reports": []}})
    with pytest.raises(InvalidRecord, match="complete and reports"):
        decoder.feed(json.dumps(bad))
    no_orders = dict(snap, seq=81, p={k: v for k, v in snap["p"].items() if k != "open_orders"})
    with pytest.raises(InvalidRecord, match="open_orders"):
        decoder.feed(json.dumps(no_orders))
    incomplete = dict(snap, seq=82, p=dict(snap["p"], open_orders={"complete": False, "reports": []}))
    assert decoder.feed(json.dumps(incomplete)).payload["open_orders"]["complete"] is False


def test_an_old_format_line_is_simply_invalid():
    with pytest.raises(InvalidRecord, match="schema_version"):
        Decoder().feed('{"schema_version":1,"source":"TESTSRC","strategy_id":"s","account_id":"a","run_id":"r","record_id":"r:1","kind":"heartbeat","source_ts_ns":null,"observed_ts_ns":1797670100000000000,"observed_mono_ns":1,"fields":{}}')



def test_reason_class_gross_realized_and_margin_interval_are_closed_sets():
    decoder = Decoder()
    decoder.feed(_lines()[0])
    rejected = {"run": "run0001", "seq": 40, "kind": "order_rejected", "obs": 1797670160000000000,
                "p": {"type": "OrderRejected", "instrument_id": "X.Y", "client_order_id": "C", "event_id": "e",
                      "ts_event": 1797670160000000000, "ts_init": 1797670160000000000, "reason": "price above limit",
                      "reason_class": "limit_up"}}
    assert decoder.feed(json.dumps(rejected)).payload["reason_class"] == "limit_up"
    rejected.update(seq=41)
    rejected["p"]["reason_class"] = "weather"
    with pytest.raises(InvalidRecord, match="reason_class"):
        decoder.feed(json.dumps(rejected))
    detail = {"run": "run0001", "seq": 42, "kind": "fill_detail", "obs": 1797670160000000000,
              "p": {"trade_id": "T1", "client_order_id": "C", "instrument_id": "X.Y",
                    "realized": {"status": "complete", "position_effect": "CLOSE", "amount": "1.1", "ccy": "USD",
                                 "gross_realized_pnl": "1.5", "swap": "-0.1"}}}
    assert decoder.feed(json.dumps(detail)).payload["realized"]["gross_realized_pnl"] == "1.5"
    detail.update(seq=45)
    detail["p"]["realized"] = {"status": "complete", "position_effect": "CLOSE"}
    with pytest.raises(InvalidRecord, match="amount and ccy"):
        decoder.feed(json.dumps(detail))
    snap = json.loads(_lines()[4])
    snap.update(seq=43, ext={"margin_interval": {"from_ns": 1797670000000000000, "to_ns": 1797670060000000000,
                                                 "margin_used_peak": "12.5", "margin_level_min": "80.1"}})
    assert decoder.feed(json.dumps(snap)).ext["margin_interval"]["margin_used_peak"] == "12.5"
    snap.update(seq=44)
    snap["ext"]["margin_interval"]["to_ns"] = 1797669000000000000
    with pytest.raises(InvalidRecord, match="to_ns before from_ns"):
        decoder.feed(json.dumps(snap))


def test_a_retired_kind_is_skipped_and_counted_not_raised_or_returned():
    decoder = Decoder()
    decoder.feed(_lines()[0])
    retired = {"run": "run0001", "seq": 30, "kind": "order_margin", "obs": 1797670160000000000,
               "p": {"client_order_id": "C1", "fill_id": "T1", "instrument_id": "X.Y", "margin": "1", "margin_ccy": "USD",
                     "method": "m", "calculated_at_ns": 1797670150000000000}}
    assert decoder.feed(json.dumps(retired)) is None and decoder.retired == {"order_margin": 1}
    retired["seq"] = 31
    assert decoder.feed(json.dumps(retired)) is None and decoder.retired == {"order_margin": 2}
    retired["kind"] = "never_existed"
    with pytest.raises(InvalidRecord, match="unknown kind"):
        decoder.feed(json.dumps(retired))
    from leafquant_monitor.log import FORMAT
    import re
    assert all(re.fullmatch(r"\d{4}-\d{2}-\d{2}", day) for day in FORMAT["retired_kinds"].values())
    assert not set(FORMAT["retired_kinds"]) & set(FORMAT["kinds"])  # a kind is either live or retired


def test_a_log_from_an_older_writer_with_a_retired_field_still_decodes_in_full():
    lines = _lines()
    old = json.loads(lines[0])
    assert old["kind"] == "run_start"
    old["p"]["long_only_targets"] = True
    decoder, clean = Decoder(), Decoder()
    records = [decoder.feed(json.dumps(old))] + [decoder.feed(line) for line in lines[1:]]
    expected = [clean.feed(line) for line in lines]
    assert [r and (r.kind, r.seq) for r in records] == [r and (r.kind, r.seq) for r in expected]
    assert not set(FORMAT["retired_fields"]["run_start"]) & set(FORMAT["kinds"]["run_start"]["optional"])  # live or retired
    old["p"]["never_existed"] = True
    with pytest.raises(InvalidRecord, match="never_existed: unknown key"):
        Decoder().feed(json.dumps(old))


def test_market_quote_is_a_closed_record_of_the_submit_time_best_bid_ask():
    decoder = Decoder()
    decoder.feed(_lines()[0])
    row = {"run": "run0001", "seq": 40, "kind": "market_quote", "obs": 1797670160000000000,
           "p": {"client_order_id": "C1", "instrument_id": "X.Y", "quote_source": "strategy_consumed_bbo_at_submit",
                 "bid_price": "10000.00", "ask_price": "10001.00", "ts_event_ns": 1797670159000000000}}
    assert decoder.feed(json.dumps(row)).kind == "market_quote"
    row["seq"] = 41
    row["p"]["quote_source"] = "guessed"
    with pytest.raises(InvalidRecord):
        decoder.feed(json.dumps(row))
    row["seq"], row["p"]["quote_source"] = 42, "strategy_consumed_bbo_at_submit"
    row["p"]["mid"] = "1"
    with pytest.raises(InvalidRecord):
        decoder.feed(json.dumps(row))
