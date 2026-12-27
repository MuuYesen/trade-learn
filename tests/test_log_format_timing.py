import json
from pathlib import Path

from leafquant_monitor.log import Decoder
from leafquant_monitor.log.timing import TimingIndex

T0 = 1_797_000_000_000_000_000
MS = 1_000_000


def _stream(domain="POSIX_MONOTONIC", origin="tl_callback_entry", market=True, accepted=True, notify=True,
            extra_accept=False, fill_before_start=False):
    start = {"run": "r", "seq": 1, "kind": "run_start", "obs": T0,
             "p": {"source": "S", "strategy_id": "s", "account_id": "a", "trade_learn": "x", "nautilus": "y",
                   "clock_domain": domain}}
    intent = {"run": "r", "seq": 2, "kind": "order_intent", "obs": T0 + 1,
              "p": {"client_order_id": "C1", "instrument_id": "X.Y", "side": "BUY", "decision_mono_ns": 1_000 * MS,
                    "submit_mono_ns": 1_001 * MS, "timing_origin": origin}}
    if market:
        intent["p"]["causal_market"] = {"callback": "runtime.step_market", "observed_mono_ns": 998 * MS}
    intent["p"]["quote"] = {"price": "2.001"}
    rows = [start, intent]
    if accepted:
        rows.append({"run": "r", "seq": 3, "kind": "order_accepted", "obs": T0 + 2, "mono": 1_030 * MS,
                     "p": {"type": "OrderAccepted", "instrument_id": "X.Y", "client_order_id": "C1",
                           "venue_order_id": "V", "event_id": "e1", "ts_event": T0, "ts_init": T0}})
    if extra_accept:
        rows.append({"run": "r", "seq": 4, "kind": "order_rejected", "obs": T0 + 3, "mono": 1_031 * MS,
                     "p": {"type": "OrderRejected", "instrument_id": "X.Y", "client_order_id": "C1", "event_id": "e2",
                           "ts_event": T0, "ts_init": T0}})
    fill_mono = 900 * MS if fill_before_start else 1_040 * MS
    rows.append({"run": "r", "seq": 5, "kind": "order_filled", "obs": T0 + 4, "mono": fill_mono,
                 "p": {"type": "OrderFilled", "instrument_id": "X.Y", "client_order_id": "C1", "venue_order_id": "V",
                       "trade_id": "T1", "order_side": "BUY", "last_qty": "1", "last_px": "2", "currency": "USD",
                       "event_id": "e3", "ts_event": T0, "ts_init": T0}})
    if notify:
        rows.append({"run": "r", "seq": 6, "kind": "order_notify", "obs": T0 + 5, "mono": 1_045 * MS,
                     "p": {"client_order_id": "C1", "instrument_id": "X.Y", "status": "4", "cumulative_filled_qty": "1",
                           "trade_ids": ["T1"]}})
    return [json.dumps(r) for r in rows]


def _timing(lines):
    decoder, index, fill = Decoder(), TimingIndex(), None
    for line in lines:
        record = decoder.feed(line)
        index.feed(record)
        fill = record if record.kind == "order_filled" else fill
    return index.for_fill(fill)


def test_three_delays_share_one_start_and_use_the_tl_receipt_for_the_fill():
    timing = _timing(_stream())
    assert timing["decision_ms"] == 2.0 and timing["response_ms"] == 30.0 and timing["reported_ms"] == 45.0
    assert timing["slippage_bps"] < 0
    assert timing["why"] == {}


def test_without_a_tl_receipt_the_fill_event_itself_is_the_endpoint():
    assert _timing(_stream(notify=False))["reported_ms"] == 40.0


def test_sdk_origin_has_no_decision_delay_and_says_why():
    timing = _timing(_stream(origin="sdk_submit_call", market=False))
    assert timing["decision_ms"] is None and timing["why"]["decision_ms"] == "无行情入口时钟"
    assert timing["response_ms"] == 30.0


def test_undeclared_clock_domain_never_subtracts():
    timing = _timing(_stream(domain="legacy_unspecified"))
    assert timing["decision_ms"] is None and timing["response_ms"] is None and timing["reported_ms"] is None
    assert set(timing["why"].values()) == {"时钟域未声明，不相减"}


def test_missing_response_two_responses_and_end_before_start_are_not_computed():
    assert _timing(_stream(accepted=False))["why"]["response_ms"] == "无应答事件"
    assert _timing(_stream(extra_accept=True))["why"]["response_ms"] == "多条应答记录"
    early = _timing(_stream(fill_before_start=True, notify=False))
    assert early["reported_ms"] is None and early["why"]["reported_ms"] == "成交早于提交起点"


def test_events_before_their_intent_are_matched_once_the_intent_arrives():
    lines = _stream()
    reordered = [lines[0]] + lines[2:] + [lines[1]]  # intent last; seq order is not the file order of a batch read
    decoder = Decoder()
    records = [json.loads(l) for l in reordered]
    index, fill = TimingIndex(), None
    for line, raw in zip(reordered, records):  # decode without the seq-order rule: stateless per line
        from leafquant_monitor.log import decode_line
        record = decode_line(line, dict(records[0]["p"]) if raw["kind"] != "run_start" else None)
        index.feed(record)
        fill = record if record.kind == "order_filled" else fill
    assert index.for_fill(fill)["response_ms"] == 30.0


def test_converted_demo_day_produces_delays_for_every_fill_with_an_intent():
    from tests.samples import FULL as demo
    decoder, index, fills = Decoder(), TimingIndex(), []
    for line in demo.read_text().splitlines():
        record = decoder.feed(line)
        index.feed(record)
        if record.kind == "order_filled":
            fills.append(record)
    computed = [index.for_fill(f) for f in fills if index.order(f.run, f.payload["client_order_id"])]
    assert computed and all(t["reported_ms"] is not None and t["reported_ms"] > 0 for t in computed)
