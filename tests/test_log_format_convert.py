import collections
import json
from pathlib import Path

import pytest

from leafquant_monitor.log import Decoder
from leafquant_monitor.log.convert import convert

DEMO = Path(__file__).resolve().parents[1] / "leafquant_monitor" / "log" / "samples" / "demo"


def _legacy(name):
    return [line for line in (DEMO / f"{name}-legacy.jsonl").read_text().splitlines() if line.strip()]


def _kinds(lines):
    return collections.Counter(json.loads(line)["kind"] for line in lines)


def test_converted_demo_days_decode_and_keep_one_run_start_per_run():
    for name in ("mt5", "ibkr"):
        decoder = Decoder()
        out = convert(_legacy(name))
        kinds = collections.Counter(decoder.feed(line).kind for line in out)
        assert kinds["run_start"] == len({json.loads(l)["run_id"] for l in _legacy(name)})


def test_every_legacy_kind_has_a_home_nothing_is_dropped_silently():
    lines = _legacy("mt5")
    legacy_kinds = _kinds(lines)
    out = [json.loads(line) for line in convert(lines)]
    new = collections.Counter(r["kind"] for r in out)
    carried = collections.Counter(r["p"]["name"] for r in out if r["kind"] == "ext")
    # mapped one-to-one
    assert new["bar"] == legacy_kinds["bar_observation"]
    for kind in ("order_initialized", "order_submitted", "order_filled"):
        assert new[kind] == legacy_kinds[kind]
    assert new["order_intent"] == legacy_kinds["submit_dispatch"]
    # every kind that is neither mapped, absorbed nor passed through is carried whole with the same count
    handled = {"bar_observation", "account_observation", "order_initialized", "order_submitted", "order_filled",
               "order_accepted", "order_canceled", "order_rejected", "order_expired", "order_updated", "order_denied",
               "submit_request", "submit_dispatch", "market_quote", "order_context", "order_event", "heartbeat",
               "market_health", "risk_check", "signal", "calculation", "exception", "lifecycle"}
    must_carry = {k: n for k, n in legacy_kinds.items() if k not in handled}
    assert must_carry and set(must_carry) >= {"fill_fact", "mt5_deal", "mt5_deal_coverage"}
    assert {k: carried[k] for k in must_carry} == must_carry
    for kind in ("heartbeat", "signal", "risk_check", "calculation", "market_health"):
        assert new[kind] + carried[kind] == legacy_kinds[kind]


def test_order_intent_carries_the_quote_and_the_fill_carries_order_reference():
    out = [json.loads(line) for line in convert(_legacy("mt5"))]
    intent = next(r for r in out if r["kind"] == "order_intent")
    assert intent["p"]["quote"]["price"] and intent["p"]["timing_origin"] in ("sdk_submit_call", "tl_callback_entry")
    fill = next(r for r in out if r["kind"] == "order_filled")
    assert fill["ext"]["order_reference"]["reference_id"]


def test_funds_only_account_observation_is_carried_not_dropped():
    legacy = json.loads(_legacy("ibkr")[0])
    del legacy["fields"]["native_info"]
    out = [json.loads(line) for line in convert([json.dumps(legacy)])]
    assert [r["kind"] for r in out] == ["run_start", "ext"] and out[1]["p"]["name"] == "account_observation"


def test_new_format_input_is_refused():
    new = (DEMO / "mt5-log.jsonl").read_text().splitlines()[0]
    with pytest.raises(ValueError, match="legacy-format"):
        convert([new])


def test_conversion_is_deterministic():
    assert convert(_legacy("mt5")) == convert(_legacy("mt5"))
