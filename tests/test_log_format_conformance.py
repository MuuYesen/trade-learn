import json
from pathlib import Path

from leafquant_monitor.log.conformance import check

DEMO = Path(__file__).resolve().parents[1] / "leafquant_monitor" / "log" / "samples" / "demo" / "mt5-log.jsonl"


def _lines():
    return DEMO.read_text().splitlines()


def test_a_wellformed_run_reports_the_gaps_it_really_has():
    failures = check(_lines(), source="MT5", account_id="99000001")
    # the converted five-minute window has orders whose intent/response lie outside it: reported, never ignored
    assert any("without an order_intent" in f or "no fill has" in f or "without an OrderAccepted" in f for f in failures)
    assert not any(f.startswith("line ") for f in failures)  # but every line is valid


def test_identity_legacy_lines_and_old_kinds_are_failures():
    legacy = (DEMO.parent / "mt5-legacy.jsonl").read_text().splitlines()[:2]
    assert any("legacy-format" in f for f in check(legacy, require_account=False, require_delays=False))
    wrong = check(_lines(), source="IBKR", require_account=False, require_delays=False)
    assert any("run_start source" in f for f in wrong)


def test_intent_must_precede_the_first_order_event():
    rows = [json.loads(l) for l in _lines()]
    intents = [r for r in rows if r["kind"] == "order_intent"]
    first_event = next(r for r in rows if r["kind"] == "order_submitted")
    intent = next(i for i in intents if i["p"]["client_order_id"] == first_event["p"]["client_order_id"])
    swapped = [json.dumps(r) for r in rows if r is not intent] + [json.dumps(intent)]  # intent now last (higher seq)
    # seq is part of the record; moving the intent after its events means a later seq
    intent["seq"] = max(r["seq"] for r in rows) + 1
    swapped = [json.dumps(r) for r in rows if r is not intent] + [json.dumps(intent)]
    assert any("written after its first event" in f for f in check(swapped, require_account=False, require_delays=False))
