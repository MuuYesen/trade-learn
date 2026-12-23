import json
from tests.samples import FULL as FULL_DEMO, start as demo_start
from pathlib import Path

from leafquant_monitor.log.conformance import check

DEMO = FULL_DEMO


def _lines():
    return DEMO.read_text().splitlines()


def test_a_wellformed_run_reports_the_gaps_it_really_has():
    failures = check(_lines(), source=demo_start()["source"], account_id=demo_start()["account_id"])
    # the converted five-minute window has orders whose intent/response lie outside it: reported, never ignored
    assert any("without an order_intent" in f or "no fill has" in f or "without an OrderAccepted" in f for f in failures)
    assert not any(f.startswith("line ") for f in failures)  # but every line is valid


def test_identity_legacy_lines_and_old_kinds_are_failures():
    legacy = ['{"schema_version":1,"source":"TESTSRC","strategy_id":"s","account_id":"a","run_id":"r","record_id":"r:1","kind":"heartbeat","source_ts_ns":null,"observed_ts_ns":1797670100000000000,"observed_mono_ns":1,"fields":{}}']
    assert any("schema_version" in f for f in check(legacy, require_account=False, require_delays=False))
    wrong = check(_lines(), source="ANOTHER", require_account=False, require_delays=False)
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


def test_a_rebalance_batch_phase_after_its_terminal_is_flagged():
    from leafquant_monitor.log.conformance import check
    import json
    from pathlib import Path
    lines = (Path(__file__).resolve().parents[1] / "leafquant_monitor/log/samples/standard.jsonl").read_text().splitlines()
    first = json.loads(lines[0])
    def row(seq, phase, **extra):
        return json.dumps(dict(run=first["run"], seq=seq, kind="rebalance_batch", obs=first["obs"] + seq,
                               mono=seq, p=dict(batch_id="B", phase=phase, **extra)))
    batch = [row(900 + i, ph, **ex) for i, (ph, ex) in enumerate(
        [("started", {}), ("completed", dict(outcome_id="O", status="succeeded")), ("buying", {})])]
    failures = check([lines[0], *batch], require_account=False, require_delays=False)
    assert any("after its terminal phase" in f for f in failures)
