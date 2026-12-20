import collections
import json
from pathlib import Path

import pytest

from leafquant_monitor.log import Decoder
from leafquant_monitor.log.convert import convert, merge_executions, scan_executions

DEMO = Path(__file__).resolve().parents[1] / "leafquant_monitor" / "log" / "samples" / "demo"


def _legacy(name):
    return [line for line in (DEMO / f"{name}-legacy.jsonl").read_text().splitlines() if line.strip()]


def _kinds(lines):
    return collections.Counter(json.loads(line)["kind"] for line in lines)


def test_converted_demo_days_decode_and_keep_one_run_start_per_run():
    for name in ("mt5", "ibkr"):
        decoder = Decoder()
        out = convert(_legacy(name), run_suffix='d1')
        kinds = collections.Counter(decoder.feed(line).kind for line in out)
        assert kinds["run_start"] == len({json.loads(l)["run_id"] for l in _legacy(name)})


def test_every_legacy_kind_has_a_home_nothing_is_dropped_silently():
    lines = _legacy("mt5")
    legacy_kinds = _kinds(lines)
    out = [json.loads(line) for line in convert(lines, run_suffix='d1')]
    new = collections.Counter(r["kind"] for r in out)
    carried = collections.Counter(r["p"]["name"] for r in out if r["kind"] == "ext")
    # mapped one-to-one
    assert new["bar"] == legacy_kinds["bar_observation"]
    for kind in ("order_initialized", "order_submitted"):
        assert new[kind] == legacy_kinds[kind]
    assert new["order_filled"] >= legacy_kinds["order_filled"]  # + fills whose native event is outside the window
    assert new["order_intent"] == legacy_kinds["submit_dispatch"]
    # every kind that is neither mapped, absorbed nor passed through is carried whole with the same count
    handled = {"bar_observation", "account_observation", "order_initialized", "order_submitted", "order_filled",
               "order_accepted", "order_canceled", "order_rejected", "order_expired", "order_updated", "order_denied",
               "submit_request", "submit_dispatch", "market_quote", "order_context", "order_event", "heartbeat",
               "market_health", "risk_check", "signal", "calculation", "exception", "lifecycle"}
    must_carry = {k: n for k, n in legacy_kinds.items() if k not in handled}
    handled |= {"fill_fact", "mt5_deal", "tradelearn_intent"}  # become order_filled(+ext.realized) / order_intent.details
    must_carry = {k: n for k, n in legacy_kinds.items() if k not in handled}
    assert "mt5_deal_coverage" in must_carry
    assert {k: carried[k] for k in must_carry} == must_carry
    for kind in ("heartbeat", "signal", "risk_check", "calculation", "market_health"):
        assert new[kind] + carried[kind] == legacy_kinds[kind]


def test_order_intent_carries_the_quote_and_the_fill_carries_order_reference():
    out = [json.loads(line) for line in convert(_legacy("mt5"), run_suffix="d1")]
    intent = next(r for r in out if r["kind"] == "order_intent")
    assert intent["p"]["quote"]["price"] and intent["p"]["timing_origin"] in ("sdk_submit_call", "tl_callback_entry")
    fill = next(r for r in out if r["kind"] == "order_filled" and "order_reference" in r.get("ext", {}))
    assert fill["ext"]["order_reference"]["reference_id"]


def test_every_execution_is_exactly_one_order_filled_with_realized_pnl():
    lines = _legacy("mt5")
    legacy = [json.loads(line) for line in lines]
    trades = {r["fields"]["fill_id"] for r in legacy if r["kind"] == "fill_fact"} | {
        r["fields"]["trade_id"] for r in legacy if r["kind"] == "order_filled"}
    out = [json.loads(line) for line in convert(lines, run_suffix='d1')]
    filled = [r for r in out if r["kind"] == "order_filled"]
    assert sorted(r["p"]["trade_id"] for r in filled) == sorted(trades)
    with_deal = {r["fields"]["fill_id"] for r in legacy if r["kind"] == "fill_fact"} | {
        str(r["fields"]["ticket"]) for r in legacy if r["kind"] == "mt5_deal"}
    details = {r["p"]["trade_id"]: r["p"] for r in out if r["kind"] == "fill_detail"}
    assert set(details) == with_deal  # a broker detail exactly where the broker deal is known
    for trade, detail in details.items():
        assert detail["client_order_id"] and detail["realized"]["status"]
    synthesized = {r["p"]["trade_id"] for r in filled if r["ext"].get("adapter", {}).get("legacy_source")}
    native = {r["fields"]["trade_id"] for r in legacy if r["kind"] == "order_filled"}
    assert synthesized == with_deal - native


def test_converted_run_declares_clock_domain_identity_and_instruments_and_keeps_number_text():
    lines = _legacy("mt5")
    out = [json.loads(line) for line in convert(lines, run_suffix='d1')]
    start = next(r for r in out if r["kind"] == "run_start")
    assert start["p"]["clock_domain"] in ("POSIX_MONOTONIC", "legacy_unspecified")
    assert start["p"]["framework_strategy_id"] and start["p"]["framework_account_id"]
    assert any(i.get("multiplier") is not None and "is_inverse" in i for i in start["p"]["instruments"])
    accepted = next(r for r in out if r["kind"] == "order_accepted")
    assert accepted["p"]["strategy_id"] == start["p"]["framework_strategy_id"]
    assert accepted["p"]["account_id"] == start["p"]["framework_account_id"]
    deal = {"entry": 0, "commission": "0.0", "fee": "0.0", "profit": "0.0", "swap": "0.0", "currency": "USD"}
    from leafquant_monitor.log.convert import _realized_from_deal
    assert _realized_from_deal(deal)["fee_gross_paid"] == "0.0"
    close = dict(deal, entry=1, commission="-0.35", profit="1.20", swap="-0.10")
    realized = _realized_from_deal(close)
    assert realized["fee_gross_paid"] == "0.35" and realized["gross_realized_pnl"] == "1.20" and realized["swap"] == "-0.10"


def test_account_snapshot_carries_open_orders_from_strategy_cache_or_marks_incomplete():
    out = [json.loads(line) for line in convert(_legacy("mt5"), run_suffix="d1")]
    snaps = [r for r in out if r["kind"] == "account_snapshot"]
    # an account event does not observe the strategy cache (incomplete); a framework_cache snapshot with an empty
    # strategy cache is a complete "no open orders"
    assert [r["p"]["open_orders"]["complete"] for r in snaps] == [False, True]
    assert all(r["p"]["open_orders"]["reports"] == [] for r in snaps)
    legacy = json.loads(_legacy("ibkr")[0])
    legacy["fields"].update(open_orders=[{"client_order_id": "C1", "instrument_id": "AAPL.IBKR", "side": "BUY",
                                           "quantity": "1", "status": "ACCEPTED", "ts_last": 1}],
                            open_orders_scope="strategy_cache")
    mapped = [json.loads(line) for line in convert([json.dumps(legacy)], run_suffix='d1')]
    orders = next(r for r in mapped if r["kind"] == "account_snapshot")["p"]["open_orders"]
    assert orders["complete"] is True and orders["reports"][0]["order_side"] == "BUY"


def test_two_segments_of_the_same_run_decode_in_one_stream_without_colliding():
    lines = _legacy("mt5")
    half = len(lines) // 2
    first, second = convert(lines[:half], run_suffix="20261217"), convert(lines[half:], run_suffix="20261218")
    runs = {json.loads(l)["run"] for l in first} & {json.loads(l)["run"] for l in second}
    assert not runs                                           # distinct run ids: '<original run>~<segment>'
    assert all("~20261217" in json.loads(l)["run"] for l in first)
    decoder = Decoder()
    for line in first + second:                               # one stream, each segment's seq restarts at 1
        decoder.feed(line)


def test_run_suffix_is_required_and_restricted():
    import pytest as _pytest
    for bad in ("", "a b", "x" * 65, None):
        with _pytest.raises(ValueError, match="run_suffix"):
            convert(_legacy("mt5")[:1], run_suffix=bad)
    with _pytest.raises(TypeError):
        convert(_legacy("mt5")[:1])


def test_a_fill_without_a_native_event_is_synthesized_once_even_with_revisions_and_replays():
    def fill_fact(rev, fee):
        return json.dumps({"schema_version": 1, "source": "MT5", "strategy_id": "s", "account_id": "a", "run_id": "r",
                           "record_id": f"r:{rev + 1}", "kind": "fill_fact", "source_ts_ns": 1_797_000_000_000_000_000,
                           "observed_ts_ns": 1_797_000_000_000_000_100 + rev, "observed_mono_ns": 5 + rev,
                           "fields": {"account_id": "a", "fill_id": "T9", "client_order_id": "C9", "venue_order_id": "V9",
                                      "instrument": "BTCUSD.MT5", "side": "BUY", "qty": "0.01", "qty_unit": "BTC",
                                      "price": "100.0", "quote_ccy": "USD", "event_ts_ns": 1_797_000_000_000_000_000,
                                      "recorded_ns": 1_797_000_000_000_000_100, "rev": rev, "fee": fee,
                                      "fee_ccy": "USD", "fee_gross_paid": fee, "fee_gross_rebate": "0",
                                      "fee_status": "final", "pnl_status": "not_applicable",
                                      "position_effect": "OPEN"}})
    out = [json.loads(line) for line in convert([fill_fact(0, "0.10"), fill_fact(1, "0.12"), fill_fact(1, "0.12")],
                                               run_suffix="d1")]
    assert [r["kind"] for r in out].count("order_filled") == 1
    details = [r for r in out if r["kind"] == "fill_detail"]
    assert len(details) == 1 and details[0]["p"]["realized"]["fee_gross_paid"] == "0.12"


# ------------------------------------------------------------------ one execution recorded in different files of a day (12-20 MT5 migration)
def _fills(out):
    """{trade_id: [seq, ...]} of the converted order_filled records."""
    result = collections.defaultdict(list)
    for line in out:
        record = json.loads(line)
        if record["kind"] == "order_filled":
            result[record["p"].get("trade_id")].append(record["seq"])
    return result


def _split_at_the_fill_fact():
    """The demo day cut so that the native order_filled of trade 9100000108 (line 58) is in the FIRST file and its legacy fill_fact
    (line 65) in the SECOND - the way the sealed files of a real day split an execution (one order_filled each, differing content)."""
    lines = _legacy("mt5")
    return lines[:62], lines[62:]


def test_an_execution_in_two_files_is_converted_twice_without_the_day_scan_and_once_with_it():
    first, second = _split_at_the_fill_fact()
    alone_first, alone_second = _fills(convert(first, run_suffix="a")), _fills(convert(second, run_suffix="b"))
    assert "9100000108" in alone_first and "9100000108" in alone_second   # the defect: two order_filled for one execution
    known = merge_executions(merge_executions(None, scan_executions(first)), scan_executions(second))
    with_first, with_second = _fills(convert(first, run_suffix="a", known_executions=known)), _fills(convert(second, run_suffix="b", known_executions=known))
    assert "9100000108" in with_first and "9100000108" not in with_second   # the native one stays, the fill_fact is dropped (no merge)
    assert len(with_first["9100000108"]) == 1


def test_a_fill_fact_without_any_native_order_filled_in_the_day_is_still_converted():
    first, second = _split_at_the_fill_fact()
    known = merge_executions(merge_executions(None, scan_executions(first)), scan_executions(second))
    alone = _fills(convert(first, run_suffix="a"))
    with_day = _fills(convert(first, run_suffix="a", known_executions=known))
    assert "9100000040" in alone and with_day["9100000040"] == alone["9100000040"]   # fill_fact only: converted as before, same seq


def test_the_converted_day_has_no_two_order_filled_of_the_same_execution_and_known_executions_changes_nothing_else():
    first, second = _split_at_the_fill_fact()
    known = merge_executions(merge_executions(None, scan_executions(first)), scan_executions(second))
    out = [convert(first, run_suffix="a", known_executions=known), convert(second, run_suffix="b", known_executions=known)]
    all_fills = collections.Counter(t for part in out for t, seqs in _fills(part).items() for _ in seqs)
    assert max(all_fills.values()) == 1
    # one file of the day on its own (nothing recorded elsewhere) converts byte for byte like before
    everything = _legacy("mt5")
    assert convert(everything, run_suffix="d1", known_executions=scan_executions(everything)) == convert(everything, run_suffix="d1")


def _details(out):
    """{trade_id: [realized, ...]} of the converted fill_detail records."""
    result = collections.defaultdict(list)
    for line in out:
        record = json.loads(line)
        if record["kind"] == "fill_detail":
            result[record["p"]["trade_id"]].append(record["p"]["realized"])
    return result


def test_fee_and_pnl_of_a_dropped_fill_fact_are_kept_as_one_fill_detail_wherever_the_files_split():
    """Trade 9100000108 has a native order_filled (line 58) and a fill_fact (line 65). The realized fee/PnL of the fill_fact lives in
    the trade's fill_detail (never in ext.realized), once per trade_id, in the same file, across files and in either order."""
    lines = _legacy("mt5")
    whole = _details(convert(lines, run_suffix="d1"))
    assert len(whole["9100000108"]) == 1 and whole["9100000108"][0]            # the reference: same file
    for cut in (62, 60, 66):                    # fill_fact after / before the native order_filled, and around them
        first, second = lines[:cut], lines[cut:]
        known = merge_executions(merge_executions(None, scan_executions(first)), scan_executions(second))
        out = convert(first, run_suffix="a", known_executions=known) + convert(second, run_suffix="b", known_executions=known)
        details = _details(out)
        assert details["9100000108"] == whole["9100000108"], cut                # fee and pnl not lost, not changed
        assert all(len(v) == 1 for v in details.values()), cut                  # one fill_detail per trade_id
        assert all("realized" not in json.loads(line).get("ext", {}) for line in out)
        assert set(details) == set(whole)


def test_a_fill_fact_without_any_native_order_filled_keeps_its_fill_detail():
    lines = _legacy("mt5")
    without_native = [l for l in lines if not (json.loads(l)["kind"] == "order_filled" and json.loads(l)["fields"].get("trade_id") == "9100000108")]
    known = merge_executions(None, scan_executions(without_native))
    out = convert(without_native, run_suffix="a", known_executions=known)
    assert len(_details(out)["9100000108"]) == 1 and _fills(out)["9100000108"]          # synthesized fill + its detail


def test_merge_executions_keeps_the_highest_revision_of_a_trade():
    low = ({"T"}, {"T"}, {"T": (0, {"fee": "1"})})
    high = (set(), {"T"}, {"T": (3, {"fee": "2"})})
    assert merge_executions(merge_executions(None, low), high)[2]["T"] == (3, {"fee": "2"})
    assert merge_executions(merge_executions(None, high), low)[2]["T"] == (3, {"fee": "2"})
