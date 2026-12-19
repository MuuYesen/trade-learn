import json
from pathlib import Path

import pytest

from leafquant_monitor.log import Decoder, InvalidRecord, LegacyRecord, FORMAT, decode_line, run_start_of

SAMPLES = Path(__file__).resolve().parents[1] / "leafquant_monitor" / "log" / "samples" / "standard.jsonl"


def _lines():
    return SAMPLES.read_text().splitlines()


def test_standard_samples_decode_with_run_identity():
    decoder = Decoder()
    records = [decoder.feed(line) for line in _lines()]
    assert [r.kind for r in records][:2] == ["run_start", "bar"]
    assert records[3].identity["strategy_id"] == "synthetic-mt5-1s"
    assert records[3].mono == 1460738341737968
    assert records[3].payload["last_px"] == "47110.44"


def test_every_kind_in_format_file_has_extra_policy():
    for kind, spec in FORMAT["kinds"].items():
        assert spec["extra"] in ("allow", "deny"), kind


def test_record_without_run_start_is_rejected():
    with pytest.raises(InvalidRecord, match="no run_start"):
        Decoder().feed(_lines()[1])


@pytest.mark.parametrize("mutate,match", [
    (lambda d: d.update(schema_version=1), "legacy"),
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
    assert start["strategy_id"] == "synthetic-mt5-1s"
    record = decode_line(lines[3], start)
    assert record.identity is start and record.duplicate is False
    with pytest.raises(InvalidRecord, match="no run_start"):
        decode_line(lines[3], None)
    assert run_start_of("other", lines) is None


def test_account_snapshot_is_one_atomic_record():
    decoder = Decoder()
    decoder.feed(_lines()[0])
    snap = json.loads(_lines()[4])
    bad = dict(snap, seq=80, p={"state": snap["p"]["state"], "positions": {"reports": []}})
    with pytest.raises(InvalidRecord, match="complete and reports"):
        decoder.feed(json.dumps(bad))


def test_legacy_lines_are_recognised_by_structure():
    legacy = Path(__file__).resolve().parents[1] / "leafquant_monitor" / "log" / "samples" / "demo" / "mt5-legacy.jsonl"
    with pytest.raises(LegacyRecord):
        Decoder().feed(legacy.read_text().splitlines()[0])
    assert issubclass(LegacyRecord, InvalidRecord)
