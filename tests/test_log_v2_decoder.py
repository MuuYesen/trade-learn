import json
from pathlib import Path

import pytest

from leafquant_monitor.v2 import Decoder, InvalidRecord, FORMAT

SAMPLES = Path(__file__).resolve().parents[1] / "leafquant_monitor" / "v2" / "samples" / "standard.jsonl"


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
    (lambda d: d.update(v=1), "must be 2"),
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


def test_seq_must_increase_and_nautilus_type_must_match():
    decoder = Decoder()
    for line in _lines()[:2]:
        decoder.feed(line)
    with pytest.raises(InvalidRecord, match="not after"):
        decoder.feed(_lines()[1])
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
    state["ext"] = {"account": {"equity": "1"}}
    assert decoder.feed(json.dumps(state)).ext == {"account": {"equity": "1"}}
    state2 = dict(state, seq=50, ext={"mystery": 1})
    with pytest.raises(InvalidRecord, match="ext keys"):
        decoder.feed(json.dumps(state2))
