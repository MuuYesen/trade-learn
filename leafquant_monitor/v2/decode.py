"""The only v2 decoder (shared by Monitor, Batcher, Ledger). Driven by ``format.json``.

``Decoder.feed(line)`` returns a ``Record`` carrying the run identity from the run's ``run_start`` record;
a record whose run has no ``run_start`` yet, or that violates the format file, raises ``InvalidRecord``
(consumers count it and alert; nothing is guessed).
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re

FORMAT = json.loads((Path(__file__).with_name("format.json")).read_text(encoding="utf-8"))
_EPOCH_NS = 946684800_000000000  # 2000-01-01: a UNIX ns clock below this is a unit or domain mistake
_IDENTITY = ("source", "strategy_id", "account_id", "framework_strategy_id", "framework_account_id")
_DEC = re.compile(r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?")


class InvalidRecord(ValueError):
    """The line does not satisfy the v2 format file."""


@dataclass(frozen=True)
class Record:
    kind: str
    run: str
    seq: int
    obs: int
    ts: int | None
    mono: int | None
    payload: dict
    ext: dict
    identity: dict  # run_start payload of this run (source, strategy_id, account_id, ...); {} for run_start itself


def _check_type(value, spec, where):
    ok = {
        "str": lambda v: isinstance(v, str) and v != "",
        "int": lambda v: type(v) is int,
        "bool": lambda v: type(v) is bool,
        "obj": lambda v: isinstance(v, dict),
        "list": lambda v: isinstance(v, list),
        "ns": lambda v: type(v) is int and v >= _EPOCH_NS,
        "dec": lambda v: isinstance(v, str) and _DEC.fullmatch(v) is not None,
    }[spec]
    if not ok(value):
        raise InvalidRecord(f"{where}: expected {spec}")


def _validate_payload(kind, payload):
    spec = FORMAT["kinds"].get(kind)
    if spec is None:
        raise InvalidRecord(f"unknown kind {kind!r}")
    required, optional = spec.get("required", {}), spec.get("optional", {})
    for key, value in payload.items():
        if value is None:
            raise InvalidRecord(f"{kind}.{key}: null keys are not written")
    for key, typ in required.items():
        if key not in payload:
            raise InvalidRecord(f"{kind}.{key}: required")
        _check_type(payload[key], typ, f"{kind}.{key}")
    for key, value in payload.items():
        if key in optional:
            _check_type(value, optional[key], f"{kind}.{key}")
        elif key not in required and spec["extra"] == "deny":
            raise InvalidRecord(f"{kind}.{key}: unknown key")
    nautilus = spec.get("nautilus")
    if nautilus is not None and payload.get("type") not in (None, nautilus) and "type" in required:
        raise InvalidRecord(f"{kind}: payload type {payload['type']!r} is not {nautilus}")


def decode_line(line, run_starts: dict | None = None) -> Record:
    """Decode one line; ``run_starts`` maps run id -> run_start payload (updated by run_start records)."""
    run_starts = {} if run_starts is None else run_starts
    try:
        obj = json.loads(line)
    except (TypeError, ValueError) as exc:
        raise InvalidRecord("not JSON") from exc
    if not isinstance(obj, dict):
        raise InvalidRecord("not an object")
    env = FORMAT["envelope"]
    for key, spec in env.items():
        if key not in obj:
            if spec["required"]:
                raise InvalidRecord(f"envelope.{key}: required")
            continue
        value = obj[key]
        if "const" in spec and value != spec["const"]:
            raise InvalidRecord(f"envelope.{key}: must be {spec['const']}")
        _check_type(value, spec["type"], f"envelope.{key}")
        if "min" in spec and value < spec["min"]:
            raise InvalidRecord(f"envelope.{key}: below {spec['min']}")
    extra = set(obj) - set(env)
    if extra:
        raise InvalidRecord(f"envelope: unknown keys {sorted(extra)}")
    kind, run, payload = obj["kind"], obj["run"], obj["p"]
    _validate_payload(kind, payload)
    ext = obj.get("ext")
    if ext is not None:
        allowed = set(FORMAT["ext_keys"].get(kind, [])) | set(FORMAT["ext_keys"]["*"])
        if set(ext) - allowed:
            raise InvalidRecord(f"{kind}: ext keys {sorted(set(ext) - allowed)} not allowed")
    if kind == "run_start":
        previous = run_starts.get(run)
        if previous is not None and any(previous.get(k) != payload.get(k) for k in _IDENTITY):
            raise InvalidRecord(f"run {run!r}: run_start identity changed")
        run_starts[run] = payload
        identity = {}
    else:
        identity = run_starts.get(run)
        if identity is None:
            raise InvalidRecord(f"run {run!r} has no run_start")
    return Record(kind=kind, run=run, seq=obj["seq"], obs=obj["obs"], ts=obj.get("ts"), mono=obj.get("mono"),
                  payload=payload, ext=ext or {}, identity=identity)


class Decoder:
    """Stateful decoder: remembers each run's ``run_start`` and checks ``seq`` is strictly increasing per run."""

    def __init__(self):
        self._run_starts: dict = {}
        self._last_seq: dict = {}

    def feed(self, line) -> Record:
        record = decode_line(line, self._run_starts)
        last = self._last_seq.get(record.run, 0)
        if record.seq <= last:
            raise InvalidRecord(f"run {record.run!r}: seq {record.seq} not after {last}")
        self._last_seq[record.run] = record.seq
        return record
