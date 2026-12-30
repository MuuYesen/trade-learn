"""The only  decoder (shared by Monitor, Batcher, Ledger). Driven by ``format.json``.

Stateless: ``decode_line(line, run_start)`` checks one line against the format file and the run's ``run_start``
payload (find it with ``run_start_of``). Stateful: ``Decoder.feed(line)`` additionally remembers run starts and
applies the replay rules: same run + same ``seq`` + same content is a replay duplicate (``Record.duplicate``,
idempotent, not an error); a seen ``seq`` with different content, a ``seq`` older than the latest seen that was not seen, or a changed run identity is ``InvalidRecord``.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, replace
import hashlib
import json
from pathlib import Path
import re

FORMAT = json.loads((Path(__file__).with_name("format.json")).read_text(encoding="utf-8"))
_EPOCH_NS = 946684800_000000000  # 2000-01-01: a UNIX ns clock below this is a unit or domain mistake
_IDENTITY = ("source", "strategy_id", "account_id", "framework_strategy_id", "framework_account_id")
_DEC = re.compile(r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?")
REPLAY_WINDOW = 65536  # recent seq digests kept per run for duplicate detection


class InvalidRecord(ValueError):
    """The line does not satisfy the format file."""


class RetiredKind(InvalidRecord):
    """The line is of a kind the format has retired (``retired_kinds``): old files still hold it; readers skip it."""

    def __init__(self, kind):
        super().__init__(f"retired kind {kind!r}")
        self.kind = kind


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
    duplicate: bool = False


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
    if spec is None and kind in FORMAT["retired_kinds"]:
        raise RetiredKind(kind)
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
    retired = FORMAT["retired_fields"].get(kind, {})  # older writers still send them: accepted, never read
    for key, value in payload.items():
        if key in optional:
            _check_type(value, optional[key], f"{kind}.{key}")
        elif key not in required and key not in retired and spec["extra"] == "deny":
            raise InvalidRecord(f"{kind}.{key}: unknown key")
    nautilus = spec.get("nautilus")
    if nautilus is not None and "type" in required and payload.get("type") != nautilus:
        raise InvalidRecord(f"{kind}: payload type {payload.get('type')!r} is not {nautilus}")
    for key, allowed in spec.get("enum", {}).items():
        if key in payload and payload[key] not in allowed:
            raise InvalidRecord(f"{kind}.{key}: must be one of {allowed}")
    if kind == "run_start":
        from .declared import check_registry_fields
        try:
            check_registry_fields(payload)
        except ValueError as exc:
            raise InvalidRecord(f"run_start: {exc}") from exc
    if kind == "session_close" and "account" in payload:
        _check_type(payload["account"].get("ccy"), "str", "session_close.account.ccy")
    if kind == "lifecycle" and payload["phase"] not in FORMAT["lifecycle_phases"]:
        raise InvalidRecord(f"lifecycle.phase: must be one of {FORMAT['lifecycle_phases']}")
    if kind == "rebalance_batch" and payload["phase"] in ("completed", "aborted"):
        for key in ("outcome_id", "status"):
            if key not in payload:
                raise InvalidRecord(f"rebalance_batch.{key}: required on a terminal phase")
    if kind == "lifecycle" and payload.get("state") not in (None, "engaged", "released"):
        raise InvalidRecord("lifecycle.state: engaged or released")
    if kind == "fill_detail":
        spec = FORMAT["realized"]
        realized = payload["realized"]
        for key, typ in spec["required"].items():
            if key not in realized:
                raise InvalidRecord(f"fill_detail.realized.{key}: required")
        for key, value in realized.items():
            typ = spec["required"].get(key) or spec["optional"].get(key)
            if typ is None:
                raise InvalidRecord(f"fill_detail.realized.{key}: unknown key")
            _check_type(value, typ, f"fill_detail.realized.{key}")
            if key in spec["enum"] and value not in spec["enum"][key]:
                raise InvalidRecord(f"fill_detail.realized.{key}: must be one of {spec['enum'][key]}")
        if realized["status"] == "complete" and ("amount" not in realized or "ccy" not in realized):
            raise InvalidRecord("fill_detail.realized: complete needs amount and ccy")
    if kind == "account_snapshot":
        state, positions = payload["state"], payload["positions"]
        for key, typ in (("account_id", "str"), ("account_type", "str"), ("balances", "list"),
                         ("reported", "bool"), ("ts_event", "ns"), ("ts_init", "ns")):
            if key not in state:
                raise InvalidRecord(f"account_snapshot.state.{key}: required")
            _check_type(state[key], typ, f"account_snapshot.state.{key}")
        if "complete" not in positions or not isinstance(positions.get("reports"), list):
            raise InvalidRecord("account_snapshot.positions: complete and reports required")
        _check_type(positions["complete"], "bool", "account_snapshot.positions.complete")
        orders = payload["open_orders"]
        if "complete" not in orders or not isinstance(orders.get("reports"), list):
            raise InvalidRecord("account_snapshot.open_orders: complete and reports required")
        _check_type(orders["complete"], "bool", "account_snapshot.open_orders.complete")


def _parse(line):
    try:
        obj = json.loads(line)
    except (TypeError, ValueError) as exc:
        raise InvalidRecord("not JSON") from exc
    if not isinstance(obj, dict):
        raise InvalidRecord("not an object")
    if "schema_version" in obj:
        raise InvalidRecord("old-format line (schema_version): not accepted; migrate it with the one-off migration")
    env = FORMAT["envelope"]
    for key, spec in env.items():
        if key not in obj:
            if spec["required"]:
                raise InvalidRecord(f"envelope.{key}: required")
            continue
        value = obj[key]
        _check_type(value, spec["type"], f"envelope.{key}")
        if "min" in spec and value < spec["min"]:
            raise InvalidRecord(f"envelope.{key}: below {spec['min']}")
    extra = set(obj) - set(env)
    if extra:
        raise InvalidRecord(f"envelope: unknown keys {sorted(extra)}")
    _validate_payload(obj["kind"], obj["p"])
    ext = obj.get("ext")
    if ext is not None:
        allowed = set(FORMAT["ext_keys"].get(obj["kind"], [])) | set(FORMAT["ext_keys"]["*"])
        if set(ext) - allowed:
            raise InvalidRecord(f"{obj['kind']}: ext keys {sorted(set(ext) - allowed)} not allowed")
    interval = (ext or {}).get("margin_interval")
    if interval is not None:
        spec = FORMAT["margin_interval"]
        if not isinstance(interval, dict):
            raise InvalidRecord("ext.margin_interval: expected obj")
        for key, typ in spec["required"].items():
            if key not in interval:
                raise InvalidRecord(f"ext.margin_interval.{key}: required")
        for key, value in interval.items():
            typ = spec["required"].get(key) or spec["optional"].get(key)
            if typ is None:
                raise InvalidRecord(f"ext.margin_interval.{key}: unknown key")
            _check_type(value, typ, f"ext.margin_interval.{key}")
        if interval["to_ns"] < interval["from_ns"]:
            raise InvalidRecord("ext.margin_interval: to_ns before from_ns")
    return obj


def _identity_changed(first, other):
    return any(first.get(k) != other.get(k) for k in _IDENTITY)


def decode_line(line, run_start: dict | None = None) -> Record:
    """Stateless decode: ``run_start`` is the payload of this run's run_start (None only for a run_start line)."""
    obj = _parse(line)
    kind, payload = obj["kind"], obj["p"]
    if kind == "run_start":
        identity = {}
    else:
        if run_start is None:
            raise InvalidRecord(f"run {obj['run']!r} has no run_start")
        identity = run_start
    return Record(kind=kind, run=obj["run"], seq=obj["seq"], obs=obj["obs"], ts=obj.get("ts"), mono=obj.get("mono"),
                  payload=payload, ext=obj.get("ext") or {}, identity=identity)


def run_start_of(run, lines) -> dict | None:
    """The latest run_start payload of ``run`` among raw ``lines`` (a segment, a file range, or a VL query result)."""
    found = None
    for line in lines:
        try:
            obj = json.loads(line)
        except (TypeError, ValueError):
            continue
        if isinstance(obj, dict) and obj.get("kind") == "run_start" and obj.get("run") == run:
            found = _parse(line)["p"]
    return found


class Decoder:
    """Stateful decoder: remembers each run's ``run_start`` and applies the replay/duplicate rules."""

    def __init__(self):
        self._run_start: dict = {}
        self._seen: dict = {}  # run -> OrderedDict(seq -> digest)
        self.retired: dict = {}  # retired kind -> number of lines skipped

    def feed(self, line) -> Record | None:
        """The decoded record, or ``None`` for a line of a retired kind (skipped and counted in ``retired``)."""
        try:
            return self._feed(line)
        except RetiredKind as skipped:
            self.retired[skipped.kind] = self.retired.get(skipped.kind, 0) + 1
            return None

    def _feed(self, line) -> Record:
        obj = _parse(line)
        run, seq = obj["run"], obj["seq"]
        digest = hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        seen = self._seen.setdefault(run, OrderedDict())
        if seq in seen:
            if seen[seq] != digest:
                raise InvalidRecord(f"run {run!r}: seq {seq} repeated with different content")
            duplicate = True
        else:
            if seen and seq < next(reversed(seen)):
                raise InvalidRecord(f"run {run!r}: seq {seq} is older than the latest seen and was not seen")
            duplicate = False
        if obj["kind"] == "run_start":
            previous = self._run_start.get(run)
            if previous is not None and _identity_changed(previous, obj["p"]):
                raise InvalidRecord(f"run {run!r}: run_start identity changed")
            self._run_start[run] = obj["p"]
        elif run not in self._run_start:
            raise InvalidRecord(f"run {run!r} has no run_start")
        if not duplicate:
            seen[seq] = digest
            while len(seen) > REPLAY_WINDOW:
                seen.popitem(last=False)
        record = decode_line(line, self._run_start.get(run) if obj["kind"] != "run_start" else None)
        return replace(record, duplicate=duplicate)
