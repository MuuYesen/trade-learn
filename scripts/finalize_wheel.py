"""Normalize wheel file records and Cargo SBOM paths, preserving native bytes."""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import io
import json
import os
import re
import uuid
from copy import copy
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


def _normalize(value):
    """Retain dependency/license facts while replacing local Cargo source URLs."""
    if isinstance(value, dict):
        return {key: _normalize(child) for key, child in value.items()}
    if isinstance(value, list):
        return [_normalize(child) for child in value]
    if isinstance(value, str):
        return re.sub(r"path\+file://[^#]*#", "path+file:///source/native#", value)
    return value


def _epoch(value=None):
    """SOURCE_DATE_EPOCH (explicit value, else the environment), or None when not requested."""
    raw = value if value is not None else os.environ.get("SOURCE_DATE_EPOCH")
    if raw in (None, ""):
        return None
    epoch = int(raw)
    if epoch < 0:
        raise ValueError("SOURCE_DATE_EPOCH must not be negative")
    return epoch


def _reproducible_sbom(document, epoch):
    """The SBOM generator stamps a random serial number and the build time; with an epoch both are
    derived from
    the content and the epoch, so the same sources always give the same bytes."""
    if not isinstance(document, dict):
        return document
    document = dict(document)
    metadata = dict(document.get("metadata") or {})
    if "timestamp" in metadata:
        metadata["timestamp"] = datetime.fromtimestamp(epoch, timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        )
        document["metadata"] = metadata
    if "serialNumber" in document:
        stripped = {k: v for k, v in document.items() if k != "serialNumber"}
        content = json.dumps(stripped, sort_keys=True, separators=(",", ":"))
        document["serialNumber"] = "urn:uuid:" + str(uuid.uuid5(uuid.NAMESPACE_URL, content))
    return document


def finalize(source: Path, destination: Path, source_date_epoch=None, extend=None) -> dict:
    """Write a checked wheel with identical native bytes and a valid RECORD.

    With ``source_date_epoch`` (or SOURCE_DATE_EPOCH) the output is reproducible: fixed member
    timestamps and a
    deterministic SBOM, so the same commit built twice gives the same sha256.

    ``extend(members, dist_info)`` lets a sibling package (tl-store's corresponding-source
    kit) add or check members before RECORD is written; it returns the members to add and
    the report entry of its own checks, so the wheel rewriting stays one implementation
    shared by every repository that publishes wheels.
    """
    epoch = _epoch(source_date_epoch)
    if source.name != destination.name:
        raise ValueError("wheel name/version/platform tags must remain unchanged")
    with ZipFile(source) as archive:
        names = archive.namelist()
        if len(set(names)) != len(names):
            raise ValueError("duplicate wheel members")
        if any(name.endswith(("RECORD.jws", "RECORD.p7s")) for name in names):
            raise ValueError("signed wheels cannot be rewritten")
        records = [name for name in names if name.endswith(".dist-info/RECORD")]
        if len(records) != 1:
            raise ValueError("wheel requires one RECORD")
        record = records[0]
        # auditwheel may add explicit ZIP directories. RECORD describes files;
        # omit directory entries so downstream exact file-set gates agree.
        infos = {info.filename: copy(info) for info in archive.infolist() if not info.is_dir()}
        members = {name: archive.read(name) for name in infos if name != record}
    native = {
        name: hashlib.sha256(body).hexdigest()
        for name, body in members.items()
        if name.endswith((".so", ".pyd", ".dylib"))
    }
    for name, body in list(members.items()):
        if name.endswith(".cyclonedx.json"):
            document = _normalize(json.loads(body))
            if epoch is not None:
                document = _reproducible_sbom(document, epoch)
            members[name] = (json.dumps(document, indent=2) + "\n").encode()
    report = {}
    if extend is not None:
        added, report = extend(members, record.rsplit("/", 1)[0])
        for name in added:
            infos[name] = ZipInfo(name)
        members.update(added)
    if epoch is not None:
        stamp = datetime.fromtimestamp(
            max(epoch, 315532800), timezone.utc
        )  # ZIP cannot go below 1980
        for info in infos.values():
            info.date_time = (
                stamp.year,
                stamp.month,
                stamp.day,
                stamp.hour,
                stamp.minute,
                stamp.second,
            )
    rows = io.StringIO(newline="")
    writer = csv.writer(rows, lineterminator="\n")
    for name, body in sorted(members.items()):
        digest = base64.urlsafe_b64encode(hashlib.sha256(body).digest()).rstrip(b"=").decode()
        writer.writerow([name, "sha256=" + digest, len(body)])
    writer.writerow([record, "", ""])
    members[record] = rows.getvalue().encode()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    try:
        with ZipFile(temporary, "w", ZIP_DEFLATED) as archive:
            for name, body in sorted(members.items()):
                archive.writestr(infos[name], body, compress_type=ZIP_DEFLATED)
        with ZipFile(temporary) as archive:
            if any(
                hashlib.sha256(archive.read(name)).hexdigest() != digest
                for name, digest in native.items()
            ):
                raise ValueError("native bytes changed")
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return {
        "path": str(destination),
        "sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
        "native_unchanged": native,
        **report,
    }


def main(argv=None) -> int:
    """Finalize one reviewed compiler-produced wheel; never publish it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, nargs="?")
    parser.add_argument("destination", type=Path, nargs="?")
    parser.add_argument("--directory", type=Path)
    parser.add_argument(
        "--source-date-epoch",
        default=None,
        help="reproducible output (default: the SOURCE_DATE_EPOCH environment variable)",
    )
    args = parser.parse_args(argv)
    if args.directory is not None:
        if args.source is not None or args.destination is not None:
            parser.error("choose directory or source/destination")
        wheels = sorted(args.directory.glob("*.whl"))
        if not wheels:
            parser.error("directory contains no wheels")
        print(
            json.dumps([finalize(path, path, args.source_date_epoch) for path in wheels], indent=2)
        )
    else:
        if args.source is None or args.destination is None:
            parser.error("source and destination are required")
        print(json.dumps(finalize(args.source, args.destination, args.source_date_epoch), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
