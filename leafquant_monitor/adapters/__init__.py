"""Adapter descriptors: the one place that says what a broker adapter is, for everything above the adapter.

Adding or removing a broker means adding or removing one adapter (with its descriptor) and one registration row;
nothing above the adapter names a broker. The definition is ``descriptor.schema.json``; this module is the one reader.

* tl-store adapters ship a descriptor data file (``<package>/descriptors/<name>.json``) and expose it through the
  ``tradelearn.adapter_descriptors`` entry-point group (name -> the file's path inside the distribution); it is read
  as data, the adapter package is never imported.
* official Nautilus adapters are described by ``official/<name>.json`` next to this file.
* a reader image that does not install the adapters carries their descriptors in ``extra/<name>.json`` (exported at
  image build time).

``registry()`` returns every installed descriptor by name; ``describe(name)`` one of them; ``find_by_source`` /
``find_by_venue`` / ``find_by_account_id`` look one up by the log ``source``, the Nautilus venue or the account id; ``export(path)`` / ``python -m
leafquant_monitor.adapters`` write the deterministic JSON snapshot that non-Python generators consume.
"""
from __future__ import annotations

import copy
import json
from importlib import resources
from importlib.metadata import entry_points
from pathlib import Path

GROUP = "tradelearn.adapter_descriptors"
_SCHEMA = json.loads(resources.files(__package__).joinpath("descriptor.schema.json").read_text(encoding="utf-8"))


class InvalidDescriptor(ValueError):
    """A descriptor that does not match ``descriptor.schema.json``."""


def _check(value, schema, where):
    if "const" in schema and value != schema["const"]:
        raise InvalidDescriptor(f"{where}: expected {schema['const']!r}")
    if "enum" in schema and value not in schema["enum"]:
        raise InvalidDescriptor(f"{where}: one of {schema['enum']}")
    kind = schema.get("type")
    kinds = kind if isinstance(kind, list) else [kind] if kind else []
    py = {"object": dict, "array": list, "string": str, "integer": int, "boolean": bool, "null": type(None)}
    if kinds and not any(isinstance(value, py[k]) and not (k == "integer" and isinstance(value, bool)) for k in kinds):
        raise InvalidDescriptor(f"{where}: expected {kinds}")
    if isinstance(value, str):
        import re
        if "pattern" in schema and not re.fullmatch(schema["pattern"].strip("^$"), value):
            raise InvalidDescriptor(f"{where}: does not match {schema['pattern']}")
        if len(value) < schema.get("minLength", 0):
            raise InvalidDescriptor(f"{where}: empty")
    if isinstance(value, int) and not isinstance(value, bool) and value < schema.get("minimum", value):
        raise InvalidDescriptor(f"{where}: below {schema['minimum']}")
    if isinstance(value, dict):
        for key in schema.get("required", ()):
            if key not in value:
                raise InvalidDescriptor(f"{where}.{key}: required")
        props = schema.get("properties", {})
        if schema.get("additionalProperties") is False and set(value) - set(props):
            raise InvalidDescriptor(f"{where}: unknown {sorted(set(value) - set(props))}")
        for key, item in value.items():
            if key in props:
                _check(item, props[key], f"{where}.{key}")
    if isinstance(value, list) and "items" in schema:
        for index, item in enumerate(value):
            _check(item, schema["items"], f"{where}[{index}]")


def validate(descriptor):
    """Raise ``InvalidDescriptor`` unless ``descriptor`` matches the schema; returns it."""
    _check(descriptor, _SCHEMA, "descriptor")
    return descriptor


def _json_files(directory):
    out = {}
    if directory.is_dir():
        for item in sorted(directory.iterdir(), key=lambda p: p.name):
            if item.name.endswith(".json"):
                out[item.name[:-5]] = json.loads(item.read_text(encoding="utf-8"))
    return out


def _official():
    return _json_files(resources.files(__package__).joinpath("official"))


def _extra():
    """Descriptors of adapters that are not installed next to this package but are known to a reader image (the image
    build exports them with ``python -m leafquant_monitor.adapters --output`` into ``adapters/extra``)."""
    return _json_files(resources.files(__package__).joinpath("extra"))


def _installed():
    """Descriptors of installed adapter distributions. The entry-point value is a valid object reference
    ``<package>.descriptors:<name>`` (importlib.metadata validates every value); the descriptor is the data file
    ``<package>/descriptors/<name>.json`` inside the distribution, read without importing the adapter package, which may
    need a framework the reader lacks."""
    out = {}
    for point in entry_points(group=GROUP):
        path = point.dist.locate_file(Path(*point.module.split(".")) / f"{point.attr}.json")
        out[point.name] = json.loads(path.read_text(encoding="utf-8"))
    return out


def registry():
    """Every known descriptor by adapter name (official + installed + extra), validated; deep copies."""
    found = {}
    for origin in (_official(), _installed(), _extra()):
        for name, descriptor in origin.items():
            if name in found:
                raise InvalidDescriptor(f"duplicate descriptor for adapter {name!r}")
            found[name] = descriptor
    for name, descriptor in found.items():
        validate(descriptor)
        if descriptor["name"] != name:
            raise InvalidDescriptor(f"descriptor name {descriptor['name']!r} differs from its registration {name!r}")
    return copy.deepcopy(found)


def describe(name):
    try:
        return registry()[name]
    except KeyError:
        raise KeyError(f"no adapter descriptor named {name!r}") from None


def find_by_source(source):
    return _only(lambda d: d["source"] == source, f"source {source!r}")


def find_by_venue(venue):
    return _only(lambda d: d["venue"] == venue, f"venue {venue!r}")


def find_by_account_id(account_id):
    """The descriptor whose ``account_identity.account_id_template`` literal prefix (the text before the first ``{``,
    e.g. ``IB-``) starts the Nautilus account id; its ``source`` is the log source of that account."""
    def matches(descriptor):
        prefix = descriptor["account_identity"]["account_id_template"].split("{", 1)[0]
        return bool(prefix) and str(account_id).startswith(prefix)
    return _only(matches, f"account id {account_id!r}")


def _only(match, what):
    rows = [d for d in registry().values() if match(d)]
    if len(rows) != 1:
        raise KeyError(f"{len(rows)} adapter descriptors for {what}")
    return rows[0]


def export(path=None):
    """The deterministic JSON snapshot ``{"schema_version": 1, "adapters": {name: descriptor}}`` (written to ``path``)."""
    text = json.dumps({"schema_version": 1, "adapters": registry()}, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if path is not None:
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(text)
    return text


def export_extra(directory):
    """Write the descriptors of the installed (non-official) adapters as ``<name>.json`` into ``directory``; a reader
    image build points it at ``leafquant_monitor/adapters/extra`` so the image knows the adapters it does not install.
    Returns the written names."""
    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)
    names = sorted(set(_installed()) - set(_official()))
    for name in names:
        text = json.dumps(describe(name), ensure_ascii=False, indent=2, sort_keys=True) + "\n"
        (target / f"{name}.json").write_text(text, encoding="utf-8")
    return names


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(prog="python -m leafquant_monitor.adapters")
    parser.add_argument("name", nargs="?")
    parser.add_argument("--output")
    parser.add_argument("--export-extra", metavar="DIR", help="write the installed non-official descriptors into DIR")
    args = parser.parse_args(argv)
    if args.export_extra:
        print("\n".join(export_extra(args.export_extra)))
    elif args.name:
        print(json.dumps(describe(args.name), ensure_ascii=False, indent=2, sort_keys=True))
    else:
        text = export(args.output)
        if not args.output:
            print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


def account_descriptor(source, account_id=None):
    """Native account ID selects the descriptor when the log source is a custom label."""
    descriptors = registry().values()
    account_matches = []
    source_matches = []
    for descriptor in descriptors:
        prefix = descriptor["account_identity"]["account_id_template"].partition("{")[0]
        if prefix and str(account_id).startswith(prefix):
            account_matches.append(descriptor)
        if descriptor["source"] == source:
            source_matches.append(descriptor)
    matches = account_matches or source_matches
    return matches[0] if len(matches) == 1 else {}



def account_total_mode(source, account_id, descriptor=None):
    """Read the declaration for the native account issuer first, then the registered log source."""
    catalog = json.loads(resources.files("tradelearn_runtime").joinpath("official_adapters.json").read_text())
    modes = {row["package"].upper(): row["account_total"] for row in catalog["adapters"] if "account_total" in row}
    modes.update(catalog["legacy_account_totals"])
    issuer = str(account_id).partition("-")[0]
    if issuer in modes and (descriptor is None or descriptor.get("venue") != issuer):
        return modes[issuer]
    if descriptor is not None and "account_total" in descriptor:
        return descriptor["account_total"]
    mode = modes.get(issuer) or modes.get(source)
    if mode is None:
        from .._diagnostics import PROCESS
        PROCESS.report('account_total_undeclared')
    return mode
