"""Adapter descriptors: one schema, one reader (leafquant_monitor.adapters)."""
import copy
import json
from types import SimpleNamespace

import pytest

from leafquant_monitor import adapters


def test_the_official_descriptors_validate_and_are_keyed_by_their_own_name():
    registry = adapters.registry()
    assert {"ibkr", "bybit", "qmt"} <= set(registry)
    for name, descriptor in registry.items():
        assert descriptor["name"] == name and descriptor["schema_version"] == 1


@pytest.mark.parametrize("mutate", [
    lambda d: d.pop("venue"),                                   # required field missing
    lambda d: d.update(unknown=1),                              # no extra keys
    lambda d: d.update(bar_price="X"),                          # closed enum
    lambda d: d["credential_schema"].append({"key": "k"}),      # nested required
    lambda d: d.update(name="Bad Name"),                        # pattern
])
def test_an_out_of_contract_descriptor_is_refused(mutate):
    bad = copy.deepcopy(adapters.describe("ibkr"))
    mutate(bad)
    with pytest.raises(adapters.InvalidDescriptor):
        adapters.validate(bad)


def test_lookup_by_source_and_venue_needs_exactly_one_match():
    assert adapters.find_by_source("IBKR")["name"] == "ibkr"
    assert adapters.find_by_venue("BYBIT")["name"] == "bybit"
    with pytest.raises(KeyError):
        adapters.find_by_source("NOPE")
    with pytest.raises(KeyError):
        adapters.describe("nope")


def test_installed_adapters_are_read_as_data_files_through_the_entry_point_group(monkeypatch, tmp_path):
    extra = copy.deepcopy(adapters.describe("ibkr"))
    extra.update(name="extra", venue="EXTRA", source="EXTRA")
    (tmp_path / "pkg" / "descriptors").mkdir(parents=True)
    (tmp_path / "pkg" / "descriptors" / "extra.json").write_text(json.dumps(extra))

    class Point:
        name = "extra"
        value = "pkg.descriptors:extra"  # a valid object reference that is never imported; the data file is pkg/descriptors/extra.json
        module, attr = "pkg.descriptors", "extra"
        dist = SimpleNamespace(locate_file=lambda value: tmp_path / value)
    monkeypatch.setattr(adapters, "entry_points", lambda group: [Point()] if group == adapters.GROUP else [])
    assert adapters.find_by_venue("EXTRA")["name"] == "extra"
    Point.name = "other"  # a descriptor that does not match its registration is refused
    with pytest.raises(adapters.InvalidDescriptor):
        adapters.registry()
    Point.name = "ibkr"
    with pytest.raises(adapters.InvalidDescriptor):  # a duplicate of an official name is refused
        adapters.registry()


def test_descriptors_exported_into_the_extra_directory_are_known_to_a_reader_image(monkeypatch, tmp_path):
    extra = copy.deepcopy(adapters.describe("ibkr"))
    extra.update(name="xtra", venue="XTRA", source="XTRA")
    (tmp_path / "xtra.json").write_text(json.dumps(extra))
    monkeypatch.setattr(adapters, "_extra", lambda: adapters._json_files(tmp_path))
    assert adapters.find_by_source("XTRA")["name"] == "xtra" and "xtra" in adapters.registry()


def test_export_is_deterministic_json(tmp_path):
    path = tmp_path / "descriptors.json"
    text = adapters.export(path)
    assert path.read_text(encoding="utf-8") == text == adapters.export()
    data = json.loads(text)
    assert data["schema_version"] == 1 and set(data["adapters"]) >= {"ibkr", "bybit", "qmt"}
    assert adapters.main(["ibkr"]) == 0


def test_infra_is_optional_and_checked():
    descriptor = copy.deepcopy(adapters.describe("ibkr"))
    adapters.validate(descriptor)  # absent is fine
    descriptor["infra"] = {"terminal_build_label": "org.example.terminal-build"}
    adapters.validate(descriptor)
    for bad in ({"terminal_build_label": ""}, {"unknown": "x"}, {"terminal_build_label": 1}):
        descriptor["infra"] = bad
        with pytest.raises(adapters.InvalidDescriptor):
            adapters.validate(descriptor)


def test_export_extra_writes_only_the_installed_non_official_descriptors(monkeypatch, tmp_path):
    installed = copy.deepcopy(adapters.describe("ibkr"))
    installed.update(name="xtra", venue="XTRA", source="XTRA")
    (tmp_path / "src" / "xpkg" / "descriptors").mkdir(parents=True)
    (tmp_path / "src" / "xpkg" / "descriptors" / "xtra.json").write_text(json.dumps(installed))

    class Point:
        name = "xtra"
        value = "xpkg.descriptors:xtra"
        module, attr = "xpkg.descriptors", "xtra"
        dist = SimpleNamespace(locate_file=lambda value: tmp_path / "src" / value)
    monkeypatch.setattr(adapters, "entry_points", lambda group: [Point()])
    assert adapters.export_extra(tmp_path / "extra") == ["xtra"]
    assert [p.name for p in (tmp_path / "extra").iterdir()] == ["xtra.json"]  # no official copy
    assert json.loads((tmp_path / "extra" / "xtra.json").read_text())["source"] == "XTRA"


def test_descriptors_declare_display_name_env_delivery_and_preserved_currency():
    registry = adapters.registry()
    assert all(d["display_name"] for d in registry.values())
    assert {n: registry[n]["display_name"] for n in ("bybit", "ibkr", "qmt")} == {"bybit": "Bybit", "ibkr": "IBKR", "qmt": "QMT"}
    assert {c["key"]: (c["delivery"], c["file_key"]) for c in registry["bybit"]["credential_schema"]} == {
        "BYBIT_API_KEY": ("env", None), "BYBIT_API_SECRET": ("env", None)}
    assert registry["qmt"]["preserved_history"]["currency"] == "CNY"
    missing = {k: v for k, v in registry["qmt"].items() if k != "display_name"}
    with pytest.raises(adapters.InvalidDescriptor):
        adapters.validate(missing)


def test_no_official_adapter_says_which_market_or_session_the_account_trades():
    """One broker account trades any market: calendar and due times are the strategy's own declaration in run_start."""
    for name in ("bybit", "ibkr", "qmt"):
        descriptor = adapters.describe(name)
        assert "calendar" not in descriptor and set(descriptor["run_state_policy"]) == {"mode", "timeout_s"}


def test_each_official_execution_adapter_declares_account_total_semantics():
    from importlib.resources import files

    catalog = json.loads(files("tradelearn_runtime").joinpath("official_adapters.json").read_text())
    descriptors = {d["distribution"]["package"]: d for d in adapters.registry().values()}
    for entry in catalog["adapters"]:
        if not entry["execution_factory"]:
            continue
        package = "nautilus_trader.adapters." + entry["package"]
        declarations = [mode for mode in (entry.get("account_total"),
                                          descriptors.get(package, {}).get("account_total")) if mode is not None]
        assert len(declarations) == 1, package
        descriptor = adapters.describe("ibkr")
        descriptor["account_total"] = declarations[0]
        adapters.validate(descriptor)
