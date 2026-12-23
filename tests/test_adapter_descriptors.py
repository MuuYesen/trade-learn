"""Adapter descriptors: one schema, one reader (leafquant_monitor.adapters)."""
import copy
import json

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
    lambda d: d["run_state_policy"].update(open_grace_s=-1),    # minimum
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


def test_installed_adapters_are_discovered_through_the_entry_point_group(monkeypatch):
    extra = copy.deepcopy(adapters.describe("ibkr"))
    extra.update(name="extra", venue="EXTRA", source="EXTRA")

    class Point:
        name = "extra"

        @staticmethod
        def load():
            return extra
    monkeypatch.setattr(adapters, "entry_points", lambda group: [Point()] if group == adapters.GROUP else [])
    assert adapters.find_by_venue("EXTRA")["name"] == "extra"
    extra["name"] = "other"  # a descriptor that does not match its registration is refused
    with pytest.raises(adapters.InvalidDescriptor):
        adapters.registry()
    extra["name"] = "ibkr"
    with pytest.raises(adapters.InvalidDescriptor):  # a duplicate of an official name is refused
        monkeypatch.setattr(Point, "name", "ibkr")
        adapters.registry()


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
