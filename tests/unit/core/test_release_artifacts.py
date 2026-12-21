"""Release metadata cleanup preserves native bytes and verifies wheel RECORD."""

import base64
import csv
import hashlib
import io
import json
from zipfile import ZipFile

import pytest


def test_wheel_finalizer_normalizes_sbom_paths_only_and_rebuilds_record(tmp_path):
    from scripts.finalize_wheel import finalize

    name = "trade_learn-0.2.9-cp312-cp312-macosx_11_0_arm64.whl"
    source = tmp_path / name
    destination = tmp_path / "final" / name
    native = b"native bytes must stay exact"
    prefix = "trade_learn-0.2.9.dist-info"
    sbom = {
        "components": [
            {
                "bom-ref": "path+file:///private/builder/native#crate@1",
                "licenses": ["Apache-2.0"],
                "url": "https://github.com/public/repo",
            }
        ]
    }
    with ZipFile(source, "w") as wheel:
        wheel.writestr("tradelearn/_rust.cpython-312-darwin.so", native)
        wheel.writestr(prefix + "/sboms/native.cyclonedx.json", json.dumps(sbom))
        wheel.writestr(prefix + "/WHEEL", "Tag: cp312-cp312-macosx_11_0_arm64\n")
        wheel.writestr(prefix + "/RECORD", "")
    finalize(source, destination)
    with ZipFile(destination) as wheel:
        assert wheel.read("tradelearn/_rust.cpython-312-darwin.so") == native
        parsed = json.loads(wheel.read(prefix + "/sboms/native.cyclonedx.json"))
        assert "/private/builder" not in repr(parsed)
        assert parsed["components"][0]["licenses"] == ["Apache-2.0"]
        assert parsed["components"][0]["url"] == "https://github.com/public/repo"
        for path, digest, size in csv.reader(io.StringIO(wheel.read(prefix + "/RECORD").decode())):
            if path.endswith("/RECORD"):
                assert digest == size == ""
            else:
                body = wheel.read(path)
                expected = (
                    base64.urlsafe_b64encode(hashlib.sha256(body).digest()).rstrip(b"=").decode()
                )
                assert digest == "sha256=" + expected and int(size) == len(body)
    with pytest.raises(ValueError, match="name"):
        finalize(source, tmp_path / "wrong-tag.whl")


def test_wheel_finalizer_with_an_epoch_is_reproducible_across_builds(tmp_path):
    """Two builds of the same sources differ only in the SBOM's random serial number and build
    time and in the ZIP
    member timestamps; with SOURCE_DATE_EPOCH the finalized wheels are byte-identical."""
    from zipfile import ZipInfo

    from scripts.finalize_wheel import finalize

    name = "tl_store-0.2.1-cp313-cp313-manylinux_2_34_x86_64.whl"
    prefix = "tl_store-0.2.1.dist-info"

    def build(directory, serial, stamp, clock):
        directory.mkdir()
        source = directory / name
        sbom = {
            "serialNumber": serial,
            "metadata": {"timestamp": stamp},
            "components": [{"name": "crate"}],
        }
        with ZipFile(source, "w") as wheel:
            for member, body in (
                ("tl_store/_native.so", b"same native bytes"),
                (prefix + "/sboms/native.cyclonedx.json", json.dumps(sbom)),
                (prefix + "/WHEEL", "Tag: cp313-cp313-manylinux_2_34_x86_64\n"),
                (prefix + "/RECORD", ""),
            ):
                info = ZipInfo(member, date_time=clock)
                wheel.writestr(info, body)
        final = directory / "final" / name
        finalize(source, final, source_date_epoch=1_797_000_000)
        return final

    first = build(
        tmp_path / "a", "urn:uuid:1111", "2026-12-20T05:33:22.3Z", (2026, 12, 20, 5, 33, 22)
    )
    second = build(
        tmp_path / "b", "urn:uuid:2222", "2026-12-20T06:31:32.0Z", (2026, 12, 20, 6, 31, 32)
    )
    assert first.read_bytes() == second.read_bytes()
    with ZipFile(first) as wheel:
        sbom = json.loads(wheel.read(prefix + "/sboms/native.cyclonedx.json"))
        assert sbom["serialNumber"].startswith("urn:uuid:") and sbom["metadata"][
            "timestamp"
        ].endswith("Z")
        assert {info.date_time for info in wheel.infolist()} == {(2026, 12, 11, 14, 40, 0)}


def test_release_flags_remap_paths_and_preserve_existing_compiler_flags(tmp_path):
    from scripts.build_release import build_environment

    env = build_environment(tmp_path, {"RUSTFLAGS": "-C debuginfo=1"})
    flags = env["CARGO_ENCODED_RUSTFLAGS"].split("\x1f")
    assert flags[:2] == ["-C", "debuginfo=1"]
    assert f"--remap-path-prefix={tmp_path.resolve()}=/source/tradelearn" in flags


def test_wheel_finalizer_extend_hook_adds_members_into_record_and_report(tmp_path):
    """A sibling package (tl-store's corresponding-source kit) reuses this finalizer instead of a second copy."""
    from scripts.finalize_wheel import finalize

    name = "tl_store-0.2.2-cp313-cp313-manylinux_2_34_x86_64.whl"
    source = tmp_path / name
    prefix = "tl_store-0.2.2.dist-info"
    with ZipFile(source, "w") as wheel:
        wheel.writestr("tl_store/_native.so", b"native")
        wheel.writestr(prefix + "/WHEEL", "Tag: cp313-cp313-manylinux_2_34_x86_64\n")
        wheel.writestr(prefix + "/RECORD", "")

    def extend(members, dist_info):
        assert dist_info == prefix and "tl_store/_native.so" in members
        return {dist_info + "/corresponding-source/KIT": b"kit"}, {"recipient_source": {"files": 1}}

    out = finalize(source, tmp_path / "final" / name, source_date_epoch=1_797_000_000, extend=extend)
    assert out["recipient_source"] == {"files": 1}
    with ZipFile(tmp_path / "final" / name) as wheel:
        assert wheel.read(prefix + "/corresponding-source/KIT") == b"kit"
        record = wheel.read(prefix + "/RECORD").decode()
        assert prefix + "/corresponding-source/KIT," in record
