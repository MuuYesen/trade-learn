import hashlib
from types import SimpleNamespace

import pytest

from leafquant_monitor.source_file_sender import SourceFileSender, source_identity_matches
from tests.windows_private_directory import make_private_test_directory


def test_only_window_sources_ignore_remounted_device():
    remounted = SimpleNamespace(st_dev=2112, st_ino=65177)
    replacement = SimpleNamespace(st_dev=2112, st_ino=65178)
    assert source_identity_matches(remounted, 0, 65177, True)
    assert not source_identity_matches(remounted, 2096, 65177, False)
    assert not source_identity_matches(replacement, 0, 65177, True)


def test_window_capture_rejects_same_inode_same_length_change(tmp_path):
    make_private_test_directory(tmp_path)
    source = tmp_path / "window.log"
    body = b'{"n":1}\n'
    source.write_bytes(body)
    source.chmod(0o600)
    anchor = dict(schema_version=1, start_ts_ns=1, end_ts_ns=None, source_schema="native-log-file.v1")
    publication = dict(
        inode=source.stat().st_ino,
        sha256=hashlib.sha256(body).hexdigest(),
        published_length=len(body),
        publication_sequence=1,
        sealed=True,
        owner_generation="test-generation",
    )
    sender = SourceFileSender(
        tmp_path / "outbox.sqlite", None, "https://test.fifo", "IBKR",
        "targets", "paper", "sdk", archive_binding_id="test",
    )
    try:
        source.write_bytes(body.replace(b"1", b"2"))
        with pytest.raises(ValueError, match="publication digest"):
            sender.capture(source, "window", native_time_anchor=anchor, sealed=True, publication=publication)
        assert sender.db.execute("SELECT count(*) FROM source_pending").fetchone() == (0,)
        source.write_bytes(body)
        sender.capture(source, "window", native_time_anchor=anchor, sealed=True, publication=publication)
        assert sender.db.execute("SELECT portable, device FROM source_files").fetchone() == (1, 0)
    finally:
        sender.close()
