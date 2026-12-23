import hashlib
import json
import sqlite3
from types import SimpleNamespace

import pytest

from leafquant_monitor.publications import retire_source_sidecars, source_publication
from leafquant_monitor.source_file_sender import SourceFileSender, canonical
from leafquant_monitor.sqs_transport import Envelope
from tests.windows_private_directory import make_private_test_directory


ANCHOR = {
    'schema_version': 1,
    'start_ts_ns': 1760000000000000000,
    'end_ts_ns': None,
    'source_schema': 'native-log-file.v1',
}


class Queue:
    def __init__(self):
        self.items = []

    def send_message(self, **kwargs):
        self.items.append(Envelope.from_json(kwargs['MessageBody']))


def _write_v2_source(folder, stem, content, *, sealed=True, seq=1):
    path = folder / f'{stem}.log'
    path.write_bytes(content)
    path.chmod(0o600)
    info = path.stat()
    digest = hashlib.sha256(content).hexdigest()
    clock = path.with_suffix('.native-time.json')
    clock.write_text(json.dumps(ANCHOR))
    clock.chmod(0o600)
    pub = {
        'schema_version': 2,
        'path': path.name,
        'owner_generation': stem[:32],
        'inode': info.st_ino,
        'published_length': len(content),
        'published_sha256': digest,
        'publication_sequence': seq,
        'sealed': sealed,
        'native_time_anchor': ANCHOR,
    }
    side = path.with_name(path.name + '.source.json')
    side.write_text(json.dumps(pub))
    side.chmod(0o600)
    return path, side, clock, info, digest


@pytest.mark.parametrize('legacy_sidecar', ['none', 'proved', 'wrong_sequence', 'unexpected_digest'])
def test_source_file_sender_migrates_legacy_device_and_survives_st_dev_change(
    tmp_path, monkeypatch, legacy_sidecar
):
    make_private_test_directory(tmp_path)
    folder = tmp_path / 'segments'
    folder.mkdir()
    stem = 'a' * 32 + '-00000000000000000000'
    payload = b'{"kind":"heartbeat"}\n'
    path, side, clock, info, digest = _write_v2_source(folder, stem, payload, sealed=True, seq=2)

    # Seed a legacy outbox.sqlite containing the old `device` column and `device` key in source_publications.
    db_path = tmp_path / 'outbox.sqlite'
    q = Queue()
    sender = SourceFileSender(
        db_path, q, 'https://test.fifo', 'TESTSRC', 'strategy', 'account',
        'public-jsonl-v1', archive_binding_id='internal-test',
    )
    sender.close()

    conn = sqlite3.connect(db_path)
    conn.execute('DROP TABLE source_files')
    conn.execute('''
        CREATE TABLE source_files(
            producer TEXT NOT NULL, file_id TEXT NOT NULL, path TEXT NOT NULL,
            device INTEGER NOT NULL, inode INTEGER NOT NULL, business_start INTEGER NOT NULL,
            offset INTEGER NOT NULL, prefix_sha TEXT NOT NULL, manifest TEXT, capability BLOB,
            seal_event_id TEXT, verified INTEGER NOT NULL DEFAULT 0, receipt TEXT,
            PRIMARY KEY(producer, file_id)
        )
    ''')
    conn.execute(
        'INSERT INTO source_files(producer,file_id,path,device,inode,business_start,offset,prefix_sha) VALUES(?,?,?,?,?,?,?,?)',
        ('public-jsonl-v1', stem, str(path.absolute()), 2096, info.st_ino, 0, 0, hashlib.sha256(b'').hexdigest()),
    )
    legacy_pub = {
        'device': 2096,
        'inode': info.st_ino,
        'owner_generation': stem[:32],
        'publication_sequence': 1,
        'published_length': len(payload),
        'sealed': False,
    }
    conn.execute(
        'INSERT INTO source_publications VALUES(?,?,?)',
        ('public-jsonl-v1', stem, canonical(legacy_pub)),
    )
    conn.execute(
        'INSERT INTO source_time_anchors VALUES(?,?,?)',
        ('public-jsonl-v1', stem, canonical(ANCHOR)),
    )
    conn.commit()
    conn.close()

    # Simulate Docker Desktop restart changing st_dev (2096 -> 2112).
    import leafquant_monitor.publications as pub_mod
    import leafquant_monitor.source_file_sender as sfs_mod

    class _ShiftedStat:
        def __init__(self, inner):
            self._inner = inner
            self.st_dev = 2112

        def __getattr__(self, name):
            return getattr(self._inner, name)

    shifted_stat = _ShiftedStat

    orig_path_stat = sfs_mod.path_stat
    orig_file_stat = sfs_mod.file_stat
    orig_verify = pub_mod.verify_private_fd
    orig_os_stat = pub_mod.os.stat
    monkeypatch.setattr(sfs_mod, 'path_stat', lambda p: shifted_stat(orig_path_stat(p)))
    monkeypatch.setattr(sfs_mod, 'file_stat', lambda fd: shifted_stat(orig_file_stat(fd)))
    monkeypatch.setattr(pub_mod, 'path_stat', lambda p: shifted_stat(orig_path_stat(p)))
    monkeypatch.setattr(pub_mod, 'file_stat', lambda fd: shifted_stat(orig_file_stat(fd)))
    monkeypatch.setattr(pub_mod, 'verify_private_fd', lambda fd: shifted_stat(orig_verify(fd)))
    monkeypatch.setattr(pub_mod.os, 'stat', lambda p, *a, **kw: shifted_stat(orig_os_stat(p, *a, **kw)) if kw.get('dir_fd') is not None else orig_os_stat(p, *a, **kw))

    migrated = SourceFileSender(
        db_path, q, 'https://test.fifo', 'TESTSRC', 'strategy', 'account',
        'public-jsonl-v1', archive_binding_id='internal-test',
    )
    try:
        cols = [row[1] for row in migrated.db.execute('PRAGMA table_info(source_files)')]
        assert 'device' not in cols
        pub = source_publication(path, ANCHOR)
        assert pub is not None and 'device' not in pub
        migrated.capture(path, stem, native_time_anchor=ANCHOR, sealed=True, publication=pub)
        migrated.send_once()
        seal = next(
            x for x in q.items
            if x.kind == 'source_seal' and x.source_file is None and json.loads(x.payload)['file_id'] == stem
        )
        m = json.loads(seal.payload)
        proof = {
            'binding_id': 'internal-test',
            'schema_version': 1,
            'status': 'verified',
            'manifest_sha256': hashlib.sha256(seal.payload).hexdigest(),
            **{k: m[k] for k in ('producer_id', 'generation', 'file_id', 'revision', 'length', 'sha256')},
        }
        migrated.collect(stem, proof)
        assert not path.exists()
        if legacy_sidecar != 'none':
            # The database can have migrated after the raw file was collected,
            # leaving a v1 publication document beside an already proved v2 row.
            document = json.loads(side.read_text())
            document.update(schema_version=1, device=2096)
            if legacy_sidecar != 'unexpected_digest':
                del document['published_sha256']
            if legacy_sidecar == 'wrong_sequence':
                document['publication_sequence'] += 1
            side.write_text(json.dumps(document))

        if legacy_sidecar in ('wrong_sequence', 'unexpected_digest'):
            assert retire_source_sidecars(migrated, folder) == {'removed': 0, 'error': True, 'scanned': 1}
            assert side.exists() and clock.exists()
        else:
            assert retire_source_sidecars(migrated, folder) == {'removed': 1, 'error': False, 'scanned': 1}
            assert not side.exists() and not clock.exists()
            assert retire_source_sidecars(migrated, folder) == {'removed': 0, 'error': False, 'scanned': 1}
    finally:
        migrated.close()


def test_tampered_bytes_or_replaced_inode_is_rejected(tmp_path):
    make_private_test_directory(tmp_path)
    folder = tmp_path / 'segments'
    folder.mkdir()
    stem = 'b' * 32 + '-00000000000000000000'
    payload = b'{"kind":"heartbeat"}\n'
    path, side, _, _, _ = _write_v2_source(folder, stem, payload, sealed=True, seq=1)

    # 1. Same inode, same length, modified byte -> source_publication must reject.
    path.write_bytes(b'{"kind":"tampered!"}\n')
    path.chmod(0o600)
    with pytest.raises(ValueError, match='source differs'):
        source_publication(path, ANCHOR)

    # 2. Restore original bytes, then replace file with a different inode -> must reject.
    backup = tmp_path / 'copy.log'
    backup.write_bytes(payload)
    backup.chmod(0o600)
    path.unlink()
    backup.rename(path)
    with pytest.raises(ValueError, match='source differs'):
        source_publication(path, ANCHOR)

    # 3. Restore matching inode in sidecar, but tamper with published_sha256 -> must reject.
    doc = json.loads(side.read_text())
    doc['inode'] = path.stat().st_ino
    doc['published_sha256'] = '0' * 64
    side.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match='source differs'):
        source_publication(path, ANCHOR)


def test_outbox_creates_unverified_partial_indexes(tmp_path):
    make_private_test_directory(tmp_path)
    sender = SourceFileSender(
        tmp_path / 'outbox.sqlite',
        object(),
        'queue',
        'PUBLIC',
        'strategy',
        'account',
        'public-jsonl-v1',
        archive_binding_id='public-test',
        mode='log',
    )
    try:
        plan = ' '.join(
            row[3]
            for row in sender.db.execute(
                'EXPLAIN QUERY PLAN SELECT file_id,path,manifest,verified FROM source_files '
                'WHERE producer=? AND verified!=2 AND manifest IS NOT NULL',
                ('public-jsonl-v1',),
            ).fetchall()
        )
        assert 'source_files_unverified' in plan
    finally:
        sender.close()
