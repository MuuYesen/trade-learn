import json
import sys
from dataclasses import replace
from types import SimpleNamespace
import pytest
from tests.test_segment_sender import source, settings, Queue, Receipts
from leafquant_monitor.logger import TradeLogger
from leafquant_monitor.sender import SegmentSender
from tests.windows_private_directory import make_private_test_directory


@pytest.fixture(autouse=True)
def _private_tmp_directory(tmp_path):
    make_private_test_directory(tmp_path)

class Recorder:
    """Records what the logger hands to the native recorder, decoded."""

    def __init__(self):
        self.records = []

    def status(self):
        return json.dumps({'run_id': 'run', 'accepted': len(self.records), 'durable': 0, 'error': None})

    def append(self, raw):
        self.records.append(json.loads(raw))
        return True

    def flush(self):
        return self.status()

    def close(self):
        return self.status()


def publication(path, *, sealed, sequence):
    import hashlib
    info = path.stat()
    anchor = json.loads(path.with_suffix('.native-time.json').read_text())
    value = dict(schema_version=2, path=path.name, owner_generation=path.name[:32],
                 inode=info.st_ino, published_length=info.st_size,
                 published_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                 publication_sequence=sequence, sealed=sealed, native_time_anchor=anchor)
    target = path.with_name(path.name + '.source.json')
    target.write_text(json.dumps(value)); target.chmod(0o600)


def test_live_prefix_sent_before_seal_and_empty_seal_update_captured(tmp_path):
    path = source(tmp_path)
    publication(path, sealed=False, sequence=1)
    q = Queue()
    receipts=Receipts(q)
    sender = SegmentSender(settings(tmp_path), q, 'queue', receipt_client=receipts)
    try:
        sender.send_once()
        assert [m.kind for m in q.messages] == ['source_chunk']
        with path.open('ab') as stream: stream.write(b'{"source":"TESTSRC","strategy_id":"strategy","account_id":"account","kind":"heartbeat","fields":{}}\n')
        publication(path, sealed=False, sequence=2)
        sender.send_once()
        assert [m.kind for m in q.messages] == ['source_chunk', 'source_chunk']
        publication(path, sealed=True, sequence=3)
        sender.send_once()
        assert [m.kind for m in q.messages][-1] == 'source_seal'
        sender.send_once()
        assert len(q.messages) == 3
        receipts.verified=True
        sender.outbox.db.execute('UPDATE receipt_retries SET next_attempt=0')
        sender.send_once()
        assert not path.exists()
        assert not path.with_name(path.name+'.source.json').exists()
        assert not path.with_suffix('.native-time.json').exists()
    finally: sender.close()


def test_logger_uses_bounded_archive_window_by_default(tmp_path, monkeypatch):
    arguments = {}
    def factory(*args, **kwargs):
        arguments.update(kwargs)
        return Recorder()
    monkeypatch.setitem(sys.modules, 'tradelearn._rust', SimpleNamespace(Recorder=factory))
    logger = TradeLogger(settings(tmp_path))
    assert arguments['archive_window_seconds'] == 300
    logger.close()
    with pytest.raises(ValueError): replace(settings(tmp_path), archive_window_seconds=0)

def test_bad_retired_sidecar_keeps_health_but_new_source_progresses(tmp_path):
    cls=SegmentSender
    path=source(tmp_path);publication(path,sealed=True,sequence=1)
    q=Queue(); receipts=Receipts(q)
    sender=cls(settings(tmp_path),q,'queue',receipt_client=receipts)
    try:
        sender.send_once()
        manifest=json.loads(next(m.payload for m in q.messages if m.kind=='source_seal'))
        seal=next(m for m in q.messages if m.kind=='source_seal')
        import hashlib
        proof=dict(binding_id='internal-test',schema_version=1,status='verified',manifest_sha256=hashlib.sha256(seal.payload).hexdigest(),**{k:manifest[k] for k in ('producer_id','generation','file_id','revision','length','sha256')})
        sender.recovery.preserve(path)
        sender.outbox.collect(path.stem,proof)
        side=path.with_name(path.name+'.source.json');side.write_text('bad')
        new=path.with_name('b'*32+'-00000000000000000000.log')
        new.write_bytes(b'fresh\n');new.with_suffix('.native-time.json').write_bytes(path.with_suffix('.native-time.json').read_bytes());new.with_suffix('.native-time.json').chmod(0o600)
        publication(new,sealed=False,sequence=1)
        sender.send_once()
        assert q.messages[-1].payload==b'fresh\n'
        assert sender.maintenance_error()=='source_sidecar_gc_failed'
        assert side.exists() and path.with_suffix('.native-time.json').exists()
    finally: sender.close()
