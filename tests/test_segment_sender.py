import hashlib
import json
import sqlite3
import threading
from dataclasses import replace

import pytest
from leafquant_monitor.logger import MonitorSettings
from leafquant_monitor.sender import SegmentSender,BackgroundSender
from leafquant_monitor.sqs_transport import Envelope
from tests.windows_private_directory import make_private_test_directory


@pytest.fixture(autouse=True)
def _private_tmp_directory(tmp_path):
    make_private_test_directory(tmp_path)

class Queue:
    def __init__(self):self.messages=[];self.offline=False
    def send_message(self, timeout=None, **kw):
        if self.offline:raise OSError('offline')
        self.messages.append(Envelope.from_json(kw['MessageBody']))

def settings(path):return MonitorSettings('TESTSRC','strategy','account',str(path),receipt_origin='https://receipts.example.org',archive_binding_id='internal-test')
def source(path):
    folder=path/'segments';folder.mkdir()
    p=folder/('a'*32+'-00000000000000000000.log')
    p.write_bytes(b'{"source":"TESTSRC","strategy_id":"strategy","account_id":"account","kind":"heartbeat","fields":{}}\n')
    p.with_suffix('.native-time.json').write_text(json.dumps(dict(schema_version=1,start_ts_ns=1760000000000000000,end_ts_ns=None,source_schema='native-log-file.v1')));p.with_suffix('.native-time.json').chmod(0o600)
    return p
class Receipts:
    def __init__(self,queue):self.queue=queue;self.verified=False
    def fetch(self,**kw):
        if not self.verified:return None
        seal=next(x for x in self.queue.messages if x.event_id==kw['seal_event_id']);m=json.loads(seal.payload)
        return dict(binding_id='internal-test',schema_version=1,status='verified',manifest_sha256=hashlib.sha256(seal.payload).hexdigest(),**{k:m[k] for k in ('producer_id','generation','file_id','revision','length','sha256')})

def test_only_v2_writer_unknown_ack_retries_and_proof_controls_gc(tmp_path):
    path=source(tmp_path);q=Queue();r=Receipts(q)
    sender=SegmentSender(settings(tmp_path),q,'queue',receipt_client=r)
    q.offline=True
    with pytest.raises(OSError):sender.send_once()
    assert path.exists();q.offline=False
    original=q.send_message
    def unknown(**kw):original(**kw);raise TimeoutError()
    q.send_message=unknown
    with pytest.raises(TimeoutError):sender.send_once()
    q.send_message=original;sender.send_once()
    assert q.messages[0].event_id==q.messages[1].event_id
    assert {x.kind for x in q.messages}=={'source_chunk','source_seal'} and path.exists()
    r.verified=True;sender.outbox.db.execute('UPDATE receipt_retries SET next_attempt=0');sender.send_once();assert not path.exists();sender.close()

def test_legacy_cursor_is_read_once_prefix_archive_only_and_eof_still_seals(tmp_path):
    p=source(tmp_path);folder=tmp_path/'sender';folder.mkdir();db=sqlite3.connect(folder/'outbox.sqlite')
    db.execute('CREATE TABLE cursors(path TEXT PRIMARY KEY,file_id TEXT,offset INTEGER)')
    db.execute('INSERT INTO cursors VALUES(?,?,?)',(str(p.resolve()),p.stem,p.stat().st_size))
    db.execute('CREATE TABLE sealed(segment TEXT PRIMARY KEY,digest TEXT,size INTEGER)')
    db.execute('INSERT INTO sealed VALUES(?,?,?)',(p.name,hashlib.sha256(p.read_bytes()).hexdigest(),p.stat().st_size));db.commit();db.close()
    q=Queue();sender=SegmentSender(settings(tmp_path),q,'queue',receipt_client=Receipts(q));sender.send_once()
    assert q.messages[0].source_file['purpose']=='archive_only' and q.messages[-1].kind=='source_seal'
    sender.send_once();assert len(q.messages)==2;sender.close()

def test_proof_gc_keeps_original_when_checkpoint_fails(tmp_path,monkeypatch):
    p=source(tmp_path);q=Queue();r=Receipts(q);r.verified=True
    sender=SegmentSender(settings(tmp_path),q,'queue',receipt_client=r)
    def fail(path):raise OSError('checkpoint unavailable')
    monkeypatch.setattr(sender.recovery,'preserve',fail)
    with pytest.raises(OSError):sender.send_once()
    assert p.exists();sender.close()

def test_missing_fixed_receipt_origin_rejected(tmp_path):
    source(tmp_path)
    with pytest.raises(ValueError):SegmentSender(replace(settings(tmp_path),receipt_origin=None),Queue(),'queue')

def test_background_factory_only_runs_on_worker_thread(tmp_path,monkeypatch):
    # This is a worker-thread test, never an external receipt-service test.
    from leafquant_monitor.sender import ArchiveReceiptClient
    monkeypatch.setattr(ArchiveReceiptClient,'fetch',lambda *a,**k:None)
    source(tmp_path);caller=threading.get_ident();q=Queue();sent=threading.Event();threads=[]
    original=q.send_message
    def send(**kw):assert threading.get_ident()!=caller;original(**kw);sent.set()
    q.send_message=send
    def factory():threads.append(threading.get_ident());return q
    bg=BackgroundSender(settings(tmp_path),factory,'queue',interval=.01);bg.start();assert sent.wait(5);bg.close()
    assert threads[0]!=caller

def test_legacy_binding_cannot_be_reassigned_during_migration(tmp_path):
    source(tmp_path);folder=tmp_path/'sender';folder.mkdir();db=sqlite3.connect(folder/'outbox.sqlite')
    db.execute('CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT NOT NULL)')
    db.execute('INSERT INTO metadata VALUES(?,?)',('connector_binding',json.dumps(['OTHER','strategy','account','queue'])));db.commit();db.close()
    with pytest.raises(ValueError):SegmentSender(settings(tmp_path),Queue(),'queue',receipt_client=Receipts(Queue()))

def test_legacy_seal_fingerprint_must_match_before_cursor_migration(tmp_path):
    p=source(tmp_path);folder=tmp_path/'sender';folder.mkdir();db=sqlite3.connect(folder/'outbox.sqlite')
    db.executescript('CREATE TABLE cursors(path TEXT PRIMARY KEY,file_id TEXT,offset INTEGER);CREATE TABLE sealed(segment TEXT PRIMARY KEY,digest TEXT,size INTEGER);')
    db.execute('INSERT INTO cursors VALUES(?,?,?)',(str(p.resolve()),p.stem,p.stat().st_size))
    db.execute('INSERT INTO sealed VALUES(?,?,?)',(p.name,'0'*64,p.stat().st_size));db.commit();db.close()
    q=Queue();s=SegmentSender(settings(tmp_path),q,'queue',receipt_client=Receipts(q))
    s.send_once()  # the bad segment is isolated and reported, never silently skipped or deleted
    assert s.maintenance_error()=='segment_capture_failed'
    assert p.exists() and q.messages==[];s.close()

def test_gc_unlink_ack_unknown_finishes_without_needing_deleted_raw(tmp_path,monkeypatch):
    p=source(tmp_path);q=Queue();r=Receipts(q);r.verified=True;s=SegmentSender(settings(tmp_path),q,'queue',receipt_client=r)
    finish=s.outbox._finish_gc
    def after_unlink(path,file_id,unlink=False):
        if unlink:path.unlink()
        raise OSError('directory sync ACK unknown after unlink')
    monkeypatch.setattr(s.outbox,'_finish_gc',after_unlink)
    with pytest.raises(OSError):s.send_once()
    assert not p.exists()
    monkeypatch.setattr(s.outbox,'_finish_gc',finish);s.outbox.db.execute('UPDATE receipt_retries SET next_attempt=0')
    s.send_once();assert s.outbox.db.execute('SELECT verified FROM source_files').fetchone()[0]==2;s.close()

def test_crash_tail_full_proof_allows_gc_but_not_recovery_fact(tmp_path):
    p=source(tmp_path)
    with p.open('ab') as f:f.write(b'{"uncommitted":"\xce')
    q=Queue();r=Receipts(q);r.verified=True;s=SegmentSender(settings(tmp_path),q,'queue',receipt_client=r)
    s.send_once();assert not p.exists()
    chunks=[e for e in q.messages if e.kind=='source_chunk'];assert chunks[-1].source_file['purpose']=='archive_only'
    assert list(s.recovery.records())==[];s.close()

def test_missing_native_anchor_never_guesses_from_payload_or_mtime(tmp_path):
    p=source(tmp_path);p.with_suffix('.native-time.json').unlink();q=Queue();s=SegmentSender(settings(tmp_path),q,'queue')
    s.send_once()  # no anchor is guessed: the segment stays untouched and the failure is reported
    assert s._bad_segments=={p.name:'ValueError'} and s.maintenance_error()=='segment_capture_failed'
    assert p.exists() and not q.messages;s.close()
