import hashlib
import json
import os
from pathlib import Path
import pytest
from leafquant_monitor.publications import retire_source_sidecars
from leafquant_monitor.source_file_sender import SourceFileSender
from leafquant_monitor.sqs_transport import Envelope
from tests.windows_private_directory import make_private_test_directory

ANCHOR={'schema_version':1,'start_ts_ns':1760000000000000000,'end_ts_ns':None,'source_schema':'native-log-file.v1'}
class Queue:
    def __init__(self): self.items=[]
    def send_message(self,**kw): self.items.append(Envelope.from_json(kw['MessageBody']))

@pytest.fixture
def outbox(tmp_path):
    make_private_test_directory(tmp_path)
    folder=tmp_path/'segments';folder.mkdir();q=Queue()
    sender=SourceFileSender(tmp_path/'outbox.sqlite',q,'https://test.fifo','TESTSRC','strategy','account','public-jsonl-v1',archive_binding_id='internal-test')
    yield sender,folder,q
    sender.close()

def proved(outbox, letter):
    s,folder,q=outbox;stem=letter*32+'-00000000000000000000';path=folder/(stem+'.log')
    path.write_bytes(b'{"ok":true}\n');path.chmod(0o600);info=path.stat()
    clock=path.with_suffix('.native-time.json');clock.write_text(json.dumps(ANCHOR));clock.chmod(0o600)
    pub={'schema_version':2,'path':path.name,'owner_generation':letter*32,'inode':info.st_ino,'published_length':info.st_size,'published_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'publication_sequence':1,'sealed':True,'native_time_anchor':ANCHOR}
    side=path.with_name(path.name+'.source.json');side.write_text(json.dumps(pub));side.chmod(0o600)
    capture={k:pub[k] for k in ('inode','published_length','published_sha256','publication_sequence','sealed','owner_generation')}
    s.capture(path,stem,native_time_anchor=ANCHOR,sealed=True,publication=capture);s.send_once()
    seal=next(x for x in q.items if x.kind=='source_seal' and x.source_file is None and json.loads(x.payload)['file_id']==stem)
    m=json.loads(seal.payload);proof={'binding_id':'internal-test','schema_version':1,'status':'verified','manifest_sha256':hashlib.sha256(seal.payload).hexdigest(),**{k:m[k] for k in ('producer_id','generation','file_id','revision','length','sha256')}}
    s.collect(stem,proof)
    assert not path.exists() and s.verified_proof(stem)==proof
    return stem,clock,side

def test_bad_entry_isolated_and_cursor_advances_to_later_proved_file(outbox):
    s,folder,_=outbox;_,bad_clock,bad_side=proved(outbox,'a');_,clock,side=proved(outbox,'b');bad_side.write_text('bad')
    result=retire_source_sidecars(s,folder,scan=1)
    assert result=={'removed':0,'error':True,'scanned':1}
    result=retire_source_sidecars(s,folder,scan=1)
    assert result=={'removed':1,'error':False,'scanned':1}
    assert bad_clock.exists() and bad_side.exists() and not clock.exists() and not side.exists()

@pytest.mark.skipif(os.name=='nt',reason='asserts the POSIX dir_fd retirement path (os.unlink/os.stat dir_fd); Windows uses move_write_through, covered by test_windows_delivery')
def test_partial_retirement_is_idempotent_after_unlink_failure(outbox,monkeypatch):
    s,folder,_=outbox;_,clock,side=proved(outbox,'c');unlink=os.unlink;calls=[]
    def interrupted(name,*args,**kwargs):
        calls.append(name)
        if len(calls)==2:raise OSError('synthetic interruption')
        return unlink(name,*args,**kwargs)
    monkeypatch.setattr(os,'unlink',interrupted)
    assert retire_source_sidecars(s,folder)=={'removed':0,'error':True,'scanned':1}
    monkeypatch.setattr(os,'unlink',unlink)
    assert side.exists()!=clock.exists()
    assert retire_source_sidecars(s,folder)=={'removed':1,'error':False,'scanned':1}
    assert not side.exists() and not clock.exists()

@pytest.mark.parametrize('damage',['publication','clock','symlink','proof'])
def test_invalid_evidence_or_sidecar_is_retained(outbox,tmp_path,damage):
    s,folder,_=outbox;stem,clock,side=proved(outbox,'d')
    if damage=='publication':
        doc=json.loads(side.read_text());doc['inode']+=1;side.write_text(json.dumps(doc))
    elif damage=='clock':
        clock.write_text(json.dumps({**ANCHOR,'start_ts_ns':ANCHOR['start_ts_ns']+1}))
    elif damage=='symlink':
        target=tmp_path/'target';target.write_text(side.read_text());side.unlink();side.symlink_to(target)
    else:s.db.execute('UPDATE source_files SET receipt=? WHERE producer=? AND file_id=?',('{}',s.producer_id,stem))
    assert retire_source_sidecars(s,folder)=={'removed':0,'error':True,'scanned':1}
    assert os.path.lexists(side) and os.path.lexists(clock)

def test_unverified_or_reappearing_source_is_never_retired(outbox):
    s,folder,_=outbox;stem,clock,side=proved(outbox,'e')
    s.db.execute('UPDATE source_files SET verified=0 WHERE producer=? AND file_id=?',(s.producer_id,stem))
    assert retire_source_sidecars(s,folder)=={'removed':0,'error':False,'scanned':1}
    s.db.execute('UPDATE source_files SET verified=2 WHERE producer=? AND file_id=?',(s.producer_id,stem))
    source=folder/(stem+'.log');source.write_bytes(b'reappeared')
    assert retire_source_sidecars(s,folder)=={'removed':0,'error':False,'scanned':1}
    assert clock.exists() and side.exists() and source.exists()

@pytest.mark.skipif(os.name=='nt',reason='asserts the POSIX dir_fd retirement path (os.unlink/os.stat dir_fd); Windows uses move_write_through, covered by test_windows_delivery')
def test_sidecar_changed_before_unlink_is_retained(outbox,monkeypatch):
    s,folder,_=outbox;_,clock,side=proved(outbox,'f');original=os.stat;changed=False
    def stat_changed(path,*args,**kwargs):
        nonlocal changed
        if kwargs.get('dir_fd') is not None and str(path).endswith('.source.json') and not changed:
            changed=True;side.write_text(side.read_text()+' ')
        return original(path,*args,**kwargs)
    monkeypatch.setattr(os,'stat',stat_changed)
    assert retire_source_sidecars(s,folder)=={'removed':0,'error':True,'scanned':1}
    assert clock.exists() and side.exists()
