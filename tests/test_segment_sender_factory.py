"""Trusted runtime injection never moves credential/network work onto callbacks."""
import json
import threading
from dataclasses import replace
import pytest
from leafquant_monitor.logger import MonitorSettings,TradeLogger
from leafquant_monitor.sender import BackgroundSender
from tests.test_segment_sender import source,Queue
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


def settings(tmp_path):
    return MonitorSettings('TESTSRC','business-001','123456',str(tmp_path),account_source='framework',sender_config='/state/sender.json',receipt_origin='https://receipts.example.org',archive_binding_id='internal-test')

def test_injected_sender_provider_is_background_and_logging_does_not_wait(tmp_path,monkeypatch):
    import leafquant_monitor.sender as module
    entered=threading.Event();release=threading.Event();threads=[]
    def provider():
        threads.append(threading.get_ident());entered.set();release.wait(2)
        raise OSError('synthetic SSM unavailable')
    monkeypatch.setattr(module,'client_from_config',lambda p:pytest.fail('injected runtime must not read credential file'))
    def factory(config,*,flush):
        return BackgroundSender(config,client_factory=provider,queue_url='https://queue/fixed.fifo',interval=.01,flush=flush)
    rec=Recorder();log=TradeLogger(settings(tmp_path),recorder=rec,sender_factory=factory)
    try:
        assert entered.wait(1) and threads[0]!=threading.get_ident()
        log.record('heartbeat',{'state':'running'})
        assert rec.records[-1]['kind']=='heartbeat' and not release.is_set()
    finally:release.set();log.close();log.finish_delivery()
    assert rec.records and log.sender.health()['error']=='OSError'

def test_official_native_strategy_constructor_forwards_only_trusted_factory(tmp_path):
    pytest.importorskip('nautilus_trader')
    from nautilus_trader.trading import StrategyConfig
    from nautilus_trader.model import StrategyId
    from leafquant_monitor.strategy import TradeLogStrategy
    calls=[]
    class Sender:
        stop=threading.Event()
        def start(self):calls.append('started')
        def close(self,timeout=30):calls.append('closed')
    def factory(config,*,flush):
        assert config==settings(tmp_path) and callable(flush);calls.append('factory');return Sender()
    s=TradeLogStrategy(StrategyConfig(strategy_id=StrategyId('business-001')),
                       monitor=settings(tmp_path),recorder=Recorder(),sender_factory=factory)
    s.logger.close();assert s.logger.sender.stop.is_set();s.logger.finish_delivery();assert calls==['factory','started','closed']

def test_factory_does_not_enable_unconfigured_sender(tmp_path):
    with pytest.raises(ValueError):
        TradeLogger(replace(settings(tmp_path),sender_config=None),recorder=Recorder(),sender_factory=lambda *a:None)


def test_stop_while_provider_waits_still_constructs_and_drains(tmp_path,monkeypatch):
    import leafquant_monitor.sender as module
    entered=threading.Event();release=threading.Event();constructed=[]
    def provider():entered.set();release.wait(2);return object()
    class Segment:
        def __init__(self,*a):constructed.append(a)
        def send_once(self,deadline=None,stop=None):return 0
        def maintenance_error(self):return None
        def close(self):pass
    monkeypatch.setattr(module,'SegmentSender',Segment)
    sender=BackgroundSender(settings(tmp_path),client_factory=provider,queue_url='fixed',interval=.01)
    sender.start();assert entered.wait(1);sender.stop.set();release.set();sender.close()
    assert constructed


def test_factory_error_reopens_same_outbox_and_retries_same_event(tmp_path,monkeypatch):
    import leafquant_monitor.sender as module
    calls=[];closed=[];complete=threading.Event();attempts=[]
    class Segment:
        def __init__(self,cfg,client,url):
            assert cfg.state_dir==str(tmp_path) and url=='fixed';self.client=client
        def send_once(self,deadline=None,stop=None):
            attempts.append('immutable-event-1')
            if self.client==1:raise TimeoutError('unknown acknowledgement')
            complete.set();return 1
        def maintenance_error(self):return None
        def close(self):closed.append(self.client)
    def provider():calls.append(len(calls)+1);return calls[-1]
    monkeypatch.setattr(module,'SegmentSender',Segment)
    sender=BackgroundSender(settings(tmp_path),client_factory=provider,queue_url='fixed',interval=.01)
    sender.start()
    try:assert complete.wait(.5)
    finally:sender.close()
    assert calls[:2]==[1,2] and attempts[:2]==['immutable-event-1']*2 and closed[:2]==[1,2]


def test_real_outbox_unknown_ack_reloads_provider_without_changing_event(tmp_path,monkeypatch):
    from leafquant_monitor.sender import ArchiveReceiptClient
    monkeypatch.setattr(ArchiveReceiptClient,'fetch',lambda *a,**k:None)
    path=source(tmp_path);queue=Queue();attempts=[];done=threading.Event();providers=[]
    original=queue.send_message
    def send(**kw):
        original(**kw);attempts.append(kw['MessageBody'])
        if len(attempts)==1:raise TimeoutError('ACK lost')
        done.set()
    queue.send_message=send
    def provider():providers.append(1);return queue
    sender=BackgroundSender(settings(tmp_path),client_factory=provider,queue_url='fixed',interval=.01)
    sender.start()
    try:assert done.wait(1)
    finally:sender.close()
    assert len(providers)==2 and attempts[0]==attempts[1] and path.exists()
