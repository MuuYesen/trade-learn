"""Same-owner safe rejection diagnostics; no native mutation, network or identities."""
import json,tempfile,unittest
from types import SimpleNamespace
from leafquant_monitor.logger import MonitorSettings,TradeLogger
from tests.windows_private_directory import make_private_test_directory
class Recorder:
 def __init__(self,error=None,closed=False,accept=False):self.error=error;self.closed=closed;self.accept=accept;self.calls=0
 def status(self):
  self.calls+=1;return json.dumps(dict(run_id='RUN_SECRET',segments=['/PATH_SECRET'],accepted=20,durable=7,error=self.error,closed=self.closed))
 def append(self,raw):return self.accept
class Health(unittest.TestCase):
 def make(self,recorder):
  t=tempfile.TemporaryDirectory();self.addCleanup(t.cleanup);make_private_test_directory(t.name);return TradeLogger(MonitorSettings('SOURCE_SECRET','STRATEGY_SECRET','ACCOUNT_SECRET',t.name,account_source='framework'),recorder=recorder)
 def test_rejection_reports_real_safe_storage_code_and_keeps_error_contract(self):
  r=Recorder('storage: Permission denied (os error 13): /PATH_SECRET TOKEN_SECRET');logger=self.make(r)
  with self.assertLogs('leafquant_monitor.logger',level='ERROR') as logs:
   with self.assertRaisesRegex(RuntimeError,'monitor record was not accepted'):logger.record('heartbeat',{'SECRET_EVENT':'EVENT_BODY_SECRET'})
  text=' '.join(logs.output)
  self.assertIn('STORAGE_EACCES',text)
  for value in ['PATH_SECRET','TOKEN_SECRET','SOURCE_SECRET','STRATEGY_SECRET','ACCOUNT_SECRET','RUN_SECRET','EVENT_BODY_SECRET']:self.assertNotIn(value,text)
  self.assertEqual(r.error,'storage: Permission denied (os error 13): /PATH_SECRET TOKEN_SECRET')
 def test_not_durable_is_not_exposed_as_current_queue_depth(self):
  summary=self.make(Recorder('recorder queue capacity exhausted')).health_summary()
  self.assertEqual(summary['recorder_code'],'QUEUE_CAPACITY_EXHAUSTED');self.assertEqual(summary['accepted_minus_durable'],13);self.assertIsNone(summary['queue_outstanding'])
 def test_closed_and_unclassified_are_explicit(self):
  self.assertEqual(self.make(Recorder(closed=True)).health_summary()['recorder_code'],'CLOSED')
  self.assertEqual(self.make(Recorder('SECRET_UNKNOWN')).health_summary()['recorder_code'],'RECORDER_ERROR_UNCLASSIFIED')
 def test_storage_categories_do_not_reveal_error_text(self):
  for error,code in [('storage: missing SECRET (os error 2)','STORAGE_ENOENT'),('storage: descriptor SECRET (os error 24)','STORAGE_EMFILE'),('storage: invalid native producer clock','STORAGE_INVALID_NATIVE_CLOCK')]:
   result=self.make(Recorder(error)).health_summary();self.assertEqual(result['recorder_code'],code);self.assertNotIn('SECRET',json.dumps(result))
 def test_sender_only_safe_class_and_counters(self):
  logger=self.make(Recorder());logger.sender=SimpleNamespace(health=lambda:dict(running=True,error='TOKEN_SECRET',sent=12,checked_at=123.0,queue='URL_SECRET'))
  v=logger.health_summary();self.assertEqual(v['sender']['error_class'],'UNCLASSIFIED');self.assertEqual(v['sender']['sent'],12);self.assertNotIn('SECRET',json.dumps(v))
 def test_healthy_record_has_no_added_status_or_log_call(self):
  r=Recorder(accept=True);logger=self.make(r);calls=r.calls;logger.record('heartbeat',{});self.assertEqual(r.calls,calls)
 def test_diagnostic_failure_does_not_replace_original_rejection(self):
  r=Recorder();logger=self.make(r)
  def broken():raise ValueError('TOKEN_SECRET')
  r.status=broken
  with self.assertLogs('leafquant_monitor.logger',level='ERROR') as logs:
   with self.assertRaisesRegex(RuntimeError,'monitor record was not accepted'):logger.record('heartbeat',{})
  self.assertIn('HEALTH_READ_FAILED',' '.join(logs.output));self.assertNotIn('TOKEN_SECRET',' '.join(logs.output))
if __name__=='__main__':unittest.main()
