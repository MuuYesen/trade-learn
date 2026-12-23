"""Real Native Strategy allocation; no network, accounts or order transmission."""
import unittest
from types import SimpleNamespace as NS
from tempfile import TemporaryDirectory

import pytest

pytest.importorskip("nautilus_trader")

from nautilus_trader.trading import StrategyConfig
from nautilus_trader.model import StrategyId
from leafquant_monitor.strategy import TradeLogStrategy
from leafquant_monitor.logger import MonitorSettings
from tests.log_recorder import Recorder
from tests.windows_private_directory import make_private_test_directory

def request(strategy, order, anchor='clock'):
 """What `submit_order` does before Nautilus sees the order: take the submit-call anchor, write the order_intent."""
 if anchor == 'clock':anchor=(strategy._event_monotonic_ns(),strategy._wall_ns())
 public=anchor if anchor else (strategy._event_monotonic_ns(),strategy._wall_ns())
 strategy._write_intent(order,anchor,public)

class DecisionTests(unittest.TestCase):
 def make(self, cls=TradeLogStrategy):
  d=TemporaryDirectory();self.addCleanup(d.cleanup);make_private_test_directory(d.name);r=Recorder()
  s=cls(StrategyConfig(strategy_id=StrategyId('strategy-001')),monitor=MonitorSettings('TESTSRC','strategy-001','TESTSRC-1',d.name,account_source='framework'),recorder=r)
  self.clock=1000
  def mono():self.clock+=10;return self.clock
  s._event_monotonic_ns=mono;s._wall_ns=lambda:1793330000000000000+self.clock
  return s,r
 def quote(self,instrument='BTCUSD.TESTVENUE'):
  return NS(instrument_id=instrument,bid_price='100',ask_price='101',ts_event=123,ts_init=124)
 def order(self,cid='cid',instrument='BTCUSD.TESTVENUE'):
  return NS(client_order_id=cid,instrument_id=instrument,side='BUY',quantity='0.01',price=None)
 def requests(self,r):return [v for v in r.records if v['kind']=='order_intent']
 def intent(self,s,order,anchor=None):
  anchor=anchor or (s._event_monotonic_ns(),s._wall_ns());s._write_intent(order,anchor,anchor)
 def test_callback_entry_precedes_market_cache_and_only_raw_points(self):
  order=self.order()
  class User(TradeLogStrategy):
   def on_strategy_quote(self,q):request(self,order)
  s,r=self.make(User)
  cache=s._cache_market
  def slow(*args):self.clock+=200;return cache(*args)
  s._cache_market=slow;s.on_quote(self.quote());f=self.requests(r)[0]
  self.assertEqual(f['p']['timing_origin'],'sdk_submit_call')
  origin=f['p'].get('causal_market');self.assertEqual(origin['callback_mono_ns'],1010)
  self.assertEqual(origin['source_ts_ns'],123)
  self.assertGreaterEqual(f['mono']-origin['callback_mono_ns'],200)
  self.assertEqual(f['p']['submit_mono_ns'],f['mono'])
  self.assertNotIn('decision_ms',f['p'])
 def test_no_latest_quote_fallback_and_instrument_mismatch(self):
  s,r=self.make();s.on_quote(self.quote());request(s,self.order())
  self.assertIsNone(self.requests(r)[0]['p'].get('causal_market'))
  order=self.order(instrument='OTHER.TESTVENUE')
  class User(TradeLogStrategy):
   def on_strategy_quote(self,q):request(self,order)
  s,r=self.make(User);s.on_quote(self.quote())
  self.assertIsNone(self.requests(r)[0]['p'].get('causal_market'))
 def test_nested_callbacks_restore_outer_and_exception_clears_context(self):
  order=self.order()
  class User(TradeLogStrategy):
   def on_strategy_quote(self,q):
    if q.ts_event==123:
     self.on_quote(NS(**dict(vars(q),ts_event=456)))
     request(self,order)
     raise LookupError('business')
    request(self,NS(**dict(vars(order),client_order_id='inner')))
  s,r=self.make(User)
  with self.assertRaises(LookupError):s.on_quote(self.quote())
  request(s,self.order('after'))
  self.assertEqual([v['p'].get('causal_market')['source_ts_ns'] if v['p'].get('causal_market') else None for v in self.requests(r)],[456,123,None])
 def test_observation_failure_preserves_business_and_does_not_reuse_outer(self):
  order=self.order();called=[]
  class User(TradeLogStrategy):
   def on_strategy_quote(self,q):called.append(q);request(self,order)
  s,r=self.make(User);s._market_origin=lambda *args:(_ for _ in ()).throw(ValueError('clock'))
  s.on_quote(self.quote());self.assertEqual(len(called),1)
  self.assertIsNone(self.requests(r)[0]['p'].get('causal_market'))

 def test_copied_async_context_expires_after_market_callback(self):
  from contextvars import copy_context
  saved=[]
  class User(TradeLogStrategy):
   def on_strategy_quote(self,q):saved.append(copy_context())
  s,r=self.make(User);s.on_quote(self.quote())
  saved[0].run(request,s,self.order())
  self.assertIsNone(self.requests(r)[0]['p'].get('causal_market'))
 def test_order_callback_does_not_inherit_triggering_quote(self):
  saved=[];order=self.order()
  class User(TradeLogStrategy):
   def on_strategy_quote(self,q):self.on_order_event(NS())
   def on_strategy_order_event(self,event):request(self,order)
  s,r=self.make(User);s.on_quote(self.quote())
  self.assertIsNone(self.requests(r)[0]['p'].get('causal_market'))

 def test_order_list_shares_one_submit_call_anchor(self):
  s,r=self.make();[request(s,o,(5000,1793330000000005000)) for o in (self.order('one'),self.order('two'))]
  self.assertEqual([v['mono'] for v in self.requests(r)],[5000,5000])
 def test_missing_entry_clock_is_not_replaced_with_later_clock(self):
  # no entry clock: no intent is claimed at all (the order's latency stays missing), never a later clock in its place
  s,r=self.make();request(s,self.order(),None);self.assertEqual(self.requests(r),[])

if __name__=='__main__':unittest.main()
