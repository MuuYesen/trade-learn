import pytest
"""Real Native Strategy allocation; no network, accounts or order transmission."""
import unittest
from types import SimpleNamespace as NS
from tempfile import TemporaryDirectory
pytest.importorskip("nautilus_trader")

from nautilus_trader.trading import StrategyConfig
from nautilus_trader.model import StrategyId
from leafquant_monitor.strategy import TradeLogStrategy
from leafquant_monitor.logger import MonitorSettings
from tests.windows_private_directory import make_private_test_directory
import json
class Recorder:
 def __init__(self):self.records=[]
 def status(self):return json.dumps(dict(run_id='run',accepted=len(self.records),durable=0,error=None))
 def append(self,raw):self.records.append(json.loads(raw));return True
 def flush(self):return self.status()
 def close(self):return self.status()

class DecisionTests(unittest.TestCase):
 def make(self, cls=TradeLogStrategy):
  d=TemporaryDirectory();self.addCleanup(d.cleanup);make_private_test_directory(d.name);r=Recorder()
  s=cls(StrategyConfig(strategy_id=StrategyId('strategy-001')),monitor=MonitorSettings('CTRADER','strategy-001','CTRADER-1',d.name,account_source='framework'),recorder=r)
  self.clock=1000
  def mono():self.clock+=10;return self.clock
  s._event_monotonic_ns=mono;s._wall_ns=lambda:1793330000000000000+self.clock
  return s,r
 def quote(self,instrument='BTCUSD.CTRADER'):
  return NS(instrument_id=instrument,bid_price='100',ask_price='101',ts_event=123,ts_init=124)
 def order(self,cid='cid',instrument='BTCUSD.CTRADER'):
  return NS(client_order_id=cid,instrument_id=instrument,side='BUY',quantity='0.01',price=None)
 def requests(self,r):return [v for v in r.records if v['kind']=='submit_request']



if __name__=='__main__':unittest.main()
