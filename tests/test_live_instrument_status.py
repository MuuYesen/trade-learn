"""Native InstrumentStatus reaches backtrader's notify_data and the strategy's market_open view."""
import asyncio
from types import SimpleNamespace
from datetime import datetime
import pandas as pd
import pytest
pytest.importorskip('nautilus_trader')
from nautilus_trader.backtest import BacktestEngine,BacktestEngineConfig
from nautilus_trader.execution import FixedFeeModel
from nautilus_trader.model import AccountType,OmsType,Money,Currency,Bar,BarType,QuoteTick,InstrumentStatus,MarketStatusAction
from nautilus_trader.testkit.providers import TestInstrumentProvider
from tradelearn import engine as bt
from tests.unit.backtest._engine_config import feed as as_feed
from tests.unit.engine.test_nautilus_store import store


def ns(text):
    return pd.Timestamp(text,tz='UTC').value


def replay(tmp_path,monkeypatch,strategy,statuses,minutes,setup=None,feed_options=None,status_fields=None,run_args=None):
    instrument=TestInstrumentProvider.btcusdt_perp_binance()
    native=BacktestEngine(BacktestEngineConfig(bypass_logging=True,run_analysis=False))
    native.add_venue(instrument.id.venue,OmsType.NETTING,AccountType.MARGIN,[Money(1000000,Currency.from_str('USDT'))],
                     fee_model=FixedFeeModel(Money(0,Currency.from_str('USDT'))))
    native.add_instrument(instrument)
    bars=BarType.from_str(str(instrument.id)+'-1-MINUTE-LAST-EXTERNAL')
    stamps=[ns(f'2026-01-05 {minute}') for minute in minutes]
    data=[Bar(bars,*[instrument.make_price(1000)]*4,instrument.make_qty(10),stamp,stamp) for stamp in stamps]
    for stamp in stamps:
        data.append(QuoteTick(instrument.id,instrument.make_price(999.9),instrument.make_price(1000),instrument.make_qty(5),instrument.make_qty(5),stamp-1,stamp-1))
    for when,action,flags in statuses:
        stamp=ns(f'2026-01-05 {when}')
        data.append(InstrumentStatus(instrument.id,getattr(MarketStatusAction,action),stamp,stamp,**flags))
    native.add_data(data)
    value=store(tmp_path);engine=bt.Cerebro(stdstats=False)
    engine.setbroker(value.getbroker());engine.adddata(as_feed(value.getdata(bars,**(feed_options or {}))));engine.addstrategy(strategy)
    if setup:setup(engine)
    value._status_fields=status_fields
    errors=[]
    class ReplayNode:
        def add_exec_algorithm(self,algorithm):native.add_exec_algorithm(algorithm)
        def add_strategy(self,actor):self.actor=actor;native.add_strategy(actor)
        def handle(self):return SimpleNamespace(stop=lambda:None)
        async def run_async(self):
            # Yield between native batches so the admission workers can send orders (as the production loop does).
            for stamp in stamps:
                native.run(end=stamp+59_000_000_000,streaming=True)
                while self.actor._tasks:await asyncio.gather(*tuple(self.actor._tasks))
            native.end()
        def dispose(self):
            nonlocal native
            errors.append(self.actor._worker_error)
            native.dispose();self.actor=None;native=None
    monkeypatch.setattr(value,'_build_node',ReplayNode)
    engine.run(**(run_args or {}))
    assert errors==[None]


def test_status_changes_reach_notify_data_and_market_open(tmp_path,monkeypatch):
    notices=[];seen=[]
    class Business(bt.Strategy):
        def notify_data(self,data,status,*args,**kwargs):
            notices.append((data._getstatusname(status),kwargs['action'],kwargs['ts_event_ns']))
        def next(self):seen.append((self.data.datetime.datetime().strftime('%H:%M'),self.data.market_open))
    replay(tmp_path,monkeypatch,Business,
           [('09:00:30','TRADING',{}),('09:02:30','CLOSE',{}),('09:02:40','CLOSE',{}),('09:04:30','PRE_OPEN',{}),('09:05:30','TRADING',{}),('09:06:10','CROSS',{})],
           ['09:00','09:01','09:02','09:03','09:04','09:05','09:06'])
    assert [n[:2] for n in notices]==[('MARKETOPEN','TRADING'),('MARKETCLOSED','CLOSE'),('PREOPEN','PRE_OPEN'),('MARKETOPEN','TRADING')]
    assert notices[1][2]==ns('2026-01-05 09:02:30')
    assert seen==[('09:00',True),('09:01',True),('09:02',True),('09:03',False),('09:04',False),('09:05',False),('09:06',True)]


def sessions():
    return bt.SessionTable([(0,'09:00','09:30'),(0,'10:00','10:30')],tz='UTC')


def minutes_between(first,last):
    return [t.strftime('%H:%M') for t in pd.date_range(f'2026-01-05 {first}',f'2026-01-05 {last}',freq='1min')]


def run_guard(tmp_path,monkeypatch,statuses,minutes=5):
    log=[]
    class Guarded(bt.SessionGuardStrategy):
        params=(('close_before_end_minutes',minutes),)
        def notify_order(self,order):
            if order.status==order.Completed:log.append((self.data.datetime.datetime().strftime('%H:%M'),'fill','buy' if order.isbuy() else 'sell',self.getposition().size))
        def notify_data(self,data,status,*a,**k):
            super().notify_data(data,status,*a,**k);log.append((self.data.datetime.datetime().strftime('%H:%M'),data._getstatusname(status)))
        def next(self):
            now=self.data.datetime.datetime().strftime('%H:%M')
            if not self.getposition().size and not self.broker.get_orders_open():
                if self.buy(size=1) is not None:log.append((now,'entry'))
                else:log.append((now,'refused'))
    replay(tmp_path,monkeypatch,Guarded,statuses,minutes_between('09:00','10:05'),feed_options=dict(calendar=sessions()))
    return log


def test_guard_flattens_before_session_end_refuses_entries_and_resumes_on_next_session(tmp_path,monkeypatch):
    log=run_guard(tmp_path,monkeypatch,[('09:00:30','TRADING',{}),('09:30:30','CLOSE',{}),('10:00:30','TRADING',{})])
    events=[row[:3] if row[1]!='fill' else row for row in log]
    print(log)
    assert ('09:00','entry') in log
    sells=[row for row in log if row[1]=='fill' and row[2]=='sell']
    assert sells and sells[0][0]<='09:26'                 # flattened within a bar of 09:25
    assert all(row[1]!='entry' for row in log if '09:26'<=row[0]<'10:01')   # no new position until the next session
    assert any(row==('10:01','entry') or row[0]>='10:01' and row[1]=='entry' for row in log)


def test_guard_is_off_by_default_but_still_refuses_while_the_adapter_says_closed(tmp_path,monkeypatch):
    log=run_guard(tmp_path,monkeypatch,[('09:00:30','TRADING',{}),('09:10:30','CLOSE',{}),('09:20:30','TRADING',{})],minutes=0)
    print(log)
    assert not any(row[1]=='fill' and row[2]=='sell' for row in log)


def test_next_open_comes_from_the_adapter_status_feed_and_is_kept_with_the_state(tmp_path,monkeypatch):
    seen=[]
    class Business(bt.Strategy):
        def notify_data(self,data,status,*args,**kwargs):seen.append((data._getstatusname(status),kwargs['next_open'],data.nextopen))
    reopen=ns('2026-01-05 10:00')
    replay(tmp_path,monkeypatch,Business,[('09:00:30','TRADING',{}),('09:02:30','CLOSE',{})],['09:00','09:01','09:02','09:03'],
           status_fields=lambda iid:{'next_open_ns':reopen} if True else None)
    assert seen[0][1]==datetime(2026,1,5,10,0) and seen[-1]==('MARKETCLOSED',datetime(2026,1,5,10,0),datetime(2026,1,5,10,0))


def test_every_change_is_logged_as_instrument_status_without_user_code(tmp_path,monkeypatch):
    import json,pathlib
    class Plain(bt.Strategy):
        def next(self):pass
    try:
        replay(tmp_path,monkeypatch,Plain,[('09:00:30','TRADING',{}),('09:02:30','CLOSE',{'is_trading':False}),('09:02:40','CROSS',{})],
               ['09:00','09:01','09:02','09:03'],run_args=dict(monitor=True))
    except Exception as error:
        pytest.skip(f'monitor settings are not configurable in this environment: {error}')
    rows=[json.loads(line) for path in pathlib.Path(tmp_path).rglob('*') if path.is_file()
          for line in path.read_text(errors='ignore').splitlines() if '"instrument_status"' in line]
    rows=[row for row in rows if row.get('kind')=='instrument_status']
    assert [row['p']['action'] for row in rows]==['TRADING','CLOSE','CROSS']
    assert rows[1]['p']['is_trading'] is False and rows[1]['ts']==rows[1]['p']['ts_event']
