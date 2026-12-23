import pytest

pytest.importorskip("nautilus_trader")  # framework_snapshot needs the framework (no string-identifier fallback)

from decimal import Decimal
from types import SimpleNamespace as NS
from leafquant_monitor.snapshots import framework_snapshot


def test_missing_account_does_not_discard_independently_available_strategy_positions_and_orders():
    position=NS(id='P-1',instrument_id='TEST',account_id='ACCOUNT-1',strategy_id='STRATEGY-1',side='LONG',quantity='2',avg_px_open='10',realized_pnl=None,quote_currency='USD',ts_last=10)
    order=NS(client_order_id='O-1',venue_order_id=None,instrument_id='TEST',account_id='ACCOUNT-1',strategy_id='STRATEGY-1',side='BUY',quantity='3',price='10',filled_qty='1',leaves_qty='2',status='ACCEPTED',ts_last=11)
    cache=NS(account=lambda _:None,positions_open=lambda **kw:[position],orders_open=lambda **kw:[order],orders_inflight=lambda **kw:[order])
    value=framework_snapshot(cache,'ACCOUNT-1','STRATEGY-1',observed_ts_ns=20)
    assert value['missing']['account']=='not_in_framework_cache'
    assert value['source_ts_ns'] is None and value['equity'] is None and value['gross_exposure'] is None and value['complete'] is False
    assert value['missing']['account_history']=='cache_is_not_complete_history'
    assert value['positions_scope']=='strategy_cache' and len(value['positions'])==1
    assert value['open_orders_scope']=='strategy_cache' and len(value['open_orders'])==1


def test_missing_account_and_empty_cache_preserves_explicit_empty_scope():
    cache=NS(account=lambda _:None,positions_open=lambda **kw:[],orders_open=lambda **kw:[],orders_inflight=lambda **kw:[])
    value=framework_snapshot(cache,'ACCOUNT-1','STRATEGY-1',observed_ts_ns=20)
    assert value['positions']==[] and value['open_orders']==[]
    assert value['positions_scope']=='strategy_cache' and value['open_orders_scope']=='strategy_cache'


def test_one_failed_cache_query_preserves_other_successes_and_marks_missing():
    def failed(**kw):raise RuntimeError('internal cache issue')
    order=NS(client_order_id='O-1',venue_order_id=None,instrument_id='TEST',account_id='ACCOUNT-1',strategy_id='STRATEGY-1',side='BUY',quantity='3',price='10',filled_qty='1',leaves_qty='2',status='ACCEPTED',ts_last=11)
    cache=NS(account=lambda _:None,positions_open=failed,orders_open=lambda **kw:[order],orders_inflight=lambda **kw:[])
    value=framework_snapshot(cache,'ACCOUNT-1','STRATEGY-1',observed_ts_ns=20)
    assert value['positions'] is None and value['missing']['positions']=='cache_query_failed'
    assert len(value['open_orders'])==1 and 'internal cache issue' not in repr(value)


def test_unavailable_order_collection_is_unknown_not_empty_or_partial():
    cache=NS(account=lambda _:None,positions_open=lambda **kw:[],orders_open=lambda **kw:[])
    value=framework_snapshot(cache,'ACCOUNT-1','STRATEGY-1',observed_ts_ns=20)
    assert value['open_orders'] is None and value['missing']['open_orders']=='cache_query_unavailable'
    assert value['positions']==[]


def test_framework_snapshot_keeps_currencies_and_never_fabricates_equity():
    balances = {'BTC': NS(currency='BTC', total=Decimal('1.00000001'), free=Decimal('1'), locked=Decimal('.00000001')),
                'USD': NS(currency='USD', total=Decimal('200'), free=Decimal('180'), locked=Decimal('20'))}
    account = NS(id='account-001', account_type=NS(name='CASH'), last_event=NS(ts_event=100, ts_init=101, is_reported=True, info={'native': 'kept'}),
                 balances=lambda: balances)
    cache = NS(account=lambda account_id: account, positions_open=lambda **kw: [], orders_open=lambda **kw: [], orders_inflight=lambda **kw: [])
    result = framework_snapshot(cache, 'account-001', 'strategy-001', observed_ts_ns=200)
    assert {row['currency'] for row in result['balances']} == {'USD', 'BTC'}
    assert result['equity'] is None
    assert result['source_ts_ns'] == 100
    assert result['native_info'] == {'native': 'kept'}
    assert result['positions_scope'] == 'strategy_cache'


def test_framework_snapshot_preserves_position_realized_pnl_currency():
    class Money:
        currency=NS(code='EUR',name='Euro')
        def as_decimal(self):return Decimal('1.2345')
    account=NS(id='account-001',account_type=NS(name='MARGIN'),last_event=NS(ts_event=1),balances=lambda:{})
    position=NS(realized_pnl=Money(),quantity=Decimal('1'))
    cache=NS(account=lambda _:account,positions_open=lambda **_: [position],orders_open=lambda **_:[],orders_inflight=lambda **_:[])
    row=framework_snapshot(cache,'account-001','strategy-001',observed_ts_ns=2)
    assert row['positions'][0]['realized_pnl']=='1.2345'
    assert row['positions'][0]['realized_pnl_currency']=='EUR'


def test_snapshot_account_mapping_queries_native_but_keeps_outer_binding():
    seen = []
    cache = NS(account=lambda identity: seen.append(str(identity)))
    result = framework_snapshot(cache, 'stable-business-account', 'business-grid',
        observed_ts_ns=200, framework_account_id='TESTSRC-001', framework_strategy_id='Grid-000')
    assert seen == ['TESTSRC-001']
    assert result['account_id'] == 'stable-business-account'
    assert result['framework_account_id'] == 'TESTSRC-001'
    assert result['framework_strategy_id'] == 'Grid-000'
