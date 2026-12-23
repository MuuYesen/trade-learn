"""Preserve actual public AccountState margin observations, never derive them."""
from types import SimpleNamespace as NS

import pytest

pytest.importorskip('nautilus_trader')

from nautilus_trader.core import UUID4
from nautilus_trader.model import (AccountId, AccountState, AccountType, AccountBalance,
    MarginBalance, Money, Currency, InstrumentId)

from leafquant_monitor.snapshots import framework_snapshot


def sample(account_type, margins):
    currency = Currency.from_str('USDT')
    event = AccountState(AccountId('BINANCE-001'), account_type,
        [AccountBalance(Money.from_str('1000.00000000 USDT'), Money.from_str('10.00000000 USDT'),
                        Money.from_str('990.00000000 USDT'))], margins, True, UUID4(), 100, 101,
        base_currency=currency)
    account = NS(account_type=account_type, last_event=event,
                 balances=lambda: {currency:event.balances[0]})
    cache = NS(account=lambda _:account, positions_open=lambda **_:[],orders_open=lambda **_:[],orders_inflight=lambda **_:[])
    return framework_snapshot(cache,'BINANCE-001','strategy-001',observed_ts_ns=200)


def test_real_official_account_state_preserves_margin_amounts_currency_and_source_time():
    row = MarginBalance(Money.from_str('12.12345678 USDT'), Money.from_str('4.00000001 USDT'),
                        InstrumentId.from_str('BTCUSDT.BINANCE'))
    result = sample(AccountType.MARGIN, [row])
    assert result['margins'] == [dict(currency='USDT', instrument_id='BTCUSDT.BINANCE',
                                     initial='12.12345678', maintenance='4.00000001')]
    assert result['margins_status'] == 'reported'
    assert result['source_ts_ns'] == 100
    assert result['observed_ts_ns'] == 200
    assert result['balances'][0]['locked'] == '10.00000000'
    assert result['margins'][0]['initial'] != result['balances'][0]['locked']


def test_cash_margin_not_applicable_and_missing_margin_report_remain_distinct():
    cash = sample(AccountType.CASH, [])
    unknown = sample(AccountType.MARGIN, [])
    assert cash['margins'] == [] and cash['margins_status'] == 'not_applicable'
    assert unknown['margins'] == [] and unknown['margins_status'] == 'unknown'
    assert unknown['missing']['margins'] == 'not_reported_in_account_state'
    assert cash['equity'] is None and unknown['equity'] is None

def test_snapshot_uses_explicit_native_actor_filter_and_keeps_original_owner():
    captured=[]
    account=NS(account_type=AccountType.CASH,last_event=NS(ts_event=1,ts_init=2,is_reported=True,info={},margins=[]),balances=lambda:{})
    position=NS(id='p',instrument_id=InstrumentId.from_str('BTCUSDT.TESTVENUE'),account_id=AccountId('TESTSRC-001'),strategy_id='NativeGrid-000',quantity=1)
    def positions(**kwargs):captured.append(kwargs);return [position] if str(kwargs['strategy_id'])=='NativeGrid-000' else []
    cache=NS(account=lambda _:account,positions_open=positions,orders_open=lambda **kwargs:captured.append(kwargs) or [],orders_inflight=lambda **kwargs:captured.append(kwargs) or [])
    result=framework_snapshot(cache,'TESTSRC-001','business-grid',framework_strategy_id='NativeGrid-000',observed_ts_ns=3)
    assert all(str(item['strategy_id'])=='NativeGrid-000' for item in captured)
    assert result['framework_strategy_id']=='NativeGrid-000'
    assert result['positions'][0]['strategy_id']=='NativeGrid-000'


def test_official_account_state_preserves_adapter_private_info_without_computation():
    currency=Currency.from_str('USD')
    info={'vendor_funds':{'schema_version':1,'currency':'USD','raw':{'balance':'100.001','equity':'102.002'}}}
    event=AccountState(AccountId('TESTSRC-123'),AccountType.MARGIN,
        [AccountBalance(Money.from_str('102.00 USD'),Money.from_str('12.00 USD'),Money.from_str('90.00 USD'))],
        [],True,UUID4(),100,101,base_currency=currency,info=info)
    account=NS(account_type=AccountType.MARGIN,last_event=event,balances=lambda:{currency:event.balances[0]})
    cache=NS(account=lambda _:account,positions_open=lambda **_:[],orders_open=lambda **_:[],orders_inflight=lambda **_:[])
    result=framework_snapshot(cache,'TESTSRC-123','strategy-001',observed_ts_ns=200)
    assert result['native_info']==info
    assert result['equity'] is None
    assert result['missing']['equity']=='not_exposed_as_standard_field'


def test_official_currency_uses_code_not_descriptive_name():
    from nautilus_trader.model import Currency
    from leafquant_monitor.snapshots import public_value
    assert public_value(Currency.from_str('USDT'))=='USDT'
