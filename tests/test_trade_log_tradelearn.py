"""SDK seam tests against real frozen TL API; no broker or network."""
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as NS

import pandas as pd
import pytest
import tradelearn
from tradelearn.backtest.event_runtime import StrategyRuntime
from tradelearn.core.strategy_events import emit_domain

from leafquant_monitor.logger import MonitorSettings, TradeLogger
from leafquant_monitor.tradelearn import TradeLogConfig, TradeLogStrategy
from tests.windows_private_directory import make_private_test_directory


@pytest.fixture(autouse=True)
def _private_tmp_directory(tmp_path):
    make_private_test_directory(tmp_path)


class Recorder:
    def __init__(self):
        self.records = []
        self.closes = self.flushes = 0
        self.failure = None
    def status(self):
        return json.dumps(dict(run_id='durable-run', accepted=len(self.records),
                               durable=len(self.records), error=None))
    def append(self, raw):
        if self.failure == 'append':
            return False
        self.records.append(json.loads(raw))
        return True
    def flush(self):
        self.flushes += 1
        return json.dumps(dict(error='FlushFailure')) if self.failure == 'flush' else self.status()
    def close(self):
        self.closes += 1
        return json.dumps(dict(error='CloseFailure')) if self.failure == 'close' else self.status()


def configured(tmp_path, *, own=False, provider=False, failure=None):
    settings = MonitorSettings('TL-PAPER', 'strategy', 'account', str(tmp_path / 'paper'), account_source='framework')
    recorder = Recorder()
    recorder.failure = failure
    context = dict(environment='paper', run_id='experiment-1', source=settings.source,
                   strategy_id=settings.strategy_id, account_id=settings.account_id,
                   state_dir=settings.state_dir)
    logger = TradeLogger(settings, recorder=recorder)
    calls = []
    def provide(strategy):
        calls.append(strategy)
        return logger
    if own:
        config = TradeLogConfig(context=context, settings=settings, recorder=recorder)
    elif provider:
        config = TradeLogConfig(context=context, logger_provider=provide)
    else:
        config = TradeLogConfig(context=context, logger=logger)
    return config, logger, recorder, calls


def runtime(config, cls=None):
    if cls is None:
        class cls(TradeLogStrategy):
            def __init__(self):
                self.calls = []  # Deliberately no super.
            def start(self): self.calls.append('start')
            def next(self): self.calls.append('next')
            def notify_order(self, order): self.calls.append('notify')
            def stop(self): self.calls.append('stop')
    cls._tl_monitor_config = config
    return StrategyRuntime(cls, feeds={'A': 'bar'})


def bar(i):
    return dict(ts=pd.Timestamp('2026-01-01', tz='UTC') + pd.Timedelta(i, 's'),
                open=1., high=1., low=1., close=1., volume=1.)




def test_owned_closes_once_and_borrowed_stays_open(tmp_path):
    for own in (False, True):
        config, _, recorder, _ = configured(tmp_path / str(own), own=own)
        r = runtime(config)
        r.start()
        r.stop()
        r.stop()
        assert recorder.closes == int(own)
        assert recorder.flushes == int(own)












@pytest.mark.parametrize('change', [dict(environment='auto'), dict(run_id=''), dict(account_id='wrong'),
                                    dict(source='wrong'), dict(state_dir='/wrong')])
def test_context_mismatch_fails_before_business_start(tmp_path, change):
    config, _, _, _ = configured(tmp_path)
    with pytest.raises(ValueError): runtime(replace(config, context=dict(config.context, **change)))


def test_missing_config_and_version_fail_explicitly(tmp_path, monkeypatch):
    with pytest.raises(ValueError): StrategyRuntime(TradeLogStrategy, feeds={'A': 'bar'})
    config, _, _, _ = configured(tmp_path)
    monkeypatch.setattr(tradelearn, '__version__', '0.2.8')
    with pytest.raises(RuntimeError, match='0.2.9'): runtime(config)


def test_only_class_factory_no_business_overrides():
    for name in ('__init__', '__new__', 'next', 'init', 'start', 'stop', 'notify_order', 'notify_trade'):
        assert name not in vars(TradeLogStrategy)


def test_import_does_not_require_nautilus():
    script = '''
import sys
class RejectNa:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith('nautilus_trader'): raise ImportError('Na unavailable')
sys.meta_path.insert(0, RejectNa())
from leafquant_monitor.tradelearn import TradeLogStrategy
assert not any(x.startswith('nautilus_trader') for x in sys.modules)
'''
    subprocess.run([sys.executable, '-c', script], check=True)




def test_api_capability_gate(tmp_path, monkeypatch):
    import leafquant_monitor.tradelearn as adapter
    config, _, _, _ = configured(tmp_path)
    monkeypatch.setattr(adapter, 'OBSERVER_API_VERSION', 2)
    with pytest.raises(RuntimeError, match='v1'): runtime(config)


def test_explicit_settings_and_logger_are_exclusive_before_writer(tmp_path):
    config, logger, _, _ = configured(tmp_path)
    with pytest.raises(ValueError, match='exactly one'):
        runtime(replace(config, settings=logger.settings))


def test_sync_provider_failure_is_not_swallowed_as_ready(tmp_path):
    config, _, _, _ = configured(tmp_path)
    def broken(strategy): raise OSError('provider unavailable')
    with pytest.raises(OSError, match='provider unavailable'):
        runtime(replace(config, logger=None, logger_provider=broken))


def test_tick_callbacks_emit_no_success_logs(tmp_path):
    config, _, recorder, _ = configured(tmp_path)
    class User(TradeLogStrategy):
        _tl_monitor_config = config
        def __init__(self): self.count = 0
        def next(self): self.count += 1
    r = StrategyRuntime(User, feeds={'A': 'tick'})
    r.start()
    before = len(recorder.records)
    for i in range(1, 6): r.step_market('A', NS(ts_event=i), kind='tick')
    assert r.strategy.count == 5
    assert len(recorder.records) == before
    r.stop()


# --- rewritten for the trading log format ---

def test_no_super_diamond_provider_once_and_business_once(tmp_path):
    config, logger, recorder, providers = configured(tmp_path, provider=True)
    class Left(TradeLogStrategy): pass
    class Right(TradeLogStrategy): pass
    class User(Left, Right):
        def __init__(self): self.calls = []
        def next(self): self.calls.append('next')
        def notify_order(self, order): self.calls.append('notify')
    r = runtime(config, User)
    r.start()
    r.step_market('A', bar(1))
    r.step_broker(NS(status='Filled'))
    r.stop()
    r.stop()
    assert providers == [r.strategy]
    assert r.strategy.calls == ['next', 'notify']
    assert sum(x['p'].get('event') == 'lifecycle.closed' for x in recorder.records) == 1
    assert recorder.closes == 0
    assert r.strategy.monitor_logger is logger


@pytest.mark.parametrize('failure', ['append', 'flush', 'close'])
def test_local_failures_visible_and_do_not_replace_business_or_stop(tmp_path, failure, caplog):
    config, _, recorder, _ = configured(tmp_path, own=True, failure=failure)
    r = runtime(config)
    with pytest.warns(RuntimeWarning, match='observer'):
        r.start()
        r.stop()
    assert r.strategy.calls == ['start', 'stop']
    assert sum('TL monitor observation failed' in m for m in caplog.messages) >= 1
    assert recorder.closes == 1


def test_primary_business_exception_survives_stop_observer_and_handler_failures(tmp_path, caplog):
    config, _, recorder, _ = configured(tmp_path, own=True)
    primary = LookupError('business-primary')
    def bad_handler(failure): raise OSError('handler')
    config = replace(config, error_handler=bad_handler)
    class Broken(TradeLogStrategy):
        def next(self): raise primary
        def stop(self): raise ValueError('cleanup-secondary')
    r = runtime(config, Broken)
    r.start()
    recorder.failure = 'append'
    with pytest.warns(RuntimeWarning, match='observer'):
        with pytest.raises(LookupError) as caught:
            r.step_market('A', bar(1))
    assert caught.value is primary
    assert sum('TL monitor observation failed' in m for m in caplog.messages) >= 2
    assert recorder.closes == 1


def test_intent_notify_are_context_only_and_no_tick_records(tmp_path):
    config, _, recorder, _ = configured(tmp_path)
    r = runtime(config)
    r.start()
    before = len(recorder.records)
    for i in range(1, 6): r.step_market('A', bar(i))
    assert len(recorder.records) == before
    # The TL intent event is context only: the order_intent is written at the real submit, not at this event.
    emit_domain(r.strategy, 'intent.submit_order', 'after',
                dict(order=dict(client_oid='cid'), runtime_context=dict(ts_event_ns=123, sequence=2)))
    r.step_broker(NS(status='Filled', ref=1))
    assert len(recorder.records) == before
    assert not any(row['kind'] in ('order_intent', 'order_context') or row['kind'].startswith('order_filled')
                   for row in recorder.records)
    r.stop()


def test_intent_does_not_copy_tick_feed_or_execution_projection(tmp_path, caplog):
    config, _, recorder, _ = configured(tmp_path)
    r = runtime(config)
    r.start()
    before = len(recorder.records)
    emit_domain(r.strategy, 'intent.submit_order', 'after', dict(
        side='buy', size=1, price=10, exectype='limit', controls={'client_oid':'intent-1'},
        data={'_name':'A','open':float('nan')},
        order={'ref':1,'info':{'client_oid':'intent-1'},
               'executed':{'price':float('nan'),'size':1}},
        runtime_context={'symbol':'A','ts_event_ns':123}))
    assert not any('observation failed' in m for m in caplog.messages)
    assert len(recorder.records) == before  # nothing of the tick feed or the execution projection is written
    assert 'nan' not in json.dumps(recorder.records).lower()
    r.stop()


def test_context_is_structured_and_copied_from_caller(tmp_path):
    config, _, recorder, _ = configured(tmp_path)
    r = runtime(config)
    config.context['environment'] = 'live'  # the caller's later mutation must not reach the running monitor
    r.start()
    assert recorder.records[0]['kind'] == 'run_start' and recorder.records[0]['p']['source'] == 'TL-PAPER'
    r.stop()


