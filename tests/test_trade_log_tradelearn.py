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
    cls.monitor_config = config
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
        monitor_config = config
        def __init__(self): self.count = 0
        def next(self): self.count += 1
    r = StrategyRuntime(User, feeds={'A': 'tick'})
    r.start()
    before = len(recorder.records)
    for i in range(1, 6): r.step_market('A', NS(ts_event=i), kind='tick')
    assert r.strategy.count == 5
    assert len(recorder.records) == before
    r.stop()
