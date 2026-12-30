"""Every stop / refusal reason is one standard ``exception`` record in the customer's own trading log."""
from pathlib import Path

import pytest

from leafquant_monitor import MonitorSettings, TradeLogger
from leafquant_monitor.run_events import describe_failure, record_run_event, record_stop


def settings(tmp_path):
    from leafquant_monitor.filesystem import create_private_directory
    directory = Path(tmp_path) / 'logs'
    if not directory.exists():
        create_private_directory(directory)  # the one creator: owner-only on POSIX and Windows
    return MonitorSettings(source='ibkr', strategy_id='S1', account_id='DU1', state_dir=str(directory))


def log_text(tmp_path):
    return ''.join(path.read_text() for path in sorted(Path(tmp_path).glob('logs/segments/*.log')))


class SecretLike(Exception):
    category, cause_type, detail = 'network', 'ConnectTimeoutError', 'attempts=4; elapsed=14.2s'


def test_recovery_refusal_is_described_in_plain_language_with_its_facts():
    fields = describe_failure(RuntimeError('recovery has no authoritative native order'), 'batch_recovery',
                              batch_id='b1', attempts=1)
    assert fields['reason_code'] == 'RECOVERY_NO_NATIVE_ORDER' and fields['category'] == 'recovery'
    assert fields['batch_id'] == 'b1' and fields['operation'] == 'batch_recovery' and '未下单' in fields['reason']
    assert fields['reason'].endswith('[批次 b1; 尝试 1; 类别 recovery]')  # readers show the reason text


def test_credential_failure_keeps_category_cause_and_timing_but_no_value():
    fields = describe_failure(SecretLike('Google取钥失败'), 'credentials')
    assert (fields['category'], fields['exception_type'], fields['detail']) == ('network', 'ConnectTimeoutError', 'attempts=4; elapsed=14.2s')
    assert fields['reason_code'] == 'EXC_SecretLike'


def test_running_logger_gets_the_stop_reason_once(tmp_path):
    logger = TradeLogger(settings(tmp_path))
    error = RuntimeError('recovery has no authoritative native order')
    assert record_stop(logger, error, batch_id='b1') is True
    assert record_stop(logger, error) is False  # the same failure is not written twice
    logger.close()
    text = log_text(tmp_path)
    assert text.count('exception_id') == 1 and 'RECOVERY_NO_NATIVE_ORDER' in text and 'b1' in text


def test_outside_a_run_one_event_is_written_and_the_log_is_released(tmp_path):
    assert record_run_event(settings(tmp_path), 'session_node_failed', SecretLike('x'), attempts=3, elapsed_s=41.5)
    assert record_run_event(settings(tmp_path), 'retries_exhausted', reason='连续失败已达上限 / retries exhausted',
                            reason_code='RETRIES_EXHAUSTED', attempts=8)  # the recorder lock was released
    text = log_text(tmp_path)
    assert text.count('"stopped"') + text.count('stopped') >= 2
    assert 'session_node_failed' in text and 'RETRIES_EXHAUSTED' in text and 'ConnectTimeoutError' in text


def test_reporting_never_raises(tmp_path):
    class Broken:
        def record(self, *a, **k):
            raise OSError('disk full')
    assert record_stop(Broken(), RuntimeError('x')) is False
    assert record_run_event(object(), 'x') is False
    assert record_stop(None, RuntimeError('x')) is False


def test_store_writes_the_stop_reason_before_cleanup_and_stop_reason_is_a_lifecycle_record(tmp_path):
    try:
        from tradelearn_runtime.store import NautilusStore
    except RuntimeError as error:  # the Nautilus bridge needs Python 3.13+/nautilus_trader
        pytest.skip(str(error))
    calls = []

    class Logger:
        def record(self, kind, fields):
            calls.append((kind, fields['reason_code']))

        def log_lifecycle(self, phase, *, reason=None):
            calls.append((phase, reason))
    store = NautilusStore.__new__(NautilusStore)
    store._host = type('Host', (), {'logger': Logger()})()
    store._handle = None
    store._record_stop(RuntimeError('recovery has no authoritative native order'))
    store._record_stop(KeyboardInterrupt())  # an operator interrupt is not a failure reason
    store.stop(reason='session_window_closed')
    assert calls == [('exception', 'RECOVERY_NO_NATIVE_ORDER'), ('stopped', 'RECOVERY_NO_NATIVE_ORDER'), ('stop', 'session_window_closed')]


def test_configuration_error_before_the_run_starts_is_logged_unless_monitoring_is_off():
    try:
        from tradelearn_runtime.store import NautilusStore
    except RuntimeError as error:  # the Nautilus bridge needs Python 3.13+/nautilus_trader
        pytest.skip(str(error))
    written = []

    class Logger:
        def record(self, kind, fields):
            written.append(fields['reason_code'])
    store = NautilusStore.__new__(NautilusStore)
    store._host = type('Host', (), {'logger': Logger()})()

    def refuse(engine, run_kwargs):
        raise ValueError('native Store cannot optimize strategies')
    store._run_cerebro_checked = refuse
    with pytest.raises(ValueError):
        store._run_cerebro(None, {})
    with pytest.raises(ValueError):
        store._run_cerebro(None, {'monitor': False})  # explicit opt-out: nothing is written
    assert written == ['EXC_ValueError']
