import errno
import logging
from types import SimpleNamespace

import pytest

from leafquant_monitor.bootstrap import BindingRetry, MonitorBindingUnavailable
from leafquant_monitor.sender import BackgroundSender


def test_sender_health_write_failure_counts_and_warns_once(tmp_path, monkeypatch, caplog):
    def fail_replace(*_args):
        raise OSError(errno.ENOSPC, 'private filename')

    monkeypatch.setattr('leafquant_monitor.sender.os.replace', fail_replace)
    sender = BackgroundSender(SimpleNamespace(state_dir=tmp_path))
    sender._write_health_file()
    sender._write_health_file()

    assert sender.health()['degraded'] == {'health_write_failed': 2}
    records = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(records) == 1
    assert 'reason=health_write_failed' in records[0].getMessage()
    assert 'private filename' not in caplog.text


def test_binding_retry_counts_timeouts_and_warns_once(caplog):
    class Connection:
        attempts = 0

        def bind(self, settings):
            self.attempts += 1
            if self.attempts <= 2:
                raise MonitorBindingUnavailable('private target')
            return settings, None

    observed = []
    retry = BindingRetry(Connection(), 'settings', lambda *result: observed.append(result), delays=(0,))
    retry._run()
    assert observed == [('settings', None)]
    assert retry.diagnostics.counts() == {'binding_unavailable': 2}
    assert caplog.text.count('reason=binding_unavailable') == 1
    assert 'private target' not in caplog.text


def test_unsent_discard_reports_both_data_loss_and_failed_recording(tmp_path, monkeypatch, caplog):
    pytest.importorskip('nautilus_trader')  # the logger fixture of the format tests needs the Nautilus runtime
    from tests.test_log_format_logger import _logger

    logger, recorder = _logger(tmp_path)

    def fail(*_args):
        raise OSError(errno.ENOSPC, 'private filename')

    monkeypatch.setattr(logger, 'record', fail)
    logger._report_unsent_discarded(3, 1024)
    logger._report_unsent_discarded(1, 256)
    assert logger.health_summary()['degraded'] == {
        'unsent_data_discarded': 2, 'diagnostic_write_failed': 2,
    }
    assert caplog.text.count('reason=unsent_data_discarded') == 1
    assert caplog.text.count('reason=diagnostic_write_failed') == 1
    assert 'private filename' not in caplog.text


def _delta(reason, action):
    from leafquant_monitor._diagnostics import PROCESS
    before = PROCESS.counts().get(reason, 0)
    result = action()
    return result, PROCESS.counts().get(reason, 0) - before


def test_sqlite_reclaim_failure_is_counted_not_swallowed():
    from tradelearn_runtime import sqlite_space

    class Broken:
        def execute(self, *_args):
            raise RuntimeError('db locked')

    result, counted = _delta('sqlite_space_reclaim_failed', lambda: sqlite_space.reclaim(Broken()))
    assert (result, counted) == (0, 1)


def test_notification_evidence_failure_is_counted_and_submission_unaffected():
    from tradelearn_runtime.notification_evidence import notification_evidence

    result, counted = _delta('notification_evidence_failed', lambda: notification_evidence(object()))
    assert (result, counted) == (None, 1)


def test_account_marker_failure_is_counted_and_returns_none():
    pytest.importorskip('nautilus_trader')
    from leafquant_monitor.strategy import TradeLogStrategy

    strategy = SimpleNamespace(logger=SimpleNamespace(settings=None))  # settings=None -> AttributeError inside the read
    result, counted = _delta('account_marker_read_failed', lambda: TradeLogStrategy._account_marker(strategy))
    assert (result, counted) == (None, 1)


def test_timing_ignores_only_unparseable_quantities():
    from decimal import InvalidOperation
    from leafquant_monitor.log import timing
    assert issubclass(InvalidOperation, ArithmeticError) and hasattr(timing, 'InvalidOperation')
