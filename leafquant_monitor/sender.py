"""Background SQS transport and proof-gated GC of sealed native segments."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import sqlite3
import stat
from pathlib import Path
import re
import threading
import time

_logger = logging.getLogger(__name__)


def _safe_error_reason(exc_or_msg):
    """Return a bounded, secret-free single-line reason string."""
    text = str(exc_or_msg or '').replace('\n', ' ').replace('\r', ' ').strip()
    text = re.sub(r'https?://[^\s]+', '<url>', text)
    return text[:200]

from .source_retry import RetryingSourceFileSender

SEND_DENIED = 'send_denied'
SEND_DENIED_MESSAGE = ('发送被拒：凭据无效或已停用，请到 Sentinel 接入指南重新获取；本地日志继续写入，策略不受影响 / '
                       'send denied: credentials invalid or disabled - get them again from the Sentinel connection '
                       'guide; local logs keep being written and the strategy is unaffected')
DENIED_RETRY_SECONDS = (60, 120, 240, 480, 600)


def _is_access_denied(exc):
    """SQS SendMessage refused by IAM (a credential/policy verdict, not an outage)."""
    response = getattr(exc, 'response', None)
    return isinstance(response, dict) and (response.get('Error') or {}).get('Code') == 'AccessDenied'


def deadline_value(deadline):
    """Resolve a fixed monotonic deadline or a live getter set when stop arrives."""
    return deadline() if callable(deadline) else deadline


def call_until(deadline, fn):
    """Run ``fn`` only inside the remaining stop budget. A call that overruns is abandoned; its result stays unconfirmed."""
    deadline = deadline_value(deadline)
    if deadline is None:
        return fn()
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError('monitor sender stop budget exhausted')
    box = {}

    def run():
        try:
            box['value'] = fn()
        except Exception as exc:
            box['error'] = exc

    worker = threading.Thread(target=run, name='leafquant-sqs-deadline', daemon=True)
    worker.start()
    worker.join(remaining)
    if worker.is_alive():
        raise TimeoutError('monitor sender stop budget exhausted')
    if 'error' in box:
        raise box['error']
    return box.get('value')


def _limit_sqs_io(sqs, remaining):
    """Bound one boto3 SQS call to ``remaining`` seconds and disable SDK retries. Returns a restore callback."""
    endpoint = getattr(sqs, '_endpoint', None)
    session = getattr(endpoint, 'http_session', None)
    manager = getattr(session, '_manager', None)
    if session is None or manager is None or remaining is None:
        return None
    from urllib3.util import Timeout
    old = (session._timeout, manager.connection_pool_kw.get('timeout'), getattr(endpoint, '_needs_retry', None),
           getattr(sqs, '_client_config', None))
    timeout = Timeout(connect=remaining, read=remaining, total=remaining)
    session._timeout = timeout
    manager.connection_pool_kw['timeout'] = timeout
    manager.clear()
    if hasattr(sqs, '_client_config') and sqs._client_config is not None:
        from botocore.config import Config
        sqs._client_config = sqs._client_config.merge(
            Config(connect_timeout=remaining, read_timeout=remaining, retries={'total_max_attempts': 1}))
    if endpoint is not None:
        endpoint._needs_retry = lambda *a, **k: False

    def restore():
        session._timeout, pool_timeout, needs_retry, client_config = old
        session._timeout = old[0]
        manager.connection_pool_kw['timeout'] = pool_timeout
        manager.clear()
        if needs_retry is not None:
            endpoint._needs_retry = needs_retry
        if client_config is not None:
            sqs._client_config = client_config

    return restore


def _invoke_sqs(sqs, payload, deadline):
    current = deadline_value(deadline)
    if current is None:
        return sqs.send_message(**payload)
    remaining = current - time.monotonic()
    if remaining <= 0:
        raise TimeoutError('monitor sender stop budget exhausted')
    restore = _limit_sqs_io(sqs, remaining)
    try:
        if restore is not None:
            return sqs.send_message(**payload)
        try:
            return sqs.send_message(**payload, timeout=remaining)
        except TypeError:
            return sqs.send_message(**payload)
    finally:
        if restore is not None:
            restore()


def sqs_send(sqs, payload, deadline=None):
    """Send one SQS message inside the remaining stop budget. Unconfirmed sends stay in the outbox."""
    boto = getattr(getattr(sqs, '_endpoint', None), 'http_session', None) is not None
    if boto or not callable(deadline):
        return _invoke_sqs(sqs, payload, deadline)
    box = {}

    def run():
        try:
            box['value'] = _invoke_sqs(sqs, payload, deadline)
        except Exception as exc:
            box['error'] = exc

    worker = threading.Thread(target=run, name='leafquant-sqs-deadline', daemon=True)
    worker.start()
    while worker.is_alive():
        current = deadline_value(deadline)
        if current is None:
            worker.join(0.05)
            continue
        remaining = current - time.monotonic()
        if remaining <= 0:
            raise TimeoutError('monitor sender stop budget exhausted')
        worker.join(min(0.05, remaining))
    if 'error' in box:
        raise box['error']
    return box.get('value')


def call_until_stop(stop, drain_seconds, fn, deadline=None):
    """Run ``fn``; once stop is set, the remaining wait cannot exceed the drain budget."""
    box = {}

    def run():
        try:
            box['value'] = fn()
        except Exception as exc:
            box['error'] = exc

    worker = threading.Thread(target=run, name='leafquant-sqs-open', daemon=True)
    worker.start()
    budget = deadline_value(deadline)
    while worker.is_alive():
        live = deadline_value(deadline)
        if live is not None:
            budget = live
        elif budget is None and stop.is_set():
            budget = time.monotonic() + drain_seconds
        if budget is None:
            worker.join(0.05)
            continue
        remaining = budget - time.monotonic()
        if remaining <= 0:
            raise TimeoutError('monitor sender stop budget exhausted')
        worker.join(min(0.05, remaining))
    if 'error' in box:
        raise box['error']
    return box.get('value')


class _StopSignal(threading.Event):
    """Stop flag that arms the absolute drain deadline on the first set()."""

    def __init__(self, owner):
        super().__init__()
        self._owner = owner

    def set(self):
        self._owner._arm_stop_deadline()
        super().set()

from ._diagnostics import LogDiagnostics
from .recovery import RecoveryIndex
from .publications import source_publication, retire_source_sidecars

from .archive_receipt_client import ArchiveReceiptClient
from .source_file_contract import validate_source_receipt, validate_native_time_anchor



# Delivery bookkeeping of a segment is only needed until it is proven archived and its file is gone; a week of
# history is kept for diagnosis, then the rows (a ~30 KiB receipt manifest per segment) are forgotten.
OUTBOX_RETENTION_SECONDS=7*24*3600


class SegmentSender:
    """Native durable batches, one shared v2 writer; old cursor is migration input."""
    def __init__(self,settings,sqs,queue_url,*,receipt_client=None):
        if not settings.receipt_origin or not settings.archive_binding_id:
            raise ValueError('trusted HTTPS receipt origin required for source sender')
        self.settings=settings
        self._sidecar_error=False
        self._bad_segments={}
        self.root=Path(settings.state_dir)
        folder=self.root/'sender';folder.mkdir(parents=True,exist_ok=True)
        old_path=folder/'outbox.sqlite'
        if old_path.exists():
            if old_path.is_symlink():raise ValueError('unsafe sender database')
            legacy=sqlite3.connect(old_path.as_uri()+'?mode=ro',uri=True)
            try:
                if legacy.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='metadata'").fetchone():
                    row=legacy.execute("SELECT value FROM metadata WHERE key='connector_binding'").fetchone()
                    if row and json.loads(row[0])!=[settings.source,settings.strategy_id,settings.account_id,queue_url]:
                        raise ValueError('legacy sender binding changed')
            finally:legacy.close()
        self.receipts=receipt_client or ArchiveReceiptClient(settings.receipt_origin)
        self.recovery=RecoveryIndex.standard(settings)
        self.outbox=RetryingSourceFileSender(folder/'outbox.sqlite',sqs,queue_url,settings.source,settings.strategy_id,settings.account_id,
                                     'public-jsonl-v1',archive_binding_id=settings.archive_binding_id,mode='log',max_retained_bytes=settings.max_disk_bytes,anchor_reader=self._native_anchor,retired_retention_seconds=OUTBOX_RETENTION_SECONDS)

    def _migration_start(self,path):
        db=self.outbox.db
        if db.execute('SELECT 1 FROM source_files WHERE producer=? AND file_id=?',('public-jsonl-v1',path.stem)).fetchone():return None
        if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='cursors'").fetchone():return 0
        row=db.execute('SELECT file_id,offset FROM cursors WHERE path=?',(str(path.resolve()),)).fetchone()
        fingerprint=None
        if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='sealed'").fetchone():
            fingerprint=db.execute('SELECT digest,size FROM sealed WHERE segment=?',(path.name,)).fetchone()
        if row is not None and fingerprint is None:
            raise ValueError('legacy cursor lacks immutable sealed fingerprint; explicit evidence migration required')
        if fingerprint is not None:
            digest=hashlib.sha256();size=0
            with path.open('rb') as stream:
                while block:=stream.read(65536):digest.update(block);size+=len(block)
            if (digest.hexdigest(),size)!=tuple(fingerprint):raise ValueError('legacy sealed source fingerprint changed')
        if row is None:return 0
        if row[0]!=path.stem or not 0<=row[1]<=path.stat().st_size:
            raise ValueError('legacy segment cursor identity changed')
        return row[1]

    def _native_anchor(self,path):
        metadata=path.with_suffix('.native-time.json')
        try:
            from .filesystem import open_read_fd
            fd=open_read_fd(metadata)
            with os.fdopen(fd,'rb') as stream:
                info=os.fstat(stream.fileno())
                if os.name=='nt':
                    from .filesystem import verify_private_fd
                    verify_private_fd(stream.fileno())
                if metadata.is_symlink() or not stat.S_ISREG(info.st_mode) or info.st_nlink!=1 or (os.name!='nt' and stat.S_IMODE(info.st_mode)!=0o600) or info.st_size>1024:
                    raise ValueError('private bounded native anchor required')
                raw=stream.read(1025)
            return validate_native_time_anchor(json.loads(raw))
        except (OSError,ValueError) as exc:raise ValueError('explicit producer native anchor required; historical migration unresolved') from exc

    def _retire_source_metadata(self):
        result=retire_source_sidecars(self.outbox,self.root/'segments')
        self._sidecar_error=result['error']
        return result

    def maintenance_error(self):
        if self._sidecar_error:
            return 'source_sidecar_gc_failed'
        return 'segment_capture_failed' if self._bad_segments else self.outbox.retry_error()

    def _capture_path(self,path):
        anchor=self._native_anchor(path)
        publication=source_publication(path,anchor)
        self.outbox.capture(path,path.stem,sealed=True if publication is None else publication['sealed'],
                            business_start=self._migration_start(path),native_time_anchor=anchor,
                            publication=publication)

    def send_once(self, deadline=None):
        # Existing proven segments can be retired before admitting new ones.
        # A receipt outage must not stop already durable messages being sent.
        receipt_error = None
        current = deadline_value(deadline)
        try:
            self.outbox.poll_receipts(self.receipts,before_collect=self.recovery.preserve,deadline=deadline)
        except Exception as exc:
            receipt_error = exc
        current = deadline_value(deadline)
        if current is not None and time.monotonic() >= current:
            if receipt_error is not None:
                raise receipt_error
            return 0
        self._retire_source_metadata()
        sent=self.outbox.send_once(deadline=deadline)
        bad={}
        for path in sorted((self.root/'segments').glob('*.log')):
            current = deadline_value(deadline)
            if current is not None and time.monotonic() >= current:
                break
            try:
                if path.is_symlink() or not re.fullmatch(r'[a-f0-9]{32}-[0-9]{20}\.log',path.name):
                    raise ValueError('unexpected sealed segment identity')
                self._capture_path(path)
            except Exception as exc:
                # One bad segment must not hold back the segments behind it. It stays untouched in place (never
                # deleted or moved), is retried on every pass and reported through maintenance_error()/health.
                bad[path.name]=type(exc).__name__
                if path.name not in self._bad_segments:
                    logging.getLogger(__name__).error(
                        'sealed segment %s cannot be captured and stays in place (%s); later segments continue',
                        path.name,type(exc).__name__)
        self._bad_segments=bad
        sent+=self.outbox.send_once(deadline=deadline)
        current = deadline_value(deadline)
        if current is None or time.monotonic() < current:
            self.outbox.poll_receipts(self.receipts,before_collect=self.recovery.preserve,deadline=deadline)
        if receipt_error is not None:
            raise receipt_error
        return sent

    def close(self):self.outbox.close()


def require_sqs_dependencies():
    """Validate the optional SDK without creating a client or reading credentials."""
    try:
        import boto3
        from botocore.config import Config
    except ModuleNotFoundError as exc:
        if exc.name not in {'boto3', 'botocore', 'botocore.config'}:
            raise
        raise ImportError("SQS sending requires boto3 and botocore; install the matching local 'trade-learn[nautilus]' source or wheel (sending still requires explicit configuration)") from exc
    return boto3, Config


def client_from_config(path):
    """Explicit send-only credentials; no default AWS chain or S3 client."""
    document = Path(path)
    if os.name=='nt':
        from .filesystem import check_private_path
        check_private_path(document)
    if os.name!='nt' and document.stat().st_mode & 0o077:
        raise ValueError('sender credentials file must be private (0600)')
    value = json.loads(document.read_text())
    if set(value) != {'region', 'queue_url', 'credentials_file'}:
        raise ValueError('invalid sender configuration')
    key_file = Path(value['credentials_file'])
    if os.name=='nt':check_private_path(key_file)
    if not key_file.is_absolute() or (os.name!='nt' and key_file.stat().st_mode & 0o077):
        raise ValueError('private absolute sender credentials path required')
    keys = json.loads(key_file.read_text())
    if (not {'access_key_id', 'secret_access_key'} <= keys.keys()
            or keys.keys() - {'access_key_id', 'secret_access_key', 'session_token'}
            or any(not isinstance(v, str) or not v for v in keys.values())):
        raise ValueError('invalid send-only credential object')
    boto3, Config = require_sqs_dependencies()
    sqs = boto3.client('sqs', region_name=value['region'], aws_access_key_id=keys['access_key_id'],
                       aws_secret_access_key=keys['secret_access_key'], aws_session_token=keys.get('session_token'),
                       config=Config(connect_timeout=5, read_timeout=10, retries={'max_attempts': 1}))
    return sqs, value['queue_url']


class BackgroundSender:
    drain_seconds = 15    # how long a stopping run may keep sending; finish_delivery() waits longer than this

    def __init__(self, settings, client_factory=None, queue_url=None, *, interval=1, flush=None, error_log_interval=60.0):
        self.settings, self.factory, self.queue_url = settings, client_factory, queue_url
        self.interval, self.flush = interval, flush
        self.error_log_interval = float(error_log_interval)
        self._stop_deadline = None
        self._sqs = None
        self._sqs_restore = None
        self.stop = _StopSignal(self)
        self.thread = None
        self._consecutive_errors = 0
        self._denied_streak = 0
        self._last_error_log_at = None
        self._last_error_type = None
        self._diagnostics = LogDiagnostics()
        self._state = {
            'running': False,
            'error': None,
            'error_reason': None,
            'consecutive_errors': 0,
            'stalled': False,
            'sent': 0,
            'checked_at': None,
            'last_success_at': None,
        }

    def _health_path(self):
        state_dir = getattr(self.settings, 'state_dir', None)
        if not state_dir:
            return None
        return Path(state_dir) / 'sender' / 'health.json'

    def _write_health_file(self):
        path = self._health_path()
        if path is None:
            return
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(f'.health.{os.getpid()}.{threading.get_ident()}.tmp')
            payload = json.dumps(self.health(), sort_keys=True, separators=(',', ':'))
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, 'w', encoding='utf-8') as file:
                file.write(payload)
            os.replace(tmp, path)
        except OSError:
            self._diagnostics.report('health_write_failed')

    def _record_error_log(self, err_type, reason):
        now = time.monotonic()
        if (
            self._consecutive_errors == 1
            or self._last_error_type != err_type
            or self._last_error_log_at is None
            or (now - self._last_error_log_at) >= self.error_log_interval
        ):
            _logger.error(
                'monitor_sender_failed error_type=%s consecutive=%d reason=%s',
                err_type,
                self._consecutive_errors,
                reason,
            )
            self._last_error_log_at = now
            self._last_error_type = err_type

    def start(self):
        if self.thread is not None:
            raise RuntimeError('sender already started')
        self.thread = threading.Thread(target=self._run, name='leafquant-sqs-sender', daemon=True)
        self.thread.start()

    def _open_sender(self, deadline=None):
        """The one SQS client + outbox construction path, including a stop that arrives during startup."""
        if self.factory is None:
            sqs, url = call_until_stop(self.stop, self.drain_seconds,
                                       lambda: client_from_config(self.settings.sender_config), deadline)
        else:
            sqs = call_until_stop(self.stop, self.drain_seconds, self.factory, deadline)
            url = self.queue_url
        self._sqs = sqs
        if self._stop_deadline is not None:
            remaining = max(self._stop_deadline - time.monotonic(), 0.001)
            self._sqs_restore = _limit_sqs_io(sqs, remaining)
        return SegmentSender(self.settings, sqs, url)

    def _run(self):
        sender = None
        try:
            while not self.stop.is_set():
                try:
                    if sender is None:
                        sender = self._open_sender(self._live_deadline)
                    if self.factory is not None and self.stop.is_set():
                        break
                    flush_error = None
                    if self.flush is not None:
                        try:
                            self.flush()  # Native barrier releases GIL; callback never waits for SQS.
                        except Exception as exc:
                            # Sealed files remain independently eligible for proof-gated GC.
                            # Preserve the recorder failure in health even if delivery succeeds.
                            flush_error = type(exc).__name__
                    if self.factory is not None and self.stop.is_set():
                        break
                    count = sender.send_once(deadline=self._live_deadline)
                    now = time.time()
                    err = flush_error or sender.maintenance_error()
                    if err:
                        self._consecutive_errors += 1
                        self._record_error_log(err, err)
                        self._state.update(
                            running=True,
                            error=err,
                            error_reason=err,
                            consecutive_errors=self._consecutive_errors,
                            stalled=True,
                            sent=self._state['sent'] + count,
                            checked_at=now,
                        )
                    else:
                        self._consecutive_errors = 0
                        self._denied_streak = 0
                        self._last_error_log_at = None
                        self._last_error_type = None
                        self._state.update(
                            running=True,
                            error=None,
                            error_reason=None,
                            consecutive_errors=0,
                            stalled=False,
                            sent=self._state['sent'] + count,
                            checked_at=now,
                            last_success_at=now,
                        )
                    self._write_health_file()
                except Exception as exc:
                    denied = _is_access_denied(exc)
                    err_type = SEND_DENIED if denied else type(exc).__name__
                    reason = SEND_DENIED_MESSAGE if denied else _safe_error_reason(exc)
                    self._consecutive_errors += 1
                    self._denied_streak = self._denied_streak + 1 if denied else 0
                    if denied:
                        # A verdict, not an outage: say it once per state change (not every retry); never stop the strategy.
                        if self._last_error_type != SEND_DENIED:
                            _logger.error('monitor_sender_failed error_type=%s reason=%s', err_type, reason)
                            self._diagnostics.report(SEND_DENIED)
                            self._last_error_type = SEND_DENIED
                    else:
                        self._record_error_log(err_type, reason)
                    self._state.update(
                        running=True,
                        error=err_type,
                        error_reason=reason,
                        consecutive_errors=self._consecutive_errors,
                        stalled=True,
                        checked_at=time.time(),
                    )
                    self._write_health_file()
                    if self.factory is not None and sender is not None:
                        sender.close()
                        sender = None
                self.stop.wait(DENIED_RETRY_SECONDS[min(self._denied_streak, len(DENIED_RETRY_SECONDS)) - 1]
                               if self._denied_streak else self.interval)
        finally:
            if self.stop.is_set() and not self._denied_streak:
                self._arm_stop_deadline()
                deadline = self._stop_deadline
                try:
                    if sender is None:
                        sender = self._open_sender(deadline)
                    self._drain(sender, deadline)
                except Exception as exc:
                    self._state.update(error=type(exc).__name__, error_reason=_safe_error_reason(exc), stalled=True,
                                       checked_at=time.time())
                    self._record_error_log(type(exc).__name__, self._state['error_reason'])
            if sender is not None:
                sender.close()
            self._state['running'] = False
            self._write_health_file()

    def _drain(self, sender, deadline):
        """The logger seals its last segment before it asks the sender to stop: ship what is left, for a bounded time.
        Anything not sent (offline, too slow) stays in the local log and outbox and goes out on the next start."""
        try:
            while time.monotonic() < deadline:
                count = sender.send_once(deadline=deadline)
                if not count:
                    return
                self._state['sent'] += count
        except Exception as exc:
            self._state.update(error=type(exc).__name__, error_reason=_safe_error_reason(exc), stalled=True,
                               checked_at=time.time())
            self._record_error_log(type(exc).__name__, self._state['error_reason'])

    def health(self):
        return dict(self._state, degraded=self._diagnostics.counts())

    def _arm_stop_deadline(self):
        if self._stop_deadline is None:
            self._stop_deadline = time.monotonic() + self.drain_seconds
            if self._sqs is not None and self._sqs_restore is None:
                remaining = max(self._stop_deadline - time.monotonic(), 0.001)
                self._sqs_restore = _limit_sqs_io(self._sqs, remaining)

    def _live_deadline(self):
        return self._stop_deadline

    def close(self, timeout=30):
        self.stop.set()
        if self.thread is not None:
            self.thread.join(timeout)
            if self.thread.is_alive():
                raise TimeoutError('SQS sender is still draining; raw segments retained')
