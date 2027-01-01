"""Explicit send-only SQS configuration for Cerebro's optional monitor.

No platform token, configuration HTTP endpoint, default AWS identity chain or
credential file is used. Source bytes, outbox and proof-gated GC stay unchanged.
"""
from dataclasses import replace
import logging
import re
from urllib.parse import urlsplit

from ._diagnostics import LogDiagnostics
from .sender import BackgroundSender, require_sqs_dependencies


class MonitorBindingUnavailable(RuntimeError):
    """Remote delivery has no verified queue/archive registration."""


class MonitorBindingRejected(MonitorBindingUnavailable):
    """The platform answered and this machine refused the answer; the message says which check."""


class MonitorBindingRefused(RuntimeError):
    """The platform refused this strategy ID for these credentials (a verdict, not an outage): the run must not start
    as if it were registered."""


def _https(value, *, origin=False):
    if not isinstance(value, str) or any(ord(c) <= 32 or ord(c) == 127 for c in value):
        raise ValueError('fixed HTTPS monitor destination required')
    parsed = urlsplit(value)
    if (parsed.scheme != 'https' or not parsed.hostname or parsed.username is not None
            or parsed.password is not None or parsed.query or parsed.fragment
            or origin and parsed.path not in ('', '/')):
        raise ValueError('fixed HTTPS monitor destination required')
    _ = parsed.port
    return parsed


class MonitorConnection:
    """Inert, per-run SQS settings; only a sender worker creates the AWS client."""
    def __init__(self, credentials, receipt_origin=None, archive_binding_id=None, endpoint=None):
        # ``endpoint`` is not user configuration: the platform returns the queue address in the handshake. Only a caller
        # that already holds a complete trusted registration (queue + receipt origin + archive binding) passes it.
        self.endpoint = self.region = None
        if endpoint is not None:
            self._set_queue(endpoint)
        elif receipt_origin is not None or archive_binding_id is not None:
            raise ValueError('a trusted registration needs its queue address')
        if (not isinstance(credentials, dict) or not {'access_key_id', 'secret_access_key'} <= set(credentials)
                or set(credentials) - {'access_key_id', 'secret_access_key', 'session_token'}
                or any(not isinstance(v, str) or not v or len(v) > 4096
                       or any(ord(c) <= 32 or ord(c) == 127 for c in v) for v in credentials.values())):
            raise ValueError('explicit restricted AWS sending credentials required')
        if receipt_origin is not None or archive_binding_id is not None:
            _https(receipt_origin, origin=True)
            if not isinstance(archive_binding_id, str) or re.fullmatch('[A-Za-z0-9_-]{1,128}', archive_binding_id) is None:
                raise ValueError('trusted archive binding required')
        self.receipt_origin, self.archive_binding_id = receipt_origin, archive_binding_id
        self._credentials = dict(credentials)
        self._client = None
        self._drain_client = None
        self._closed = False

    def _set_queue(self, endpoint):
        queue = _https(endpoint)
        match = re.fullmatch(r'sqs\.([a-z]{2}(?:-[a-z]+)+-[0-9])\.amazonaws\.com(?:\.cn)?', queue.netloc)
        if match is None or re.fullmatch(r'/[0-9]{12}/[A-Za-z0-9_-]{1,80}(?:\.fifo)?', queue.path) is None:
            raise ValueError('exact AWS SQS queue URL required')
        region = match.group(1)
        if queue.netloc.endswith('.com.cn') != region.startswith('cn-'):
            raise ValueError('SQS region and partition differ')
        self.endpoint, self.region = endpoint, region

    @classmethod
    def from_options(cls, options):
        if isinstance(options, dict) and 'endpoint' in options:
            raise ValueError('monitor endpoint is no longer configurable: the platform returns the queue address; '
                             'pass only credentials')
        if not isinstance(options, dict) or set(options) != {'credentials'}:
            raise ValueError('monitor requires credentials; platform token is not SQS authorization')
        if not isinstance(options['credentials'], dict) or set(options['credentials']) != {'access_key_id', 'secret_access_key'}:
            raise ValueError('monitor credentials require access_key_id and secret_access_key')
        return cls(**options)

    def client(self, drain=False):
        if self._closed:
            raise RuntimeError('monitor connection closed')
        if drain:
            if self._drain_client is None:
                self._drain_client = self._make_client(connect_timeout=3, read_timeout=3)
            return self._drain_client
        if self._client is None:
            self._client = self._make_client(connect_timeout=5, read_timeout=10)
        return self._client

    def _make_client(self, *, connect_timeout, read_timeout):
        boto3, config = require_sqs_dependencies()
        keys = self._credentials
        return boto3.client('sqs', region_name=self.region,
            aws_access_key_id=keys['access_key_id'], aws_secret_access_key=keys['secret_access_key'],
            aws_session_token=keys.get('session_token'),
            config=config(connect_timeout=connect_timeout, read_timeout=read_timeout,
                          retries={'total_max_attempts': 1}))

    def bind(self, settings):
        if self._closed:
            raise RuntimeError('monitor connection closed')
        if self.receipt_origin is None or self.archive_binding_id is None:
            from ._monitor_binding import resolve
            # The scope is only the strategy ID resolved for this run; the platform decides queue and receipt origin.
            registration = resolve(self._credentials, settings.strategy_id)
            self._set_queue(registration['queue_url'])
            self.receipt_origin = registration['receipt_origin']
            self.archive_binding_id = registration['archive_binding_id']
        require_sqs_dependencies()  # Fail before creating recorder/state or threads.
        bound = replace(settings, sender_config=self.endpoint,
                        receipt_origin=self.receipt_origin, archive_binding_id=self.archive_binding_id)
        def factory(current, *, flush):
            if current != bound:
                raise ValueError('monitor transport identity changed')
            return BackgroundSender(current, client_factory=self.client, queue_url=self.endpoint, flush=flush)
        return bound, factory

    def close(self):
        self._closed = True
        self._credentials.clear()
        for attr in ('_client', '_drain_client'):
            client = getattr(self, attr)
            if client is not None:
                try:
                    client.close()
                finally:
                    setattr(self, attr, None)


class BindingRetry:
    """Background re-attempts of the registration handshake after ``MonitorBindingUnavailable`` (a timeout is not a
    verdict). The run keeps writing its local log meanwhile and never waits; once the binding is verified the sender
    is attached and ships the local segments from the persisted breakpoint. One implementation for every run."""
    DELAYS = (1, 2, 4, 8, 16, 32, 64, 128, 256, 300)
    REJECTED_DELAY = 30  # the platform is up and answering: a local check that fails can be retried soon

    def __init__(self, connection, settings, attach, *, delays=None):
        import threading
        self.connection, self.settings, self.attach = connection, settings, attach
        self.delays = tuple(self.DELAYS if delays is None else delays)
        self.stopped = threading.Event()
        self.bound = threading.Event()
        self.attempts = 0
        self.thread = None
        self.diagnostics = LogDiagnostics()

    def start(self):
        import threading
        self.thread = threading.Thread(target=self._run, name='leafquant-monitor-binding', daemon=True)
        self.thread.start()
        return self

    def stop(self, timeout=10):
        self.stopped.set()
        if self.thread is not None and self.thread is not __import__('threading').current_thread():
            self.thread.join(timeout)

    def _run(self):
        rejected = False
        while not self.stopped.is_set():
            delay = self.delays[min(self.attempts, len(self.delays) - 1)]
            if rejected:
                delay = min(delay, self.REJECTED_DELAY)
            if self.stopped.wait(delay):
                return
            self.attempts += 1
            try:
                bound, factory = self.connection.bind(self.settings)
            except MonitorBindingRejected as error:
                if not rejected:
                    logging.getLogger(__name__).warning('%s', error)
                rejected = True
                self.diagnostics.report('binding_rejected_by_local_check')
                continue
            except MonitorBindingUnavailable:
                rejected = False
                self.diagnostics.report('binding_unavailable')
                continue
            except Exception:  # Permanent binding failure; the local writer can keep running.
                self.diagnostics.report('binding_failed')
                return
            if self.stopped.is_set():
                return
            try:
                self.attach(bound, factory)
            except Exception:  # Attaching the optional sender cannot stop the local writer.
                self.diagnostics.report('sender_attach_failed')
                return
            self.bound.set()
            return
