"""Standard stop/refusal events of a TradeLearn run: one ``exception`` record in the customer's own trading log.

Every reason a run does not trade or stops (recovery refused, node cannot start, credentials unavailable, preflight
failed, retries exhausted, window closed) is written here, so the customer reads *why* from the log they already have
(Ledger shows ``exception`` records as the run's abnormal events). Strategies never format these records themselves.

* ``record_stop(logger, error)`` — inside a run, on the host's logger (used by the Store on every abnormal end).
* ``record_run_event(settings, operation, ...)`` — outside a run (no node yet / node gone): open the log, write one
  record, close it. Both never raise: reporting a failure must not hide the failure.

Each is followed by a ``lifecycle`` ``stopped`` record (reason = ``reason_code``). Only existing record kinds are used.

Fields: ``operation`` (what was being done), ``exception_type``, ``category`` (network | auth | credential_missing |
server | config_mismatch | recovery | unknown), ``reason_code``, ``reason`` (plain-language sentence, zh / en) and any
scalar facts (``batch_id``, ``attempts``, ``elapsed_s`` ...). Never a credential, a response body or a traceback.
"""
from __future__ import annotations

import logging

_NETWORK = {'EndpointConnectionError', 'ConnectTimeoutError', 'ReadTimeoutError', 'ConnectionError', 'TimeoutError',
            'ProxyConnectionError', 'NewConnectionError', 'ConnectionClosedError', 'gaierror', 'SSLError',
            'ConnectionResetError', 'ConnectionRefusedError', 'BrokenPipeError', 'HTTPClientError', 'TimeoutExpired'}

# (substring of the exception message, reason_code, category, plain-language reason). Messages are TradeLearn's own.
_KNOWN = (
    ('recovery has no authoritative native order', 'RECOVERY_NO_NATIVE_ORDER', 'recovery',
     '恢复失败：券商侧查不到本批次已记录的订单，已停止，未下单 / Recovery failed: the broker has no record of the persisted order; stopped without trading'),
    ('earlier phase requires native terminal fill reconciliation', 'RECOVERY_PHASE_UNSETTLED', 'recovery',
     '恢复失败：上一阶段订单未在券商侧终结，已停止，未下单 / Recovery failed: the previous phase is not settled at the broker; stopped without trading'),
    ('persisted intents require native order reconciliation', 'RECOVERY_UNRECONCILED', 'recovery',
     '恢复失败：已记录的订单意图无法与券商核对，已停止，未下单 / Recovery failed: persisted intents cannot be reconciled with the broker; stopped without trading'),
    ('unconfirmed previous batch', 'PREVIOUS_BATCH_UNCONFIRMED', 'recovery',
     '上一批次状态未确认，已停止，未下单 / The previous batch is unconfirmed; stopped without trading'),
    ('business Runtime failed', 'RUNTIME_FAILED', 'recovery',
     '业务运行时失败，需要对账后再启动 / The business runtime failed; reconcile before restarting'),
)
_CATEGORY_TEXT = {
    'network': '网络不通或超时 / Network unreachable or timed out',
    'auth': '凭据被拒绝 / Credentials were rejected',
    'credential_missing': '凭据缺失 / Credentials are missing',
    'server': '服务端暂时不可用 / The remote service is unavailable',
    'config_mismatch': '配置或凭据结构无效 / Configuration or credential structure is invalid',
}


def _category(error):
    declared = getattr(error, 'category', None)
    if isinstance(declared, str) and declared:
        return declared
    names = {cls.__name__ for cls in type(error).__mro__}
    if names & _NETWORK:
        return 'network'
    if names & {'ValueError', 'JSONDecodeError', 'TypeError'}:
        return 'config_mismatch'
    return 'unknown'


def describe_failure(error, operation='run_failed', **facts):
    """The ``exception`` record fields for ``error`` (see the module doc)."""
    message = str(error)[:300]
    code = getattr(error, 'reason_code', None)
    category = _category(error)
    reason = _CATEGORY_TEXT.get(category, '运行异常 / Run failed')
    for needle, known_code, known_category, text in _KNOWN:
        if needle in message:
            code, category, reason = code or known_code, known_category, text
            break
    fields = dict(operation=operation, exception_type=getattr(error, 'cause_type', None) or type(error).__name__,
                  category=category, reason_code=code or f'EXC_{type(error).__name__}', reason=reason)
    detail = getattr(error, 'detail', None)
    if detail:
        fields['detail'] = str(detail)[:200]
    for source in (getattr(error, 'log_facts', None) or {}, facts):
        fields.update({key: value for key, value in dict(source).items()
                       if isinstance(value, (str, int, float, bool)) and value is not None})
    fields['reason'] = _with_facts(fields['reason'], fields)
    return fields


_FACT_LABELS = (('batch_id', '批次'), ('attempts', '尝试'), ('elapsed_s', '耗时秒'), ('category', '类别'), ('detail', '详情'))


def _with_facts(reason, fields):
    """Readers show ``operation``, ``exception_type`` and ``reason`` of an ``exception`` record, so the key parameters
    ride in the reason text too (they stay separate fields for machines)."""
    parts = [f'{label} {fields[key]}' for key, label in _FACT_LABELS if fields.get(key) not in (None, '')]
    return f'{reason} [{"; ".join(parts)}]' if parts else reason


def _stopped(logger, fields):
    """The run's exit as a ``lifecycle`` ``stopped`` record carrying the reason code (a whitelisted phase)."""
    writer = getattr(logger, 'log_lifecycle', None)
    if writer is not None:
        try:
            writer('stopped', reason=str(fields.get('reason_code'))[:200])
        except Exception:
            logging.getLogger(__name__).warning('lifecycle stopped could not be written to the trading log', exc_info=False)


def record_stop(logger, error, operation='run_failed', **facts):
    """Write the stop reason on a live run's logger; True when written. At most once per error object."""
    if logger is None or getattr(error, '_lq_stop_recorded', False):
        return False
    try:
        fields = describe_failure(error, operation, **facts)
        logger.record('exception', fields)
        error._lq_stop_recorded = True
        _stopped(logger, fields)
        return True
    except Exception:  # reporting must never replace the original failure
        logging.getLogger(__name__).warning('stop reason could not be written to the trading log', exc_info=False)
        return False


def record_run_event(settings, operation, error=None, *, reason=None, reason_code=None, **facts):
    """Outside a run: open the trading log of ``settings`` (a ``MonitorSettings``), write one record, close it."""
    try:
        from .logger import TradeLogger
        fields = describe_failure(error, operation, **facts) if error is not None else dict(operation=operation, **facts)
        if reason is not None:
            fields['reason'] = _with_facts(reason, fields)
        if reason_code is not None:
            fields['reason_code'] = reason_code
        fields.setdefault('exception_type', operation.upper())
        logger = TradeLogger(settings)
        try:
            logger.record('exception', fields)
            _stopped(logger, fields)
        finally:
            logger.close()
        return True
    except Exception:
        logging.getLogger(__name__).warning('run event could not be written to the trading log', exc_info=False)
        return False
