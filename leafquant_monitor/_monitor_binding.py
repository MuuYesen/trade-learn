"""Private monitor registration discovery using the registered IAM user's proof.

Only the fixed Sentinel TLS authority receives a locally signed fixed STS
request. No secret, platform bearer, arbitrary URL, AWS permission or account
identity is provisioned here. An unverified response never configures a sender.
"""
import datetime as dt
from email.utils import parsedate_to_datetime
import hashlib
import hmac
import http.client
import json
import logging
import re
import ssl
import time

_AUTHORITY = 'sentinel.leafquant.com'
_STS_HOST = 'sts.ap-southeast-1.amazonaws.com'
_STS_BODY = 'Action=GetCallerIdentity&Version=2011-06-15'
_LIMIT = 24576


def _deny():
    from .bootstrap import MonitorBindingUnavailable
    raise MonitorBindingUnavailable('trusted monitor archive registration unavailable; local logs retained, remote delivery disabled')


def _reject(reason):
    """The platform answered, and this machine's own check refused the answer: say which check."""
    from .bootstrap import MonitorBindingRejected
    raise MonitorBindingRejected(f'monitor registration rejected by the local check ({reason}); local logs retained, '
                                 f'retrying / 平台返回的登记信息未通过本机校验（{reason}）；日志保留在本地，稍后重试')


def _server_time(response):
    """The platform's clock from the response ``Date`` header, or None."""
    try:
        return parsedate_to_datetime(response.getheader('Date')).timestamp()
    except (TypeError, ValueError, OverflowError):
        return None


def _clock_reject(seconds):
    n = abs(int(round(seconds)))
    from .bootstrap import MonitorBindingRejected
    raise MonitorBindingRejected(
        f'本机时间与平台相差 {n} 秒，请校准系统时间；日志保留在本地，远程发送关闭 / '
        f'local clock differs from the platform by {n} s; calibrate the system clock')


def _missing_date_reject():
    from .bootstrap import MonitorBindingRejected
    raise MonitorBindingRejected(
        '平台响应没有时间，无法核对本机时间；日志保留在本地，远程发送关闭 / '
        'platform response has no time; cannot check the local clock')


def _corrected_now(server_time):
    """Local time shifted by the platform Date offset. Missing Date or >5 min skew is a hard reject."""
    local = time.time()
    if server_time is None:
        _missing_date_reject()
    skew = server_time - local
    if abs(skew) > 300:
        _clock_reject(skew)
    return local + skew


def _refuse():
    from .bootstrap import MonitorBindingRefused
    raise MonitorBindingRefused(
        'the platform refused this strategy: its class name is already used by another strategy, not registered for these '
        'credentials, or the credentials are not valid / 平台拒绝该策略（类名重名、非本客户或凭据无效）；'
        '同类多实例请改类名')


def _post(path, value, deadline):
    """``(body, platform time or None)``."""
    # http.client neither follows redirects nor consumes environment proxies.
    def remaining():
        seconds = deadline-time.monotonic()
        if seconds <= 0:
            _deny()
        return min(3, seconds)
    connection = http.client.HTTPSConnection(_AUTHORITY, timeout=remaining(),
                                            context=ssl.create_default_context())
    response = None
    try:
        connection.connect()
        # Keep the socket while a Connection: close response still owns its
        # file handle. Reapply the *remaining* total budget before every read.
        sock = connection.sock
        sock.settimeout(remaining())
        connection.request('POST', path, body=json.dumps(value,separators=(',',':')),
                           headers={'Content-Type':'application/json','Accept':'application/json'})
        sock.settimeout(remaining())
        response = connection.getresponse()
        if response.status == 403:
            _refuse()
        if response.status != 200 or response.getheader('Content-Type','').split(';')[0].strip().lower() != 'application/json':
            _deny()
        body = bytearray()
        while True:
            sock.settimeout(remaining())
            chunk = response.read1(min(4096,_LIMIT+1-len(body)))
            if not chunk:
                break
            body.extend(chunk)
            if len(body)>_LIMIT:
                _deny()
        if time.monotonic() >= deadline:
            _deny()
        result = json.loads(body)
        if not isinstance(result,dict):
            _deny()
        return result,_server_time(response)
    finally:
        if response is not None:
            response.close()
        connection.close()


def _sign(credentials, challenge, deny=_deny, at=None):
    """Sign the fixed STS GetCallerIdentity challenge; `deny` is raised for anything unexpected (shared with tradelearn.sentinel).
    ``at``: the platform's time when known, so a wrong local clock cannot make the signature look expired."""
    if (not isinstance(credentials,dict) or set(credentials)!={'access_key_id','secret_access_key'}
            or not re.fullmatch(r'AKIA[A-Z0-9]{16}',str(credentials.get('access_key_id','')))
            or any(not isinstance(v,str) or not v or len(v)>4096 or re.search(r'[\x00-\x20\x7f]',v) for v in credentials.values())):
        deny()
    if (not isinstance(challenge,dict) or set(challenge)!={'protocol','challenge_id','expires_in','method','url','body','region','headers'}
            or challenge['protocol']!='leafquant.sts.v1' or type(challenge['expires_in']) is not int or challenge['expires_in']!=60
            or not re.fullmatch(r'[a-f0-9]{8}-[a-f0-9]{4}-[1-5][a-f0-9]{3}-[89ab][a-f0-9]{3}-[a-f0-9]{12}',str(challenge['challenge_id']))
            or challenge['method']!='POST' or challenge['url']!='https://'+_STS_HOST+'/'
            or challenge['body']!=_STS_BODY or challenge['region']!='ap-southeast-1'):
        deny()
    headers=challenge['headers']
    if (not isinstance(headers,dict) or set(headers)!={'host','content-type','x-leafquant-context'}
            or headers['host']!=_STS_HOST or headers['content-type']!='application/x-www-form-urlencoded; charset=utf-8'
            or not re.fullmatch(r'[a-f0-9]{64}',str(headers['x-leafquant-context']))):
        deny()
    date=(dt.datetime.now(dt.timezone.utc) if at is None
          else dt.datetime.fromtimestamp(at,dt.timezone.utc)).strftime('%Y%m%dT%H%M%SZ')
    headers={**headers,'x-amz-date':date}
    names=';'.join(sorted(headers))
    canonical='POST\n/\n\n'+''.join(k+':'+headers[k]+'\n' for k in sorted(headers))+'\n'+names+'\n'+hashlib.sha256(_STS_BODY.encode()).hexdigest()
    scope=date[:8]+'/ap-southeast-1/sts/aws4_request'
    message='AWS4-HMAC-SHA256\n'+date+'\n'+scope+'\n'+hashlib.sha256(canonical.encode()).hexdigest()
    key=('AWS4'+credentials['secret_access_key']).encode()
    for part in (date[:8],'ap-southeast-1','sts','aws4_request'):
        key=hmac.new(key,part.encode(),hashlib.sha256).digest()
    signature=hmac.new(key,message.encode(),hashlib.sha256).hexdigest()
    headers['authorization']='AWS4-HMAC-SHA256 Credential='+credentials['access_key_id']+'/'+scope+', SignedHeaders='+names+', Signature='+signature
    return {'challenge_id':challenge['challenge_id'],'headers':headers}


def resolve(credentials, strategy_id):
    """Return a short-lived verified registration (with the platform's queue address), or retain local-only operation.
    The scope is ``{audience, strategy_id}`` only; a refusal (HTTP 403) raises ``MonitorBindingRefused``."""
    from .bootstrap import MonitorBindingRefused, MonitorBindingUnavailable, _https
    try:
        # Reject non-registered key kinds before requesting a challenge.
        if not re.fullmatch(r'AKIA[A-Z0-9]{16}',str(credentials.get('access_key_id',''))):
            _deny()
        if (not isinstance(strategy_id,str) or not 0<len(strategy_id)<=256 or strategy_id!=strategy_id.strip()
                or re.search(r'[\x00-\x1f\x7f]',strategy_id)):
            _deny()
        deadline=time.monotonic()+5
        scope={'audience':'leafquant-monitor','strategy_id':strategy_id}
        challenge,challenged_at=_post('/api/monitor/challenge',scope,deadline)
        proof=_sign(credentials,challenge,at=_corrected_now(challenged_at))
        result,answered_at=_post('/api/monitor/binding',{'scope':scope,'proof':proof},deadline)
        now=_corrected_now(answered_at)
        if abs(now-time.time())>5:
            logging.getLogger(__name__).warning('本机时钟比平台%s %.0f 秒（请校时） / local clock is %.0f s %s the platform',
                                                '慢' if now>time.time() else '快',abs(now-time.time()),
                                                abs(now-time.time()),'behind' if now>time.time() else 'ahead of')
        if (set(result)!={'protocol','queue_url','receipt_origin','archive_binding_id','expires_at'}
                or result['protocol']!='leafquant.monitor-binding.v1'):
            _reject('unexpected registration fields or protocol')
        if (not isinstance(result['queue_url'],str)
                or not re.fullmatch(r'https://sqs\.ap-southeast-1\.amazonaws\.com/[0-9]{12}/[A-Za-z0-9_-]{1,80}(?:\.fifo)?',result['queue_url'])):
            _reject('queue address')
        # The Date header drops the fraction of a second, so the 60 s window gets one more.
        if type(result['expires_at']) is not int or not now<result['expires_at']<=now+61:
            _reject('registration expired or valid too long')
        if (not isinstance(result['archive_binding_id'],str)
                or not re.fullmatch(r'[A-Za-z0-9_-]{1,128}',result['archive_binding_id'])):
            _reject('archive binding')
        try:
            _https(result['receipt_origin'],origin=True)
        except ValueError:
            _reject('receipt address')
        return result
    except (MonitorBindingUnavailable, MonitorBindingRefused):
        raise
    except Exception:
        # Neither signed headers nor connection/response text reach diagnostics.
        _deny()
