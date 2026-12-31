"""Compact exact strategy recovery facts, written only before proven raw GC.

Not a second cloud writer. The trading callback never opens this database.
"""
import json
import os
from pathlib import Path
import sqlite3
import time
import base64
import hashlib
import zlib

KINDS={'order_intent','order_filled','order_fill_voided'}
# The index is a sliding window over the raw-log retention (30 days), not a forever-growing archive: a strategy that
# trades ~3k orders a day holds ~200k compact facts (~350 MB measured on a demo account) in that window, so the byte budget
# and the identity count leave about 80% headroom; emptied pages are returned to the filesystem after every sweep. Facts older than the window are dropped by ``_maintain`` before the budget check.
RETENTION_SECONDS=30*24*3600
MAX_BYTES=640*1024*1024
IDENTITY_FACTOR=3
RECENT_ORDERS=4096  # accepted orders whose ids are kept (MonitorSettings.capacity's default, the same day of orders)


class RecoveryIndex:
    """Exact restart facts of the trading log format: the order reference an ``order_intent`` carried and every
    ``order_filled`` (revisions, execution identity). Lines carry no identity; the index belongs to one state
    directory and one binding, and a line is keyed by ``<run>:<seq>``."""
    def __init__(self,settings,*,retention_seconds=None,max_bytes=None):
        if retention_seconds is not None and (type(retention_seconds) is not int or retention_seconds<=0):raise ValueError('explicit positive recovery retention required')
        if max_bytes is not None and (type(max_bytes) is not int or not 0<max_bytes<=MAX_BYTES):raise ValueError('bounded recovery budget required')
        self.max_bytes=max_bytes
        self.retention_seconds=retention_seconds
        self.settings=settings
        self.path=Path(settings.state_dir)/'recovery.sqlite'
        self.binding=json.dumps([settings.source,settings.strategy_id,settings.account_id,
                                 settings.framework_strategy_id,settings.framework_account_id],separators=(',',':'))

    @classmethod
    def standard(cls,settings):
        """The index every sender and replay uses: the 30-day window and the full byte budget."""
        return cls(settings,retention_seconds=RETENTION_SECONDS,max_bytes=MAX_BYTES)

    @staticmethod
    def record_key(line):
        return f"{line['run']}:{line['seq']}"

    @staticmethod
    def _compact(line):
        """The line itself when it is a restart fact, else None (an intent only matters with a reference)."""
        kind=line.get('kind')
        if kind not in KINDS:return None
        if kind=='order_intent' and 'reference_id' not in line.get('p',{}):return None  # order_accepted carries the ids
        return line

    @staticmethod
    def _pack(line):
        raw=json.dumps(line,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
        if len(raw)>96*1024:raise ValueError('recovery fact exceeds source line bound')
        encoded=dict(kind=line['kind'],obs=line.get('obs'),record_id=RecoveryIndex.record_key(line),
            _recovery_zlib_v1=dict(raw_length=len(raw),sha256=hashlib.sha256(raw).hexdigest(),
                data=base64.b64encode(zlib.compress(raw,6)).decode()))
        return json.dumps(encoded,sort_keys=True,separators=(',',':'),allow_nan=False)

    @staticmethod
    def _unpack(body):
        value=json.loads(body)
        envelope=value['_recovery_zlib_v1'];length=envelope['raw_length']
        if type(length) is not int or not 0<length<=96*1024:raise ValueError('invalid recovery length')
        compressed=base64.b64decode(envelope['data'],validate=True);decoder=zlib.decompressobj()
        raw=decoder.decompress(compressed,96*1024+1)
        if (not decoder.eof or decoder.unused_data or decoder.unconsumed_tail or len(raw)!=length
                or hashlib.sha256(raw).hexdigest()!=envelope['sha256']):raise ValueError('invalid recovery encoding')
        line=json.loads(raw)
        if (line.get('kind'),line.get('obs'),RecoveryIndex.record_key(line))!=(value.get('kind'),value.get('obs'),value.get('record_id')):
            raise ValueError('recovery envelope binding changed')
        return line

    def _maintain(self,db):
        # facts is a derived restart index, never the raw business archive. Rows written by the legacy format have no
        # ``obs`` and are dropped once at the format switch (the switch happens flat, with no open orders).
        db.execute("DELETE FROM facts WHERE json_extract(body,'$.obs') IS NULL")
        if self.retention_seconds is not None:
            cutoff=time.time_ns()-self.retention_seconds*1_000_000_000
            db.execute("DELETE FROM facts WHERE json_extract(body,'$.obs')<?",(cutoff,))

    def _open(self):
        if self.path.is_symlink():raise ValueError('unsafe strategy recovery index')
        db=sqlite3.connect(self.path)
        os.chmod(self.path,0o600);db.execute('PRAGMA synchronous=FULL')
        # Of an accepted order only its two ids are kept, for the most recent RECENT_ORDERS: enough to recognise an
        # own order that fills while the process is down, at a few hundred KB instead of a line per order for 30 days.
        db.execute('CREATE TABLE IF NOT EXISTS recent_orders(ordinal INTEGER PRIMARY KEY AUTOINCREMENT,client_id TEXT UNIQUE NOT NULL,venue_id TEXT)')
        db.executescript('CREATE TABLE IF NOT EXISTS binding(value TEXT NOT NULL); CREATE TABLE IF NOT EXISTS facts(ordinal INTEGER PRIMARY KEY AUTOINCREMENT,record_id TEXT UNIQUE NOT NULL,body TEXT NOT NULL);')
        with db:
            row=db.execute('SELECT value FROM binding').fetchone()
            if row is None:db.execute('INSERT INTO binding VALUES(?)',(self.binding,))
            elif row[0]!=self.binding:db.close();raise ValueError('strategy recovery binding changed')
        with db:self._maintain(db)
        from tradelearn_runtime.sqlite_space import reclaim
        reclaim(db)
        return db

    def preserve(self,path):
        db=self._open()
        try:
            with db,Path(path).open('rb') as stream:
                total=db.execute('SELECT coalesce(sum(length(CAST(body AS BLOB))),0) FROM facts').fetchone()[0]
                count=db.execute('SELECT count(*) FROM facts').fetchone()[0]
                budget=min(self.settings.max_disk_bytes if self.max_bytes is None else self.max_bytes,MAX_BYTES)
                while raw:=stream.readline(96*1024+1):
                    if not raw.endswith(b'\n'):
                        # Only the final unterminated tail is archive_only. A later
                        # LF means a malformed/oversize complete record, never ignored.
                        while rest:=stream.read(65536):
                            if b'\n' in rest:raise ValueError('invalid complete recovery source line')
                        break
                    if len(raw)>96*1024:raise ValueError('invalid recovery source line')
                    fact=json.loads(raw)
                    if 'run' not in fact:continue  # not a line of this format: never a restart fact
                    if fact.get('kind')=='order_accepted':
                        order=fact.get('p') or {}
                        if order.get('client_order_id') and order.get('origin') is None:
                            db.execute('INSERT OR REPLACE INTO recent_orders(client_id,venue_id) VALUES(?,?)',
                                       (order['client_order_id'],order.get('venue_order_id')))
                        continue
                    fact=self._compact(fact)
                    if fact is None:continue
                    key=self.record_key(fact)
                    if (self.retention_seconds is not None
                            and fact['obs']<time.time_ns()-self.retention_seconds*1_000_000_000):continue
                    body=self._pack(fact)
                    old=db.execute('SELECT body FROM facts WHERE record_id=?',(key,)).fetchone()
                    if old is not None and self._unpack(old[0])!=fact:raise ValueError('strategy recovery fact conflict')
                    if old is None:
                        total+=len(body.encode('utf-8'));count+=1
                        if total>budget or count>self.settings.max_event_history*IDENTITY_FACTOR:
                            raise BufferError('strategy recovery identity/UTF8 budget exhausted; retain raw')
                        db.execute('INSERT INTO facts(record_id,body) VALUES(?,?)',(key,body))
                if db.execute('SELECT count(*) FROM facts').fetchone()[0]>self.settings.max_event_history*IDENTITY_FACTOR:
                    raise BufferError('strategy recovery identity capacity exhausted')
                db.execute('DELETE FROM recent_orders WHERE ordinal<=(SELECT max(ordinal) FROM recent_orders)-?',
                           (RECENT_ORDERS,))
        finally:db.close()
        from .filesystem import sync_committed_database
        sync_committed_database(self.path)

    def recent_orders(self):
        """``(client order id, venue order id)`` of the most recently accepted orders, oldest first."""
        if not self.path.exists():return []
        db=self._open()
        try:return db.execute('SELECT client_id,venue_id FROM recent_orders ORDER BY ordinal').fetchall()
        finally:db.close()

    def records(self):
        if not self.path.exists():return
        db=self._open()
        try:
            for row in db.execute('SELECT body FROM facts ORDER BY ordinal'):
                yield json.dumps(self._unpack(row[0]),ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()+b'\n'
        finally:db.close()
