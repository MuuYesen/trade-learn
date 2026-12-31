"""Compact exact strategy recovery facts, written only before proven raw GC.

Not a second cloud writer. The trading callback never opens this database.
"""
import json
import os
from pathlib import Path
import sqlite3
import time
from decimal import Decimal
import base64
import hashlib
import zlib

KINDS={'order_intent','order_filled','order_fill_voided'}
# The index is a sliding window of MonitorSettings.history_retention_seconds (counted from each order's records), not a
# forever-growing archive; facts of an order that is still open stay. No byte or count budget: trading volume never fails it.
OPEN_ORDERS_FILE='open-orders.json'
BOOKS_FILE='books.json'


def _write(path,value):
    temporary=path.with_suffix('.tmp')
    with temporary.open('w') as stream:
        os.chmod(temporary,0o600)
        stream.write(json.dumps(value,separators=(',',':')))
        stream.flush();os.fsync(stream.fileno())  # a power cut leaves the old file or the new one, never an empty one
    os.replace(temporary,path)
    from .filesystem import sync_committed_database
    sync_committed_database(path)


def save_state(settings,open_ids,*,booked_ns,counted,positions,holdings):
    """What pruning by age must not lose: the orders still open, and the log's books as of one record."""
    root=Path(settings.state_dir)
    _write(root/OPEN_ORDERS_FILE,sorted(open_ids))
    _write(root/BOOKS_FILE,dict(booked_ns=booked_ns,counted=counted,holdings={k:str(v) for k,v in holdings.items()},
                                positions={k:[str(q),str(p)] for k,(q,p) in positions.items()}))


def _read(path,parse,recovery):
    try:return parse(json.loads(path.read_text()))
    except (ValueError,KeyError,TypeError,ArithmeticError,AttributeError) as error:
        raise ValueError(f'saved log state {path} is unreadable ({type(error).__name__}). Recover: stop the strategy, '
                         f'move that file away and start again; {recovery}') from error


def load_books(settings):
    """``(time of the newest record counted, {run id: last record counted}, positions, holdings)``."""
    path=Path(settings.state_dir)/BOOKS_FILE
    if not path.exists():return 0,{},{},{}
    return _read(path,lambda saved:(int(saved['booked_ns']),{k:int(v) for k,v in saved['counted'].items()},
                                    {k:(Decimal(q),Decimal(p)) for k,(q,p) in saved['positions'].items()},
                                    {k:Decimal(v) for k,v in saved['holdings'].items()}),
                 'positions are then rebuilt from the records still on disk, so one whose fills have aged out is missing '
                 'and its broker-side close is reported as unrecognised instead of recorded')


class RecoveryIndex:
    """Exact restart facts of the trading log format: the order reference an ``order_intent`` carried and every
    ``order_filled`` (revisions, execution identity). Lines carry no identity; the index belongs to one state
    directory and one binding, and a line is keyed by ``<run>:<seq>``."""
    def __init__(self,settings,*,retention_seconds=None):
        if retention_seconds is not None and (type(retention_seconds) is not int or retention_seconds<=0):raise ValueError('explicit positive recovery retention required')
        self.retention_seconds=retention_seconds
        self.settings=settings
        self.path=Path(settings.state_dir)/'recovery.sqlite'
        self.binding=json.dumps([settings.source,settings.strategy_id,settings.account_id,
                                 settings.framework_strategy_id,settings.framework_account_id],separators=(',',':'))

    @classmethod
    def standard(cls,settings):
        """The index every sender and replay uses: the settings' window."""
        return cls(settings,retention_seconds=settings.history_retention_seconds)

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

    def _expired(self):
        """``(cutoff, open order ids, records counted per run, time of the saved books)``: a record older than the cutoff, of an order not open
        and already counted into the saved books (by its number, so a clock step changes nothing) is dropped. None
        while nothing may age out: before the first run reported its open orders."""
        path=Path(self.settings.state_dir)/OPEN_ORDERS_FILE
        if self.retention_seconds is None or not path.exists():return None
        open_ids=_read(path,lambda ids:{str(i) for i in ids},'nothing then ages out until the run has read the account again')
        booked_ns,counted=load_books(self.settings)[:2]
        return time.time_ns()-self.retention_seconds*1_000_000_000,open_ids,counted,booked_ns

    @staticmethod
    def _is_counted(record_id,counted):
        run,_,seq=record_id.rpartition(':')
        return int(seq)<=counted.get(run,-1)

    def _maintain(self,db):
        # facts is a derived restart index, never the raw business archive. Rows written by the legacy format have no
        # ``obs`` and are dropped once at the format switch (the switch happens flat, with no open orders).
        db.execute("DELETE FROM facts WHERE json_extract(body,'$.obs') IS NULL")
        expired=self._expired()
        if expired is None:return
        cutoff,open_ids,counted,booked_ns=expired
        keep=json.dumps(sorted(open_ids))
        db.create_function('lq_counted',1,lambda record_id:self._is_counted(record_id,counted))
        db.execute("DELETE FROM facts WHERE json_extract(body,'$.obs')<? AND lq_counted(record_id) "
                   "AND coalesce(cid,'') NOT IN (SELECT value FROM json_each(?))",(cutoff,keep))
        db.execute('DELETE FROM own_orders WHERE obs<? AND client_id NOT IN (SELECT value FROM json_each(?))',
                   (min(cutoff,booked_ns+1),keep))  # an order accepted after the last save is not yet safe to forget

    def _open(self):
        if self.path.is_symlink():raise ValueError('unsafe strategy recovery index')
        db=sqlite3.connect(self.path)
        os.chmod(self.path,0o600);db.execute('PRAGMA synchronous=FULL')
        # Of an accepted order only its ids and time are kept: enough to recognise an own order that fills while the
        # process is down, at a few dozen bytes per order instead of a line.
        db.executescript('CREATE TABLE IF NOT EXISTS own_orders(client_id TEXT PRIMARY KEY,venue_id TEXT,obs INTEGER NOT NULL);'
            'CREATE TABLE IF NOT EXISTS binding(value TEXT NOT NULL); CREATE TABLE IF NOT EXISTS facts(ordinal INTEGER PRIMARY KEY AUTOINCREMENT,record_id TEXT UNIQUE NOT NULL,body TEXT NOT NULL);')
        if 'cid' not in {row[1] for row in db.execute('PRAGMA table_info(facts)')}:
            db.execute('ALTER TABLE facts ADD COLUMN cid TEXT')
        if db.execute("SELECT 1 FROM sqlite_master WHERE name='recent_orders'").fetchone():
            with db:  # ids written by 0.5.9 builds before the window: keep them, aged from now
                db.execute('INSERT OR IGNORE INTO own_orders(client_id,venue_id,obs) SELECT client_id,venue_id,? FROM recent_orders',
                           (time.time_ns(),))
                db.execute('DROP TABLE recent_orders')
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
            expired=self._expired()
            with db,Path(path).open('rb') as stream:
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
                    cid=(fact.get('p') or {}).get('client_order_id')
                    aged=(expired is not None and fact.get('obs',0)<expired[0] and cid not in expired[1]
                          and self._is_counted(self.record_key(fact),expired[2]))
                    if fact.get('kind')=='order_accepted':
                        aged=expired is not None and fact.get('obs',0)<min(expired[0],expired[3]+1) and cid not in expired[1]
                        order=fact.get('p') or {}
                        if cid and order.get('origin') is None and not aged:
                            db.execute('INSERT OR REPLACE INTO own_orders(client_id,venue_id,obs) VALUES(?,?,?)',
                                       (cid,order.get('venue_order_id'),fact['obs']))
                        continue
                    fact=self._compact(fact)
                    if fact is None or aged:continue
                    key=self.record_key(fact)
                    old=db.execute('SELECT body FROM facts WHERE record_id=?',(key,)).fetchone()
                    if old is not None and self._unpack(old[0])!=fact:raise ValueError('strategy recovery fact conflict')
                    if old is None:
                        db.execute('INSERT INTO facts(record_id,body,cid) VALUES(?,?,?)',(key,self._pack(fact),cid))
        finally:db.close()
        from .filesystem import sync_committed_database
        sync_committed_database(self.path)

    def own_orders(self):
        """``(client order id, venue order id, accepted at)`` of the accepted orders still in the window."""
        if not self.path.exists():return []
        db=self._open()
        try:return db.execute('SELECT client_id,venue_id,obs FROM own_orders ORDER BY obs').fetchall()
        finally:db.close()

    def records(self):
        if not self.path.exists():return
        db=self._open()
        try:
            for row in db.execute('SELECT body FROM facts ORDER BY ordinal'):
                yield json.dumps(self._unpack(row[0]),ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()+b'\n'
        finally:db.close()
