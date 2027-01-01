"""Public owned facts. Logging never drives inventory or execution accounting."""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import MutableMapping
import marshal
import zlib
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, ROUND_HALF_EVEN
import json
import hashlib
import logging
import math
from pathlib import Path
import re
import threading
import time
import uuid

from tradelearn.core.observation_clock import monotonic_ns
from tradelearn.core.retention import ORDER_RETENTION_SECONDS
from ._diagnostics import LogDiagnostics

from .snapshots import public_fields, public_value
from .log.emit import bar_payload, order_event_payload, order_intent_payload, without_nulls
from .log.render import ConsoleLogEmitter
from .log.writer import LogWriter
from .order_window import OrderWindow
from .trade_marks import TradeMarks, mark



EXECUTION_FIELDS = ('client_order_id', 'venue_order_id', 'instrument_id', 'side', 'quantity', 'price', 'currency',
                    'commission', 'commission_currency', 'position_id', 'revision', 'correction_of', 'correction_kind',
                    'execution_source_ts_ns')


def _execution_facts(fields):
    return {k: fields[k] for k in EXECUTION_FIELDS if fields.get(k) is not None}


class _PackedHistory(MutableMapping):
    """Lossless in-process history. Values are decoded only when read."""
    def __init__(self):
        self._rows = OrderedDict()

    def __getitem__(self, key):
        return marshal.loads(zlib.decompress(self._rows[key]))

    def __setitem__(self, key, value):
        self._rows[key] = zlib.compress(marshal.dumps(value), 1)

    def __delitem__(self, key):
        del self._rows[key]

    def __contains__(self, key):
        return key in self._rows

    def __iter__(self):
        return iter(self._rows)

    def __len__(self):
        return len(self._rows)

    def move_to_end(self, key):
        self._rows.move_to_end(key)

    def popitem(self, last=True):
        k, data = self._rows.popitem(last=last)
        return k, marshal.loads(zlib.decompress(data))


@dataclass(frozen=True)
class MonitorSettings:
    source: str
    strategy_id: str
    account_id: str
    state_dir: str
    account_source: str = 'framework'
    heartbeat_seconds: int = 10
    account_seconds: int = 30
    # None = the adapter descriptor decides (account_updates push|poll); True/False override it.
    account_poll: bool | None = None
    capacity: int = 4096
    segment_bytes: int = 8 * 1024 * 1024
    max_disk_bytes: int = 1024 * 1024 * 1024
    history_hot_limit: int = 0
    history_spill_batch: int = 32
    history_index_max_bytes: int = 64 * 1024 * 1024
    # An order's facts (reference, fill identities, recovery index) are dropped this long after its last record, never
    # while it is open. The one place this is set; longer than any adapter's start-up reconciliation look-back (MT5 24 h).
    history_retention_seconds: int = ORDER_RETENTION_SECONDS
    archive_window_seconds: int = 300
    # Sender gets a separate private config. A URL alone grants no permission.
    sender_config: str | None = None
    receipt_origin: str | None = None
    archive_binding_id: str | None = None
    framework_strategy_id: str | None = None
    framework_account_id: str | None = None
    # What the strategy declares about itself (calendar, benchmark, display_name, timezone, ...): the one place.
    declarations: dict | None = None

    def __post_init__(self):
        from .log.declared import check_declarations
        object.__setattr__(self, 'declarations', check_declarations(self.declarations))
        identities = [self.source, self.strategy_id, self.account_id]
        identities.extend(v for v in (self.framework_strategy_id, self.framework_account_id) if v is not None)
        for value in identities:
            if not isinstance(value, str) or not value or value.strip() != value or re.search(r'[\x00-\x1f\x7f]', value):
                raise ValueError('invalid monitor identity')
        if self.account_source != 'framework':
            raise ValueError('invalid account observation source')
        if any(type(v) is not int or v <= 0 for v in (self.heartbeat_seconds, self.account_seconds,
                self.capacity, self.segment_bytes, self.max_disk_bytes,
                self.archive_window_seconds)):
            raise ValueError('positive monitor budgets required')
        if self.account_poll is not None and type(self.account_poll) is not bool:
            raise ValueError('account_poll must be true, false or null (the adapter descriptor decides)')
        if type(self.history_hot_limit) is not int or self.history_hot_limit < 0:
            raise ValueError('non-negative history hot limit required')
        if self.history_hot_limit > 0:
            if type(self.history_spill_batch) is not int or self.history_spill_batch < 1:
                raise ValueError('positive history spill batch required')
            if type(self.history_index_max_bytes) is not int or self.history_index_max_bytes < 1:
                raise ValueError('positive history index byte budget required')
        if not isinstance(self.state_dir, str) or not self.state_dir:
            raise ValueError('durable monitor state directory required')
        if self.sender_config is not None:
            from urllib.parse import urlsplit
            if not isinstance(self.receipt_origin,str):raise ValueError('trusted HTTPS receipt origin required')
            origin=urlsplit(self.receipt_origin)
            if (origin.scheme!='https' or not origin.hostname or origin.username is not None or origin.password is not None
                    or origin.path not in ('','/') or origin.query or origin.fragment
                    or not isinstance(self.archive_binding_id,str) or re.fullmatch(r'[A-Za-z0-9_-]{1,128}',self.archive_binding_id) is None):
                raise ValueError('trusted receipt origin and archive binding required')


    @classmethod
    def from_file(cls, path):
        values = json.loads(Path(path).read_text())
        if 'max_event_history' in values:
            raise ValueError(f'{path}: max_event_history was removed (order records now age out by time, not by count): '
                             'delete that key')
        return cls(**values)


EVENT_FIELDS = ('client_order_id', 'venue_order_id', 'trade_id', 'instrument_id', 'account_id', 'strategy_id',
                'position_id', 'side', 'avg_px_open', 'avg_px_close', 'realized_pnl', 'quote_currency',
                'settlement_currency', 'order_side', 'order_type', 'time_in_force', 'last_qty', 'last_px',
                'quantity', 'price', 'currency', 'commission', 'liquidity_side', 'reason', 'reconciliation',
                'ts_init', 'ts_event', 'filled_qty', 'leaves_qty', 'trigger_price', 'due_post_only',
                'voided_qty', 'commission_voided', 'correction_id', 'is_reopened', 'info')


ACCOUNT_HEARTBEAT_NS = 60 * 1_000_000_000
BUDGET_CHECK_EVERY = 256


class TradeLogger:
    def __init__(self, settings, *, recorder=None, sender_factory=None, console=True):
        if sender_factory is not None and (not callable(sender_factory) or settings.sender_config is None):
            raise ValueError('trusted sender factory requires explicit sender configuration')
        if settings.sender_config is not None and sender_factory is None:
            from .sender import require_sqs_dependencies
            require_sqs_dependencies()
        from .filesystem import preflight_state_directory
        preflight_state_directory(settings.state_dir)
        if settings.sender_config is not None:
            from .filesystem import preflight_sender
            preflight_sender(settings, credential_files=sender_factory is None)
        self.settings = settings
        self._diagnostics = LogDiagnostics()
        from .adapters import account_descriptor, account_total_mode
        account_id = settings.framework_account_id or settings.account_id
        descriptor = account_descriptor(settings.source, account_id)
        self._account_info_keys = descriptor.get('account_info', {})
        self._account_total_mode = account_total_mode(settings.source, account_id, descriptor)
        if recorder is None:
            from tradelearn._rust import Recorder
            recorder = Recorder(str(Path(settings.state_dir) / 'segments'), settings.capacity,
                                settings.segment_bytes, settings.max_disk_bytes,
                                archive_window_seconds=settings.archive_window_seconds)
        self.recorder = recorder
        recorder_state = json.loads(recorder.status())
        self.run_id = recorder_state['run_id']
        accepted = recorder_state.get('accepted')
        self._history_accepted = None
        if settings.history_hot_limit:
            self._history_accepted = accepted if type(accepted) is int and accepted >= 0 else math.inf
        self._sequence = 0
        self._monotonic_ns = monotonic_ns
        self._error = None
        self._order_traces = {}
        from .history_index import make_packed_history
        self._order_references = make_packed_history(settings, 'order_reference')
        self._active_calculation = None
        self._pending_submits = {}
        self._fill_events = make_packed_history(settings, 'fill_event')
        self._fills = _PackedHistory()
        self._window = OrderWindow()
        self._booked_ns = 0          # time of the newest record counted into the books below (saved with them)
        self._counted = {}           # run id -> last record of that run counted into the books: by number, not by clock
        self._last_obs_ns = 0
        self._next_expiry_ns = 0
        self._state_writer = None    # the thread writing the saved state; never more than one, nothing queues behind it
        self._state_written = None   # the fill marks it put on disk, to be dropped from memory here
        self._watched_until_ns = 0    # the newest account snapshot a previous run wrote: it had read the account up to then
        self._first_record_ns = 0     # the oldest record of this log still on disk
        # The log's own books, independent of the bounded fill history above: what it holds (open positions and instruments
        # only, voids taken out) and the recent orders it sent, by client and by venue order id.
        self._positions = {}         # position id -> (signed net quantity, average entry price)
        self._holdings = {}          # instrument id -> signed net quantity
        self._last_snapshot = None   # (fingerprint, observed_ns) of the last written account_snapshot
        self._budget_checks = 0
        self._budget_warned = False
        self._pending_tl_entry = None  # Set synchronously by the TL observer.
        self._tl_orders = {}
        self._tl_order_calcs = {}
        self._staged_tl_references = {}
        self._instruments = {}
        self._console = None if console is False else ConsoleLogEmitter(stream=None if console is True else console)
        self.writer = LogWriter(self.run_id, self._run_identity(), self._append_counted,
                                on_record=None if self._console is None else self._emit_console)
        self._restore_fill_revisions()
        # Broker fills read back from the node cache count only from the last account snapshot an earlier run wrote (each one
        # follows a read of the cache; a minute of overlap): a start that fails before reading the account moves nothing. A log
        # that never wrote one starts at its oldest record, a new log at this start: never the account's older history.
        self.broker_fill_floor_ns = (self._watched_until_ns - 60 * 10**9 if self._watched_until_ns
                                     else self._first_record_ns or time.time_ns())
        self.sender = None
        self._exit_delivery = None
        self._closed = False
        if settings.sender_config is not None:
            from .sender import BackgroundSender
            self.sender = (sender_factory(settings, flush=self.flush) if sender_factory is not None
                           else BackgroundSender(settings, flush=self.flush))
            self.sender.start()
            self._arm_exit_delivery()

    def attach_sender(self, settings, sender_factory):
        """Start the sender of a binding verified after this logger was created (the registration handshake failed
        at start and was retried in the background). The local segments are shipped from the persisted breakpoint."""
        if self.sender is not None:
            return
        if not callable(sender_factory) or settings.sender_config is None:
            raise ValueError('trusted sender factory requires explicit sender configuration')
        sender = sender_factory(settings, flush=self.flush)
        sender.start()
        self.settings = settings
        self.sender = sender
        self._sender_pending = False
        self._arm_exit_delivery()

    def _arm_exit_delivery(self):
        """Direct Nautilus use never calls finish_delivery; process exit must still join the sender."""
        if self.sender is None or self._exit_delivery is not None:
            return
        import atexit

        def ship():
            try:
                self.finish_delivery()
            except Exception as exc:
                logging.getLogger(__name__).error(
                    'final log delivery on process exit failed (%s); sealed segments stay local',
                    type(exc).__name__)

        self._exit_delivery = ship
        atexit.register(ship)

    @staticmethod
    def _execution_key(fields):
        values = tuple(fields.get(name) for name in ('instrument_id', 'client_order_id', 'trade_id'))
        if any(not isinstance(v, str) or not v for v in values):
            raise ValueError('execution requires instrument, client order and native trade identity')
        return values

    def reconciled_fill_decision(self, event):
        """What to do with a fill: ``keep`` (written), ``replay`` (an execution already recorded: skipped silently),
        ``synthetic`` (start-up reconciliation made it up for a position rebuilt from the broker, venue order id ``S-...``:
        skipped silently) or ``unrecognised`` (a real broker fill of an order this logger never saw submitted: not written,
        so the monitor does not count it twice, but the caller reports it so that a person can look).

        Only ``reconciliation`` fills are ever filtered; a fill of one of our own orders that arrived while the node was down is
        kept. Fills that are not reconciliation fills are always kept.
        """
        if self.stale_fill(event):
            return 'stale'
        if not getattr(event, 'reconciliation', False):
            return 'keep'
        cid = str(event.client_order_id)
        if str(getattr(event, 'venue_order_id', '')).startswith('S-'):
            return 'synthetic'
        if (str(event.instrument_id), cid, str(event.trade_id)) in self._fills:
            return 'replay'
        known = (self.owns_order(cid, getattr(event, 'venue_order_id', '')) or cid in self._order_traces
                 or cid in self._order_references or any(k[1] == cid for k in self._fills))
        return 'keep' if known else 'unrecognised'

    def _save_state(self, open_ids):
        """Hand a consistent copy of the state to a writer thread: nothing here waits for a disk. While the last write
        is still running this round is skipped, the next one carries it."""
        if self._state_writer is not None and self._state_writer.is_alive():
            return
        self._forget_written_marks()
        # as of the newest record written: the books already hold whatever it and every earlier one changed
        self._booked_ns = max(self._booked_ns, self._last_obs_ns)
        self._counted[self.run_id] = self.writer.seq
        state = dict(booked_ns=self._booked_ns, counted=dict(self._counted), positions=dict(self._positions),
                     holdings=dict(self._holdings))
        self._state_writer = threading.Thread(target=self._write_state, name='lq-order-state', daemon=True,
                                              args=(open_ids, self._marks.pending(), state))
        self._state_writer.start()

    def _write_state(self, open_ids, marks, state):
        from .recovery import save_state
        try:
            # in this order: the records, what they counted, the open orders, the books
            if json.loads(self.recorder.flush()).get('error'):
                raise RuntimeError('records not on disk')
            self._marks.write(marks)
            save_state(self.settings, open_ids, **state)
            self._state_written = marks
        except Exception:
            self._diagnostics.report('order_state_write_failed')

    def _forget_written_marks(self):
        written, self._state_written = self._state_written, None
        if written:
            self._marks.forget(written)

    def wait_state_saved(self, timeout=30):
        if self._state_writer is not None:
            self._state_writer.join(timeout)
        self._forget_written_marks()

    def stale_fill(self, event):
        """A fill the log has counted and whose facts have since aged out (a report repeated days later): it must not
        be counted again. One never counted, however old, is not stale."""
        execution = tuple(str(getattr(event, n, None)) for n in ('instrument_id', 'client_order_id', 'trade_id'))
        if execution in self._fills:
            return False
        return mark(*execution, getattr(event, 'order_side', None)) in self._marks

    def _void_mark(self, fields, *, reverse):
        """Remember a void; with ``reverse`` (the voided fill's facts have aged out) also take its quantity back from the
        books, once, if that fill was counted."""
        fill = tuple(str(fields.get(k)) for k in ('instrument_id', 'client_order_id', 'trade_id', 'side'))
        void = mark(*fill, void_of=fields.get('event_id'))
        if reverse and void not in self._marks:
            quantity = self._marks.get(mark(*fill))
            if quantity is not False:
                quantity = fields.get('voided_qty') or quantity
                if quantity is not None:
                    self._book(dict(fields, quantity=quantity, price='0'), quantity)
        self._marks.add(void)

    def has_execution(self, instrument_id, trade_id):
        """Whether this trade of the instrument is recorded, under whatever client order id."""
        instrument_id, trade_id = str(instrument_id), str(trade_id)
        return self._window.has_trade(instrument_id, trade_id)

    def held_position(self, position_id):
        """``(signed net quantity, average entry price)`` the log still holds in the position, or None."""
        return self._positions.get(str(position_id))

    def net_quantity(self, instrument_id):
        """Signed quantity the log holds of one instrument (buys positive, voided fills taken out)."""
        return self._holdings.get(str(instrument_id), Decimal(0))

    def owns_order(self, client_order_id, venue_order_id):
        """Whether the log sent this order: by its client order id or the venue's id of it."""
        return self._window.owns(client_order_id, venue_order_id)

    def _remember_order(self, fields, seen_ns=None):
        if fields.get('client_order_id'):
            self._window.touch(fields['client_order_id'], seen_ns or time.time_ns(), venue_order_id=fields.get('venue_order_id'), own=True)

    def expire_orders(self, open_ids, now_ns=None):
        """Once a minute, on the framework thread, with the orders the node still holds open or in flight."""
        now_ns = time.time_ns() if now_ns is None else now_ns
        if now_ns < self._next_expiry_ns:
            return
        self._next_expiry_ns = now_ns + 60 * 10**9
        open_ids = {str(cid) for cid in (open_ids() if callable(open_ids) else open_ids)}
        cutoff = now_ns - self.settings.history_retention_seconds * 10**9
        dropped = self._window.expire(cutoff, open_ids)
        for cid, order in dropped:
            self._order_references.pop(cid, None)
            self._order_traces.pop(cid, None)
            for execution in order.executions:
                self._fills.pop(execution, None)
            for event_id in order.event_ids:
                self._fill_events.pop(event_id, None)
        # an open order's spilled copies are written again well before the spill would expire them
        for cid, order in self._window.due_rewrite(open_ids, now_ns, self.settings.history_retention_seconds * 10**9 // 3):
            for history, key in ((self._order_references, cid), *((self._fill_events, e) for e in order.event_ids)):
                value = history.get(key)
                if value is not None and hasattr(history, 'acknowledge'):
                    history[key] = value
                    history.acknowledge(key, f'{self.run_id}:{self.writer.seq}', accepted=self._history_accepted)
        self._save_state(open_ids)

    def _book(self, fields, quantity=None):
        """Apply one execution to the log's books; ``quantity`` (a void) takes that much of it back."""
        if fields.get('quantity') is None or fields.get('price') is None:
            return
        sign = -1 if str(fields.get('side')).endswith('SELL') else 1
        change = sign * Decimal(str(fields['quantity'])) if quantity is None else -sign * Decimal(str(quantity))
        price = Decimal(str(fields['price']).split(' ')[0])
        instrument, position = str(fields.get('instrument_id')), fields.get('position_id')
        net = self._holdings.get(instrument, Decimal(0)) + change
        self._holdings[instrument] = net
        if not net:
            del self._holdings[instrument]
        if not position:
            return
        held, average = self._positions.get(str(position), (Decimal(0), price))
        net = held + change
        if quantity is None and (not held or (held > 0) == (change > 0)):
            average = (abs(held) * average + abs(change) * price) / abs(net)
        elif quantity is None and held and net and (net > 0) != (held > 0):
            average = price
        self._positions[str(position)] = (net, average)
        if not net:
            del self._positions[str(position)]

    def _restore_fill_revisions(self):
        # Recovery happens before strategy startup, never on a trading callback.
        # Keep a bounded recent index; old raw segments remain authoritative.
        from .recovery import RecoveryIndex, load_books
        def durable_records():
            yield from RecoveryIndex.standard(self.settings).records()
            for path in sorted((Path(self.settings.state_dir) / 'segments').glob('*.log')):
                with path.open('rb') as stream:
                    yield from stream
        # The framework binding is part of the identity: a changed native account/strategy mapping must not adopt the
        # fill revisions of the previous one (a run_start without the keys is a binding of None).
        identity = {k: getattr(self.settings, k) for k in (
            'source', 'strategy_id', 'account_id', 'framework_strategy_id', 'framework_account_id')}
        booked = set()  # a record kept by the recovery index may still be in its segment: book each execution once
        # The books were saved as of one record: only later ones are added, so records past the window may be gone.
        self._booked_ns, self._counted, self._positions, self._holdings = load_books(self.settings)
        saved_ns = self._booked_ns
        self._marks = TradeMarks(self.settings.state_dir)
        counted = dict(self._counted)
        if time.time_ns() < saved_ns:
            logging.getLogger(__name__).warning(
                'the wall clock is %.0f s behind the saved log state: fills stamped before it may be left out of the '
                'positions the log holds after another restart', (saved_ns - time.time_ns()) / 1e9)
        for client_id, venue_id, seen_ns in RecoveryIndex.standard(self.settings).own_orders():
            self._remember_order(dict(client_order_id=client_id, venue_order_id=venue_id), seen_ns)
        for raw in durable_records():
            if not raw.endswith(b'\n'):
                continue  # Interrupted tail is archive-only, never a recovered business fact.
            if len(raw) > 96 * 1024:
                raise ValueError('corrupt durable source segment')
            line = json.loads(raw)
            if type(line.get('obs')) is int:
                self._first_record_ns = min(self._first_record_ns or line['obs'], line['obs'])
                if line.get('kind') == 'account_snapshot':
                    self._watched_until_ns = max(self._watched_until_ns, line['obs'])
            if 'schema_version' in line:
                raise ValueError('a legacy-format line is in the state directory; migrate or remove it before starting')
            kind, p = line.get('kind', ''), line.get('p', {})
            if kind == 'run_start':
                if any(p.get(k) != v for k, v in identity.items()):
                    raise ValueError('source segment identity differs from connector binding')
                continue
            record_id = f"{line['run']}:{line['seq']}"
            seen_ns = line.get('obs') or 0
            if (kind == 'order_intent' or kind.startswith('order_')) and p.get('origin') is None:
                self._remember_order(p, seen_ns)
            if kind == 'order_intent' and p.get('reference_id'):
                cid = p['client_order_id']
                reference = self._validate_reference(dict(
                    instrument_id=p['instrument_id'], side=p['side'], **{k: p['quote'][k] for k in (
                        'price', 'price_currency', 'quantity_unit', 'source_ts_ns', 'source_reference')}))
                if p['reference_id'] != self._reference_id(cid, reference, line['run']):
                    raise ValueError('durable order reference digest or origin conflict')
                bound = dict(reference, reference_id=p['reference_id'], reference_revision=0, origin_run_id=line['run'])
                if cid in self._order_references and self._order_references[cid] != bound:
                    raise ValueError('durable order reference identity conflict')
                self._order_references[cid] = bound
                if hasattr(self._order_references, 'acknowledge'):
                    self._order_references.acknowledge(cid, record_id)
                    self._order_references.maybe_spill()
                self._window.touch(cid, seen_ns)
                self._order_traces[cid] = p.get('trace_id')
                continue
            if kind not in ('order_filled', 'order_fill_voided'):
                continue
            fields = self._fill_fields_of(p)
            if not fields.get('trade_id') or not fields.get('event_id'):
                continue
            self._fill_events[fields['event_id']] = dict(fields)
            if hasattr(self._fill_events, 'acknowledge'):
                self._fill_events.acknowledge(fields['event_id'], record_id)
                self._fill_events.maybe_spill()
            execution = self._execution_key(fields)
            old = self._fills.get(execution)
            revision = fields.get('revision', 0)
            self._window.touch(execution[1], seen_ns, execution=execution, event_id=fields['event_id'])
            counts = line['seq'] > counted.get(line['run'], -1)
            if kind == 'order_filled':
                self._marks.add(mark(*execution, fields.get('side')), fields.get('quantity'))
            else:
                self._void_mark(fields, reverse=counts and old is None)
            once = hash((execution, revision, kind))  # an int per execution: startup only, but days of them
            if once not in booked and line['seq'] > counted.get(line['run'], -1):
                booked.add(once)
                if kind == 'order_filled' and old is None:
                    self._book(fields)
                elif kind == 'order_fill_voided' and old is not None:
                    self._book(old['fields'], fields.get('voided_qty') or old['fields'].get('quantity'))
                self._booked_ns = max(self._booked_ns, seen_ns)
                self._counted[line['run']] = max(self._counted.get(line['run'], -1), line['seq'])
            if old is None or revision > old['revision']:
                self._fills[execution] = dict(event_id=fields['event_id'], revision=revision, fields=_execution_facts(fields))
                self._fills.move_to_end(execution)

    @staticmethod
    def _fill_fields_of(p):
        """The bookkeeping view (quantity/price/commission...) of a recorded order_filled payload."""
        fields = dict(client_order_id=p.get('client_order_id'), venue_order_id=p.get('venue_order_id'),
                      trade_id=p.get('trade_id'), instrument_id=p.get('instrument_id'), side=p.get('order_side'),
                      quantity=p.get('last_qty'), price=p.get('last_px'), currency=p.get('currency'),
                      event_id=p.get('event_id'), voided_qty=p.get('voided_qty'), position_id=p.get('position_id'))
        commission = p.get('commission')
        if commission:
            amount, _, currency = commission.partition(' ')
            fields.update(commission=amount, commission_currency=currency or None)
        for name in ('revision', 'correction_of', 'correction_kind', 'execution_source_ts_ns'):
            if p.get(name) is not None:
                fields[name] = p[name]
        return {k: v for k, v in fields.items() if v is not None}

    def _run_identity(self):
        import tradelearn
        from tradelearn.core.observation_clock import CLOCK_DOMAIN
        try:
            import nautilus_trader
            nautilus = nautilus_trader.__version__
        except Exception:
            nautilus = 'unknown'
        settings = self.settings
        return dict(source=settings.source, strategy_id=settings.strategy_id, account_id=settings.account_id,
                    trade_learn=tradelearn.__version__, nautilus=nautilus, clock_domain=CLOCK_DOMAIN,
                    framework_strategy_id=settings.framework_strategy_id,
                    framework_account_id=settings.framework_account_id, volume_available=True)

    def _emit_console(self, record):
        if self._console is None:
            return
        try:
            self._console.emit(record)
        except Exception:
            self._diagnostics.report('console_write_failed')

    def _flush_console(self):
        if self._console is None:
            return
        try:
            self._console.flush()
        except Exception:
            self._diagnostics.report('console_write_failed')

    def _append_counted(self, line):
        """Every accepted line (run_start rewrites included) advances the acceptance ordinal the history spill
        compares with the recorder's durable count."""
        accepted = self.recorder.append(line)
        if accepted and type(self._history_accepted) is int:
            self._history_accepted += 1
        return accepted

    def _emit(self, kind, payload, *, observed_ts_ns=None, source_ts_ns=None, observed_mono_ns=None, ext=None):
        """Write one record of the trading log format; returns its record id (``<run>:<seq>``)."""
        observed_ts_ns = time.time_ns() if observed_ts_ns is None else observed_ts_ns
        observed_mono_ns = self._monotonic_ns() if observed_mono_ns is None else observed_mono_ns
        if any(type(v) is not int or v < 0 for v in (observed_ts_ns, observed_mono_ns)):
            raise ValueError('invalid observation clock')
        if source_ts_ns is not None and (type(source_ts_ns) is not int or source_ts_ns < 0):
            raise ValueError('invalid source clock')
        rejection_code = None
        try:
            line = self.writer.emit(kind, payload, obs=observed_ts_ns, ts=source_ts_ns, mono=observed_mono_ns, ext=ext)
            if len(line.encode()) + 1 > 96 * 1024:
                self._error = 'RecordExceedsTransportLineLimit'
                raise ValueError('record exceeds shared complete log-line transport limit')
        except RuntimeError:
            rejection_code = self._report_recorder_rejection()
            self._error = ('storage: recorder disk limit exceeded'
                           if rejection_code == 'RECORDER_DISK_BUDGET_EXHAUSTED' else 'RuntimeError')
            raise
        self._budget_checks += 1
        if self._budget_checks % BUDGET_CHECK_EVERY == 1:
            self._enforce_local_budget()
        self._last_obs_ns = observed_ts_ns
        return f'{self.run_id}:{self.writer.seq}'

    def _enforce_local_budget(self):
        """Local-only logs roll (oldest sealed segment first); with a sender nothing unconfirmed is deleted. While
        the sender is still pending (the registration handshake is being retried) rolling waits until a hard share of
        the budget (``HARD``), so a binding that never succeeds cannot fill the disk and stop trading: at the hard
        limit the oldest sealed segments are dropped anyway, a diagnostic record is written and the console says once
        that unsent data was discarded. The strategy is never stopped by a full log directory."""
        from . import local_retention
        try:
            directory = Path(self.settings.state_dir) / 'segments'
            budget = self.settings.max_disk_bytes
            if not directory.is_dir():
                return
            pending = getattr(self, '_sender_pending', False) and self.sender is None
            high = local_retention.HARD if pending else local_retention.HIGH
            if local_retention.usage(directory) < high * budget:
                if pending and not self._budget_warned and local_retention.usage(directory) >= local_retention.HIGH * budget:
                    self._budget_warned = True
                    logging.getLogger(__name__).warning(
                        'local strategy log is near its %d byte budget: kept for the pending monitor binding', budget)
                return
            if self.sender is None:
                from .recovery import RecoveryIndex
                index = RecoveryIndex.standard(self.settings)
                removed, freed = local_retention.prune_oldest_sealed(directory, budget, preserve=index.preserve, high=high)
                note = 'oldest sealed segments are removed' if removed else 'no sealed segment to remove yet'
                if pending and removed:
                    self._report_unsent_discarded(removed, freed)
            else:
                note = 'unconfirmed segments are kept; sending must catch up (or the binding must succeed)'
            if not self._budget_warned:
                self._budget_warned = True
                logging.getLogger(__name__).warning('local strategy log is near its %d byte budget: %s', budget, note)
        except Exception:  # Retention is housekeeping and must never raise into trading.
            self._diagnostics.report('local_retention_failed')

    def _report_unsent_discarded(self, segments, freed):
        """Segments dropped at the hard limit while the monitor binding was still pending: one diagnostic record per
        event and a single console notice, so the loss is never silent."""
        self._diagnostics.report('unsent_data_discarded')
        if not getattr(self, '_discard_announced', False):
            self._discard_announced = True
            import sys
            sys.stderr.write('[TradeLearn] 监控绑定尚未成功，本地日志已达磁盘预算硬上限：最旧的未发送日志已被丢弃。'
                             ' / Unsent log data was discarded: the local log hit its hard disk limit while the '
                             'monitor binding is still pending.\n')
            sys.stderr.flush()
        try:
            self.record('exception', {'operation': 'local_log_roll', 'exception_type': 'UNSENT_DATA_DISCARDED',
                                      'segments': segments, 'bytes': freed})
        except Exception:  # The log may be unwritable when reporting data already discarded.
            self._diagnostics.report('diagnostic_write_failed')

    # Kinds written as they are (non-null fields); the others are mapped by ``record`` below.
    _PASS_THROUGH = frozenset({'heartbeat', 'market_health', 'risk_check', 'signal', 'calculation', 'exception',
                               'instrument_status', 'rebalance_batch'})

    def record(self, kind, fields, *, source_ts_ns=None, observed_ts_ns=None, observed_mono_ns=None):
        """Single entry for facts the strategy layer observes; maps each onto the trading log format."""
        clocks = dict(observed_ts_ns=observed_ts_ns, observed_mono_ns=observed_mono_ns)
        if kind in {'risk_check', 'exception'}:
            field = 'risk_check_id' if kind == 'risk_check' else 'exception_id'
            fields = dict(fields)
            fields.setdefault(field, f'{self.run_id}:{kind}:{uuid.uuid4().hex}')
        if kind in self._PASS_THROUGH:
            return self._emit(kind, public_value(dict(fields)), source_ts_ns=source_ts_ns, **clocks)
        if kind == 'lifecycle':
            payload = dict(phase=fields.get('state', 'unknown'), event=fields.get('event'), symbol=fields.get('symbol'))
            return self._emit('lifecycle', payload, source_ts_ns=source_ts_ns, **clocks)
        if kind == 'bar_observation':
            self.register_instrument(fields.get('instrument_metadata'))
            return self._emit('bar', bar_payload(public_value(fields)), source_ts_ns=source_ts_ns, **clocks)
        if kind == 'order_notify':
            return self._emit('order_notify', public_value(dict(fields)), source_ts_ns=source_ts_ns, **clocks)
        if kind == 'ext':
            # Adapter-owned records with no standard form (coverage markers, ...): name + fields, nothing else.
            return self._emit('ext', dict(name=fields['name'], fields=without_nulls(public_value(dict(fields['fields'])))),
                              source_ts_ns=source_ts_ns, **clocks)
        raise ValueError(f'no trading-log mapping for fact kind {kind!r}')

    def register_instrument(self, metadata):
        """Declare one instrument's public facts (multiplier, is_inverse, currencies, precisions) in ``run_start``; the
        first registration of an instrument is written with the next record, later ones are ignored."""
        if isinstance(metadata, dict) and metadata.get('id') and metadata['id'] not in self._instruments:
            self._instruments[metadata['id']] = without_nulls(metadata)
            self.writer.update_identity(instruments=list(self._instruments.values()))

    def log_fill_detail(self, *, trade_id, client_order_id, instrument_id, realized, rev=0, observed_ts_ns=None):
        """The broker's own detail of an earlier fill (realized PnL, swap, fee split). It often arrives after the fill
        (deal history, close details), so it is its own record keyed by ``trade_id``; a higher ``rev`` supersedes."""
        payload = dict(trade_id=str(trade_id), client_order_id=str(client_order_id), instrument_id=str(instrument_id),
                       realized=realized)
        if rev:
            payload['rev'] = rev
        return self._emit('fill_detail', payload, observed_ts_ns=observed_ts_ns)

    def log_lifecycle(self, phase, *, state=None, reason=None, observed_ts_ns=None):
        """A run-level phase the runtime reaches: ``startup_flatten`` (the runtime closes inherited positions at start;
        ``state`` engaged -> released) or ``fatal_stop`` (the safety latch; engaged -> released). The orders of a startup
        flatten are ordinary Nautilus orders and leave their own intent/event/fill_detail records."""
        payload = dict(phase=phase, state=state, reason=reason)
        return self._emit('lifecycle', payload, observed_ts_ns=observed_ts_ns)

    def log_rebalance(self, batch_id, phase, *, reason=None, targets_count=None, targets=None, orders=None, outcome_id=None,
                      status=None, observed_ts_ns=None):
        """One rebalance-batch fact (any rebalancing strategy): phase started|selling|buying|completed|aborted. The
        terminal phases need ``outcome_id`` and ``status`` (succeeded|partial|failed); ``orders`` are the
        client_order_ids sent in this phase. ``targets`` (started only): symbol -> planned target weight, as the plan
        stated it (not recomputed)."""
        payload = dict(batch_id=str(batch_id), phase=phase, reason=reason, targets_count=targets_count,
                       targets=None if targets is None else {str(k): v for k, v in targets.items()},
                       orders=None if orders is None else [str(o) for o in orders], outcome_id=outcome_id, status=status)
        return self._emit('rebalance_batch', payload, observed_ts_ns=observed_ts_ns, source_ts_ns=observed_ts_ns)

    def take_tl_entry(self):
        """The TradeLearn decision entry of the order now being submitted (once), or None for SDK-origin orders."""
        entry, self._pending_tl_entry = self._pending_tl_entry, None
        return entry

    def _stage_tl_order(self, client_order_id, fields, quote, risk, *, decision=None, is_child=False):
        if decision is None:
            decision = self.take_tl_entry()
        cid = str(client_order_id)
        if fields is not None:
            fields = dict(fields)
            if not is_child and self._active_calculation is not None:
                trace = f'{self.run_id}:trace:{uuid.uuid4().hex}'
                fields['calculation_id'] = self._active_calculation['calculation_id']
                fields['_staged_trace_id'] = trace
                self._active_calculation['trace_ids'].append(trace)
                self._tl_order_calcs[cid] = (self._active_calculation, trace)
        self._tl_orders[cid] = decision, fields, quote, risk

    def _take_tl_order(self, client_order_id, *, discard=False):
        cid = str(client_order_id)
        staged_calc = self._tl_order_calcs.pop(cid, None)
        entry = self._tl_orders.pop(cid, (None, None, None, None))
        if discard and staged_calc is not None:
            calc, trace = staged_calc
            if trace in calc['trace_ids']:
                calc['trace_ids'].remove(trace)
        return entry

    def _stage_order_reference(self, client_order_id, reference):
        if reference is not None:
            self._staged_tl_references[str(client_order_id)] = self._validate_reference(reference)

    def _take_order_reference(self, client_order_id):
        return self._staged_tl_references.pop(str(client_order_id), None)

    def log_market_quote(self, *, client_order_id, instrument_id, quote, observed_ts_ns=None, observed_mono_ns=None):
        """The best bid/ask the strategy had in the cache when it submitted ``client_order_id`` (one small record per
        order; nothing when the cache holds no quote)."""
        payload = dict(client_order_id=str(client_order_id), instrument_id=str(instrument_id),
                       quote_source='strategy_consumed_bbo_at_submit', bid_price=str(quote.bid_price),
                       ask_price=str(quote.ask_price), ts_event_ns=int(quote.ts_event))
        return self._emit('market_quote', payload, observed_ts_ns=observed_ts_ns, observed_mono_ns=observed_mono_ns)

    def log_order_intent(self, request, *, dispatch, decision=None, details=None, observed_ts_ns=None, observed_mono_ns=None):
        """One ``order_intent`` per order, written BEFORE the order reaches Nautilus. ``decision`` is the TL entry
        (clocks + market callback), absent for SDK-origin submissions; the quote comes from the bound reference."""
        cid = request['client_order_id']
        self._remember_order(dict(client_order_id=cid))
        reference = self._order_references.get(cid)
        payload = order_intent_payload(request, dispatch, decision=decision, reference=reference, details=details)
        if reference is not None:
            payload['reference_id'] = reference.get('reference_id')
        trace = self._order_traces.get(cid)
        if trace and 'trace_id' not in payload:
            payload['trace_id'] = trace
        return self._emit('order_intent', payload, observed_ts_ns=observed_ts_ns, observed_mono_ns=observed_mono_ns)

    def record_event(self, kind, event, *, observed_ts_ns=None, observed_mono_ns=None, extra=None, origin=None,
                     adopt=False):
        """A fill Nautilus books to the EXTERNAL actor is recorded under this strategy, keeping the native client order id:
        ``adopt`` for one of the strategy's own orders (read back after a restart), ``origin='broker'`` for one the broker made
        on the strategy's holdings without any order of it."""
        if not hasattr(type(event), 'to_dict'):
            return None  # no official serialisation (PositionOpened/Changed/Closed): derived from fills + account_snapshot
        if self.settings.framework_strategy_id is not None and getattr(event, 'strategy_id', None) is None:
            raise ValueError('event identity missing explicit native actor binding')
        bindings = {'strategy_id': self.settings.framework_strategy_id or self.settings.strategy_id,
                    'account_id': self.settings.framework_account_id or self.settings.account_id}
        for field, expected in bindings.items():
            value = getattr(event, field, None)
            if value is not None and str(value) != expected and not ((origin or adopt) and field == 'strategy_id'):
                raise ValueError('event identity does not match connector binding')
        if kind == 'order_filled' and self.stale_fill(event):
            logging.getLogger(__name__).warning(
                'fill %s of order %s was counted before and its record has aged out: not recorded again', event.trade_id, event.client_order_id)
            return None
        fields = public_fields(event, EVENT_FIELDS)
        if origin or adopt:
            fields['strategy_id'] = bindings['strategy_id']
        if self.settings.framework_strategy_id is not None:
            fields['framework_strategy_id'] = fields['strategy_id']
        if self.settings.framework_account_id is not None:
            fields['framework_account_id'] = fields['account_id']
        fields['order_reference'] = self._order_references.get(fields['client_order_id'])
        fields['event_id'] = public_value(getattr(event, 'id', None) or getattr(event, 'event_id', None))
        fields['side'] = fields['order_side'] if fields['order_side'] is not None else fields['side']
        fields['quantity'] = fields['last_qty'] if fields['last_qty'] is not None else fields['quantity']
        fields['price'] = fields['last_px'] if fields['last_px'] is not None else fields['price']
        commission = getattr(event, 'commission', None)
        fields['commission_currency'] = public_value(getattr(commission, 'currency', None))
        fields['realized_pnl_currency'] = public_value(getattr(getattr(event, 'realized_pnl', None), 'currency', None))
        cid = fields['client_order_id']
        fields['order_reference'] = self._order_references.get(cid)
        fields['trace_id'] = self._order_traces.get(cid)
        fields['phase'] = 'strategy_callback'
        if extra:
            # Extensions may attach metadata, never replace validated native
            # facts or the logger-owned causal/revision identity.
            protected = set(EVENT_FIELDS) | {
                'framework_strategy_id', 'framework_account_id', 'order_reference',
                'event_id', 'trace_id', 'phase', 'commission_currency', 'realized_pnl_currency',
                'revision', 'correction_of', 'correction_kind', 'execution_source_ts_ns'}
            for name in protected & extra.keys():
                if public_value(extra[name]) != fields.get(name):
                    raise ValueError('observation extra cannot rewrite validated event identity')
        trade = fields.get('trade_id')
        if kind in ('order_filled', 'order_fill_voided') and trade:
            fields['execution_source_ts_ns'] = getattr(event, 'ts_event', None)
            execution = self._execution_key(fields)
            previous = self._fills.get(execution)
            event_id = fields['event_id']
            if previous:
                fields['execution_source_ts_ns'] = previous['fields'].get('execution_source_ts_ns')
            if event_id and event_id in self._fill_events:
                replay = self._fill_events[event_id]
            else:
                replay = None
            if replay is not None:
                for name in ('quantity', 'price', 'commission', 'commission_currency', 'client_order_id',
                             'venue_order_id', 'instrument_id', 'side', 'currency', 'voided_qty'):
                    if fields.get(name) is not None and replay.get(name) != fields[name]:
                        raise ValueError('native fill event identity changed its exact facts')
                for name in ('revision', 'correction_of', 'correction_kind', 'execution_source_ts_ns'):
                    if name in replay:
                        fields[name] = replay[name]
                if kind == 'order_fill_voided':
                    for name in ('quantity', 'price', 'commission', 'commission_currency', 'client_order_id',
                                 'venue_order_id', 'instrument_id', 'side', 'currency'):
                        if fields.get(name) is None:
                            fields[name] = replay.get(name)
            changed = (previous is not None and any(fields.get(name) != previous['fields'].get(name)
                       for name in ('quantity', 'price', 'commission', 'commission_currency', 'side', 'currency')))
            if replay is None and previous and previous['event_id'] != event_id and (changed or kind == 'order_fill_voided'):
                fields['revision'] = previous['revision'] + 1
                fields['correction_of'] = previous['event_id']
                if kind == 'order_fill_voided':
                    fields['correction_kind'] = 'fill_voided'
                    # The void event references a prior execution, rather than a
                    # second fill. Carry its immutable public execution fields.
                    for name in ('quantity', 'price', 'side', 'currency', 'client_order_id',
                                 'venue_order_id', 'instrument_id'):
                        original = previous['fields'][name]
                        if fields.get(name) is not None and fields[name] != original:
                            raise ValueError('fill void identity conflicts with original execution')
                        fields[name] = original
                else:
                    immutable = ('quantity', 'side', 'currency', 'client_order_id', 'instrument_id')
                    if any(fields.get(name) != previous['fields'].get(name) for name in immutable):
                        raise ValueError('execution correction changed immutable identity')
                    old_venue, new_venue = previous['fields'].get('venue_order_id'), fields.get('venue_order_id')
                    if old_venue is not None and new_venue is not None and old_venue != new_venue:
                        raise ValueError('execution venue order identity changed')
                    fields['correction_kind'] = ('price_restatement' if fields['price'] != previous['fields']['price']
                                                 else 'fee_revision')
            elif replay is None and previous:
                for name in ('revision', 'correction_of', 'correction_kind'):
                    if name in previous['fields']:
                        fields[name] = previous['fields'][name]
            elif replay is None:
                fields['revision'] = 0
                if kind == 'order_fill_voided':
                    # Preserve the public reference; server will reject a void
                    # until its original execution has arrived.
                    fields['correction_kind'] = 'fill_voided'
        if extra:
            fields.update(public_value(extra))
        body = type(event).to_dict(event) if hasattr(type(event), 'to_dict') else None
        if body is None:
            raise ValueError(f'{type(event).__name__} has no official serialisation; it is not a loggable order event')
        ext = {}
        if kind == 'order_filled' and fields.get('order_reference'):
            ext['order_reference'] = fields['order_reference']
        payload = order_event_payload(public_value(body), {k: fields.get(k) for k in (
            'revision', 'correction_of', 'correction_kind', 'execution_source_ts_ns')})
        if origin or adopt:
            payload['strategy_id'] = bindings['strategy_id']
        if origin:
            payload['origin'] = origin
        record_id = self._emit(kind, payload, source_ts_ns=getattr(event, 'ts_event', None),
                               observed_ts_ns=observed_ts_ns, observed_mono_ns=observed_mono_ns, ext=ext or None)
        fact = dict(record_id=record_id, run_id=self.run_id)
        # Advance only after queue admission. A rejected append must be safe to
        # retry against the last accepted correction parent, including voids.
        if kind.startswith('order_') and not origin:
            self._remember_order({k: None if fields.get(k) is None else str(fields[k]) for k in ('client_order_id', 'venue_order_id')},
                                 self._last_obs_ns)
        if kind in ('order_filled', 'order_fill_voided') and trade and event_id:
            text = {k: None if v is None else str(v) for k, v in fields.items()}
            if replay is None:
                if kind == 'order_filled' and previous is None:
                    self._marks.add(mark(*execution, text.get('side')), text.get('quantity'))
                    self._book(text)
                elif kind == 'order_fill_voided' and previous is not None:
                    before = {k: None if v is None else str(v) for k, v in previous['fields'].items()}
                    self._book(before, text.get('voided_qty') or before.get('quantity'))
                if kind == 'order_fill_voided':
                    self._void_mark(text, reverse=previous is None)
                self._booked_ns = max(self._booked_ns, self._last_obs_ns)
            self._window.touch(execution[1], self._last_obs_ns, execution=execution, event_id=event_id)
            self._fill_events[event_id] = dict(fields)
            if hasattr(self._fill_events, 'acknowledge'):
                self._fill_events.acknowledge(event_id, fact['record_id'], accepted=self._history_accepted)
            self._fill_events.move_to_end(event_id)
            if hasattr(self._fill_events, 'maybe_spill'):
                self._fill_events.maybe_spill(self._history_durable_watermark)
            if previous is None or fields.get('revision', 0) >= previous['revision']:
                self._fills[execution] = dict(event_id=event_id, revision=fields.get('revision', 0), fields=_execution_facts(fields))
                self._fills.move_to_end(execution)
        return fact

    _PRICE_SIGNAL_EXACT = frozenset({
        'mid_price', 'price', 'bid_price', 'ask_price', 'bid', 'ask', 'last_price', 'mark_price',
        'limit_price', 'stop_price', 'open', 'high', 'low', 'close', 'fast', 'slow', 'ma', 'ema', 'sma', 'vwap',
    })
    _PRICE_SIGNAL_SUFFIXES = ('_price', '_px', '_bid', '_ask', '_mid', '_ma', '_ema', '_sma', '_vwap')

    @classmethod
    def _is_price_signal_field(cls, name):
        return isinstance(name, str) and (name in cls._PRICE_SIGNAL_EXACT or name.endswith(cls._PRICE_SIGNAL_SUFFIXES))

    def _instrument_precision(self, instrument_id, kind):
        if not instrument_id:
            return None
        meta = self._instruments.get(str(instrument_id))
        if not isinstance(meta, dict):
            return None
        prec = meta.get(f'{kind}_precision')
        if type(prec) is int and prec >= 0:
            return prec
        inc = meta.get(f'{kind}_increment')
        if inc is not None:
            try:
                dec = Decimal(str(inc))
                if dec.is_finite() and dec > 0:
                    exp = dec.as_tuple().exponent
                    return max(0, -exp) if isinstance(exp, int) else None
            except (InvalidOperation, ValueError):
                return None
        return None

    def _format_signal_fields(self, fields):
        instrument = fields.get('instrument_id')
        price_precision = self._instrument_precision(instrument, 'price')
        size_precision = self._instrument_precision(instrument, 'size')
        out = {}
        for key, value in fields.items():
            precision = (size_precision if key == 'target_position'
                         else price_precision if self._is_price_signal_field(key) else None)
            if precision is None or value is None or isinstance(value, bool):
                out[key] = value
                continue
            if isinstance(value, (Decimal, int, float, str)):
                try:
                    dec = value if isinstance(value, Decimal) else Decimal(str(value))
                except (InvalidOperation, ValueError):
                    out[key] = value
                    continue
                if not dec.is_finite():
                    out[key] = value  # let public_value fail on non-finite numbers
                    continue
                out[key] = format(dec.quantize(Decimal(10) ** -precision, rounding=ROUND_HALF_EVEN), 'f')
            else:
                out[key] = value
        return out

    def signal(self, fields, *, observed_ts_ns=None, observed_mono_ns=None):
        formatted = self._format_signal_fields(fields)
        trace = formatted.pop('_staged_trace_id', None) or f'{self.run_id}:trace:{uuid.uuid4().hex}'
        formatted['trace_id'] = trace
        if 'calculation_id' not in formatted and self._active_calculation is not None:
            formatted['calculation_id'] = self._active_calculation['calculation_id']
        self.record('signal', formatted, observed_ts_ns=observed_ts_ns, observed_mono_ns=observed_mono_ns)
        if self._active_calculation is not None and trace not in self._active_calculation['trace_ids']:
            self._active_calculation['trace_ids'].append(trace)
        return trace

    def risk_check(self, *, trace_id, passed, reason, fields=None, observed_ts_ns=None):
        return self.record('risk_check', dict(fields or {}, trace_id=trace_id, passed=bool(passed), reason=reason),
                           observed_ts_ns=observed_ts_ns)

    @staticmethod
    def _validate_reference(reference):
        from decimal import Decimal
        required={'instrument_id','side','price','price_currency','quantity_unit','source_ts_ns','source_reference'}
        if not isinstance(reference,dict) or set(reference)!=required:
            raise ValueError('complete explicit order reference required')
        if (reference['side'] not in {'BUY','SELL'} or type(reference['source_ts_ns']) is not int
                or reference['source_ts_ns']<=0 or any(not isinstance(reference[k],str) or not reference[k]
                    for k in required-{'source_ts_ns'})):
            raise ValueError('invalid order reference identity/clock')
        price=reference['price']
        if not re.fullmatch(r'\d+(?:\.\d+)?',price) or not Decimal(price).is_finite() or Decimal(price)<=0:
            raise ValueError('exact positive order reference price required')
        return dict(reference)

    def _reference_id(self, cid, reference, origin_run_id):
        import hashlib
        identity=[self.settings.source,self.settings.strategy_id,self.settings.account_id,origin_run_id,cid,reference]
        return hashlib.sha256(json.dumps(identity,sort_keys=True,separators=(',',':')).encode()).hexdigest()

    def bind_order(self, client_order_id, trace_id, *, reference=None):
        cid = str(client_order_id)
        if cid in self._order_traces and self._order_traces[cid] != trace_id:
            raise ValueError('order trace cannot change')
        prepared=None
        if reference is not None:
            reference=self._validate_reference(reference)
            old=self._order_references.get(cid)
            if old is not None:
                if old['origin_run_id']!=self.run_id:
                    raise ValueError('client order ID reuse cannot rebind a recovered reference')
                if {k:old[k] for k in reference}!=reference:
                    raise ValueError('immutable order reference cannot change')
            else:
                reference_id=self._reference_id(cid,reference,self.run_id)
                prepared=dict(reference,reference_id=reference_id,reference_revision=0,origin_run_id=self.run_id)
                # Persisted with the order_intent that is written before the order reaches Nautilus.
        self._order_traces[cid] = trace_id
        self._window.touch(cid, time.time_ns())
        if prepared is not None:
            self._order_references[cid]=prepared
            if hasattr(self._order_references, 'maybe_spill'):
                self._order_references.maybe_spill(self._history_durable_watermark)

    def sample_account(self, cache, *, observed_ts_ns, force=False, prefer_last=False):
        """One atomic ``account_snapshot`` when the account, positions or open orders changed since the last one, or
        when the heartbeat (60 s) is due; the snapshot is read from the official cache on the framework thread."""
        from .log import reports
        settings = self.settings
        account_id = settings.framework_account_id or settings.account_id
        from nautilus_trader.model import AccountId, StrategyId
        native_account = AccountId(account_id)
        account = cache.account(native_account)
        actor = StrategyId(settings.framework_strategy_id or settings.strategy_id)
        # every order not closed, emulated and waiting triggers included; the account's too (an own order read back
        # after a restart may sit under EXTERNAL)
        self.expire_orders(lambda: [o.client_order_id for o in (*cache.orders(strategy_id=actor),
                                    *cache.orders(account_id=native_account)) if not o.is_closed], observed_ts_ns)
        if account is None or getattr(account, 'last_event', None) is None:
            return None
        state = reports.account_state_dict(account.last_event)
        if not state.get('balances'):
            return None  # an empty/failed query result is no account state: never written
        orders = cache.orders_open(strategy_id=actor, account_id=native_account)
        order_reports = [reports.order_report(o, account_id=native_account, ts_init=observed_ts_ns) for o in orders]
        positions = cache.positions_open(strategy_id=actor, account_id=native_account)
        position_reports = [reports.position_report(p, account_id=native_account, ts_init=observed_ts_ns)
                            for p in positions]
        positions_block = dict(complete=True, reports=position_reports)
        ext = reports.open_price_valuation(cache, positions, observed_ns=observed_ts_ns, prefer_last=prefer_last)
        scalars, groups = self.account_scalars(account.last_event, state, cache, native_account, positions,
                                                prefer_last=prefer_last)
        if scalars is not None:
            scalars.update(self.account_info(account.last_event, state, positions))
            ext = dict(ext or {}, account=scalars)
        if groups:
            ext = dict(ext or {}, account_by_currency=groups)
        payload = dict(state=state, positions=positions_block, open_orders=dict(complete=True, reports=order_reports))
        fingerprint = self._snapshot_fingerprint(state, position_reports, order_reports, ext, positions_block['complete'],
                                                 wallet=bool(groups))
        last = self._last_snapshot
        if (not force and last is not None and last[0] == fingerprint
                and observed_ts_ns - last[1] < ACCOUNT_HEARTBEAT_NS):
            return None
        record_id = self._emit('account_snapshot', payload, observed_ts_ns=observed_ts_ns,
                               source_ts_ns=state.get('ts_event'), ext=ext)
        self._last_snapshot = (fingerprint, observed_ts_ns)
        return record_id

    def account_scalars(self, event, state, cache, account_id, positions, *, prefer_last=False, closing=False):
        from .log import reports
        mode = reports.account_mode_for_type(self._account_total_mode, state['account_type'])
        if mode == 'wallet':
            primary, groups = reports.wallet_account_groups(state, cache, account_id, prefer_last)
            return (None if primary is None else dict(groups[primary], currency=primary)), groups
        balance = reports.account_balance(state)
        if balance is None:
            return None, {}
        unrealized = None
        if mode is not None and not closing:
            unrealized = reports.unrealized_from_marks(cache, positions, balance['currency'], prefer_last)
        verified = reports.equity_total_verified(event, self._account_info_keys.get('equity_total'), balance['total'])
        if not verified:
            self._diagnostics.report('account_equity_unverified')
            if closing:
                return None, {}
        scalars = reports.account_scalars(balance, unrealized, mode=mode if verified else None)
        return (dict(scalars, ccy=balance['currency']) if closing else scalars), {}

    def account_info(self, account_state, state, positions):
        """The venue's ``account_info`` facts of one ``AccountState``, the same for ``account_snapshot`` and
        ``session_close``; the descriptor's keys were read once, when the logger was built."""
        from .log import reports
        facts, mixed = reports.account_info_facts(account_state, self._account_info_keys, [
            *(row['currency'] for row in state['balances']), *(getattr(p, "settlement_currency", None) for p in positions)])
        if mixed:
            self._diagnostics.report('account_info_multi_currency')
        return facts

    # Marks move with every quote: what they derive (the cash balance, the unrealized PnL, each position's mark price) must not
    # make an otherwise unchanged account look changed, or a quiet account is written at every monitor tick. Real account,
    # position and order changes (the venue's AccountState, quantities, open orders) still write at once; the 60 s heartbeat
    # still writes the latest marks.
    _MARK_DERIVED = {'account': ('balance', 'unrealized_pnl'), 'positions': ('mark_price', 'unrealized_pnl')}

    @classmethod
    def _snapshot_fingerprint(cls, state, position_reports, order_reports, ext, complete, *, wallet=False):
        def stable(rows):  # report_id/ts_init are fresh per sample like the valuation clocks
            return [{k: v for k, v in row.items() if k not in ('report_id', 'ts_init')} for row in rows]

        def untimed(value):
            if isinstance(value, dict):
                return {k: untimed(v) for k, v in value.items() if k != 'ts'}
            return value
        stable_ext = untimed(ext)
        if isinstance(stable_ext, dict):
            account = stable_ext.get('account')
            if isinstance(account, dict):
                stable_ext['account'] = {k: v for k, v in account.items()
                                         if k not in cls._MARK_DERIVED['account'] and (not wallet or k != 'equity')}
                if wallet:
                    stable_ext['account']['equity_available'] = 'equity' in account
            groups = stable_ext.get('account_by_currency')
            if isinstance(groups, dict):
                stable_ext['account_by_currency'] = {ccy: 'equity' in group for ccy, group in groups.items()}
            positions = stable_ext.get('positions')
            if isinstance(positions, dict):
                stable_ext['positions'] = {name: ({k: v for k, v in row.items() if k not in cls._MARK_DERIVED['positions']}
                                                  if isinstance(row, dict) else row) for name, row in positions.items()}
        return json.dumps([state, stable(position_reports), stable(order_reports), stable_ext, complete], sort_keys=True,
                          separators=(',', ':'), ensure_ascii=False)

    @staticmethod
    def _safe_error_class(value):
        allowed={'RuntimeError','ValueError','TypeError','OSError','JSONDecodeError',
                 'ClientError','TimeoutError','ConnectionError','EndpointConnectionError',
                 'ConnectTimeoutError','ReadTimeoutError','BufferError','PermissionError',
                 'RecordExceedsTransportLineLimit'}
        return value if value in allowed else ('UNCLASSIFIED' if value is not None else None)

    @staticmethod
    def _recorder_code(error,closed):
        fixed={'recorder queue capacity exhausted':'QUEUE_CAPACITY_EXHAUSTED',
               'recorder worker disconnected':'WORKER_DISCONNECTED',
               'native recorder requires native payload':'RECORDER_MODE_MISMATCH',
               'invalid object JSON or record exceeds segment_bytes':'INVALID_RECORD_OR_SIZE',
               'explicit native recorder and valid producer clock required':'INVALID_NATIVE_CLOCK_OR_MODE',
               'recorder closed':'CLOSED'}
        if error in fixed:return fixed[error]
        if isinstance(error,str) and error.startswith('storage:'):
            if error=='storage: recorder disk limit exceeded':return 'RECORDER_DISK_BUDGET_EXHAUSTED'
            if error=='storage: storage already failed':return 'STORAGE_ALREADY_FAILED_ORIGINAL_UNAVAILABLE'
            if 'native formatter failed' in error:return 'NATIVE_FORMATTER_FAILED'
            if error=='storage: invalid native producer clock':return 'STORAGE_INVALID_NATIVE_CLOCK'
            errno=re.search(r'\(os error ([0-9]+)\)',error)
            if errno:
                code={2:'STORAGE_ENOENT',5:'STORAGE_EIO',13:'STORAGE_EACCES',16:'STORAGE_EBUSY',17:'STORAGE_EEXIST',24:'STORAGE_EMFILE',28:'STORAGE_ENOSPC',30:'STORAGE_EROFS',122:'STORAGE_EDQUOT'}.get(int(errno.group(1)))
                if code:return code
            return 'STORAGE_ERROR_UNCLASSIFIED'
        if error is not None:return 'RECORDER_ERROR_UNCLASSIFIED'
        return 'CLOSED' if closed is True else 'OK'

    def health_summary(self):
        """Same-owner read-only diagnostics. Never return native text, identities or paths."""
        result=dict(schema_version=1,checked_at_ns=time.time_ns(),queue_capacity=self.settings.capacity,
                    queue_outstanding=None,queue_outstanding_available=False,
                    logger_error_class=self._safe_error_class(self._error),degraded=self._diagnostics.counts())
        try:
            state=json.loads(self.recorder.status())
            accepted=state.get('accepted');durable=state.get('durable');closed=state.get('closed')
            accepted=accepted if type(accepted) is int and accepted>=0 else None
            durable=durable if type(durable) is int and durable>=0 else None
            closed=closed if type(closed) is bool else None
            result.update(recorder_code=self._recorder_code(state.get('error'),closed),recorder_closed=closed,
                          accepted=accepted,durable=durable,
                          accepted_minus_durable=accepted-durable if accepted is not None and durable is not None and accepted>=durable else None)
        except Exception as exc:
            result.update(recorder_code='HEALTH_READ_FAILED',recorder_closed=None,accepted=None,durable=None,
                          accepted_minus_durable=None,status_read_error_class=self._safe_error_class(type(exc).__name__))
        degraded=[name for name,index in (('fill_event',self._fill_events),('order_reference',self._order_references))
                  if getattr(index,'error',None) is not None]
        result['history_index']=dict(enabled=self.settings.history_hot_limit>0,degraded=degraded)
        if self.sender is not None:
            try:
                sender=self.sender.health();sent=sender.get('sent');checked=sender.get('checked_at');running=sender.get('running')
                result['sender']=dict(running=running if type(running) is bool else None,
                    error_class=self._safe_error_class(sender.get('error')),
                    sent=sent if type(sent) is int and sent>=0 else None,
                    checked_at=checked if type(checked) in (int,float) and math.isfinite(checked) else None)
            except Exception as exc:result['sender']=dict(error_class='HEALTH_READ_FAILED',status_read_error_class=self._safe_error_class(type(exc).__name__))
        return result

    def _report_recorder_rejection(self):
        # Existing bounded application/Docker logs are the persistence destination.
        # Diagnostic failures cannot replace the original append rejection or drive trading.
        try:
            summary=self.health_summary()
            if summary['recorder_code']=='OK':summary['recorder_code']='APPEND_REJECTED_WITHOUT_NATIVE_ERROR'
            logging.getLogger(__name__).error('monitor_recorder_rejected %s',json.dumps(summary,sort_keys=True,separators=(',',':'),allow_nan=False))
            return summary['recorder_code']
        except Exception:  # Preserve the original append failure if its diagnostic cannot be logged.
            self._diagnostics.report('diagnostic_write_failed')

    def health(self):
        result = json.loads(self.recorder.status())
        if self._error is not None:
            result['error'] = self._error
        if self.sender is not None:
            result['sender'] = self.sender.health()
        return result

    def _history_durable_watermark(self):
        # An acceptance ordinal is distinct from record_id. Failed appends
        # consume an ID, and the recorder's durable count only includes successes.
        state = json.loads(self.recorder.status())
        accepted, durable = state.get('accepted'), state.get('durable')
        if (state.get('error') or type(accepted) is not int or type(durable) is not int
                or accepted != self._history_accepted or not 0 <= durable <= accepted):
            return -1
        return durable

    def flush(self):
        self._flush_console()
        result = json.loads(self.recorder.flush())
        if result.get('error'):
            self._error = result['error']
            raise RuntimeError('native monitor persistence failed')
        # A successful native barrier is the only authority for capacity
        # recovery. Preserve unrelated observation/IO errors.
        if self._error == 'storage: recorder disk limit exceeded':
            self._error = None
        return result

    def close(self):
        if self._closed:
            return getattr(self, '_close_result', {'closed': True})
        self._flush_console()
        # Seal local raw data. Network sending stops asynchronously; no network
        # wait is added to the framework lifecycle callback.
        for name in ('_order_references', '_fill_events'):
            history = getattr(self, name, None)
            close = getattr(history, 'close', None)
            if callable(close):
                close()
        self.wait_state_saved()
        self._marks.close()  # what is not yet written is brought back by the records at the next start
        result = json.loads(self.recorder.close())
        if self.sender is not None:
            self.sender.stop.set()
        self._closed = True
        self._close_result = result
        return result

    def finish_delivery(self, timeout=40):
        """Application shutdown may join sender outside strategy callbacks.

        This is not an archive receipt and never permits deleting raw segments.
        """
        hook = self._exit_delivery
        if hook is not None:
            import atexit
            atexit.unregister(hook)
            self._exit_delivery = None
        result = self.close()
        if self.sender is not None:
            self.sender.close(timeout)
        return result
