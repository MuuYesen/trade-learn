"""``tradelearn logs``: read the local strategy log files and show them with the one renderer."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

from .decode import InvalidRecord, LegacyRecord, decode_line
from .render import render_record, should_show
from .timing import TimingIndex

DEFAULT_ROOT = Path('.tradelearn/nautilus')


def find_files(paths):
    """Segment files under the given files/directories; default: every strategy under ``.tradelearn/nautilus``."""
    roots = [Path(p) for p in paths] or [DEFAULT_ROOT]
    found = []
    for root in roots:
        if root.is_file():
            found.append(root)
        elif root.is_dir():
            found.extend(p for p in root.rglob('*.log') if p.is_file())
    return sorted(found, key=lambda p: (p.stat().st_mtime, p.name))


def _lines(files):
    for path in files:
        with path.open('r', encoding='utf-8', errors='replace') as stream:
            for line in stream:
                line = line.rstrip('\n')
                if line:
                    yield line


def show(lines, *, account=False, market=False, show_all=False, raw=False, run=None, out=None):
    """Print the records of ``lines``; returns the number printed. Legacy lines are shown as such, invalid lines
    are named, never skipped silently."""
    out = out or sys.stdout
    lines = list(lines)
    run_starts = {}
    for line in lines:  # a run's identity is in its run_start, wherever it sits in the files
        try:
            obj = json.loads(line)
        except ValueError:
            continue
        if isinstance(obj, dict) and obj.get('kind') == 'run_start' and 'schema_version' not in obj:
            run_starts[obj.get('run')] = obj.get('p')
    index, decoded = TimingIndex(), []
    for line in lines:
        try:
            obj = json.loads(line) if line.startswith('{') else None
            record = decode_line(line, run_starts.get(obj.get('run')) if obj else None)
        except LegacyRecord:
            decoded.append((line, 'legacy', None))
            continue
        except (InvalidRecord, ValueError) as exc:
            decoded.append((line, 'invalid', exc))
            continue
        index.feed(record)
        decoded.append((line, 'ok', record))
    printed = 0
    for line, state, record in decoded:
        if state == 'legacy':
            if show_all or raw:
                print('[旧格式] ' + line[:300], file=out)
                printed += 1
            continue
        if state == 'invalid':
            print(f'[不合规] {record}', file=out)
            printed += 1
            continue
        if run is not None and record.run != run:
            continue
        if not (show_all or should_show(record, account=account, market=market)):
            continue
        if raw:
            print(line, file=out)
        else:
            timing = index.for_fill(record) if record.kind == 'order_filled' else None
            print(render_record(record, timing=timing).text + '\n', file=out)
        printed += 1
    return printed


def main(argv=None):
    parser = argparse.ArgumentParser(prog='tradelearn logs', description='Show the local strategy log (trades and errors by default).')
    parser.add_argument('paths', nargs='*', help='log files or directories (default: .tradelearn/nautilus)')
    parser.add_argument('--account', action='store_true', help='also show account snapshots')
    parser.add_argument('--market', action='store_true', help='also show bars and market health')
    parser.add_argument('--all', dest='show_all', action='store_true', help='show every record')
    parser.add_argument('--raw', action='store_true', help='print the JSONL lines instead of the rendering')
    parser.add_argument('--run', help='only this run id')
    parser.add_argument('--follow', '-f', action='store_true', help='keep reading new lines')
    args = parser.parse_args(argv)
    files = find_files(args.paths)
    if not files:
        print('no log files found', file=sys.stderr)
        return 1
    options = dict(account=args.account, market=args.market, show_all=args.show_all, raw=args.raw, run=args.run)
    show(_lines(files), **options)
    if args.follow:
        seen = {p: p.stat().st_size for p in files}
        try:
            while True:
                time.sleep(1)
                for path in find_files(args.paths):
                    size = path.stat().st_size
                    if size > seen.get(path, 0):
                        with path.open('rb') as stream:
                            stream.seek(seen.get(path, 0))
                            chunk = stream.read().decode('utf-8', errors='replace')
                        seen[path] = size
                        show([l for l in chunk.splitlines() if l], **options)
        except KeyboardInterrupt:
            return 0
    return 0
