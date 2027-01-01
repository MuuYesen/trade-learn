"""``tradelearn logs``: read the local strategy log files and show them with the one renderer."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

from .render import format_date_banner, render_lines
from .root import DEFAULT_STATE_DIR

DEFAULT_ROOT = Path(DEFAULT_STATE_DIR)


def find_files(paths):
    """Segment files under the given files/directories; default: every strategy under ``DEFAULT_STATE_DIR``."""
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
    rows = render_lines(lines, account=account, market=market, show_all=show_all, run=run, include_hidden=False)
    printed, last_date = 0, None
    for row in rows:
        if row.invalid:
            print(row.text, file=out)
        elif raw:
            print(row.raw, file=out)
        else:
            if row.date != last_date:
                print(format_date_banner(row.date, row.strategy_id, row.account_id), file=out)
                last_date = row.date
            print(row.text, file=out)
        printed += 1
    return printed


def main(argv=None):
    parser = argparse.ArgumentParser(prog='tradelearn logs', description='Show the local strategy log (trades and errors by default).')
    parser.add_argument('paths', nargs='*', help=f'log files or directories (default: {DEFAULT_STATE_DIR})')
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
