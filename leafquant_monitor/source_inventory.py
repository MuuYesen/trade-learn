"""Explicit closure (code plus the one package data file) for roles which read or send but do not create a recorder."""
from pathlib import Path

TRANSPORT_MODULES = ('__init__.py', 'codec.py', 'sqs_transport.py', 'source_file_contract.py',
                     'source_file_sender.py', 'archive_receipt_client.py', 'filesystem.py')
# The reader side (Monitor, Batcher, Ledger) decodes through ``leafquant_monitor.log``. The package reads its format
# description (format.json) at import, so that data file belongs to the closure as much as the modules do.
LOG_MODULES = ('__init__.py', 'decode.py', 'declared.py', 'render.py', 'timing.py', 'format.json')


def transport_sources():
    root = Path(__file__).resolve().parent
    result = {'leafquant_monitor/' + name: root / name for name in TRANSPORT_MODULES}
    result.update({'leafquant_monitor/log/' + name: root / 'log' / name for name in LOG_MODULES})
    if any(path.is_symlink() or not path.is_file() for path in result.values()):
        raise ValueError('regular public transport source closure required')
    return result
