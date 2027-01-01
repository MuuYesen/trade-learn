"""Explicit closure (code plus the one package data file) for roles which read or send but do not create a recorder."""
from pathlib import Path

TRANSPORT_MODULES = ('__init__.py', 'sqs_transport.py', 'source_file_contract.py',
                     'source_file_sender.py', 'archive_receipt_client.py', 'filesystem.py', 'snapshots.py', '_diagnostics.py',
                     'sender.py', 'source_retry.py', 'recovery.py', 'publications.py')
# The reader side (Monitor, Batcher, Ledger) decodes through ``leafquant_monitor.log``. The package reads its format
# description (format.json) at import, so that data file belongs to the closure as much as the modules do.
LOG_MODULES = ('__init__.py', 'decode.py', 'declared.py', 'emit.py', 'execution.py', 'render.py', 'reports.py', 'timing.py',
               'format.json')


# The adapter descriptors (schema, reader and the official descriptors) are read by ``source_file_contract``.
ADAPTER_MODULES = ('__init__.py', 'descriptor.schema.json')


def transport_sources():
    root = Path(__file__).resolve().parent
    result = {'leafquant_monitor/' + name: root / name for name in TRANSPORT_MODULES}
    result.update({'leafquant_monitor/adapters/' + name: root / 'adapters' / name for name in ADAPTER_MODULES})
    result.update({'leafquant_monitor/adapters/official/' + path.name: path
                   for path in sorted((root / 'adapters' / 'official').glob('*.json'))})
    result.update({'leafquant_monitor/adapters/extra/' + path.name: path
                   for path in sorted((root / 'adapters' / 'extra').glob('*.json'))})  # exported at image build
    result.update({'leafquant_monitor/log/' + name: root / 'log' / name for name in LOG_MODULES})
    if any(path.is_symlink() or not path.is_file() for path in result.values()):
        raise ValueError('regular public transport source closure required')
    return result
