"""Framework observations require the supported framework's typed public API (no fallback to string identifiers)."""
import sys
import unittest
from unittest.mock import Mock, patch

from leafquant_monitor.snapshots import framework_snapshot


class FrameworkDependencyTests(unittest.TestCase):
    def test_snapshot_does_not_fall_back_to_string_identifiers(self):
        cache = Mock()
        cache.account.return_value = None
        with patch.dict(sys.modules, {'nautilus_trader': None, 'nautilus_trader.model': None}):
            with self.assertRaises(ModuleNotFoundError):
                framework_snapshot(cache, 'account', 'strategy', observed_ts_ns=1)
        cache.account.assert_not_called()


if __name__ == '__main__':
    unittest.main()
