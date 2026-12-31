"""The start-up check names the instruments the gateway did not load."""
from types import SimpleNamespace as NS

import pytest

pytest.importorskip("nautilus_trader")   # the main test job runs without nautilus

from tradelearn_runtime.execution import _require_loaded_instruments  # noqa: E402


def cache(loaded):
    return NS(instrument=lambda iid: object() if str(iid) in loaded else None)


def test_all_loaded_passes():
    _require_loaded_instruments(['AAPL=STK.SMART', 'KO=STK.SMART'], cache({'AAPL=STK.SMART', 'KO=STK.SMART'}))


def test_the_error_names_the_missing_ones_and_the_loaded_count():
    with pytest.raises(ValueError) as error:
        _require_loaded_instruments(['AAPL=STK.SMART', 'NVDAA=STK.SMART', 'KO=STK.SMART', 'ZZZ=STK.SMART'], cache({'AAPL=STK.SMART', 'KO=STK.SMART'}))
    assert str(error.value) == 'required instrument is not loaded: missing=NVDAA=STK.SMART,ZZZ=STK.SMART; loaded=2/4'


def test_nothing_loaded_is_visible_as_zero_loaded():
    with pytest.raises(ValueError, match=r'loaded=0/2$'):
        _require_loaded_instruments(['A=STK.SMART', 'B=STK.SMART'], cache(set()))
