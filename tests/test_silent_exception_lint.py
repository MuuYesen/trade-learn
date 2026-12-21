from importlib import util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts' / 'check_silent_exceptions.py'
SPEC = util.spec_from_file_location('check_silent_exceptions', SCRIPT)
lint = util.module_from_spec(SPEC)
SPEC.loader.exec_module(lint)


@pytest.mark.parametrize('fallback', ['pass', 'continue', 'break', 'return', 'return None',
                                      'return []', 'return {}', 'return ()', 'return False',
                                      'return ""', 'fallback = None'])
@pytest.mark.parametrize('exception', ['', ' Exception', ' builtins.BaseException',
                                       ' (ValueError, Exception)'])
def test_broad_silent_fallbacks_are_flagged(fallback, exception):
    source = f'try:\n    work()\nexcept{exception}:\n    {fallback}\n'
    assert lint.find_violations(source) == [3]


@pytest.mark.parametrize('handler', [
    'except FileNotFoundError:\n    return None',
    'except Exception:\n    raise',
    'except Exception:\n    degraded("write_failed")\n    return None',
    'except Exception:  # silent-except: Error already recorded by the response boundary.\n    return',
])
def test_narrow_reported_and_documented_handlers(handler):
    assert lint.find_violations(f'try:\n    work()\n{handler}\n') == []


def test_exemption_must_have_actual_reason_in_comment():
    assert lint.find_violations('try:\n    work()\nexcept:  # silent-except:\n    pass') == [3]
    assert lint.find_violations('try:\n    work()\nexcept:\n    return "# silent-except: string"') == []
