"""The single owner-only directory creator used for backtest run directories."""
import os
import stat

import pytest

from leafquant_monitor.filesystem import (
    check_private_directory, create_private_directory, private_directory_descriptor,
)


def test_descriptor_is_a_protected_dacl_for_the_user_and_system_only():
    assert private_directory_descriptor('S-1-5-21-1') == 'D:P(A;OICI;FA;;;S-1-5-21-1)(A;OICI;FA;;;SY)'


def test_creates_nested_parents_and_refuses_an_existing_directory(tmp_path):
    target = tmp_path / 'a' / 'b' / 'run'
    create_private_directory(target)
    assert target.is_dir()
    with pytest.raises(FileExistsError):
        create_private_directory(target)


@pytest.mark.skipif(os.name == 'nt', reason='POSIX permission bits')
def test_posix_directory_is_owner_only_whatever_the_umask(tmp_path):
    old = os.umask(0)
    try:
        create_private_directory(tmp_path / 'run')
    finally:
        os.umask(old)
    assert stat.S_IMODE((tmp_path / 'run').stat().st_mode) == 0o700


@pytest.mark.skipif(os.name != 'nt', reason='Windows ACL; runs on the Windows CI leg only')
def test_windows_directory_passes_the_private_directory_check_on_every_python(tmp_path):
    create_private_directory(tmp_path / 'run')
    check_private_directory(tmp_path / 'run')
