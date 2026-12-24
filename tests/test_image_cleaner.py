import os
from datetime import datetime, timedelta

from coca_project.src.image_cleaner import cleanup_pre_yesterday_5pm


def test_old_file_is_deleted(tmp_path):
    folder = tmp_path / "scan_001"
    folder.mkdir()

    old_file = folder / "old.npy"
    old_file.write_text("old data")

    old_time = (datetime.now() - timedelta(days=3)).timestamp()
    os.utime(old_file, (old_time, old_time))

    cleanup_pre_yesterday_5pm(tmp_path)

    assert not old_file.exists()


def test_new_file_inside_old_folder_is_preserved(tmp_path):
    folder = tmp_path / "scan_002"
    folder.mkdir()

    new_file = folder / "new.npy"
    new_file.write_text("new data")

    old_folder_time = (datetime.now() - timedelta(days=3)).timestamp()
    os.utime(folder, (old_folder_time, old_folder_time))

    cleanup_pre_yesterday_5pm(tmp_path)

    assert new_file.exists()


def test_mixed_old_and_new_files(tmp_path):
    folder = tmp_path / "scan_003"
    folder.mkdir()

    old_file = folder / "old.npy"
    new_file = folder / "new.npy"

    old_file.write_text("old")
    new_file.write_text("new")

    old_time = (datetime.now() - timedelta(days=3)).timestamp()
    os.utime(old_file, (old_time, old_time))

    cleanup_pre_yesterday_5pm(tmp_path)

    assert not old_file.exists()
    assert new_file.exists()


def test_empty_folder_is_removed(tmp_path):
    folder = tmp_path / "empty_scan"
    folder.mkdir()

    cleanup_pre_yesterday_5pm(tmp_path)

    assert not folder.exists()