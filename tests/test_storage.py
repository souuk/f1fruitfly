from pathlib import Path

import pytest

from flydriver.storage import atomic_replace


def test_atomic_replace_retries_a_temporary_reader_lock(tmp_path, monkeypatch):
    source, destination = tmp_path / "new.tmp", tmp_path / "best.json"
    source.write_text("new")
    destination.write_text("old")
    replace = Path.replace
    calls = 0

    def temporarily_locked(path, target):
        nonlocal calls
        calls += 1
        if calls == 1:
            assert destination.read_text() == "old"
            raise PermissionError("Reader still has the old manifest open")
        return replace(path, target)

    monkeypatch.setattr(Path, "replace", temporarily_locked)
    atomic_replace(source, destination)
    assert destination.read_text() == "new"
    assert calls == 2


def test_atomic_replace_preserves_incumbent_when_the_lock_persists(tmp_path, monkeypatch):
    source, destination = tmp_path / "new.tmp", tmp_path / "best.json"
    source.write_text("new")
    destination.write_text("old")

    def locked(*args):
        raise PermissionError("Locked")

    monkeypatch.setattr(Path, "replace", locked)
    monkeypatch.setattr("flydriver.storage.time.sleep", lambda _: None)
    with pytest.raises(PermissionError):
        atomic_replace(source, destination)
    assert destination.read_text() == "old"
