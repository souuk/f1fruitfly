import hashlib
import io

import pytest

from flydriver.sources import SOURCE_REVISION, SourceFile, fetch_sources, verify_source


def small_source(data=b"real test data"):
    blob = hashlib.sha1(f"blob {len(data)}\0".encode() + data, usedforsecurity=False).hexdigest()
    return SourceFile("fixture.bin", len(data), blob)


def test_verify_source_checks_git_blob_and_records_sha256(tmp_path):
    path = tmp_path / "source"
    path.write_bytes(b"real test data")
    record = verify_source(path, small_source())
    assert record["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.parametrize("data,match", [(b"bad", "size"), (b"fake test data", "hash")])
def test_corrupt_sources_are_rejected(tmp_path, data, match):
    path = tmp_path / "source"
    path.write_bytes(data)
    with pytest.raises(ValueError, match=match):
        verify_source(path, small_source())


def test_offline_mode_never_attempts_network(monkeypatch, tmp_path):
    def unexpected_network(*args, **kwargs):
        pytest.fail("Offline preparation attempted network access")

    monkeypatch.setattr("flydriver.sources.urlopen", unexpected_network)
    with pytest.raises(FileNotFoundError, match="Offline source"):
        fetch_sources(tmp_path, offline=True)


def test_download_is_verified_before_becoming_cached(monkeypatch, tmp_path):
    monkeypatch.setattr("flydriver.sources.SOURCE_FILES", (small_source(),))
    monkeypatch.setattr("flydriver.sources.urlopen", lambda *a, **kw: io.BytesIO(b"real test data"))
    paths, records = fetch_sources(tmp_path)
    assert paths["fixture.bin"].read_bytes() == b"real test data"
    assert records[0]["git_blob_sha1"] == small_source().git_blob_sha1
    assert not list(tmp_path.rglob("*.part"))


def test_failed_download_leaves_no_trusted_cache_entry(monkeypatch, tmp_path):
    monkeypatch.setattr("flydriver.sources.SOURCE_FILES", (small_source(),))
    monkeypatch.setattr("flydriver.sources.urlopen", lambda *a, **kw: io.BytesIO(b"fake test data"))
    with pytest.raises(ValueError, match="hash"):
        fetch_sources(tmp_path)
    assert not (tmp_path / SOURCE_REVISION / "fixture.bin").exists()
    assert not list(tmp_path.rglob("*.part"))
