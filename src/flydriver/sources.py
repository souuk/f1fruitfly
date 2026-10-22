"""Pinned public FlyWire 783 files distributed by the Shiu brain-model repository."""

from __future__ import annotations

import hashlib
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from urllib.request import Request, urlopen

SOURCE_REPOSITORY = "https://github.com/philshiu/Drosophila_brain_model"
SOURCE_REVISION = "91bdd1e7dcf193f3e7ca5a8933497fcef63b7960"
SOURCE_RELEASE = "FlyWire 783"


@dataclass(frozen=True)
class SourceFile:
    name: str
    size: int
    git_blob_sha1: str

    @property
    def url(self) -> str:
        return (
            "https://raw.githubusercontent.com/philshiu/Drosophila_brain_model/"
            f"{SOURCE_REVISION}/{self.name}"
        )


SOURCE_FILES = (
    SourceFile("Completeness_783.csv", 3327347, "b5a26b82b69a3c2e7fd99cd6810c36fc8f0e492b"),
    SourceFile("Connectivity_783.parquet", 100804642, "d386555d1a5f40ebfa1380bcb05b1fab044855fd"),
)


def verify_source(path: Path, source: SourceFile) -> dict:
    """Verify size and Git's blob identity, and record a SHA-256 content digest."""
    if path.stat().st_size != source.size:
        raise ValueError(f"Source size mismatch: {path}. Remove it and run prepare-data again.")
    git_hash = hashlib.sha1(f"blob {source.size}\0".encode(), usedforsecurity=False)
    sha256 = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            git_hash.update(chunk)
            sha256.update(chunk)
    if git_hash.hexdigest() != source.git_blob_sha1:
        raise ValueError(f"Source hash mismatch: {path}. Remove it and run prepare-data again.")
    return {**asdict(source), "sha256": sha256.hexdigest(), "url": source.url}


def fetch_sources(cache_dir: Path, *, offline: bool = False) -> tuple[dict[str, Path], list[dict]]:
    """Download only missing sources; never trust an existing cache without verification."""
    directory = cache_dir / SOURCE_REVISION
    directory.mkdir(parents=True, exist_ok=True)
    paths, records = {}, []
    for source in SOURCE_FILES:
        destination = directory / source.name
        if not destination.exists():
            if offline:
                raise FileNotFoundError(f"Offline source is missing: {destination}")
            request = Request(source.url, headers={"User-Agent": "f1fruitfly/0.1"})
            fd, temporary_name = tempfile.mkstemp(dir=directory, suffix=".part")
            temporary = Path(temporary_name)
            try:
                with os.fdopen(fd, "wb") as output, urlopen(request, timeout=60) as response:
                    total = 0
                    while chunk := response.read(1024 * 1024):
                        total += len(chunk)
                        if total > source.size:
                            raise ValueError(f"Download exceeds pinned size: {source.name}")
                        output.write(chunk)
                verify_source(temporary, source)
                temporary.replace(destination)
            finally:
                temporary.unlink(missing_ok=True)
        records.append(verify_source(destination, source))
        paths[source.name] = destination
    return paths, records
