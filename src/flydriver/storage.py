"""Atomic publication with short retries for Windows readers and filesystem scanners."""

import time
from pathlib import Path


def atomic_replace(source: Path, destination: Path) -> None:
    for delay in (0.01, 0.02, 0.05, 0.1, 0.2, None):
        try:
            source.replace(destination)
            return
        except PermissionError:
            if delay is None:
                raise
            time.sleep(delay)
