"""Server-held selection lifetimes fence queued runs independently of engine lifetime."""

import hashlib
import os
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO

from .primitives import lock_file


def _path(home: str | None = None) -> Path:
    name = (
        ".run-selection.lock"
        if home is None
        else ".run-selection-" + hashlib.sha256(home.encode()).hexdigest() + ".lock"
    )
    return Path(os.environ.get("DINKSTER_HOME", "~/.dinkster")).expanduser() / name


@contextmanager
def hold_selection(home: str, epoch: int, *, independent: bool = False) -> Generator[None]:
    with lock_file(_path(home if independent else None), timeout=0) as handle:
        # Windows locks byte zero. Readers inspect the remainder only on contention.
        handle.seek(1)
        handle.truncate()
        handle.write(f"{home}:{epoch}".encode())
        try:
            yield
        finally:
            handle.truncate(1)


def selection_current(home: str, epoch: str) -> bool:
    def inspect(handle: BinaryIO) -> None:
        nonlocal current
        handle.seek(1)
        current = handle.read(128) == f"{home}:{epoch}".encode()

    for path in (_path(), _path(home)):
        current = False
        try:
            with lock_file(path, existing=True, timeout=0, on_contention=inspect):
                pass
        except TimeoutError:
            if current:
                return True
        except OSError:
            pass
    return False
