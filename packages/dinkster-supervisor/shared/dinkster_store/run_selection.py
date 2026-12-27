"""A Home can leave its previous engine running. Its queue must lose the selection."""

import os
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO

from .primitives import lock_file


def _path() -> Path:
    return Path(os.environ.get("DINKSTER_HOME", "~/.dinkster")).expanduser() / ".run-selection.lock"


@contextmanager
def hold_selection(home: str, epoch: int) -> Generator[None]:
    with lock_file(_path(), timeout=0) as handle:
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

    current = False
    try:
        with lock_file(_path(), existing=True, timeout=0, on_contention=inspect):
            return False
    except TimeoutError:
        return current
    except OSError:
        return False
