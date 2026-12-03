"""Idle helper maintenance under the library's format gate."""

from __future__ import annotations

import os
import re
import stat
from pathlib import Path

from filelock import FileLock, Timeout

_UUID = r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}"
_OWNED = re.compile(rf"helper-owned-{_UUID}\.lock")
_RESERVED = re.compile(rf"helper-(?:owned-)?{_UUID}\.lock")


def _idle_identity(entry: os.stat_result) -> tuple[int, int] | None:
    if stat.S_ISREG(entry.st_mode) and entry.st_nlink == 1 and entry.st_size == 0:
        return entry.st_dev, entry.st_ino
    return None


def cleanup_helpers(root: Path) -> None:
    """Retry maintenance without delaying close behind another admission."""
    gate = root / "records-format.lock"
    if not gate.exists():
        return
    try:
        with FileLock(gate, preserve_lock_file=True).acquire(timeout=0):
            remove_idle_helpers(root)
    except Timeout:
        pass


def remove_idle_helpers(root: Path) -> None:
    """Caller holds records-format.lock through the census and every unlink.

    Old helpers can census without that gate, but retain a legacy lifetime
    identity while doing so. Never delete anything until all of them detach.
    Only the gated protocol may allocate helper-owned UUID identities.
    """
    paths = list(root.glob("helper-*.lock"))
    for path in paths:
        if _OWNED.fullmatch(path.name):
            continue
        try:
            with FileLock(path, preserve_lock_file=True).acquire(timeout=0):
                pass
        except FileNotFoundError:
            continue
        except (OSError, Timeout):
            return

    for path in paths:
        if _RESERVED.fullmatch(path.name) is None:
            continue
        try:
            before = _idle_identity(path.lstat())
            if before is None:
                continue
            held: list[tuple[int, int] | None] = []
            lock = FileLock(
                path,
                preserve_lock_file=True,
                on_acquired=lambda fd, held=held: held.append(_idle_identity(os.fstat(fd))),
            )
            with lock.acquire(timeout=0):
                if held != [before] or _idle_identity(path.lstat()) != before:
                    continue
            # No legacy census can run, and all other openers share the gate.
            # Close the native handle first so Windows can remove the name.
            if _idle_identity(path.lstat()) == before:
                path.unlink()
        except (OSError, Timeout):
            # Changed names, native contention and Windows sharing violations
            # retain the file for the next ordinary attachment or close.
            continue
