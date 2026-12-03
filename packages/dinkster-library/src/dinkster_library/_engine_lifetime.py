"""Permanent native engine locks with a per-start reference identity."""

from __future__ import annotations

import errno
import os
import re
import stat
import time
from pathlib import Path

from filelock import lock_descriptor


def _open(path: Path, *, create: bool = False) -> int:
    flags = os.O_RDWR | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0)
    flags |= getattr(os, "O_BINARY", 0)
    if create:
        flags |= os.O_CREAT
    fd = os.open(path, flags, 0o600)
    try:
        info = os.fstat(fd)
        named = path.lstat()
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_nlink != 1
            or stat.S_ISLNK(named.st_mode)
            or getattr(named, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
            or not os.path.samestat(info, named)
        ):
            raise OSError(errno.EINVAL, "engine lifetime lock must be a single-link regular file")
        return fd
    except BaseException:
        os.close(fd)
        raise


def _clean_legacy(root: Path) -> None:
    for path in root.iterdir():
        if re.fullmatch(r"engine-lifetime-[0-9a-f]{32}-[0-9a-f]{32}\.lock", path.name) is None:
            continue
        try:
            fd = _open(path)
        except FileNotFoundError:
            continue
        try:
            info = os.fstat(fd)
            if info.st_size != 0:
                raise OSError(errno.EINVAL, "historical engine lifetime lock is not empty")
            if not lock_descriptor(fd, blocking=False):
                raise BlockingIOError(errno.EAGAIN, "a previous engine is still running")
            # Historical tokens are never reused. Windows requires closing the
            # descriptor before unlink; a reference probe cannot revive a token.
        finally:
            os.close(fd)
        try:
            current = path.lstat()
            if not (
                os.path.samestat(info, current)
                and current.st_nlink == 1
                and current.st_size == 0
                and not stat.S_ISLNK(current.st_mode)
                and not getattr(current, "st_file_attributes", 0)
                & stat.FILE_ATTRIBUTE_REPARSE_POINT
            ):
                raise OSError(errno.EINVAL, "historical engine lifetime lock changed")
            path.unlink()
        except FileNotFoundError:
            pass


def acquire(root: Path, engine: str, token: str) -> int:
    fd = _open(root / f"engine-lifetime-{engine}.lock", create=True)
    try:
        # An idle reference probe briefly owns the same native lock. Give it
        # time to release without waiting indefinitely for a real engine.
        deadline = time.monotonic() + 5
        while not lock_descriptor(fd, blocking=False):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise BlockingIOError(errno.EAGAIN, "the previous engine is still running")
            time.sleep(min(0.05, remaining))
        os.lseek(fd, 0, os.SEEK_SET)
        previous = os.read(fd, 34)
        # An empty file or a partial token can survive a killed first start.
        if previous and re.fullmatch(rb"\x00[0-9a-f]{0,32}", previous) is None:
            raise OSError(errno.EINVAL, "engine lifetime lock contents are invalid")
        _clean_legacy(root)
        # Windows locks byte zero. Observers read only the token beyond it;
        # neither observers nor shutdown truncate or replace this identity.
        os.lseek(fd, 1, os.SEEK_SET)
        data = token.encode("ascii")
        while data:
            written = os.write(fd, data)
            if written == 0:
                raise OSError(errno.EIO, "engine lifetime token could not be written")
            data = data[written:]
        return fd
    except BaseException:
        os.close(fd)
        raise


def held(root: Path, engine: str, token: str) -> bool:
    for path, legacy in (
        (root / f"engine-lifetime-{engine}.lock", False),
        (root / f"engine-lifetime-{engine}-{token}.lock", True),
    ):
        try:
            fd = _open(path)
        except FileNotFoundError:
            continue
        try:
            if lock_descriptor(fd, blocking=False):
                continue
            if legacy:
                return True
            os.lseek(fd, 1, os.SEEK_SET)
            if os.read(fd, 32) == token.encode("ascii"):
                return True
        finally:
            os.close(fd)
    return False
