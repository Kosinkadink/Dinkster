"""Storage callers observe complete publications and native exclusion."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
from dinkster_store.primitives import atomic_write, lock_file, replace_file


def test_failed_write_keeps_old_bytes_and_removes_temporary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "state"
    path.write_bytes(b"old")

    def fail(fd: int) -> None:
        raise OSError("storage unavailable")

    monkeypatch.setattr(os, "fsync", fail)
    with pytest.raises(OSError, match="storage unavailable"):
        atomic_write(path, b"replacement")
    assert path.read_bytes() == b"old"
    assert list(tmp_path.iterdir()) == [path]
    staged = tmp_path / "staged"
    staged.write_bytes(b"caller owned")
    with pytest.raises(OSError, match="storage unavailable"):
        replace_file(staged, path)
    assert staged.read_bytes() == b"caller owned"
    assert path.read_bytes() == b"old"


@pytest.mark.parametrize("durable", [True, False])
def test_open_reader_keeps_old_snapshot_during_publication(tmp_path: Path, durable: bool) -> None:
    path = tmp_path / "state"
    path.write_bytes(b"old snapshot")
    if os.name == "nt":
        import ctypes
        import msvcrt
        from ctypes import wintypes

        kernel = getattr(ctypes, "WinDLL")("kernel32", use_last_error=True)  # noqa: B009
        kernel.CreateFileW.argtypes = [
            wintypes.LPCWSTR,
            wintypes.DWORD,
            wintypes.DWORD,
            wintypes.LPVOID,
            wintypes.DWORD,
            wintypes.DWORD,
            wintypes.HANDLE,
        ]
        kernel.CreateFileW.restype = wintypes.HANDLE
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        # Match R1's existing reader contract: allow reads, writes and deletion.
        native = kernel.CreateFileW(str(path), 0x80000000, 7, None, 3, 0x80, None)
        assert native != ctypes.c_void_p(-1).value
        try:
            fd = msvcrt.open_osfhandle(native, os.O_RDONLY | os.O_BINARY)
        except BaseException:
            kernel.CloseHandle(native)
            raise
        snapshot = os.fdopen(fd, "rb")
    else:
        snapshot = path.open("rb")
    with snapshot as reader:
        atomic_write(path, "different new snapshot", durable=durable)
        assert path.read_bytes() == b"different new snapshot"
        assert reader.read() == b"old snapshot"


def test_published_mode_is_set_before_visibility(tmp_path: Path) -> None:
    path = tmp_path / "state"
    atomic_write(path, b"private")
    if os.name != "nt":
        assert path.stat().st_mode & 0o777 == 0o600
    atomic_write(path, b"shared", mode=0o640)
    if os.name != "nt":
        assert path.stat().st_mode & 0o777 == 0o640
    staged = tmp_path / "staged"
    staged.write_bytes(b"staged")
    before = staged.stat().st_mode
    replace_file(staged, path, durable=False)
    assert path.stat().st_mode == before


def test_native_lock_excludes_another_process_and_supports_shared_readers(tmp_path: Path) -> None:
    path = tmp_path / "gate"
    command = [
        sys.executable,
        "-c",
        "from pathlib import Path; import sys; "
        "from dinkster_store.primitives import lock_file\n"
        "try:\n"
        " with lock_file(Path(sys.argv[1]), timeout=0.1, existing=True, "
        "shared=sys.argv[2]=='shared'): print('acquired')\n"
        "except TimeoutError: print('timeout')\n",
        str(path),
        "exclusive",
    ]

    def attempt(shared: bool = False) -> str:
        result = subprocess.run(
            [*command[:-1], "shared" if shared else "exclusive"],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
        return result.stdout.strip()

    with lock_file(path):
        assert attempt() == "timeout"
        assert attempt(shared=True) == "timeout"
    with lock_file(path, shared=True):
        assert attempt(shared=True) == "acquired"
        assert attempt() == "timeout"
    assert attempt() == "acquired"
    assert path.is_file()
    missing = tmp_path / "missing"
    with pytest.raises(FileNotFoundError), lock_file(missing, existing=True):
        pytest.fail("a probe created its lock identity")
    assert not missing.exists()
