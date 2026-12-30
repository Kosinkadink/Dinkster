"""Durable launch cancellation and supervisor-owned child cleanup receipts."""

from __future__ import annotations

import asyncio
import hashlib
import os
import sys
import time
from collections.abc import Callable, Generator
from contextlib import contextmanager
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path
from typing import cast
from uuid import UUID, uuid4

from dinkster_shared_routes.pack_jobs import PackJobManager
from dinkster_store.primitives import lock_file, read_text
from filelock import FileLock

from .environment_state import (
    EnvironmentError,
    content_digest,
    read_document,
    write_document,
    writer_lock,
)


def bind_process_entry(
    directory: Path, instance: str, public_key: str, *, manager: PackJobManager | None = None
) -> None:
    """Bind Home's public key through the OS-owned lifecycle mailbox, never HTTP."""
    if not directory.is_dir():
        raise EnvironmentError("supervisor control directory is unavailable")
    with FileLock(directory / ".entry-control.lock", timeout=5):
        request_id = uuid4().hex
        deadline = time.monotonic() + 5
        with FileLock(directory / ".entry-message.lock", timeout=5):
            write_document(
                directory / "entry-request.json",
                {
                    "id": request_id,
                    "instance": instance,
                    "publicKey": public_key,
                    "expiresAt": time.time() + 5,
                    **(
                        {"manager": {"url": manager.url, "authorization": manager.authorization}}
                        if manager is not None
                        else {}
                    ),
                },
            )
        try:
            while time.monotonic() < deadline:
                with FileLock(directory / ".entry-message.lock", timeout=5):
                    path = directory / "entry-response.json"
                    response = read_document(path) if path.is_file() else {}
                if response.get("id") == request_id:
                    if response.get("instance") != instance or response.get("bound") is not True:
                        raise EnvironmentError("supervisor entry binding refused")
                    return
                if process_state(directory, instance) != "running":
                    raise EnvironmentError("supervisor control process stopped")
                time.sleep(0.05)
            raise EnvironmentError("supervisor entry binding timed out")
        finally:
            with FileLock(directory / ".entry-message.lock", timeout=5):
                (directory / "entry-request.json").unlink(missing_ok=True)
                (directory / "entry-response.json").unlink(missing_ok=True)


async def serve_entry_bindings(
    directory: Path,
    instance: str,
    stopped: asyncio.Event,
    bind: Callable[[str], None],
    *,
    manager: Callable[[PackJobManager], None] | None = None,
) -> None:
    last_id: object = None
    response: dict[str, object] | None = None
    while not stopped.is_set():
        try:
            with FileLock(directory / ".entry-message.lock", timeout=0):
                path = directory / "entry-request.json"
                request = read_document(path) if path.is_file() else {}
                if request.get("id") and request["id"] != last_id:
                    last_id = request["id"]
                    response = {"id": last_id, "instance": instance, "bound": False}
                    expires, key = request.get("expiresAt"), request.get("publicKey")
                    if (
                        request.get("instance") == instance
                        and type(expires) in (int, float)
                        and cast(float, expires) > time.time()
                        and isinstance(key, str)
                    ):
                        try:
                            descriptor = request.get("manager")
                            value = None
                            if descriptor is not None:
                                if (
                                    manager is None
                                    or not isinstance(descriptor, dict)
                                    or set(cast("dict[str, object]", descriptor))
                                    != {"url", "authorization"}
                                    or not isinstance(descriptor["url"], str)
                                    or not isinstance(descriptor["authorization"], str)
                                ):
                                    raise ValueError("Invalid private installation manager.")
                                value = PackJobManager(
                                    descriptor["url"], descriptor["authorization"]
                                )
                            bind(key)
                            if value is not None and manager is not None:
                                manager(value)
                            response["bound"] = True
                        except ValueError:
                            pass
                if response is not None and request.get("id") == response["id"]:
                    write_document(directory / "entry-response.json", response)
                    response = None
        except (OSError, EnvironmentError):
            # A suspended native reader must not block the public listener.
            pass
        try:
            await asyncio.wait_for(stopped.wait(), timeout=0.05)
        except TimeoutError:
            pass


def _boot_identity() -> dict[str, str]:
    """Use the kernel's boot session, independent of wall-clock adjustments."""
    try:
        if sys.platform == "linux":
            boot = UUID(read_text(Path("/proc/sys/kernel/random/boot_id"), "ascii").strip())
            machine = UUID(read_text(Path("/etc/machine-id"), "ascii").strip())
        elif sys.platform == "darwin":
            import ctypes

            value = ctypes.create_string_buffer(37)
            size = ctypes.c_size_t(len(value))
            libc = ctypes.CDLL(None)
            if libc.sysctlbyname(b"kern.bootsessionuuid", value, ctypes.byref(size), None, 0):
                return {}
            boot = UUID(value.value.decode("ascii"))
            host = ctypes.create_string_buffer(16)
            if libc.gethostuuid(host, (ctypes.c_long * 2)(1, 0)):
                return {}
            machine = UUID(bytes=host.raw)
        elif sys.platform == "win32":
            import ctypes
            import winreg

            # SystemBootEnvironmentInformation starts with the BootIdentifier GUID.
            info = ctypes.create_string_buffer(32)
            if ctypes.WinDLL("ntdll").NtQuerySystemInformation(90, info, len(info), None):
                return {}
            boot = UUID(bytes_le=info.raw[:16])
            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\Cryptography"
            ) as key:
                machine = UUID(winreg.QueryValueEx(key, "MachineGuid")[0])
        else:
            return {}
    except (OSError, ValueError, AttributeError, TypeError):
        return {}
    if not boot.int or not machine.int:
        return {}
    host_id = hashlib.sha256(b"dinkster.supervisor\0" + machine.bytes).hexdigest()
    return {"bootId": str(boot), "machineDigest": host_id}


def prepare_process(directory: Path, instance: str) -> None:
    directory.mkdir(parents=True, mode=0o700)
    _write(directory, instance, "pending", 0)


def process_document(directory: Path) -> dict[str, object]:
    # Windows cannot replace an open destination, even with delete sharing.
    # This lock covers I/O only; the supervisor holds its lifetime lock separately.
    with FileLock(directory / ".state.lock", timeout=30):
        return read_document(directory / "state.json")


def process_state(directory: Path, instance: str, *, pid: int = 0) -> str:
    document = process_document(directory)
    state, recorded_pid = document.get("state"), document.get("pid")
    if (
        document.get("instance") != instance
        or not isinstance(state, str)
        or state not in {"pending", "running", "stopped", "cancelled"}
        or type(recorded_pid) is not int
        or recorded_pid < 0
        or (state in {"running", "stopped"} and recorded_pid == 0)
        or (state in {"pending", "cancelled"} and recorded_pid != 0)
        or (state == "stopped" and pid not in {0, recorded_pid})
    ):
        raise EnvironmentError("invalid supervisor lifecycle record")
    if state not in {"running", "pending"} or pid not in {0, recorded_pid}:
        return state
    evidence = document
    if "bootId" not in document and "machineDigest" not in document:
        observation = directory / "boot-observation.json"
        if not observation.is_file() or observation.is_symlink():
            return state
        evidence = read_document(observation)
        if evidence.get("receiptDigest") != content_digest(directory / "state.json"):
            return state
    recorded = evidence.get("bootId")
    if not isinstance(recorded, str):
        return state
    try:
        boot = UUID(recorded)
    except ValueError:
        return state
    current = _boot_identity()
    if (
        not current
        or not boot.int
        or str(boot) != recorded
        or current["machineDigest"] != evidence.get("machineDigest")
        or current["bootId"] == recorded
    ):
        return state
    # A pending launch has no children and process_lifetime refuses to claim it.
    if state == "pending":
        return "previous-boot"
    # A held lifetime lock contradicts restart evidence.
    try:
        with lock_file(directory / ".lock", existing=True, timeout=0):
            return "previous-boot" if process_document(directory) == document else state
    except OSError:
        return state


def observe_legacy_process(directory: Path, instance: str, pid: int) -> bool:
    """Only a confirmed stop may establish a baseline for an older launch."""
    with writer_lock(directory):
        document = process_document(directory)
        if (
            document.get("instance") != instance
            or document.get("state") != "running"
            or pid not in (0, document.get("pid"))
            or "bootId" in document
            or "machineDigest" in document
            or not (identity := _boot_identity())
        ):
            return False
        observation = directory / "boot-observation.json"
        if observation.is_symlink() or observation.is_junction():
            raise EnvironmentError("boot observation must not be linked")
        expected: dict[str, object] = {
            **identity,
            "receiptDigest": content_digest(directory / "state.json"),
        }
        if observation.exists():
            return read_document(observation) == expected
        write_document(observation, expected)
        return True


def pip_supervisor() -> dict[str, object] | None:
    """Identify the pip installation by its directory object, not its spelling."""
    try:
        package = distribution("dinkster-supervisor")
        if (package.read_text("INSTALLER") or "").strip() != "pip":
            return None
        site = Path(str(package.locate_file(""))).stat()
        if site.st_ino:
            return {"device": site.st_dev, "inode": site.st_ino, "version": package.version}
    except (PackageNotFoundError, OSError, ValueError, KeyError):
        pass
    return None


def _write(
    directory: Path, instance: str, state: str, pid: int, *, descendants: bool = False
) -> None:
    launcher = pip_supervisor() if state == "running" else None
    with FileLock(directory / ".state.lock", timeout=30):
        write_document(
            directory / "state.json",
            {
                "instance": instance,
                "state": state,
                "pid": pid,
                **({"pipSupervisor": launcher} if launcher else {}),
                **_boot_identity(),
                "descendantsStopped": descendants,
                "updatedAt": time.time(),
            },
        )


@contextmanager
def process_lifetime(directory: Path, instance: str) -> Generator[bool]:
    """Claim a pending launch; hold its lock until child cleanup and supervisor exit."""
    with writer_lock(directory):
        state = process_state(directory, instance)
        if state == "cancelled":
            yield False
            return
        if state != "pending":
            raise EnvironmentError("supervisor launch was already claimed")
        _write(directory, instance, "running", os.getpid())
        yield True


def complete_process(directory: Path, instance: str, *, descendants: bool = False) -> None:
    """Called only by the lock-holding supervisor after listener and child cleanup."""
    if process_state(directory, instance) != "running":
        raise EnvironmentError("supervisor lifecycle was not running")
    _write(directory, instance, "stopped", os.getpid(), descendants=descendants)


def cancel_pending_process(directory: Path, instance: str) -> bool:
    """Cancel unclaimed launches; return True while a supervisor owns the guard."""
    lock = writer_lock(directory)
    try:
        lock.__enter__()
    except EnvironmentError:
        return True
    try:
        state = process_state(directory, instance)
        if state == "pending":
            _write(directory, instance, "cancelled", 0)
        return False
    finally:
        lock.__exit__(None, None, None)
