"""Owned server processes and external, sampled memory evidence."""

from __future__ import annotations

import contextlib
import ctypes
import json
import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import psutil

from tools.workflow_benchmark_guard import PressureGuard
from tools.workflow_benchmark_report import system_memory_summary


class NvmlDevice:
    class Memory(ctypes.Structure):
        _fields_ = [(name, ctypes.c_ulonglong) for name in ("total", "free", "used")]

    def __init__(self, uuid: str):
        self.uuid = uuid
        self.lib = ctypes.CDLL("nvml.dll" if os.name == "nt" else "libnvidia-ml.so.1")
        signatures = {
            "nvmlInit_v2": [],
            "nvmlShutdown": [],
            "nvmlDeviceGetHandleByUUID": [ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)],
            "nvmlDeviceGetUUID": [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint],
            "nvmlDeviceGetName": [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint],
            "nvmlSystemGetDriverVersion": [ctypes.c_char_p, ctypes.c_uint],
            "nvmlDeviceGetMemoryInfo": [ctypes.c_void_p, ctypes.POINTER(self.Memory)],
        }
        for name, arguments in signatures.items():
            function = getattr(self.lib, name)
            function.argtypes = arguments
            function.restype = ctypes.c_int

    def call(self, name: str, *arguments: Any) -> None:
        status = getattr(self.lib, name)(*arguments)
        if status:
            raise RuntimeError(f"{name} failed: NVML status {status}")

    def __enter__(self) -> NvmlDevice:
        self.call("nvmlInit_v2")
        try:
            self.handle = ctypes.c_void_p()
            self.call("nvmlDeviceGetHandleByUUID", self.uuid.encode(), ctypes.byref(self.handle))
            actual = ctypes.create_string_buffer(96)
            self.call("nvmlDeviceGetUUID", self.handle, actual, len(actual))
            if actual.value.decode() != self.uuid:
                raise ValueError("NVML returned another device")
        except BaseException:
            self.call("nvmlShutdown")
            raise
        return self

    def identity(self) -> dict[str, str]:
        name, driver = ctypes.create_string_buffer(96), ctypes.create_string_buffer(96)
        self.call("nvmlDeviceGetName", self.handle, name, len(name))
        self.call("nvmlSystemGetDriverVersion", driver, len(driver))
        return {
            "kind": "cuda",
            "uuid": self.uuid,
            "name": name.value.decode(),
            "driver": driver.value.decode(),
        }

    def read(self) -> dict[str, int]:
        memory = self.Memory()
        self.call("nvmlDeviceGetMemoryInfo", self.handle, ctypes.byref(memory))
        result = {name: int(getattr(memory, name)) for name in ("total", "free", "used")}
        if result["total"] <= 0 or max(result["used"], result["free"]) > result["total"]:
            raise ValueError("invalid NVML reading")
        return result

    def __exit__(self, *args: Any) -> None:
        self.call("nvmlShutdown")


def _present(process: psutil.Process) -> bool:
    """Whether a process still runs, or has stopped running without letting go.

    Linux reports a process as a zombie once its leader thread has exited. Its
    other threads keep its memory and devices until the last of them is gone,
    which takes seconds for tens of gigabytes; only then can it be reaped.
    """
    return process.status() != psutil.STATUS_ZOMBIE or process.num_threads() > 1


class OwnedServer:
    """A server and every process it starts, never a shared server.

    A POSIX root that leads its own session owns that session, which keeps
    orphaned workers. Any other root owns the descendants seen while it runs;
    they are remembered so a worker that outlives its parent stays owned.
    """

    process: subprocess.Popen[Any] | None
    created: float | None

    def __init__(
        self,
        command: list[str] | None,
        cwd: Path | None,
        env: dict[str, str] | None,
        log: Path | None,
        *,
        root: psutil.Process | None = None,
        release: Callable[[], object] | None = None,
    ):
        self.release = release
        self.lock = threading.Lock()
        self.process = None
        self.pid = 0 if root is None else root.pid
        if root is None:
            assert command is not None and log is not None
            group: dict[str, Any] = (
                {"start_new_session": True}
                if os.name == "posix"
                else {"creationflags": getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)}
            )
            with log.open("xb") as output:
                process = subprocess.Popen(
                    command, cwd=cwd, env=env, stdout=output, stderr=subprocess.STDOUT, **group
                )
            self.process, self.pid = process, process.pid
        self.created = None
        self.root = root
        self.engine: psutil.Process | None = None
        self.halting = threading.Lock()
        self.halt_epoch_ns: int | None = None
        self.below: set[psutil.Process] = set()
        self.killed: dict[psutil.Process, dict[str, Any]] = {}
        self.known: dict[tuple[int, float], psutil.Process] = {}
        with contextlib.suppress(psutil.NoSuchProcess):
            self.root = root or psutil.Process(self.pid)
            self.created = self.root.create_time()
            self.known[(self.pid, self.created)] = self.root
        self.session = os.name == "posix" and self.created is not None and self._leads_session()

    def _leads_session(self) -> bool:
        with contextlib.suppress(ProcessLookupError):
            return os.getsid(self.pid) == self.pid
        return False

    @classmethod
    def attach(cls, port: int, release: Callable[[], object]) -> OwnedServer:
        """Own the server another command started, found by its loopback listener."""
        for connection in psutil.net_connections(kind="inet"):
            address = connection.laddr
            if (
                connection.status == psutil.CONN_LISTEN
                and address
                and address.port == port
                and address.ip in ("127.0.0.1", "0.0.0.0")
                and connection.pid
            ):
                return cls(
                    None, None, None, None, root=psutil.Process(connection.pid), release=release
                )
        raise RuntimeError("started server has no listener to own")

    def exit_code(self) -> int | None:
        """The owned child's exit code, or zero once an attached root is gone."""
        if self.process is not None:
            return self.process.poll()
        with contextlib.suppress(psutil.NoSuchProcess):
            if self.root is not None and self.root.is_running() and _present(self.root):
                return None
        return 0

    def _session_members(self) -> list[psutil.Process]:
        # A worker can outlive its parent; ancestry alone is not a cleanup boundary.
        members = []
        for process in psutil.process_iter():
            with contextlib.suppress(psutil.NoSuchProcess, ProcessLookupError):
                if os.getsid(process.pid) == self.pid:
                    if (self.created is not None and process.create_time() < self.created) or (
                        process.pid == self.pid and process.create_time() != self.created
                    ):
                        raise RuntimeError("session ownership changed")
                    if _present(process):
                        members.append(process)
        return members

    def _tree_members(self) -> list[psutil.Process]:
        with self.lock:
            for process in list(self.known.values()):
                with contextlib.suppress(psutil.Error):
                    for child in process.children(recursive=True):
                        self.known.setdefault((child.pid, child.create_time()), child)
            members = []
            for process in self.known.values():
                with contextlib.suppress(psutil.Error):
                    if process.is_running() and _present(process):
                        members.append(process)
            return members

    def members(self) -> list[psutil.Process]:
        return self._session_members() if self.session else self._tree_members()

    def assert_listener(self, port: int) -> None:
        for process in self.members():
            with contextlib.suppress(psutil.Error):
                if any(
                    c.status == psutil.CONN_LISTEN
                    and c.laddr.port == port
                    and c.laddr.ip in ("127.0.0.1", "0.0.0.0")
                    for c in process.net_connections(kind="inet")
                ):
                    return
        raise RuntimeError("HTTP listener is not owned by the benchmark session")

    def name_engine(self, supervisor: object, engine: object) -> dict[str, Any]:
        """Record the engine an attached supervisor names; `halt` spares both of them."""
        if supervisor != self.pid:
            raise RuntimeError("the supervisor is not the owned listener")
        for process in self.members():
            if process.pid == engine:
                self.engine = process
                return {"pid": process.pid, "created": process.create_time()}
        raise RuntimeError("the supervisor's engine is not an owned process")

    def _allocating(self) -> list[psutil.Process]:
        owned = self.members()
        if self.release is None:
            return owned
        if self.engine is not None:
            # A process whose parent died first is no longer found below the engine.
            with contextlib.suppress(psutil.Error):
                self.below.update(self.engine.children(recursive=True))
        return [process for process in owned if process in self.below]

    def halt(self, timeout: float = 5.0) -> None:
        """Kill what allocates memory, without the grace a supported shutdown gives.

        An attached supervisor and the engine it named stay alive, so `stop`
        still runs the supported shutdown; only owned processes below that
        engine die, and none when no engine was named. A server this harness
        started has nothing to preserve and dies whole. This returns once each
        of them was killed or the timeout passed, not once they are gone: a
        killed process takes time to give its memory back, which the memory
        samples show. Any thread may call this, any number of times.
        """
        with self.halting:
            start = time.monotonic()
            if self.halt_epoch_ns is None:
                self.halt_epoch_ns = time.time_ns()
            while True:
                pending = [process for process in self._allocating() if process not in self.killed]
                for process in pending:
                    with contextlib.suppress(psutil.Error):
                        identity = {
                            "pid": process.pid,
                            "created": process.create_time(),
                            "name": process.name(),
                        }
                        process.kill()
                        self.killed[process] = identity
                if not pending or time.monotonic() - start >= timeout:
                    break
                time.sleep(0.02)

    def halted(self) -> dict[str, Any]:
        """When `halt` first ran and what it killed; empty when it never ran."""
        with self.halting:
            if self.halt_epoch_ns is None:
                return {}
            return {"halt_epoch_ns": self.halt_epoch_ns, "terminated": list(self.killed.values())}

    def stop(self) -> bool:
        steps: list[tuple[int | None, float]] = []
        refused: Exception | None = None
        if self.release is not None:
            # An attached server gets its supported shutdown before any signal.
            try:
                self.release()
            except Exception as error:
                refused = error
            steps.append((None, 60 if refused is None else 0))
        if os.name == "posix":
            interrupt = [] if self.release is not None else [(int(signal.SIGINT), 15.0)]
            steps += [*interrupt, (int(signal.SIGTERM), 5), (int(signal.SIGKILL), 5)]
        else:
            steps.append((int(signal.SIGTERM), 20))
        stopped = self._signal_until_gone(steps)
        if refused is not None:
            raise RuntimeError("supported shutdown failed; owned processes were signalled") from (
                refused
            )
        return stopped

    def _signal_until_gone(self, steps: list[tuple[int | None, float]]) -> bool:
        for sig, timeout in steps:
            deadline = time.monotonic() + timeout
            signalled = set()
            while True:
                members = self.members()
                if not members:
                    self._reap()
                    return True
                for process in members:
                    with contextlib.suppress(psutil.Error):
                        identity = (process.pid, process.create_time())
                        if sig is not None and identity not in signalled:
                            process.send_signal(sig)
                            signalled.add(identity)
                if time.monotonic() >= deadline:
                    break
                time.sleep(0.1)
        if self.members():
            return False
        self._reap()
        return True

    def _reap(self) -> None:
        """Collect the exit of a server this harness started, once no owned process is left."""
        if self.process is None:
            return
        try:
            self.process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            # That error's text is the server's command line.
            raise RuntimeError("the owned server left no process but could not be reaped") from None


def system_memory() -> dict[str, int]:
    """Host-wide RAM and swap; swap traffic counters stay zero on Windows."""
    swap = psutil.swap_memory()
    return {
        "available_bytes": psutil.virtual_memory().available,
        "swap_used_bytes": swap.used,
        "swap_in_bytes": swap.sin,
        "swap_out_bytes": swap.sout,
    }


class PagingCounters:
    """Host paging rates, RAM use and commit charge between consecutive reads.

    Windows keeps psutil's swap traffic at zero, so its rates come from PDH and
    count every page written to disk to free RAM, mapped files included.
    Elsewhere psutil's swap traffic gives the rates in 4 KiB pages, and no
    commit charge is read because the host does not enforce one by default.
    A read that fails raises: a run without pressure readings must stop.
    """

    PATHS = {
        "pages_in_per_second": r"\Memory\Pages Input/sec",
        "pages_out_per_second": r"\Memory\Pages Output/sec",
        "committed_bytes": r"\Memory\Committed Bytes",
        "commit_limit_bytes": r"\Memory\Commit Limit",
    }

    class Value(ctypes.Structure):
        _fields_ = [("status", ctypes.c_ulong), ("value", ctypes.c_double)]

    def __init__(self) -> None:
        self.lib: Any = None
        self.query: ctypes.c_void_p | None = None
        self.counters: dict[str, ctypes.c_void_p] = {}
        if sys.platform == "win32":
            self.lib = ctypes.WinDLL("pdh")
            handle = ctypes.POINTER(ctypes.c_void_p)
            signatures = {
                "PdhOpenQueryW": [ctypes.c_wchar_p, ctypes.c_size_t, handle],
                "PdhAddEnglishCounterW": [
                    ctypes.c_void_p,
                    ctypes.c_wchar_p,
                    ctypes.c_size_t,
                    handle,
                ],
                "PdhCollectQueryData": [ctypes.c_void_p],
                "PdhGetFormattedCounterValue": [
                    ctypes.c_void_p,
                    ctypes.c_ulong,
                    ctypes.c_void_p,
                    ctypes.POINTER(self.Value),
                ],
                "PdhCloseQuery": [ctypes.c_void_p],
            }
            for name, arguments in signatures.items():
                function = getattr(self.lib, name)
                function.argtypes = arguments
                function.restype = ctypes.c_ulong
            self.query = ctypes.c_void_p()
            self._pdh("PdhOpenQueryW", None, 0, ctypes.byref(self.query))
            for name, path in self.PATHS.items():
                self.counters[name] = ctypes.c_void_p()
                self._pdh(
                    "PdhAddEnglishCounterW", self.query, path, 0, ctypes.byref(self.counters[name])
                )
            self._pdh("PdhCollectQueryData", self.query)
        self.swap = psutil.swap_memory()
        self.previous = time.monotonic()
        if self.query is not None:
            # A rate needs two collections apart; the first read spans this wait.
            time.sleep(0.25)

    def _pdh(self, name: str, *arguments: Any) -> None:
        status = getattr(self.lib, name)(*arguments)
        if status:
            raise RuntimeError(f"{name} failed: PDH status {status:#010x}")

    def read(self) -> dict[str, Any]:
        now = time.monotonic()
        interval, self.previous = now - self.previous, now
        result: dict[str, Any] = {
            "interval_seconds": interval,
            "ram_percent": psutil.virtual_memory().percent,
        }
        if self.query is not None:
            self._pdh("PdhCollectQueryData", self.query)
            for name, counter in self.counters.items():
                value = self.Value()
                # 0x200 formats a double; statuses 0 and 1 are valid and new data.
                self._pdh("PdhGetFormattedCounterValue", counter, 0x200, None, ctypes.byref(value))
                if value.status not in (0, 1):
                    raise RuntimeError(f"invalid paging counter {name}: status {value.status:#x}")
                result[name] = value.value
            if result["commit_limit_bytes"] <= 0:
                raise RuntimeError("invalid commit limit")
            return result
        swap = psutil.swap_memory()
        seconds = interval * 4096
        result["pages_in_per_second"] = (swap.sin - self.swap.sin) / seconds if seconds else 0.0
        result["pages_out_per_second"] = (swap.sout - self.swap.sout) / seconds if seconds else 0.0
        result["committed_bytes"] = result["commit_limit_bytes"] = None
        self.swap = swap
        return result

    def close(self) -> None:
        if self.query is not None:
            self._pdh("PdhCloseQuery", self.query)


class MemorySampler:
    """Sample tree RSS, host RAM, swap and paging pressure, and optional device memory.

    Sampling needs no hooks in the server. Windows also reports each process's
    private bytes, its share of the host commit charge. Every sample passes
    through the pressure guard; `check` raises once the guard has stopped the run,
    and a stop with a job outstanding halts the server from the sampling thread.

    A guard's first stop is written beside the samples, with the sample that
    caused it, before anything acts on it, so it outlasts a teardown that the
    report does not. With `ram_qualified` the diagnostic rule governs the run and
    the plain rule is followed too: its first stop is retained and stops nothing.
    """

    def __init__(
        self,
        server: OwnedServer,
        path: Path,
        gpu_uuid: str | None,
        job_outstanding: Callable[[], bool],
        interval: float = 0.1,
        *,
        ram_qualified: bool = False,
    ):
        self.server, self.path, self.gpu_uuid, self.interval = server, path, gpu_uuid, interval
        self.job_outstanding = job_outstanding
        self.stopping, self.ready = threading.Event(), threading.Event()
        self.errors: list[str] = []
        self.guard = PressureGuard(ram_qualified)
        self.plain = PressureGuard() if ram_qualified else None
        self.stops = path.with_suffix(".stops.jsonl")
        self.recorded: list[PressureGuard] = []
        self.state: dict[str, Any] = {
            "samples_file": path.name,
            "requested_interval_seconds": interval,
            "sampled_peaks_are_lower_bounds": True,
            "sampled_peak_tree_rss_bytes": 0,
            "sampled_peak_tree_private_bytes": None,
            "sampled_peak_device_used_bytes": None,
            "sampled_minimum_available_bytes": None,
            "sampled_peak_swap_used_bytes": None,
            "swap_in_bytes": None,
            "swap_out_bytes": None,
            "allocator_peak_bytes": None,
            "unload_residual_bytes": None,
            "count": 0,
            "maximum_gap_seconds": 0.0,
        }
        self.thread = threading.Thread(target=self._run, daemon=True, name="workflow-memory")

    def _run(self) -> None:
        try:
            context = NvmlDevice(self.gpu_uuid) if self.gpu_uuid else contextlib.nullcontext()
            counters = PagingCounters()
            with (
                contextlib.closing(counters),
                context as device,
                self.path.open("x", buffering=1) as output,
            ):
                previous = first_system = None
                reports_private = hasattr(psutil.Process().memory_info(), "private")
                final = False
                while not final:
                    # One sample follows the stop request, so the record ends after it.
                    final = self.stopping.is_set()
                    start = time.monotonic()
                    rss = 0
                    processes = []
                    for process in self.server.members():
                        with contextlib.suppress(psutil.Error):
                            usage = process.memory_info()
                            rss += usage.rss
                            processes.append(
                                {
                                    "pid": process.pid,
                                    "created": process.create_time(),
                                    "rss_bytes": usage.rss,
                                    "private_bytes": getattr(usage, "private", None),
                                }
                            )
                    private = (
                        sum(process["private_bytes"] or 0 for process in processes)
                        if reports_private
                        else None
                    )
                    memory = device.read() if device else None
                    system = system_memory()
                    row = {
                        "monotonic_seconds": start,
                        "epoch_ns": time.time_ns(),
                        "tree_rss_bytes": rss,
                        "tree_private_bytes": private,
                        "processes": processes,
                        "device": memory,
                        "system": system,
                        "pressure": counters.read(),
                        "query_seconds": time.monotonic() - start,
                    }
                    output.write(json.dumps(row) + "\n")
                    self.guard.observe(
                        start, row["epoch_ns"], row["pressure"], system["available_bytes"]
                    )
                    if self.plain is not None:
                        self.plain.observe(start, row["epoch_ns"], row["pressure"])
                    self._record_stops(row)
                    if self.guard.stopped is not None and self.job_outstanding():
                        # The caller may be waiting on a server too starved to answer.
                        self.server.halt(0)
                    first_system = first_system or system
                    self.state.update(system_memory_summary(self.state, first_system, system))
                    self.state["sampled_peak_tree_rss_bytes"] = max(
                        rss, self.state["sampled_peak_tree_rss_bytes"]
                    )
                    if private is not None:
                        self.state["sampled_peak_tree_private_bytes"] = max(
                            private, self.state["sampled_peak_tree_private_bytes"] or 0
                        )
                    if memory:
                        self.state["sampled_peak_device_used_bytes"] = max(
                            memory["used"], self.state["sampled_peak_device_used_bytes"] or 0
                        )
                    if previous is not None:
                        self.state["maximum_gap_seconds"] = max(
                            start - previous, self.state["maximum_gap_seconds"]
                        )
                    previous = start
                    self.state["count"] += 1
                    self.state["last_sample_monotonic_seconds"] = time.monotonic()
                    self.ready.set()
                    self.stopping.wait(max(0, self.interval - (time.monotonic() - start)))
        except Exception as error:
            self.errors.append(f"{type(error).__name__}: {error}")
        finally:
            self.ready.set()

    def _record_stops(self, row: dict[str, Any]) -> None:
        """Append each guard's first stop, as its state then and the sample that caused it."""
        for guard in (self.plain, self.guard):
            if guard is None or guard.stopped is None or guard in self.recorded:
                continue
            self.recorded.append(guard)
            record = {
                "applied": guard is self.guard,
                "job_outstanding": self.job_outstanding(),
                "rolling_pages_out": guard.rolling,
                "guard": guard.summary(),
                "sample": row,
            }
            try:
                with self.stops.open("a") as output:
                    output.write(json.dumps(record) + "\n")
            except OSError as error:
                # The stop still takes effect; the run fails on the missing record.
                self.errors.append(f"pressure stop record: {type(error).__name__}: {error}")

    def start(self) -> None:
        self.thread.start()
        if not self.ready.wait(5) or self.errors or not self.state["count"]:
            raise RuntimeError(f"memory sampling unavailable: {self.errors}")

    def check(self) -> None:
        if self.errors or not self.thread.is_alive():
            raise RuntimeError(f"memory sampling stopped: {self.errors}")
        if time.monotonic() - self.state["last_sample_monotonic_seconds"] > 5:
            raise RuntimeError("memory sampling is stale; stopping the workload")
        if self.guard.stopped is not None:
            raise RuntimeError("memory pressure: " + self.guard.stopped["reason"])

    def admit(self) -> None:
        """Refuse the next job unless the run is unstopped and the host has headroom."""
        self.check()
        refusal = self.guard.refusal()
        if refusal is not None:
            raise RuntimeError("memory pressure: " + refusal)

    def stop(self) -> dict[str, Any]:
        self.stopping.set()
        if self.thread.ident is not None:
            self.thread.join(5)
        diagnostic: dict[str, Any] = {}
        if self.plain is not None:
            diagnostic["plain_pressure_guard"] = self.plain.summary()
        if self.stops.is_file():
            diagnostic["pressure_stops_file"] = self.stops.name
        return {
            **self.state,
            **diagnostic,
            "pressure_guard": self.guard.summary(),
            "errors": list(self.errors),
            "cleanup_verified": not self.thread.is_alive(),
        }
