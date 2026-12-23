"""Windows memory attribution of a benchmark run's processes, read from outside.

A standalone companion: it imports nothing from the benchmark, runs from any
checkout, and measures a run it did not start. It follows the run's
`memory.jsonl` for the owned processes and their sample clock, and writes rows
of two kinds to its own file:

- counters, about every 0.2 seconds: each process's private bytes, working set
  and private working set, and its GPU process memory per adapter, from one
  collection of wildcard performance counters;
- backing, about every 10 seconds: each process's committed and resident bytes
  by what backs them, from a walk of its address space and working set.

Given the engine's memory status address, it also writes a row whenever the
bytes of the native pool consumers there change.

It opens a process for query access only, which cannot read its memory, keeps
no file or module name, and loads nothing into the processes it measures. What
it cannot read is named as unavailable or inaccessible, never estimated.
"""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import functools
import http.client
import json
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from array import array
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import Any

PROCESS_ID = "process_id"
PROCESS_COUNTERS = {
    "private_bytes": r"\Process(*)\Private Bytes",
    "working_set_bytes": r"\Process(*)\Working Set",
    "private_working_set_bytes": r"\Process(*)\Working Set - Private",
}
GPU_COUNTERS = {
    "dedicated_bytes": r"\GPU Process Memory(*)\Dedicated Usage",
    "shared_bytes": r"\GPU Process Memory(*)\Shared Usage",
    "committed_bytes": r"\GPU Process Memory(*)\Total Committed",
}
PATHS = {PROCESS_ID: r"\Process(*)\ID Process", **PROCESS_COUNTERS, **GPU_COUNTERS}
GPU_INSTANCE = re.compile(r"pid_(\d+)_(luid_\w+_phys_\d+)")

# One counter's instances in the host's order, or why this read has none.
Instances = list[tuple[str, int | None]] | str

VERIFIED = "verified"
# The name a pack gives the consumer that accounts for its native pools.
NATIVE_CONSUMER = "native-pools"
# Region types of a committed address range.
PRIVATE, MAPPED, IMAGE = 0x20000, 0x40000, 0x1000000
# How a mapped view answers a request for its file: with a name, or with the
# error of a section the page file backs.
A_FILE, NOT_A_FILE = 0, 1006
BACKINGS = ("private", "mapped_file", "mapped_section", "mapped_unknown", "image", "other")
# Pages that fill a working-set query, kept small so that no single call into the
# measured process is long, and the share of time the sweeps may take.
QUERY_PAGES, SWEEP_SHARE = 4096, 0.05
# Per page of a working-set answer: bit 0 of byte 8 says the page is in the
# working set, bit 7 of byte 9 that a section still backs it.
ENTRY_BYTES = 16
IS_RESIDENT = bytes(value & 1 for value in range(256))
IS_SHARED = bytes(value >> 7 for value in range(256))


class CounterArrays:
    """One PDH query of wildcard counters; a read collects once for all of them."""

    MORE_DATA = 0x800007D2

    class Item(ctypes.Structure):
        _fields_ = [
            ("name", ctypes.c_wchar_p),
            ("status", ctypes.c_ulong),
            ("value", ctypes.c_longlong),
        ]

    def __init__(self) -> None:
        self.lib: Any = ctypes.WinDLL("pdh")  # type: ignore[attr-defined]
        handle, size = ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_ulong)
        signatures = {
            "PdhOpenQueryW": [ctypes.c_wchar_p, ctypes.c_size_t, handle],
            "PdhAddEnglishCounterW": [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_size_t, handle],
            "PdhCollectQueryData": [ctypes.c_void_p],
            "PdhGetFormattedCounterArrayW": [
                ctypes.c_void_p,
                ctypes.c_ulong,
                size,
                size,
                ctypes.c_void_p,
            ],
            "PdhCloseQuery": [ctypes.c_void_p],
        }
        for name, arguments in signatures.items():
            function = getattr(self.lib, name)
            function.argtypes = arguments
            function.restype = ctypes.c_ulong
        self.query = ctypes.c_void_p()
        status = self.lib.PdhOpenQueryW(None, 0, ctypes.byref(self.query))
        if status:
            raise RuntimeError(f"PdhOpenQueryW failed: PDH status {status:#010x}")
        self.counters: dict[str, ctypes.c_void_p] = {}
        self.missing: dict[str, str] = {}
        for name, path in PATHS.items():
            counter = ctypes.c_void_p()
            status = self.lib.PdhAddEnglishCounterW(self.query, path, 0, ctypes.byref(counter))
            if status:
                self.missing[name] = f"not on this host: PDH status {status:#010x}"
            else:
                self.counters[name] = counter

    def read(self) -> dict[str, Instances]:
        status = self.lib.PdhCollectQueryData(self.query)
        if status:
            return dict.fromkeys(PATHS, f"no collection: PDH status {status:#010x}")
        return {
            **self.missing,
            **{name: self._array(self.counters[name]) for name in self.counters},
        }

    def _array(self, counter: ctypes.c_void_p) -> Instances:
        status = self.MORE_DATA
        # The instance list can grow between the sizing call and the read.
        for _ in range(3):
            size, count = ctypes.c_ulong(0), ctypes.c_ulong(0)
            # 0x400 formats a 64-bit integer.
            status = self.lib.PdhGetFormattedCounterArrayW(
                counter, 0x400, ctypes.byref(size), ctypes.byref(count), None
            )
            if status != self.MORE_DATA:
                break
            buffer = ctypes.create_string_buffer(size.value)
            status = self.lib.PdhGetFormattedCounterArrayW(
                counter, 0x400, ctypes.byref(size), ctypes.byref(count), buffer
            )
            if status == 0:
                items = ctypes.cast(buffer, ctypes.POINTER(self.Item))
                # Statuses 0 and 1 are valid and new data.
                return [
                    (items[i].name, items[i].value if items[i].status in (0, 1) else None)
                    for i in range(count.value)
                ]
            if status != self.MORE_DATA:
                break
        return [] if status == 0 else f"no reading: PDH status {status:#010x}"

    def close(self) -> None:
        self.lib.PdhCloseQuery(self.query)


def owned_counters(
    pids: list[int], arrays: dict[str, Instances]
) -> tuple[dict[int, dict[str, Any]], dict[str, str]]:
    """The counters of the given processes, and what this read lacks.

    The process counters name an instance by its executable, not its pid, so each
    is matched to the pid list by position and trusted only when both name the
    same instances in the same order.
    """
    unavailable = {name: values for name, values in arrays.items() if isinstance(values, str)}
    ids = arrays[PROCESS_ID]
    process: dict[int, dict[str, int | None]] = {}
    for name in PROCESS_COUNTERS:
        values = arrays[name]
        if isinstance(values, str):
            continue
        if isinstance(ids, str):
            unavailable[name] = "no process id list to match"
        elif [instance for instance, _ in values] != [instance for instance, _ in ids]:
            unavailable[name] = "instances differ from the process id list"
        else:
            for (_, pid), (_, value) in zip(ids, values, strict=True):
                if pid is not None:
                    process.setdefault(pid, {})[name] = value
    gpu: dict[int, dict[str, dict[str, int | None]]] = {}
    for name in GPU_COUNTERS:
        values = arrays[name]
        if isinstance(values, str):
            continue
        matches = [GPU_INSTANCE.fullmatch(instance) for instance, _ in values]
        if None in matches:
            unavailable[name] = "unrecognized instance name"
            continue
        for match, (_, value) in zip(matches, values, strict=True):
            assert match is not None
            gpu.setdefault(int(match[1]), {}).setdefault(match[2], {})[name] = value
    gpu_read = any(name not in unavailable for name in GPU_COUNTERS)
    owned = {}
    for pid in pids:
        adapters = gpu.get(pid, {})
        owned[pid] = {
            **{name: process.get(pid, {}).get(name) for name in PROCESS_COUNTERS},
            # Empty when the counters were read and list no instance for the process.
            "gpu": [
                {"adapter": adapter, **{name: adapters[adapter].get(name) for name in GPU_COUNTERS}}
                for adapter in sorted(adapters)
            ]
            if gpu_read
            else None,
        }
    return owned, unavailable


def page_entries(base: int, pages: int, page_size: int) -> array[int]:
    """A working-set query for consecutive pages: each address, then room for its answer."""
    entries = array("Q", bytes(ENTRY_BYTES * pages))
    entries[0::2] = array("Q", range(base, base + pages * page_size, page_size))
    return entries


def page_flags(answer: bytes) -> tuple[int, int]:
    """How many pages of a working-set answer are resident, and resident and shared."""
    resident = int.from_bytes(answer[8::ENTRY_BYTES].translate(IS_RESIDENT), "little")
    shared = int.from_bytes(answer[9::ENTRY_BYTES].translate(IS_SHARED), "little")
    return resident.bit_count(), (resident & shared).bit_count()


def attribute(
    regions: Iterable[tuple[int, int, int, int]],
    mapping: Callable[[int], int],
    resident: Callable[[array[int]], bytes],
    page_size: int,
) -> dict[str, Any]:
    """Committed and resident bytes of one address space by what backs them.

    `regions` gives each committed range as base, size, type and allocation base;
    `mapping` answers whether a mapped view has a file; `resident` answers a
    working-set query. A resident page is in the process's working set. A shared
    one is still backed by its section, so an image or file view's resident bytes
    less its shared ones are private copies the process wrote to.
    """
    totals = {
        name: {"committed_bytes": 0, "resident_bytes": 0, "resident_shared_bytes": 0}
        for name in BACKINGS
    }
    queued = {name: array("Q") for name in BACKINGS}
    views: dict[int, str] = {}
    errors: dict[str, int] = {}

    def settle(name: str) -> None:
        if queued[name]:
            pages, shared = page_flags(resident(queued[name]))
            totals[name]["resident_bytes"] += pages * page_size
            totals[name]["resident_shared_bytes"] += shared * page_size
            queued[name] = array("Q")

    count = pages = 0
    for base, size, kind, allocation in regions:
        count += 1
        if kind == MAPPED:
            if allocation not in views:
                error = mapping(base)
                views[allocation] = {A_FILE: "mapped_file", NOT_A_FILE: "mapped_section"}.get(
                    error, "mapped_unknown"
                )
                if views[allocation] == "mapped_unknown":
                    errors[str(error)] = errors.get(str(error), 0) + 1
            name = views[allocation]
        else:
            name = {PRIVATE: "private", IMAGE: "image"}.get(kind, "other")
        totals[name]["committed_bytes"] += size
        pages += size // page_size
        # Small ranges of one backing share a query; a large one fills several.
        for first in range(0, size // page_size, QUERY_PAGES):
            queued[name].extend(
                page_entries(
                    base + first * page_size,
                    min(QUERY_PAGES, size // page_size - first),
                    page_size,
                )
            )
            if len(queued[name]) >= 2 * QUERY_PAGES:
                settle(name)
    for name in BACKINGS:
        settle(name)
    return {**totals, "regions": count, "pages_queried": pages, "mapping_errors": errors}


class Processes:
    """Query-only handles to processes: their identity, address ranges and working sets."""

    QUERY, LIMITED = 0x0400, 0x1000
    DENIED, NO_SUCH_PROCESS = 5, 87
    COMMITTED, RUNNING = 0x1000, 259

    class Range(ctypes.Structure):
        _fields_ = [
            ("base", ctypes.c_void_p),
            ("allocation", ctypes.c_void_p),
            ("allocation_protection", ctypes.c_ulong),
            ("partition", ctypes.c_ushort),
            ("size", ctypes.c_size_t),
            ("state", ctypes.c_ulong),
            ("protection", ctypes.c_ulong),
            ("type", ctypes.c_ulong),
        ]

    class Host(ctypes.Structure):
        _fields_ = [
            ("architecture", ctypes.c_ulong),
            ("page_size", ctypes.c_ulong),
            ("lowest_address", ctypes.c_void_p),
            ("highest_address", ctypes.c_void_p),
            ("processors", ctypes.c_size_t),
            ("processor_count", ctypes.c_ulong),
            ("processor_type", ctypes.c_ulong),
            ("granularity", ctypes.c_ulong),
            ("processor_level", ctypes.c_ushort),
            ("processor_revision", ctypes.c_ushort),
        ]

    def __init__(self) -> None:
        self.lib: Any = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
        handle, word = ctypes.c_void_p, ctypes.c_ulong
        time_pointer = ctypes.POINTER(ctypes.c_ulonglong)
        signatures: dict[str, tuple[list[Any], Any]] = {
            "OpenProcess": ([word, ctypes.c_int, word], handle),
            "CloseHandle": ([handle], ctypes.c_int),
            "GetProcessTimes": ([handle] + [time_pointer] * 4, ctypes.c_int),
            "GetExitCodeProcess": ([handle, ctypes.POINTER(word)], ctypes.c_int),
            "GetSystemInfo": ([ctypes.POINTER(self.Host)], None),
            "VirtualQueryEx": (
                [handle, ctypes.c_void_p, ctypes.POINTER(self.Range), ctypes.c_size_t],
                ctypes.c_size_t,
            ),
            "K32QueryWorkingSetEx": ([handle, ctypes.c_void_p, word], ctypes.c_int),
            "K32GetMappedFileNameW": ([handle, ctypes.c_void_p, ctypes.c_void_p, word], word),
        }
        for name, (arguments, result) in signatures.items():
            function = getattr(self.lib, name)
            function.argtypes, function.restype = arguments, result
        host = self.Host()
        self.lib.GetSystemInfo(ctypes.byref(host))
        self.page_size, self.highest_address = host.page_size, host.highest_address
        # Holds a view's file name only long enough to learn that it has one.
        self.name = ctypes.create_unicode_buffer(1024)

    def open(self, pid: int, created: float) -> tuple[int | None, bool, str]:
        """A handle to the process a sample named, whether it allows a sweep, and its identity.

        An open handle keeps the pid from being reused, so readings by pid taken
        while it is held belong to this process.
        """
        for access in (self.QUERY, self.LIMITED):
            handle = self.lib.OpenProcess(access, False, pid)
            if handle:
                break
            error = ctypes.get_last_error()
            if error != self.DENIED:
                gone = error == self.NO_SUCH_PROCESS
                return None, False, "exited" if gone else f"inaccessible: OpenProcess error {error}"
        else:
            return None, False, f"inaccessible: OpenProcess error {self.DENIED}"
        times = [ctypes.c_ulonglong() for _ in range(4)]
        code = ctypes.c_ulong()
        if not self.lib.GetProcessTimes(handle, *(ctypes.byref(value) for value in times)):
            identity = f"inaccessible: GetProcessTimes error {ctypes.get_last_error()}"
        # A file time counts 100 ns from 1601; a sample's creation time is Unix seconds.
        elif abs(times[0].value / 1e7 - 11644473600 - created) > 0.001:
            identity = "pid reused"
        elif self.lib.GetExitCodeProcess(handle, ctypes.byref(code)) and code.value != self.RUNNING:
            identity = "exited"
        else:
            return handle, access == self.QUERY, VERIFIED
        self.lib.CloseHandle(handle)
        return None, False, identity

    def close(self, handle: int) -> None:
        self.lib.CloseHandle(handle)

    def regions(self, handle: int, problems: list[str]) -> Iterator[tuple[int, int, int, int]]:
        """Each committed range of a process: base, size, type and allocation base.

        A walk that stops early says why in `problems`.
        """
        found = self.Range()
        address = 0
        while address < self.highest_address:
            if not self.lib.VirtualQueryEx(
                handle, address, ctypes.byref(found), ctypes.sizeof(found)
            ):
                problems.append(f"VirtualQueryEx error {ctypes.get_last_error()}")
                return
            if found.state == self.COMMITTED:
                yield found.base or 0, found.size, found.type, found.allocation or 0
            address = (found.base or 0) + found.size

    def mapping(self, handle: int, address: int) -> int:
        """Whether the view at an address has a file: `A_FILE`, or the error that says not."""
        if self.lib.K32GetMappedFileNameW(handle, address, self.name, len(self.name)):
            return A_FILE
        # No error at all is not an answer either.
        return ctypes.get_last_error() or -1

    def resident(self, handle: int, entries: array[int]) -> bytes:
        """The answer to a working-set query made with `page_entries`."""
        address, count = entries.buffer_info()
        if not self.lib.K32QueryWorkingSetEx(handle, address, count * entries.itemsize):
            raise OSError(f"QueryWorkingSetEx error {ctypes.get_last_error()}")
        return entries.tobytes()

    def backing(self, handle: int) -> dict[str, Any]:
        """One sweep of a process: `attribute` of its address space, and whether it is whole."""
        problems: list[str] = []
        try:
            result = attribute(
                self.regions(handle, problems),
                functools.partial(self.mapping, handle),
                functools.partial(self.resident, handle),
                self.page_size,
            )
        except OSError as error:
            return {"status": f"incomplete: {error}"}
        code = ctypes.c_ulong()
        if self.lib.GetExitCodeProcess(handle, ctypes.byref(code)) and code.value != self.RUNNING:
            problems.append("exited during the sweep")
        return {"status": f"incomplete: {problems[0]}" if problems else "complete", **result}


def native_consumers(status: Any) -> dict[str, dict[str, int]]:
    """Per device, the bytes each native pool consumer holds in an engine's memory status."""
    try:
        found = {
            device: {
                name: size
                for name, size in entry["consumers"].items()
                if name.endswith(NATIVE_CONSUMER)
            }
            for device, entry in status["memoryGovernor"].items()
        }
    except (AttributeError, KeyError, TypeError):
        found = None
    if found is None or any(
        type(size) is not int for sizes in found.values() for size in sizes.values()
    ):
        raise ValueError("not a memory status with governor consumers")
    if not any(found.values()):
        raise ValueError("no native pool consumer in the status")
    return found


class EngineMemory:
    """Follows an engine's memory status for its native pool consumers, on its own thread.

    The engine answers from what each worker reported after its latest completed
    invocation, without asking the worker. So a reading is not current, and not
    per pool: a consumer's bytes are the sum of its pools on that device. A row
    is written when the reading changes.
    """

    def __init__(
        self,
        url: str,
        interval: float,
        write: Callable[[dict[str, Any]], None],
        clock: dict[str, Any],
        run: dict[str, Any],
    ):
        self.url, self.interval, self.write, self.clock, self.run = url, interval, write, clock, run
        self.stopping = threading.Event()
        self.thread = threading.Thread(target=self._follow, daemon=True, name="engine-memory")
        self.thread.start()

    def _read(self) -> tuple[dict[str, dict[str, int]] | None, str | None]:
        try:
            with urllib.request.urlopen(self.url, timeout=2) as response:
                answer = response.read()
        except urllib.error.HTTPError as error:
            return None, f"HTTP status {error.code}"
        except (OSError, http.client.HTTPException) as error:
            return None, type(error).__name__
        try:
            status = json.loads(answer)
        except ValueError:
            return None, "not JSON"
        try:
            return native_consumers(status), None
        except ValueError as error:
            return None, str(error)

    def _follow(self) -> None:
        written: object = None
        while not self.stopping.is_set():
            start = time.monotonic()
            reading = self._read()
            self.run["engine_reads"] += 1
            if reading != written:
                consumers, unavailable = written = reading
                self.write(
                    {
                        "kind": "engine",
                        "epoch_ns": time.time_ns(),
                        **self.clock,
                        "as_of": "last completed invocation",
                        "aggregation": "per consumer and device, not per pool",
                        "native_consumers": consumers,
                        "unavailable": unavailable,
                    }
                )
                self.run["engine_rows"] += 1
            self.stopping.wait(max(0, self.interval - (time.monotonic() - start)))

    def stop(self) -> None:
        self.stopping.set()
        self.thread.join(5)


class Samples:
    """A run's samples file, read as the run appends to it."""

    def __init__(self, path: Path):
        self.path, self.offset, self.partial = path, 0, b""

    def newest(self) -> dict[str, Any] | None:
        """The last whole row appended since the previous call, if any."""
        with self.path.open("rb") as stream:
            stream.seek(self.offset)
            data = stream.read()
        self.offset += len(data)
        *whole, self.partial = (self.partial + data).split(b"\n")
        return json.loads(whole[-1]) if whole else None


def follow(
    run: dict[str, Any],
    samples: Samples,
    write: Callable[[dict[str, Any]], None],
    counters: Any,
    processes: Any,
    options: argparse.Namespace,
    deadline: float,
    availability: dict[str, dict[str, Any]],
    clock: dict[str, Any],
) -> None:
    """Write rows for one run until its samples stop, keeping its totals in `run`.

    `clock` names the newest sample for every row, also those of another thread.
    """
    sample: dict[str, Any] | None = None
    heard = time.monotonic()
    sweep_due = 0.0
    previous: float | None = None
    while True:
        start = time.monotonic()
        newest = samples.newest()
        if newest is not None:
            sample, heard = newest, start
            clock.update(
                sample_epoch_ns=sample["epoch_ns"],
                sample_monotonic_seconds=sample["monotonic_seconds"],
            )
        # The run's last sample follows its server's exit and names no process.
        elif sample is not None and not sample["processes"] and start - heard > 1:
            run["ended"] = "server gone"
            return
        elif start - heard > options.quiet_seconds:
            run["ended"] = "samples stopped"
            return
        if start > deadline:
            raise TimeoutError
        if sample is not None and sample["processes"]:
            names = [
                {"pid": process["pid"], "created": process["created"]}
                for process in sample["processes"]
            ]
            opened = [(named, *processes.open(named["pid"], named["created"])) for named in names]
            try:
                arrays = counters.read()
                values, unavailable = owned_counters(
                    [named["pid"] for named, handle, _, _ in opened if handle is not None], arrays
                )
                absent = {**dict.fromkeys(PROCESS_COUNTERS), "gpu": None}
                query = time.monotonic() - start
                write(
                    {
                        "kind": "counters",
                        "epoch_ns": time.time_ns(),
                        **clock,
                        "processes": [
                            {**named, "identity": identity, **values.get(named["pid"], absent)}
                            for named, _, _, identity in opened
                        ],
                        "unavailable": unavailable,
                        "query_seconds": query,
                    }
                )
                for name, summary in availability.items():
                    if name in unavailable:
                        summary["unavailable"] = unavailable[name]
                    else:
                        summary["reads"] += 1
                        summary["peak_instances"] = max(
                            len(arrays[name]), summary["peak_instances"]
                        )
                run["counter_rows"] += 1
                run["maximum_query_seconds"] = max(query, run["maximum_query_seconds"])
                if previous is not None:
                    run["maximum_gap_seconds"] = max(start - previous, run["maximum_gap_seconds"])
                previous = start
                if options.snapshot_interval and start >= sweep_due:
                    began, stamp = time.monotonic(), time.time_ns()
                    swept = [
                        {
                            **named,
                            **(
                                {"status": identity}
                                if handle is None
                                else processes.backing(handle)
                                if sweepable
                                else {"status": "inaccessible: query access denied"}
                            ),
                        }
                        for named, handle, sweepable, identity in opened
                    ]
                    sweep = time.monotonic() - began
                    write(
                        {
                            "kind": "backing",
                            "epoch_ns": stamp,
                            **clock,
                            "processes": swept,
                            "sweep_seconds": sweep,
                        }
                    )
                    run["backing_rows"] += 1
                    run["maximum_sweep_seconds"] = max(sweep, run["maximum_sweep_seconds"])
                    # A slow sweep waits longer, so sweeps keep to their share of time.
                    sweep_due = began + max(options.snapshot_interval, sweep / SWEEP_SHARE)
            finally:
                for _, handle, _, _ in opened:
                    if handle is not None:
                        processes.close(handle)
        time.sleep(max(0, options.interval - (time.monotonic() - start)))


def run(options: argparse.Namespace, counters: Any, processes: Any) -> int:
    """Follow each samples file from its creation to its last row; 0 when all were followed."""
    if options.status_url and "?" in options.status_url:
        raise SystemExit("--status-url takes the status address alone, without a query")
    present = [str(path) for path in options.samples if path.exists()]
    if present:
        raise SystemExit(f"start before the run: samples already exist: {', '.join(present)}")
    deadline = time.monotonic() + options.timeout_seconds
    summary: dict[str, Any] = {
        "kind": "summary",
        "ended": "complete",
        "interval_seconds": options.interval,
        "snapshot_interval_seconds": options.snapshot_interval,
        "runs": [],
        "counters": {
            name: {"path": path, "reads": 0, "peak_instances": 0, "unavailable": None}
            for name, path in PATHS.items()
        },
    }
    with options.output.open("x", buffering=1, encoding="utf-8") as output:
        lock = threading.Lock()

        def write(row: dict[str, Any]) -> None:
            with lock:
                output.write(json.dumps(row) + "\n")

        waiting = dict(enumerate(options.samples))
        try:
            while waiting:
                started = next((index for index, path in waiting.items() if path.exists()), None)
                if started is None:
                    if time.monotonic() > deadline:
                        raise TimeoutError
                    time.sleep(0.1)
                    continue
                path = waiting.pop(started)
                # A run is named by its argument's position and its directory, not its path.
                summary["runs"].append(
                    {
                        "samples": started,
                        "directory": path.resolve().parent.name,
                        "ended": None,
                        "counter_rows": 0,
                        "backing_rows": 0,
                        "maximum_gap_seconds": 0.0,
                        "maximum_query_seconds": 0.0,
                        "maximum_sweep_seconds": 0.0,
                        "engine_reads": 0,
                        "engine_rows": 0,
                    }
                )
                clock = {
                    "samples": started,
                    "sample_epoch_ns": None,
                    "sample_monotonic_seconds": None,
                }
                engine = (
                    EngineMemory(
                        options.status_url,
                        options.status_interval,
                        write,
                        clock,
                        summary["runs"][-1],
                    )
                    if options.status_url
                    else None
                )
                try:
                    follow(
                        summary["runs"][-1],
                        Samples(path),
                        write,
                        counters,
                        processes,
                        options,
                        deadline,
                        summary["counters"],
                        clock,
                    )
                finally:
                    if engine is not None:
                        engine.stop()
        except TimeoutError:
            summary["ended"] = "timeout"
        except KeyboardInterrupt:
            summary["ended"] = "interrupted"
        write(summary)
    return 0 if summary["ended"] == "complete" else 1


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    result.add_argument(
        "--samples",
        type=Path,
        action="append",
        required=True,
        help="A run's memory.jsonl, not yet created; repeat for runs that follow one another.",
    )
    result.add_argument("--output", type=Path, required=True, help="Rows file to create.")
    result.add_argument("--interval", type=float, default=0.2, help="Seconds between counter rows.")
    result.add_argument(
        "--snapshot-interval",
        type=float,
        default=10.0,
        help="Least seconds between backing rows; 0 writes none.",
    )
    result.add_argument(
        "--status-url",
        help="The engine's memory status on this host, such as "
        "http://127.0.0.1:PORT/memory/status; adds rows for its native pool consumers.",
    )
    result.add_argument(
        "--status-interval", type=float, default=1.0, help="Seconds between status reads."
    )
    result.add_argument(
        "--quiet-seconds",
        type=float,
        default=30.0,
        help="A run whose samples stop for this long with its server still listed has ended.",
    )
    result.add_argument(
        "--timeout-seconds", type=float, default=14400.0, help="Stop after this long in all."
    )
    return result


def main(argv: list[str] | None = None) -> int:
    options = parser().parse_args(argv)
    if sys.platform != "win32":
        raise SystemExit("these counters exist on Windows only; run this beside the run there")
    with contextlib.closing(CounterArrays()) as counters:
        code = run(options, counters, Processes())
    print(f"process attribution: {options.output}")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
