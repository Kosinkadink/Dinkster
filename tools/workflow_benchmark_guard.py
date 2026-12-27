"""Host memory-pressure limits that stop a benchmark before it pages the machine.

The guard folds timestamped pressure samples one at a time and reads nothing
else, so the samples a run retains replay to the decision the run took:

  PYTHONPATH=. python tools/workflow_benchmark_guard.py /evidence/dinkster-1/memory.jsonl

A sample is adverse while RAM is at the sustained limit, pages are written out
at the sustained rate, or pages are read in at the sustained rate with RAM at
its paging limit. Adverse samples stop a run only when they last unbroken for
the sustained time, and separated bursts never do. The pages written out are
therefore also summed over a rolling window that outlasts the gaps between
stages and jobs; pages read in add nothing to it, so reading model files into a
host with free RAM never counts.

A guard made with `ram_qualified` judges that rolling sum by whether the host
was short of RAM: the sum stops a run only when RAM reached the qualifying
level within the same window, or when it reaches the larger volume that stops
a run whatever RAM read. Such a guard also stops at once when the RAM still
available falls below a floor, which needs each sample's available reading.
Every other limit is unchanged.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import deque
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

LIMITS: dict[str, float] = {
    "admit_below_ram_percent": 90.0,
    "admit_below_commit_fraction": 0.9,
    "stop_at_ram_percent": 98.0,
    "stop_at_commit_fraction": 0.95,
    "sustained_seconds": 5.0,
    "sustained_ram_percent": 95.0,
    "sustained_pages_out_per_second": 256.0,
    "sustained_paging_ram_percent": 90.0,
    "sustained_pages_in_per_second": 4096.0,
    "rolling_seconds": 300.0,
    "rolling_pages_out": 16384.0,
}
# The rule of a guard made with `ram_qualified`, beside LIMITS.
RAM_QUALIFIED: dict[str, float] = {
    "qualifying_ram_percent": 90.0,
    "unqualified_rolling_pages_out": 262144.0,
    "stop_below_available_bytes": 2147483648.0,
}


def _commit_fraction(pressure: dict[str, Any]) -> float | None:
    """Commit charge over its limit; absent where the host enforces no limit."""
    if pressure["committed_bytes"] is None:
        return None
    return pressure["committed_bytes"] / pressure["commit_limit_bytes"]


class PressureGuard:
    """Fold pressure samples into one latched stop and the peaks that led to it."""

    def __init__(self, ram_qualified: bool | Mapping[str, float] = False) -> None:
        # A mapping is the rule a report recorded; one without a floor has none.
        rule = RAM_QUALIFIED if ram_qualified is True else ram_qualified
        self.rule: dict[str, float] | None = dict(rule) if rule else None
        self.stopped: dict[str, Any] | None = None
        self.latest: dict[str, Any] | None = None
        self.adverse_since: float | None = None
        self.qualified_at: float | None = None
        self.rolling = 0.0
        self.window: deque[tuple[float, float]] = deque()
        self.state: dict[str, Any] = {
            "samples": 0,
            "pages_out": 0.0,
            "peak_rolling_pages_out": 0.0,
            "peak_ram_percent": 0.0,
            "peak_commit_fraction": None,
        }

    def observe(
        self,
        seconds: float,
        epoch_ns: int,
        pressure: dict[str, Any],
        available_bytes: float | None = None,
    ) -> None:
        """Fold the sample read at `seconds` on a clock that never steps back."""
        values = [pressure[name] for name in ("ram_percent", "interval_seconds")]
        values += [pressure[name] for name in ("pages_in_per_second", "pages_out_per_second")]
        if any(type(value) not in (int, float) or not 0 <= value < math.inf for value in values):
            raise ValueError("invalid pressure sample")
        ram, interval, pages_in, pages_out = values
        floor = self.rule.get("stop_below_available_bytes") if self.rule else None
        if floor is not None and (
            type(available_bytes) not in (int, float) or not 0 <= available_bytes < math.inf
        ):
            raise ValueError("the available-RAM floor needs each sample's available bytes")
        commit = _commit_fraction(pressure)
        written = pages_out * interval
        if written > 0:
            self.window.append((seconds, written))
        while self.window and self.window[0][0] <= seconds - LIMITS["rolling_seconds"]:
            self.window.popleft()
        rolling = self.rolling = math.fsum(pages for _, pages in self.window)
        if self.rule and ram >= self.rule["qualifying_ram_percent"]:
            self.qualified_at = seconds
        adverse = (
            ram >= LIMITS["sustained_ram_percent"]
            or pages_out >= LIMITS["sustained_pages_out_per_second"]
            or (
                ram >= LIMITS["sustained_paging_ram_percent"]
                and pages_in >= LIMITS["sustained_pages_in_per_second"]
            )
        )
        if not adverse:
            self.adverse_since = None
        elif self.adverse_since is None:
            self.adverse_since = seconds
        reason = None
        if ram >= LIMITS["stop_at_ram_percent"]:
            reason = "RAM reached {stop_at_ram_percent:g}%"
        elif commit is not None and commit >= LIMITS["stop_at_commit_fraction"]:
            reason = "commit charge reached {stop_at_commit_fraction:g} of its limit"
        elif floor is not None and available_bytes < floor:
            reason = "available RAM fell below {stop_below_available_bytes:.0f} bytes"
        elif (
            self.adverse_since is not None
            and seconds - self.adverse_since >= LIMITS["sustained_seconds"]
        ):
            reason = (
                "{sustained_seconds:g} unbroken seconds at {sustained_ram_percent:g}% RAM, "
                "{sustained_pages_out_per_second:g} pages out per second, or "
                "{sustained_pages_in_per_second:g} pages in per second with "
                "{sustained_paging_ram_percent:g}% RAM"
            )
        elif rolling >= LIMITS["rolling_pages_out"]:
            volume = "pages written out within {rolling_seconds:g} seconds"
            if not self.rule:
                reason = "{rolling_pages_out:g} " + volume
            elif rolling >= self.rule["unqualified_rolling_pages_out"]:
                reason = "{unqualified_rolling_pages_out:g} " + volume
            elif (
                self.qualified_at is not None
                and self.qualified_at > seconds - LIMITS["rolling_seconds"]
            ):
                # The sum stays armed: RAM reaching the level later stops the run too.
                reason = (
                    "{rolling_pages_out:g} " + volume + " of RAM at {qualifying_ram_percent:g}%"
                )
        if reason is not None and self.stopped is None:
            self.stopped = {
                "reason": reason.format(**LIMITS, **(self.rule or {})),
                "epoch_ns": epoch_ns,
            }
        self.latest = pressure
        self.state["samples"] += 1
        self.state["pages_out"] += written
        self.state["peak_rolling_pages_out"] = max(rolling, self.state["peak_rolling_pages_out"])
        self.state["peak_ram_percent"] = max(ram, self.state["peak_ram_percent"])
        if commit is not None:
            self.state["peak_commit_fraction"] = max(
                commit, self.state["peak_commit_fraction"] or 0.0
            )

    def refusal(self) -> str | None:
        """Why the latest sample leaves too little headroom to submit a job."""
        if self.latest is None:
            return "no pressure sample"
        commit = _commit_fraction(self.latest)
        if self.latest["ram_percent"] >= LIMITS["admit_below_ram_percent"]:
            return "RAM is not below {admit_below_ram_percent:g}%".format(**LIMITS)
        if commit is not None and commit >= LIMITS["admit_below_commit_fraction"]:
            return "commit charge is not below {admit_below_commit_fraction:g} of its limit".format(
                **LIMITS
            )
        return None

    def summary(self) -> dict[str, Any]:
        summary = {"limits": LIMITS, "stopped": self.stopped, **self.state}
        if self.rule:
            summary["ram_qualified_rolling"] = self.rule
        return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "samples",
        type=Path,
        nargs="+",
        help="retained memory.jsonl files of one host, replayed in order as one record",
    )
    parser.add_argument(
        "--ram-qualified-rolling-limit",
        action="store_true",
        help="replay as a guard whose rolling limit is qualified by RAM, with its "
        "available-RAM floor",
    )
    args = parser.parse_args(argv)
    guard = PressureGuard(args.ram_qualified_rolling_limit)
    for path in args.samples:
        with path.open() as stream:
            for line in stream:
                row = json.loads(line)
                guard.observe(
                    row["monotonic_seconds"],
                    row["epoch_ns"],
                    row["pressure"],
                    row.get("system", {}).get("available_bytes"),
                )
    print(json.dumps(guard.summary(), indent=2, sort_keys=True))
    return 1 if guard.stopped else 0


if __name__ == "__main__":
    sys.exit(main())
