"""Summarize alternating Dinkster and ComfyUI workflow reports of one workload.

One report per side is a single cold job and its warm jobs, so page-cache,
thermal and ordering effects fall on whichever side ran first. Run the two
systems alternately, each in a fresh server, and pass every report:

  PYTHONPATH=. python tools/workflow_benchmark_series.py \
    --dinkster /evidence/d1/report.json /evidence/d2/report.json /evidence/d3/report.json \
    --comfyui /evidence/c1/report.json /evidence/c2/report.json /evidence/c3/report.json \
    --json /evidence/series.json

Every report is validated with its retained files. All of them must describe one
workload, input set, device, machine and set of revisions, and their job clocks
must show the systems strictly alternating without overlap. The summary lists
each side's samples in run order with the median, the Dinkster / ComfyUI ratio
of medians and the ComfyUI spread, (max - min) / median, for wall time, tree RSS
and, when the workload times steps, step medians. Host RAM, swap and page-out
readings are listed per report without a ratio. It states no verdict.
"""

from __future__ import annotations

import argparse
import itertools
import json
import statistics
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from tools.workflow_benchmark_report import (
    COPIED_INPUTS_SCOPE,
    REPORT_KIND,
    host_memory,
    validate_workflow_files,
    validate_workflow_report,
    warm_jobs_change,
    workflow_comparability_problems,
)

Reports = Sequence[dict[str, Any]]


def _job_window(report: dict[str, Any]) -> tuple[int, int, str]:
    start, end = report["runs"][0]["start_epoch_ns"], report["runs"][-1]["end_epoch_ns"]
    if type(start) is not int or type(end) is not int or start >= end:
        raise ValueError("job clocks are missing or reversed")
    return start, end, report["system"]


def series_problems(ours: Reports, theirs: Reports) -> tuple[str, ...]:
    """Reasons the validated reports are not one alternating matched series."""
    if not ours or len(ours) != len(theirs):
        return ("need the same nonzero number of Dinkster and ComfyUI reports",)
    problems = []
    for index, (dinkster, comfyui) in enumerate(zip(ours, theirs, strict=True), 1):
        # Matching each pair and every ComfyUI report against one Dinkster
        # report makes all reports equal on the compared fields.
        found = {
            *workflow_comparability_problems(dinkster, comfyui),
            *workflow_comparability_problems(ours[0], comfyui),
        }
        problems.extend(f"run {index}: {problem}" for problem in sorted(found))
    if any(report.get("warm_summary") is None for report in (*ours, *theirs)):
        problems.append("every report needs at least one warm job")
    try:
        windows = sorted(_job_window(report) for report in (*ours, *theirs))
    except (KeyError, IndexError, TypeError, ValueError) as error:
        return (*problems, f"invalid job clocks: {error}")
    for earlier, later in itertools.pairwise(windows):
        if earlier[2] == later[2]:
            problems.append("the two systems did not alternate")
        if earlier[1] >= later[0]:
            problems.append("reports overlap in time")
    return tuple(dict.fromkeys(problems))


def compare_series(ours: Reports, theirs: Reports) -> dict[str, Any]:
    """Per-side samples, medians and the reference spread of a matched series."""
    ours = sorted(ours, key=_job_window)
    theirs = sorted(theirs, key=_job_window)

    def metric(sample: Callable[[dict[str, Any]], float]) -> dict[str, Any]:
        dinkster = [sample(report) for report in ours]
        comfyui = [sample(report) for report in theirs]
        reference = statistics.median(comfyui)
        return {
            "dinkster": {"samples": dinkster, "median": statistics.median(dinkster)},
            "comfyui": {"samples": comfyui, "median": reference},
            "ratio": statistics.median(dinkster) / reference,
            "comfyui_spread": (max(comfyui) - min(comfyui)) / reference,
        }

    result = {
        "report_kind": REPORT_KIND,
        "runs_per_side": len(ours),
        "execution_order": [
            system for _, _, system in sorted(_job_window(report) for report in (*ours, *theirs))
        ],
        "sources": ours[0]["sources"],
        "workflow_sha256": ours[0]["workload"]["graph_sha256"],
        "device": ours[0]["device"],
        "warm_jobs_change": warm_jobs_change(ours[0]["workload"]),
        "cold_client_wall_seconds": metric(lambda report: report["runs"][0]["client_wall_seconds"]),
        "warm_client_wall_seconds": metric(lambda report: report["warm_summary"]["median_seconds"]),
        "sampled_peak_tree_rss_bytes": metric(
            lambda report: report["memory"]["sampled_peak_tree_rss_bytes"]
        ),
        "host_memory": {
            "dinkster": [host_memory(report) for report in ours],
            "comfyui": [host_memory(report) for report in theirs],
        },
        "copied_inputs": {
            "dinkster": [report.get("copied_inputs") for report in ours],
            "comfyui": [report.get("copied_inputs") for report in theirs],
            "scope": COPIED_INPUTS_SCOPE,
        },
        "notes": [
            "Ratios are Dinkster / ComfyUI medians; a warm sample is one report's warm median.",
            "comfyui_spread is (max - min) / median of the ComfyUI samples.",
            "Cold means first job in a fresh server, not cold disk/page caches.",
            "Complete HTTP graphs include output saving and polling.",
            "Memory peaks are sampled lower bounds. Host RAM, swap and pages written out are "
            "host-wide readings per report in run order, null in reports that did not sample them.",
            "Outputs are not compared; this is not a parity verdict.",
        ],
    }
    if "step_progress" in ours[0]["workload"]:
        result["cold_step_median_seconds"] = metric(
            lambda report: report["runs"][0]["steps"]["median_seconds"]
        )
        result["warm_step_median_seconds"] = metric(
            lambda report: statistics.median(
                row["steps"]["median_seconds"] for row in report["runs"][1:]
            )
        )
        result["notes"].append(
            "A step sample is one job's median time between progress ticks, timed in-process "
            "for ComfyUI and at the engine's progress events for Dinkster; a warm sample is "
            "the median over one report's warm jobs."
        )
    return result


def _load(path: Path, label: str) -> tuple[dict[str, Any], list[str]]:
    report = json.loads(path.read_text())
    problems = list(validate_workflow_report(report))
    if not problems:
        problems.extend(validate_workflow_files(report, path.parent))
    return report, [f"{label} {path}: {problem}" for problem in problems]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for system in ("dinkster", "comfyui"):
        parser.add_argument(
            "--" + system, type=Path, nargs="+", required=True, help=f"{system} report.json files"
        )
    parser.add_argument("--json", type=Path, help="write the summary JSON here")
    args = parser.parse_args(argv)
    problems: list[str] = []
    sides: dict[str, list[dict[str, Any]]] = {}
    for system in ("dinkster", "comfyui"):
        loaded = [_load(path.absolute(), system) for path in getattr(args, system)]
        sides[system] = [report for report, _ in loaded]
        problems.extend(problem for _, found in loaded for problem in found)
    if not problems:
        problems.extend(series_problems(sides["dinkster"], sides["comfyui"]))
    if problems:
        print("\n".join(problems), file=sys.stderr)
        return 1
    text = json.dumps(compare_series(sides["dinkster"], sides["comfyui"]), indent=2, sort_keys=True)
    if args.json is not None:
        args.json.write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
