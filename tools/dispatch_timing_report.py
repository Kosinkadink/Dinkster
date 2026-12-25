"""Say what delayed the first node of each run, and what only ran at the same time.

Reads the file named by ``DINKSTER_DISPATCH_TIMING`` (see
``dinkster_protocol.dispatch_timing``) and, for every run in it, prints:

- the gap between the ``run_started`` and the first ``node_started`` event;
- the steps of that first node before it started, in order, with how long each took;
- what the node was waiting for, moment by moment: the gap divided among the work on
  the path the node waited on, so the parts add up to the gap;
- how long the engine's event loop served nothing during the gap, and how much of the
  gap the engine's cyclic garbage collector took, which is part of the work it ran inside;
- measured work that overlapped the gap and was not on that path.

The path is followed, not guessed: it is the task that ran the node, every task one of
its waits names, and so on, plus the worker process a group on the path launched while
the engine waited for its connections or its handshakes. Work on the path delayed
dispatch. Anything else that overlaps the gap ran at the same time and did not.

    python tools/dispatch_timing_report.py timing.jsonl [--run RUN_ID] [--json]

Standard library only, so it runs with any Python 3.10 or later.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from itertools import pairwise
from pathlib import Path
from typing import Any

_FACTS = ("t", "dur", "wall", "pid", "thread", "task", "loop", "kind", "name", "_depth")
# What a wait on the path means when no measured work ran beneath it.
_MEANING = {
    "group.await_connections": "the worker process starting, before its first record",
    "worker.await_connection": "the worker process starting, before its first record",
    "session.read_hello": "the engine waiting for a worker's hello",
    "worker.hello.send": "the worker waiting for the engine to read its hello",
    "group.join_activation": "waiting for a group activation another task runs",
    "engine.node.invoke": "the node running",
}
_NODE_STEPS = (
    "engine.node.resolve_inputs",
    "engine.node.validate_inputs",
    "engine.node.plan",
    "engine.node.cache_key",
    "engine.node.coalesce",
    "engine.node.cache_get",
    "engine.node.admission",
)
# While the engine waits in one of these, the worker the group launched is on the path.
_WAITS_FOR_WORKER = ("group.await_connections", "group.handshakes", "worker.await_connection")
# The handshakes of a group run in tasks of their own, one per pack.
_HANDSHAKE_PARTS = ("session.read_hello", "session.parse_hello")


def read(path: Path) -> list[dict[str, Any]]:
    """Every record in the file, including those a worker wrote to a log instead."""
    records: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        start = line.find("{")
        if start < 0:
            continue
        try:
            record = json.loads(line[start:])
        except ValueError:
            continue
        if isinstance(record, dict) and {"t", "dur", "kind", "name"} <= record.keys():
            records.append(record)
    return sorted(records, key=lambda record: record["t"])


def _ms(nanoseconds: float) -> float:
    return round(nanoseconds / 1e6, 3)


def _detail(record: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in record.items() if key not in _FACTS}


def _overlap(record: dict[str, Any], begin: int, end: int) -> int:
    return min(end, record["t"] + record["dur"]) - max(begin, record["t"])


def _path(
    records: list[dict[str, Any]], engine: int, node_task: object, begin: int, end: int
) -> list[dict[str, Any]]:
    """The measured work the node's task waited on between ``begin`` and ``end``."""
    spans = [r for r in records if r["kind"] in ("work", "wait") and r["dur"] > 0]
    ours = [r for r in spans if r["pid"] == engine]
    # Each task on the path, and how many waits lie between it and the node's task.
    tasks: dict[object, int] = {node_task: 0}
    grown = True
    while grown:
        grown = False
        for r in ours:
            if r.get("task") in tasks and _overlap(r, begin, end) > 0:
                awaited = r.get("awaits")
                if awaited is not None and awaited not in tasks:
                    tasks[awaited] = tasks[r.get("task")] + 1
                    grown = True
    on_path = [r for r in ours if r.get("task") in tasks and _overlap(r, begin, end) > 0]
    for r in on_path:
        r["_depth"] = tasks[r.get("task")]
    deepest = max(tasks.values()) + 1
    # The worker a group on the path launched, while the engine waited for it.
    launched = {
        r.get("worker_pid")
        for r in records
        if r["pid"] == engine
        and r.get("task") in tasks
        and r["name"] in ("group.launch", "worker.launch")
    }
    waits = [r for r in on_path if r["name"] in _WAITS_FOR_WORKER]
    for wait in waits:
        lo, hi = max(begin, wait["t"]), min(end, wait["t"] + wait["dur"])
        for r in spans:
            if _overlap(r, lo, hi) <= 0:
                continue
            if r["pid"] in launched or (
                r["pid"] == engine
                and wait["name"] == "group.handshakes"
                and r["name"] in _HANDSHAKE_PARTS
            ):
                if r not in on_path:
                    r["_depth"] = deepest
                    on_path.append(r)
    return on_path


def _attribute(path: list[dict[str, Any]], begin: int, end: int) -> list[tuple[int, Any]]:
    """Divide the gap among the path: each moment goes to the work that began last."""
    edges = {begin, end}
    for r in path:
        edges.update(e for e in (r["t"], r["t"] + r["dur"]) if begin < e < end)
    ordered = sorted(edges)
    shares: list[tuple[int, Any]] = []
    for lo, hi in pairwise(ordered):
        active = [r for r in path if r["t"] <= lo and r["t"] + r["dur"] >= hi]
        # Synchronous work is what a waiter is waiting for. Among waits, the one
        # furthest along the path says most exactly what the node was waiting for.
        chosen = max(
            active,
            key=lambda r: (r["kind"] == "work", r["_depth"] if r["kind"] == "wait" else 0, r["t"]),
            default=None,
        )
        shares.append((hi - lo, chosen))
    return shares


def analyze(records: list[dict[str, Any]], run: str | None = None) -> list[dict[str, Any]]:
    """One summary per run that started a node."""
    summaries: list[dict[str, Any]] = []
    for started in (r for r in records if r["name"] == "engine.run_started"):
        run_id = started.get("run")
        if run is not None and run_id != run:
            continue
        engine = started["pid"]
        first = next(
            (r for r in records if r["name"] == "engine.node_started" and r.get("run") == run_id),
            None,
        )
        if first is None:
            continue
        begin, end = started["t"], first["t"]
        node = first.get("node")
        mine = [
            r
            for r in records
            if r.get("run") == run_id and r.get("node") == node and r["name"] in _NODE_STEPS
        ]
        steps = [
            {
                "step": r["name"].removeprefix("engine.node."),
                "ms": _ms(r["dur"]),
                "from_run_start_ms": _ms(r["t"] - begin),
                **{k: v for k, v in _detail(r).items() if k not in ("run", "node")},
            }
            for r in mine
        ]
        path = _path(records, engine, first.get("task"), begin, end)
        totals: dict[tuple[str, str, str], int] = defaultdict(int)
        largest: dict[tuple[str, str, str], tuple[int, dict[str, Any]]] = {}
        for share, record in _attribute(path, begin, end):
            if record is None:
                key = ("engine", "", "(nothing measured)")
            else:
                process = "engine" if record["pid"] == engine else f"worker {record['pid']}"
                key = (process, record["kind"], record["name"])
                if share > largest.get(key, (0, {}))[0]:
                    largest[key] = (share, _detail(record))
            totals[key] += share
        delayed = [
            {
                "process": process,
                "kind": kind,
                "name": name,
                "ms": _ms(total),
                "largest_piece": largest.get((process, kind, name), (0, {}))[1],
            }
            for (process, kind, name), total in sorted(totals.items(), key=lambda kv: -kv[1])
        ]
        blocked = sum(
            max(0, _overlap(r, begin, end))
            for r in records
            if r["kind"] == "blocked" and r["pid"] == engine
        )
        collections = [r for r in records if r["kind"] == "collect" and r["pid"] == engine]
        beside = sorted(
            (
                {
                    "process": "engine" if r["pid"] == engine else f"worker {r['pid']}",
                    "kind": r["kind"],
                    "name": r["name"],
                    "inside_gap_ms": _ms(_overlap(r, begin, end)),
                    "whole_ms": _ms(r["dur"]),
                    **_detail(r),
                }
                for r in records
                if r["kind"] in ("work", "wait") and r not in path and _overlap(r, begin, end) > 0
            ),
            key=lambda item: -item["inside_gap_ms"],
        )
        joined = [
            r
            for r in path
            if r.get("began") is False
            and r["name"] in ("lazy_worker.ensure_started", "group.join_activation")
        ]
        summaries.append(
            {
                "run": run_id,
                "first_node": node,
                "first_node_type": first.get("node_type"),
                "gap_ms": _ms(end - begin),
                "first_node_steps": steps,
                "delayed_by": delayed,
                "joined_work_already_running": [{"name": r["name"], **_detail(r)} for r in joined],
                "engine_loop_blocked_ms": _ms(blocked),
                "engine_collector_ms": _ms(
                    sum(max(0, _overlap(r, begin, end)) for r in collections)
                ),
                "engine_whole_heap_collections": sum(
                    1
                    for r in collections
                    if r.get("generation") == 2 and _overlap(r, begin, end) > 0
                ),
                "beside": beside,
            }
        )
    return summaries


def render(summary: dict[str, Any], limit: int) -> str:
    lines = [
        f"run {summary['run']}: {summary['gap_ms']} ms from run_started to the first "
        f"node_started ({summary['first_node']}, {summary['first_node_type']})",
        "  steps of that node before it started:",
    ]
    for step in summary["first_node_steps"]:
        extra = {k: v for k, v in step.items() if k not in ("step", "ms", "from_run_start_ms")}
        lines.append(
            f"    {step['ms']:>10.3f} ms  {step['step']:<16} "
            f"at +{step['from_run_start_ms']:.3f} ms  {extra or ''}".rstrip()
        )
    for joined in summary["joined_work_already_running"]:
        lines.append(f"  it joined work that was already running: {joined}")
    lines.append("  what the node was waiting for, adding up to the gap:")
    for item in summary["delayed_by"][:limit]:
        lines.append(
            f"    {item['ms']:>10.3f} ms  {item['process']:<14} {item['kind']:<4} "
            f"{item['name']:<30} "
            + (f"[{_MEANING[item['name']]}] " if item["name"] in _MEANING else "")
            + f"largest: {item['largest_piece'] or ''}".rstrip()
        )
    lines.append(
        f"  engine event loop served nothing for {summary['engine_loop_blocked_ms']} ms of the gap"
    )
    lines.append(
        f"  engine garbage collector ran for {summary['engine_collector_ms']} ms of the gap, "
        f"inside the work above ({summary['engine_whole_heap_collections']} whole-heap collections)"
    )
    lines.append("  overlapped the gap without being waited for (inside gap / whole):")
    for item in summary["beside"][:limit]:
        extra = {
            k: v
            for k, v in item.items()
            if k not in ("process", "kind", "name", "inside_gap_ms", "whole_ms")
        }
        lines.append(
            f"    {item['inside_gap_ms']:>10.3f} / {item['whole_ms']:>10.3f} ms  "
            f"{item['process']:<14} {item['kind']:<4} {item['name']:<30} {extra or ''}".rstrip()
        )
    if not summary["beside"]:
        lines.append("    nothing")
    if len(summary["beside"]) > limit:
        lines.append(f"    ... {len(summary['beside']) - limit} more; raise --limit")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n", 1)[0])
    parser.add_argument("path", type=Path, help="the file DINKSTER_DISPATCH_TIMING named")
    parser.add_argument("--run", help="report only this run id")
    parser.add_argument("--limit", type=int, default=25, help="overlapping lines per run")
    parser.add_argument("--json", action="store_true", help="print the summaries as JSON")
    args = parser.parse_args(argv)
    summaries = analyze(read(args.path), args.run)
    if args.json:
        print(json.dumps(summaries, indent=1))
    else:
        if not summaries:
            print("no run in this file started a node", file=sys.stderr)
            return 1
        print("\n\n".join(render(summary, args.limit) for summary in summaries))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
