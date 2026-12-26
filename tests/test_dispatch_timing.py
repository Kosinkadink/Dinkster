"""Dispatch timing records only when asked, and its report follows what a node waited on."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from tools.dispatch_timing_report import analyze, read

_RECORDS = """
import asyncio, gc, sys
from dinkster_protocol import dispatch_timing

async def main():
    dispatch_timing.watch_loop()
    worker = asyncio.create_task(asyncio.sleep(0.05))
    with dispatch_timing.wait("outer", awaits=dispatch_timing.task_of(worker)) as facts:
        await worker
        facts["learned"] = 7
    with dispatch_timing.work("inner", size=3):
        pass
    # A whole-heap collection that takes over a millisecond: many live containers.
    live = [[index] for index in range(400_000)]
    gc.collect()
    dispatch_timing.mark("instant")

class Helper:
    def call(self, operation, **arguments):
        return operation, arguments

helper = Helper()
dispatch_timing.time_calls(helper, "call", "helper.call")
assert helper.call("read", id=3) == ("read", {"id": 3})
asyncio.run(main())
print(dispatch_timing.enabled())
"""


def _run(tmp_path: Path, *, on: bool) -> tuple[str, Path]:
    timing = tmp_path / "timing.jsonl"
    environment = {"PATH": "", **({"DINKSTER_DISPATCH_TIMING": str(timing)} if on else {})}
    result = subprocess.run(
        [sys.executable, "-c", _RECORDS], env=environment, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    assert "DINKSTER_DISPATCH_TIMING" not in result.stderr
    return result.stdout.strip(), timing


def test_nothing_is_written_unless_the_environment_names_a_file(tmp_path: Path) -> None:
    said, timing = _run(tmp_path, on=False)
    assert said == "False" and not timing.exists()


def test_each_kind_of_record_carries_its_clock_reading_task_and_facts(tmp_path: Path) -> None:
    said, timing = _run(tmp_path, on=True)
    assert said == "True"
    records = {record["name"]: record for record in read(timing)}
    outer, inner, instant = records["outer"], records["inner"], records["instant"]
    assert outer["kind"] == "wait" and outer["dur"] >= 40_000_000 and outer["learned"] == 7
    # The wait names another task, the one it was for.
    assert isinstance(outer["awaits"], int) and outer["awaits"] != outer["task"]
    assert inner["kind"] == "work" and inner["loop"] is True and inner["size"] == 3
    assert instant["kind"] == "mark" and instant["dur"] == 0
    assert outer["t"] <= inner["t"] <= instant["t"]
    helper = records["helper.call"]
    assert helper["kind"] == "work" and helper["operation"] == "read" and helper["loop"] is False
    assert inner["task"] == outer["task"] == instant["task"]
    collection = records["gc.collect"]
    assert collection["kind"] == "collect" and collection["generation"] == 2
    assert collection["dur"] >= 1_000_000 and collection["t"] <= instant["t"]


def _record(kind: str, name: str, start: int, length: int, pid: int, task: int, **more: object):
    return {
        "t": start * 1_000_000,
        "dur": length * 1_000_000,
        "pid": pid,
        "task": task,
        "loop": True,
        "kind": kind,
        "name": name,
        **more,
    }


def test_the_report_divides_the_gap_among_the_work_the_first_node_waited_on(
    tmp_path: Path,
) -> None:
    """A run joins a group start that began 100 ms before it. Its first node starts
    400 ms after the run: the worker loaded packs for 250 of them and the engine parsed
    a hello for 100. A second group, started by nobody the node waits on, is busy for
    the whole gap and is reported beside it, not as a cause."""
    engine, worker, other = 10, 20, 30
    records = [
        # The activation task (2) launched the worker before the run and waits for it.
        _record("wait", "group.launch", 0, 1, engine, 2, worker_pid=worker),
        _record("wait", "group.await_connections", 1, 349, engine, 2),
        _record("work", "worker.load_pack", 100, 250, worker, 1, pack="big"),
        _record("wait", "group.handshakes", 350, 150, engine, 2),
        _record("wait", "session.read_hello", 350, 50, engine, 5, pack="big"),
        _record("work", "session.parse_hello", 400, 100, engine, 5, pack="big"),
        # The run: its node's task (1) plans, and planning joins the activation.
        _record("mark", "engine.run_started", 100, 0, engine, 1, run="r"),
        _record("wait", "engine.node.plan", 100, 400, engine, 1, run="r", node="n"),
        _record("wait", "group.join_activation", 100, 400, engine, 1, began=False, awaits=2),
        _record("mark", "engine.node_started", 500, 0, engine, 1, run="r", node="n"),
        _record("blocked", "event_loop", 400, 100, engine, 9),
        # Collections inside the parse, one of the whole heap, and one in the other worker.
        _record("collect", "gc.collect", 410, 60, engine, 5, generation=2),
        _record("collect", "gc.collect", 480, 30, engine, 5, generation=1),
        _record("collect", "gc.collect", 300, 50, other, 1, generation=2),
        # Unrelated: another group's worker, and the task that waits for it.
        _record("wait", "group.await_connections", 0, 900, engine, 7),
        _record("work", "worker.load_pack", 50, 800, other, 1, pack="elsewhere"),
    ]
    timing = tmp_path / "timing.jsonl"
    # A worker that cannot open the file writes its lines to a log with a prefix.
    timing.write_text(
        "".join(f"DINKSTER_DISPATCH_TIMING {json.dumps(record)}\n" for record in records)
    )
    (summary,) = analyze(read(timing))
    assert summary["gap_ms"] == 400 and summary["first_node"] == "n"
    assert [(step["step"], step["ms"]) for step in summary["first_node_steps"]] == [("plan", 400)]
    delayed = {(item["process"], item["name"]): item["ms"] for item in summary["delayed_by"]}
    assert delayed == {
        (f"worker {worker}", "worker.load_pack"): 250,
        ("engine", "session.read_hello"): 50,
        ("engine", "session.parse_hello"): 100,
    }
    assert sum(delayed.values()) == summary["gap_ms"]
    assert [joined["name"] for joined in summary["joined_work_already_running"]] == [
        "group.join_activation"
    ]
    assert summary["engine_loop_blocked_ms"] == 100
    # The collector's time is inside the parse, not added to it; the last one is cut by the gap.
    assert summary["engine_collector_ms"] == 80
    assert summary["engine_whole_heap_collections"] == 1
    assert {(item["process"], item["name"]) for item in summary["beside"]} == {
        ("engine", "group.await_connections"),
        (f"worker {other}", "worker.load_pack"),
    }
