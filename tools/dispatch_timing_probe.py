"""Start a fresh server, submit one job at a chosen moment and report its dispatch delay.

Each call starts ``python -m dinkster.serve`` in a new directory with dispatch timing
on, waits until the node types it needs are announced, submits one job and prints what
``dispatch_timing_report`` makes of the run. ``--when`` chooses the moment:

- ``immediate``: as soon as the nodes are announced, while the server may still be
  warming its worker groups in the background;
- ``prewarmed``: after the background warm-up of the worker groups has finished;
- ``cold``: at once, with the background warm-up turned off, so the run itself starts
  the worker.

Arguments after ``--`` go to the server unchanged. The default job makes one empty
latent on the CPU; ``--job`` names a JSON file with ``graph`` and ``targets`` to
submit another. Run it with the interpreter that serves:

    python tools/dispatch_timing_probe.py --when immediate --out /tmp/probe-a -- \\
        --trusted-installed-pack dinkster-sd --trusted-installed-pack dinkster-latent

It never touches a GPU by itself; hide devices from the server with the environment.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dispatch_timing_report import analyze, read, render  # noqa: E402

_ENV = "DINKSTER_DISPATCH_TIMING"
_DEFAULT_JOB: dict[str, Any] = {
    "graph": {
        "nodes": {
            "latent": {
                "nodeType": "dinkster.sd.empty_sd3_latent_image",
                "inputs": {"width": 64, "height": 64, "batch_size": 1},
            }
        }
    },
    "targets": ["latent"],
}


def _free_port() -> int:
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return int(listener.getsockname()[1])


def _request(url: str, body: dict[str, Any] | None = None) -> tuple[int, Any]:
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"} if data else {}
    )
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            return response.status, json.loads(response.read() or b"null")
    except urllib.error.HTTPError as error:
        return error.code, error.read().decode(errors="replace")


def _mark(path: Path, name: str, **detail: object) -> None:
    record = {
        "t": time.perf_counter_ns(),
        "dur": 0,
        "wall": time.time_ns(),
        "pid": os.getpid(),
        "thread": "probe",
        "loop": False,
        "kind": "mark",
        "name": name,
        **detail,
    }
    with path.open("ab", buffering=0) as sink:
        sink.write((json.dumps(record, separators=(",", ":")) + "\n").encode())


def _node_types(graph: dict[str, Any]) -> set[str]:
    return {node["nodeType"] for node in graph["nodes"].values() if "nodeType" in node}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n", 1)[0])
    parser.add_argument("--when", choices=("immediate", "prewarmed", "cold"), required=True)
    parser.add_argument("--out", type=Path, required=True, help="a directory that does not exist")
    parser.add_argument("--job", type=Path, help="JSON file with graph and targets")
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("server", nargs="*", help="arguments for dinkster.serve, after --")
    args = parser.parse_args(argv)

    job = json.loads(args.job.read_text()) if args.job else _DEFAULT_JOB
    needed = _node_types(job["graph"])
    args.out.mkdir(parents=True)
    timing = (args.out / "timing.jsonl").resolve()
    port = _free_port()
    base = f"http://127.0.0.1:{port}"
    environment = {**os.environ, _ENV: str(timing)}
    environment.pop("DINKSTER_DISABLE_PREWARM", None)
    if args.when == "cold":
        environment["DINKSTER_DISABLE_PREWARM"] = "1"
    command = [
        sys.executable,
        "-m",
        "dinkster.serve",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--library-root",
        "",
        *args.server,
    ]
    deadline = time.monotonic() + args.timeout
    with (args.out / "server.log").open("wb") as log:
        server = subprocess.Popen(
            command, cwd=args.out, env=environment, stdout=log, stderr=subprocess.STDOUT
        )
        try:
            while True:
                if server.poll() is not None:
                    raise SystemExit(f"server exited with {server.returncode}; see server.log")
                if time.monotonic() > deadline:
                    raise SystemExit("server did not announce the job's node types in time")
                try:
                    status, nodes = _request(base + "/api/nodes")
                except (urllib.error.URLError, OSError):
                    status, nodes = 0, None
                if (
                    status == 200
                    and isinstance(nodes, dict)
                    and "composing" not in nodes
                    and needed <= set(nodes.get("nodes", {}))
                ):
                    break
                time.sleep(0.02)
            _mark(timing, "probe.announced")
            if args.when == "prewarmed":
                while not any(
                    record["name"] == "prewarm.worker_groups"
                    for record in (read(timing) if timing.exists() else ())
                ):
                    if time.monotonic() > deadline:
                        raise SystemExit("worker groups did not finish warming in time")
                    time.sleep(0.05)
                # Let the server finish whatever the warm-up's completion scheduled.
                time.sleep(1.0)
            _mark(timing, "probe.submit", when=args.when)
            status, answer = _request(
                base + "/api/jobs", {"clientId": "dispatch-probe", "jobId": "one", **job}
            )
            if status != 202:
                raise SystemExit(f"job refused with {status}: {answer}")
            _mark(timing, "probe.accepted")
            while True:
                status, state = _request(base + "/api/jobs/dispatch-probe/one")
                if status == 200 and state.get("state") in ("completed", "failed", "cancelled"):
                    break
                if time.monotonic() > deadline:
                    raise SystemExit("job did not finish in time")
                time.sleep(0.05)
            _mark(timing, "probe.finished", state=state["state"])
        finally:
            server.terminate()
            try:
                server.wait(timeout=30)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait(timeout=30)

    records = read(timing)
    summaries = analyze(records)
    (args.out / "summary.json").write_text(json.dumps(summaries, indent=1))
    by_name = {record["name"]: record for record in records if record["name"].startswith("probe.")}
    print(f"job {state['state']} ({args.when}); files in {args.out}")
    started = next((r for r in records if r["name"] == "engine.run_started"), None)
    if started is not None and "probe.submit" in by_name:
        print(
            f"submit to run_started: "
            f"{(started['t'] - by_name['probe.submit']['t']) / 1e6:.3f} ms; "
            f"announced to submit: "
            f"{(by_name['probe.submit']['t'] - by_name['probe.announced']['t']) / 1e6:.3f} ms"
        )
    for summary in summaries:
        print(render(summary, 25))
    return 0 if summaries and state["state"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
