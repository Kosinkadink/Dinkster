"""Run from a private Python copy with a fresh library per control/observed arm.

Copy export_fixture.py into the private site-packages with the three media packs.
Put dinkster-pack.toml in pack/ beside python/. Run python -I -B replay.py
from the directory containing both, never from the source installation.
"""

import argparse
import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
import sysconfig
import time
import urllib.error
import urllib.request
from contextlib import closing
from pathlib import Path
from typing import Any

import psutil
from dinkster_store.primitives import atomic_write, open_read, open_sqlite, read_text

TOOLS = Path(__file__).resolve().parent
CASES = "c0 d0 c5 d5 d4 c4 c3 d3 d2 c2 c1 d1 c1r d1r c2r d2r c3r d3r c4r d4r c5r d5r".split()


def sha(path):
    with open_read(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fixtures(args, base):
    jobs = {}
    refs = {}
    inputs = {}
    copies = base.parent / "fixtures"
    copies.mkdir(exist_ok=True)
    for index in range(6):
        job = json.loads(read_text(args.jobs / f"{index}.json"))["job"]
        jobs[job["jobRef"], job["attemptId"]] = index
        (artifact,) = [a for a in job["artifacts"] if a["mediaType"] == "video/mp4"]
        refs[index] = sha(args.installation / "dinkster-library/output/parity" / artifact["name"])
    for path in (args.installation / "engine-state/main").rglob(".produced-scratch.sqlite"):
        with closing(open_sqlite(path, mode="ro", immutable=True)) as db:
            key = db.execute("select job,attempt from owner").fetchone()
            if key not in jobs:
                continue
            rows = db.execute(
                "select digest,size from publications where offered=1 order by size desc"
            ).fetchall()
            assert [size for _, size in rows] == [845893760, 780936]
            files = []
            for digest, size in rows:
                name = digest.split(":")[-1]
                assert len(bytes.fromhex(name)) == 32
                source = path.parent / name[:2] / name
                dest = copies / name
                if not dest.exists():
                    shutil.copyfile(source, dest)
                    dest.chmod(0o444)
                assert dest.stat().st_size == size and sha(source) == sha(dest)
                files.append(str(dest))
            inputs[jobs[key]] = files
    assert len(inputs) == 6
    atomic_write(base / "inputs.json", json.dumps(inputs))
    return refs, inputs


def graph(case: str) -> dict[str, Any]:
    direct = case.startswith("d")
    nodes: dict[str, Any] = {
        "fixture": dict(nodeType="local.replay.fixture", inputs={"index": int(case[1])})
    }
    images = {"$link": dict(node="fixture", output="IMAGE")}
    audio = {"$link": dict(node="fixture", output="AUDIO")}
    if direct:
        inputs = {"video": images, "video.fps": 24.0, "video.audio": audio}
    else:
        nodes["combine"] = dict(
            nodeType="dinkster.video.create_video",
            inputs=dict(images=images, audio=audio, fps=24.0),
        )
        inputs = {"video": {"$link": dict(node="combine", output="video")}}
    nodes["save"] = dict(
        nodeType="dinkster.video.save_video",
        inputs=dict(inputs, filename_prefix="export/" + case),
        slotVariants=dict(video="images" if direct else "video", format="h264"),
    )
    return dict(
        clientId="export",
        jobId=str(time.time_ns()),
        graph=dict(nodes=nodes),
        targets=["save"],
        cacheEnabled=False,
    )


def run(args, base, out):
    port = args.port
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", port))
    endpoint = out / "endpoint.json"
    keep = "SYSTEMROOT SYSTEMDRIVE WINDIR PATH COMSPEC PATHEXT NUMBER_OF_PROCESSORS "
    keep += "PROCESSOR_ARCHITECTURE PROGRAMFILES PROGRAMDATA PUBLIC"
    env = {k: v for k, v in os.environ.items() if k.upper() in keep.split()}
    for name in (
        "HOME USERPROFILE DINKSTER_HOME XDG_DATA_HOME APPDATA LOCALAPPDATA TMP TEMP TMPDIR".split()
    ):
        path = out / name.lower()
        path.mkdir()
        env[name] = str(path)
    if os.name == "posix" and "TMPDIR" in os.environ:
        # Use the lane's short root for Unix worker sockets.
        env["TMPDIR"] = os.environ["TMPDIR"]
    env.update(
        CUDA_VISIBLE_DEVICES="",
        DINKSTER_ACCELERATOR="cpu",
        DINKSTER_LANE_PORT=str(port),
        PYTHONDONTWRITEBYTECODE="1",
        DINKSTER_FFI_LIB=str(args.ffi.resolve(strict=True)),
        DINKSTER_LIBRARY_COMMAND=json.dumps([sys.executable, "-I", "-B", "-m", "dinkster_library"]),
    )

    def api(route, body=None):
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/{route}",
            data=json.dumps(body).encode() if body else None,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=30) as response:
            return json.load(response)

    command = [
        sys.executable,
        "-I",
        "-B",
        str(TOOLS / "host.py"),
        "--port",
        str(port),
        "--allow-mount-changes",
        "--no-default-packs",
        "--pack",
        str(base / "pack"),
        "--strict-packs",
        "--bound-endpoint",
        str(endpoint),
        "--library-root",
        str(out / "library"),
        "--engine-state-root",
        str(out / "state"),
        "--aimdo",
        "off",
    ]
    children = set()
    with (out / "server.log").open("xb") as log:
        proc = subprocess.Popen(command, env=env, cwd=out, stdout=log, stderr=subprocess.STDOUT)
        try:
            for _ in range(240):
                assert proc.poll() is None, proc.returncode
                try:
                    if (
                        endpoint.exists()
                        and api("health")["ok"]
                        and not api("composition").get("composing")
                    ):
                        break
                except urllib.error.URLError:
                    pass
                time.sleep(0.25)
            else:
                raise TimeoutError("server startup")
            for case in CASES:
                body = graph(case)
                start = time.perf_counter()
                api("jobs", body)
                post = time.perf_counter() - start
                while time.perf_counter() - start < 100:
                    job = api("jobs/export/" + body["jobId"])
                    elapsed = time.perf_counter() - start
                    if job["state"] in ("completed", "failed", "cancelled"):
                        break
                    time.sleep(0.1)
                else:
                    raise TimeoutError(case)
                assert job["state"] == "completed" and not job["cacheEnabled"], case
                row = {k: job[k] for k in ("runId", "submittedAt", "finishedAt")}
                row.update(request_s=elapsed, post_s=post, case=case)
                atomic_write(out / f"{case}.json", json.dumps(row))
                print(case, elapsed, flush=True)
                children.update(psutil.Process(proc.pid).children(recursive=True))
        finally:
            if proc.poll() is None:
                children.update(psutil.Process(proc.pid).children(recursive=True))
                endpoint.with_suffix(".stop").touch()
            try:
                proc.wait(30)
            except subprocess.TimeoutExpired:
                proc.terminate()
                proc.wait(10)
            for child in children:
                if child.is_running():
                    child.terminate()
                    child.wait(10)
    assert proc.returncode == 0


def report(out, refs, inputs):
    phases = json.loads(read_text(out / "phases.json"))
    rows = []
    with closing(open_sqlite(out / "state/execution.sqlite", mode="ro")) as db:
        for case in CASES:
            row = json.loads(read_text(out / f"{case}.json"))
            start, end, duration = {}, {}, {}
            finished = row["finishedAt"]
            run_end = None
            for ts, name, payload in db.execute(
                "select ts,name,payload from journal where ts between ? and ? order by ts",
                (row["submittedAt"], finished),
            ):
                event = json.loads(payload)
                if event.get("runId") != row["runId"]:
                    continue
                if name == "node_started":
                    start[event["nodeId"]] = ts
                elif name == "node_finished":
                    end[event["nodeId"]] = ts
                    duration[event["nodeId"]] = event["detail"]["duration_ms"] / 1000
                elif name == "run_finished":
                    run_end = ts
            assert run_end is not None and ("combine" in duration) == case.startswith("c")
            index = int(case[1])
            (movie,) = (out / "library/output/export").glob(case + "_*.mp4")
            digest = sha(movie)
            assert digest == refs[index], case
            row.update(
                start=start,
                end=end,
                duration_s=duration,
                run_finished=run_end,
                terminal_s=finished - run_end,
                export_s=finished - start.get("combine", start["save"]),
                mp4_sha256=digest,
                inputs=[Path(f).name for f in inputs[index]],
            )
            if out.name == "observed":
                trace = phases[row["runId"]]
                assert {
                    "owners_ns",
                    "complete_ns",
                    "settle_ns",
                    "finish_ns",
                    "outputs",
                } <= trace.keys()
                row["trace"] = trace
            else:
                assert not phases
            rows.append(row)
    atomic_write(out / "timings.json", json.dumps(rows, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("control", "observed"))
    parser.add_argument("--port", type=int, required=True)
    for option in ("--installation", "--jobs", "--ffi"):
        parser.add_argument(option, type=Path, required=True)
    args = parser.parse_args()
    base = Path.cwd()
    if not (sys.flags.isolated and sys.flags.dont_write_bytecode and __debug__):
        parser.error("run with -I -B and assertions enabled")
    assert Path(sys.prefix) == base / "python" and not base.is_relative_to(
        args.installation.resolve()
    )
    fixture = Path(sysconfig.get_path("purelib")) / "export_fixture.py"
    assert sha(fixture) == sha(TOOLS / fixture.name)
    assert sha(base / "pack/dinkster-pack.toml") == sha(TOOLS / "dinkster-pack.toml")
    out = base / args.arm
    out.mkdir()
    refs, inputs = fixtures(args, base)
    run(args, base, out)
    assert (base / "worker.json").stat().st_mtime_ns >= (base / "inputs.json").stat().st_mtime_ns
    worker = json.loads(read_text(base / "worker.json"))
    assert Path(worker["library"]) == args.ffi.resolve() and worker["sha256"] == sha(args.ffi)
    host = json.loads(read_text(out / "host.json"))
    assert {"dinkster.serve", "dinkster_server.queue", "dinkster_library.client"} <= host.keys()
    assert {
        "dinkster_video.video_save",
        "dinkster_video.video_components",
        "dinkster_runtime.patcher",
        "av",
    } <= worker["modules"].keys()
    for modules in (host, worker["modules"]):
        for name, path in modules.items():
            source = Path(path).resolve()
            assert source.is_relative_to(base / "python"), source
            modules[name] = dict(path=str(source), sha256=sha(source))
    atomic_write(out / "origins.json", json.dumps(dict(host=host, worker=worker), indent=2))
    report(out, refs, inputs)
