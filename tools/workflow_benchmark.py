"""Run an exported API workflow against a fresh ordinary Dinkster or ComfyUI server.

Run `python -m tools.workflow_benchmark dinkster|comfyui OPTIONS` from the
checkout, or use scripts/benchmark_inference.py or scripts/benchmark_comfyui.py
from the dinkster-evidence checkout with --workflow to select this contract
before Torch or residency bootstrap. Example from the Dinkster checkout:

  python ../dinkster-evidence/scripts/benchmark_inference.py \
    --workflow tests/fixtures/lumina2-workflow-api.json \
    --workflow-provenance export.json --native-jobs native-jobs.json --artifacts artifacts.json \
    --repo /work/Dinkster --server-python /work/Dinkster/.venv-gpu/bin/python \
    --reference-root /work/ComfyUI --reference-commit FULL_COMMIT \
    --seed-input 48:33.seed --seed 1064 --warm-runs 5 \
    --gpu-uuid GPU-UUID --port 18765 --output /evidence/dinkster-lumina

artifacts.json is a list of {path, category, name, sha256}; paths are absolute,
category is a ComfyUI model-folder category (or input), and name is its relative
workflow filename. export.json records template_commit, template_path,
template_sha256, api_sha256 and exporter. Dinkster also requires native_jobs_sha256
and --native-jobs containing one native frontend compiler export per job.
Warm runs change only the seed unless --changed-text gives each of them new text
for the same literal text inputs; the cold run keeps the exported text.
No fixed model or reference revision is embedded here. --offline-check authenticates
inputs and prepares commands without starting servers, querying GPUs or importing Torch.

With --installation the Dinkster server is a supervisor-managed installation,
started and stopped through its supervisor and otherwise left as it is; see
docs/workflow-benchmark.md for its isolation rules. --step-progress adds the
median step time of one node to every job.

Hold normal host/GPU locks around physical runs; this tool neither grants nor
steals a GPU claim. Reports retain public histories, output files, sampled
RSS/device memory, host RAM and swap, and client wall intervals. GPU v2 reports
require source-hashed per-worker allocator windows; CPU v1 reports and
--sampled-memory-only GPU v3 reports leave allocator fields null. Raw logs are
local evidence.
"""

from __future__ import annotations

import argparse
import contextlib
import errno
import functools
import hashlib
import json
import math
import os
import platform
import secrets
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterator, Sequence
from pathlib import Path, PurePosixPath
from typing import IO, Any

from tools.workflow_benchmark_observer import (
    ObserverInstallation,
    validate_free_response,
    validate_window,
)
from tools.workflow_benchmark_process import MemorySampler, NvmlDevice, OwnedServer
from tools.workflow_benchmark_report import (
    ALLOCATOR_PEAK_SCOPE,
    REPORT_KIND,
    comfyui_history_status,
    comfyui_step_ticks,
    dinkster_journal_completed,
    dinkster_step_ticks,
    file_digest,
    job_workflow,
    json_digest,
    native_job_request,
    seeded_workflow,
    step_node,
    step_summary,
    summary,
    validate_workflow_files,
    validate_workflow_report,
    validate_workload,
)


def save(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def source_identity(root: Path, expected: str | None = None) -> dict[str, Any]:
    def git(*args: str) -> str:
        return subprocess.check_output(
            ["git", "-C", str(root), *args], text=True, timeout=30
        ).strip()

    commit = git("rev-parse", "HEAD")
    if expected is not None and commit != expected:
        raise ValueError("checkout differs from the requested exact revision")
    if git("status", "--porcelain=v1", "--untracked-files=all"):
        raise ValueError(f"source checkout is dirty: {root}")
    return {
        "root": str(root),
        "commit": commit,
        "tree": git("rev-parse", "HEAD^{tree}"),
        "clean": True,
    }


# A file's volume, file index, size and modification time.
FileIdentity = tuple[int, int, int, int]


def _identity(stream: IO[bytes]) -> FileIdentity | None:
    """Which file is open and its state; None where the system gives files no index."""
    stat = os.fstat(stream.fileno())
    return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns) if stat.st_ino else None


def authenticate_artifacts(
    manifest: Path,
) -> tuple[list[dict[str, Any]], list[FileIdentity | None]]:
    """Hash every file the manifest names.

    Each entry comes with the identity of the file that was hashed, or None when
    that file changed while it was read or cannot be identified.
    """
    entries = json.loads(manifest.read_text())
    if not isinstance(entries, list) or not entries:
        raise ValueError("artifact manifest must be a nonempty list")
    result, identities, seen = [], [], set()
    for entry in entries:
        path = Path(entry["path"])
        name, category = entry["name"], entry["category"]
        for value in (name, category):
            if (
                not isinstance(value, str)
                or not value
                or "\\" in value
                or ":" in value
                or PurePosixPath(value).is_absolute()
                or ".." in PurePosixPath(value).parts
            ):
                raise ValueError("artifact names/categories must be safe relative paths")
        if "/" in category or name == "." or category == ".":
            raise ValueError("invalid artifact category/name")
        key = (category, name)
        if key in seen:
            raise ValueError("duplicate artifact category/name")
        seen.add(key)
        if not path.is_absolute() or not path.is_file():
            raise ValueError("artifact path must name an absolute local file")
        with path.open("rb") as stream:
            before = _identity(stream)
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
            identities.append(before if before == _identity(stream) else None)
        if digest != entry["sha256"]:
            raise ValueError(f"artifact digest differs: {category}/{name}")
        size = path.stat().st_size
        if size <= 0:
            raise ValueError("empty input artifact")
        result.append(
            {
                "path": str(path.resolve()),
                "category": category,
                "name": name,
                "sha256": digest,
                "bytes": size,
            }
        )
    return result, identities


def server_command(
    args: argparse.Namespace,
    artifacts: list[dict[str, Any]],
    identities: list[FileIdentity | None],
) -> tuple[list[str], list[str]]:
    """Stage the authenticated inputs under the output directory and name the server's command.

    No staged file is read again. A hard link must be the very file that was
    hashed, in the state it was hashed in. A copy, made only across filesystems,
    must have the hashed size and come from a file still in that state. The
    copied inputs are returned with the command.
    """
    output = args.output
    for name in (
        "images",
        "user",
        "temp",
        "library",
        "base/input",
        "base/models",
        "base/custom_nodes",
        "base/datasets",
    ):
        (output / name).mkdir(parents=True, exist_ok=True)
    model_directories = (
        "audio_encoders",
        "background_removal",
        "checkpoints",
        "classifiers",
        "clip",
        "clip_vision",
        "configs",
        "controlnet",
        "detection",
        "diffusers",
        "diffusion_models",
        "embeddings",
        "frame_interpolation",
        "geometry_estimation",
        "gligen",
        "hypernetworks",
        "latent_upscale_models",
        "loras",
        "model_patches",
        "optical_flow",
        "photomaker",
        "style_models",
        "t2i_adapter",
        "text_encoders",
        "unet",
        "upscale_models",
        "vae",
        "vae_approx",
    )
    for root in (output / "base/models", output / "images"):
        for name in model_directories:
            (root / name).mkdir()
    model_paths: dict[str, str | bool] = {"is_default": True}
    if args.system == "comfyui":
        model_paths["custom_nodes"] = str(
            Path(__file__).resolve().parents[1] / "scripts/comfyui_benchmark_nodes"
        )
    copied = []
    for artifact, identity in zip(artifacts, identities, strict=True):
        category = artifact["category"]
        directory = output / "base" / ("input" if category == "input" else "models/" + category)
        target = directory / artifact["name"]
        target.parent.mkdir(parents=True, exist_ok=True)
        hashed = target
        try:
            os.link(artifact["path"], target)
        except OSError as error:
            if error.errno != errno.EXDEV:
                raise
            if shutil.disk_usage(target.parent).free < artifact["bytes"] + 1024**3:
                raise ValueError(
                    "insufficient space to stage an input on another filesystem"
                ) from error
            shutil.copyfile(artifact["path"], target)
            hashed = Path(artifact["path"])
            copied.append(f"{category}/{artifact['name']}")
        with hashed.open("rb") as stream:
            unchanged = identity is not None and _identity(stream) == identity
        if not unchanged or target.stat().st_size != artifact["bytes"]:
            raise ValueError(
                f"input changed between hashing and staging: {category}/{artifact['name']}"
            )
        if category != "input":
            model_paths[category] = str(directory)
    save(output / "models.yaml", {"benchmark": model_paths})
    common = [
        "--base-directory",
        str(output / "base"),
        "--extra-model-paths-config",
        str(output / "models.yaml"),
        "--input-directory",
        str(output / "base/input"),
        "--output-directory",
        str(output / "images"),
        "--user-directory",
        str(output / "user"),
        "--temp-directory",
        str(output / "temp"),
        "--database-url",
        "sqlite:///" + str(output / "user/comfyui.db"),
        "--disable-all-custom-nodes",
        "--disable-api-nodes",
    ]
    if args.cpu and args.system == "comfyui":
        common.append("--cpu")
    if args.system == "comfyui":
        common += ["--whitelist-custom-nodes", "dinkster_benchmark_shim"]
        return [
            str(args.server_python),
            str(args.reference_root / "main.py"),
            "--listen",
            "127.0.0.1",
            "--port",
            str(args.port),
            *common,
        ], copied
    (output / "library/mounts.toml").write_text(
        "[mounts.comfy-output]\npath = "
        + json.dumps(str(output / "images"))
        + '\nmode = "readwrite"\n[mounts.comfy-input]\npath = '
        + json.dumps(str(output / "base/input"))
        + "\n"
    )
    return [
        str(args.server_python),
        "-m",
        "dinkster.serve",
        "--host",
        "127.0.0.1",
        "--port",
        str(args.port),
        "--library-root",
        str(output / "library"),
        "--comfy-root",
        str(args.reference_root),
        "--execution-python",
        str(args.server_python),
        "--aimdo",
        "auto",
        *["--comfy-arg=" + value for value in common],
    ], copied


def installation_identity(root: Path, engine: dict[str, Any]) -> dict[str, Any]:
    """Active snapshot of a managed environment and the local sources it was built from."""
    generation = (root / "current").read_text().strip()
    if not generation.isdigit():
        raise ValueError("managed installation has no active snapshot")
    build = root / "builds" / generation
    development = json.loads((build / "development-sources.json").read_text())
    sources = [
        {key: value for key, value in source.items() if key != "files"}
        for source in development["sources"]
    ]
    engines = [source for source in sources if source.get("kind") == "engine"]
    if (
        len(engines) != 1
        or engines[0].get("commit") != engine["commit"]
        or engines[0].get("dirty") is not False
    ):
        raise ValueError("managed installation was not built from the recorded Dinkster checkout")
    return {
        "root": str(root),
        "generation": int(generation),
        "engine_version": development.get("engineVersion"),
        "python": str(build / "python" / ("python.exe" if os.name == "nt" else "bin/python3")),
        "sources": sources,
    }


def isolation(args: argparse.Namespace) -> dict[str, Any]:
    """Refuse a managed start whose installation or home directories leave the isolated root.

    The engine grants its account's default model folders as writable mounts
    when it starts, so the directories it derives them from are checked first.
    """
    root = args.isolated_root.resolve()
    names = ("USERPROFILE", "APPDATA", "LOCALAPPDATA") if os.name == "nt" else ("HOME",)
    found = {}
    for name in ("DINKSTER_HOME", *names):
        value = os.environ.get(name)
        if not value or not Path(value).resolve().is_relative_to(root):
            raise ValueError(f"{name} must name a directory inside --isolated-root")
        found[name] = str(Path(value).resolve())
    if not args.installation.resolve().is_relative_to(root):
        raise ValueError("--installation must be inside --isolated-root")
    return {"root": str(root), "environment": found}


def require_isolated_mounts(
    mounts: dict[str, Any], root: Path, artifacts: list[dict[str, Any]]
) -> None:
    """Every mount stays inside the isolated root or is a read-only home of an input."""
    paths = {row["id"]: Path(row["path"]).resolve() for row in mounts["mounts"]}
    inputs = [Path(artifact["path"]) for artifact in artifacts]
    for row in mounts["mounts"]:
        path = paths[row["id"]]
        if path.is_relative_to(root.resolve()) or (
            row["mode"] == "read" and any(file.is_relative_to(path) for file in inputs)
        ):
            continue
        raise ValueError(f"mount {row['id']} leaves the isolated root: {path}")
    for file in inputs:
        if not any(file.is_relative_to(path) for path in paths.values()):
            raise ValueError(f"input artifact is outside every mount: {file}")


def managed_log(installation: dict[str, Any]) -> Path:
    """Where the supervisor appends the engine's output for the active snapshot."""
    return Path(installation["root"], "runtime", str(installation["generation"]), "main.log")


def supervisor_command(args: argparse.Namespace, *operation: str) -> list[str]:
    return [
        str(args.supervisor_python),
        "-B",
        "-m",
        "dinkster_supervisor.environment",
        "--root",
        str(args.installation),
        *operation,
        "--yes",
        "--json",
    ]


def run_supervisor(
    command: list[str], environment: dict[str, str], output: Path, name: str, timeout: float
) -> dict[str, Any]:
    """Run one supervisor operation, retaining its receipt and diagnostics."""
    receipt, log = output / f"supervisor-{name}.json", output / f"supervisor-{name}.log"
    with receipt.open("xb") as stdout, log.open("xb") as stderr:
        try:
            code = subprocess.run(
                command, env=environment, stdout=stdout, stderr=stderr, timeout=timeout
            ).returncode
        except subprocess.TimeoutExpired:
            # That error's text is the command line.
            raise RuntimeError(
                f"supervisor {name} did not finish in {timeout:g} seconds; inspect {log.name}"
            ) from None
    try:
        result = json.loads(receipt.read_text())
    except ValueError:
        result = None
    if code or not isinstance(result, dict) or result.get("status") != "applied":
        raise RuntimeError(f"supervisor {name} was not applied; inspect {receipt.name}")
    return result


def check_jobs(workload: dict[str, Any], base: str, deadline: float) -> None:
    """Have the engine accept every job before any is timed.

    A fresh engine answers 409 until it has indexed the mounted inputs.
    """
    for index in range(len(workload["seeds"])):
        while True:
            try:
                checked = request(
                    base, "/api/workflows/check", native_job_request(workload, index), timeout=30
                )
            except urllib.error.HTTPError as error:
                if error.code != 409 or time.monotonic() >= deadline:
                    raise RuntimeError(
                        f"workflow check refused job {index}: HTTP {error.code}"
                    ) from error
                time.sleep(2)
                continue
            if not isinstance(checked, dict) or checked.get("checked") is not True:
                raise RuntimeError(f"workflow check did not accept job {index}")
            break


def request(base: str, path: str, body: Any = None, *, timeout: float = 10) -> Any:
    data = None if body is None else json.dumps(body, allow_nan=False).encode()
    query = urllib.request.Request(
        base + path, data=data, headers={"Content-Type": "application/json"}
    )
    # Never retry POST: a lost response leaves acceptance unknown.
    with urllib.request.urlopen(query, timeout=timeout) as response:
        return json.load(response)


def queue_resumed(response: Any) -> bool:
    return isinstance(response, dict) and response.get("paused") is False


def queue_paused(response: Any) -> bool:
    return isinstance(response, dict) and response.get("paused") is True


def _resume_queue(base: str) -> None:
    resumed = request(base, "/api/queue/resume", {})
    if not queue_resumed(resumed):
        raise RuntimeError("Dinkster queue resume acknowledgement is invalid")


@contextlib.contextmanager
def paused_queue(base: str) -> Iterator[None]:
    try:
        paused = request(base, "/api/queue/pause", {})
        if not queue_paused(paused):
            raise RuntimeError("Dinkster queue pause acknowledgement is invalid")
    except BaseException as primary:
        try:
            _resume_queue(base)
        except BaseException as resume_error:
            primary.add_note(
                f"Dinkster queue resume also failed: {type(resume_error).__name__}: {resume_error}"
            )
        raise
    try:
        yield
    except BaseException as primary:
        try:
            _resume_queue(base)
        except BaseException as resume_error:
            primary.add_note(
                f"Dinkster queue resume also failed: {type(resume_error).__name__}: {resume_error}"
            )
        raise
    else:
        _resume_queue(base)


def runtime_identity(
    python: Path, root: Path, environment: dict[str, str], system: str, *, installed: bool
) -> dict[str, Any]:
    code = """
import importlib.metadata, importlib.util, json, platform, sys
spec = importlib.util.find_spec('dinkster')
print(json.dumps({
    'python': sys.executable, 'python_version': platform.python_version(),
    'dinkster_origin': spec.origin if spec else None,
    'packages': {d.metadata['Name']: d.version for d in importlib.metadata.distributions()},
}))
"""
    value = json.loads(
        subprocess.check_output(
            [str(python), "-c", code],
            cwd=root,
            env={**environment, "CUDA_VISIBLE_DEVICES": "-1"},
            text=True,
            timeout=120,
        )
    )
    # A managed installation runs installed wheels; its build record names their checkout.
    if system == "dinkster" and (
        not value["dinkster_origin"]
        or not (installed or Path(value["dinkster_origin"]).resolve().is_relative_to(root))
    ):
        raise ValueError("server interpreter does not import Dinkster from the recorded checkout")
    return value


class JournalReader:
    """Pages one run's journal, during the job when its progress is wanted.

    The engine prunes live progress when a run ends, so step ticks exist
    only in pages read before then.
    """

    def __init__(self, base: str, identity: str, destination: Path):
        self.base, self.identity, self.destination = base, identity, destination
        self.after = 0
        self.records: list[dict[str, Any]] = []
        self.watermarks: dict[str, Any] = {}

    def page(self, scope: Any) -> bool:
        """Read one page; true once the terminal record and all before it are held."""
        if (
            not isinstance(scope, str)
            or not scope
            or any(character.isspace() for character in scope)
        ):
            raise ValueError("job has no valid journal scope")
        route = (
            "/api/runs/"
            + urllib.parse.quote(self.identity, safe="")
            + "/journal?"
            + urllib.parse.urlencode({"scope": scope, "limit": 1000, "after": self.after})
        )
        try:
            page = request(self.base, route)
        except urllib.error.HTTPError as error:
            if error.code != 404:
                raise
            return False
        self.watermarks = {key: page[key] for key in ("latestSeq", "coalescedBelow")}
        if page["records"]:
            cursor = page["records"][-1]["seq"]
            if cursor <= self.after:
                raise ValueError("journal cursor did not advance")
            self.records.extend(page["records"])
            self.after = cursor
        return (
            dinkster_journal_completed(self.records, self.identity)
            and self.after >= page["latestSeq"]
        )

    def finish(self, scope: Any) -> None:
        deadline = time.monotonic() + 10
        while not self.page(scope):
            if time.monotonic() >= deadline:
                raise TimeoutError("terminal journal evidence did not arrive")
            time.sleep(0.1)
        save(self.destination, {"records": self.records, **self.watermarks})


def wait_ready(args: argparse.Namespace, server: OwnedServer, base: str) -> dict[str, Any] | None:
    """Retain the ready server's startup answer; a Dinkster server also returns its mounts."""
    deadline = time.monotonic() + args.startup_timeout
    route = "/object_info" if args.system == "comfyui" else "/api/composition"
    while time.monotonic() < deadline:
        if server.exit_code() is not None:
            raise RuntimeError("server exited before readiness; inspect server.log")
        try:
            response = request(base, route, timeout=min(10, max(0.01, deadline - time.monotonic())))
        except (urllib.error.URLError, TimeoutError):
            time.sleep(args.poll_interval)
            continue
        server.assert_listener(args.port)
        if args.system == "comfyui":
            save(args.output / "startup.json", response)
            return None
        packs = [entry.get("state") for entry in response.get("packs", {}).values()]
        if "failed" in packs:
            raise RuntimeError("a pack failed to load; inspect startup.json and server.log")
        if not response.get("composing") and "pending" not in packs:
            mounts = request(base, "/api/mounts")
            save(args.output / "mounts.json", mounts)
            if any(row["state"] == "failed" for row in mounts["mounts"]):
                raise ValueError("model/input mount scan failed")
            if not any(row["state"] in ("pending", "scanning") for row in mounts["mounts"]):
                save(args.output / "startup.json", response)
                return mounts
        time.sleep(args.poll_interval)
    raise TimeoutError("server readiness deadline exceeded")


def output_snapshot(root: Path) -> dict[str, tuple[int, int]]:
    files = {}
    for path in root.rglob("*"):
        if path.is_symlink():
            raise ValueError("output symlinks are not benchmark evidence")
        if path.is_file():
            stat = path.stat()
            files[str(path.relative_to(root))] = (stat.st_mtime_ns, stat.st_size)
    return files


def retain_outputs(output: Path, index: int, sources: dict[str, Path]) -> list[dict[str, Any]]:
    rows = []
    for name, source in sources.items():
        retained = output / "outputs" / str(index) / name
        retained.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, retained)
        rows.append(
            {
                "file": retained.relative_to(output).as_posix(),
                "source_name": name,
                "sha256": file_digest(retained),
                "bytes": retained.stat().st_size,
            }
        )
    if not rows:
        raise ValueError("job completed without new output files")
    return rows


def changed_outputs(root: Path, before: dict[str, tuple[int, int]]) -> dict[str, Path]:
    after = output_snapshot(root)
    return {name: root / name for name, stat in after.items() if before.get(name) != stat}


def published_outputs(history: dict[str, Any], mounts: dict[str, Any]) -> dict[str, Path]:
    """Files a managed engine published for one job, by their mount-relative names."""
    roots = {row["id"]: Path(row["path"]) for row in mounts["mounts"]}
    sources = {}
    for artifact in history.get("artifacts", ()):
        kind, mount, *parts = PurePosixPath(artifact["virtualPath"]).parts
        if kind != "mounts" or mount not in roots or not parts or ".." in parts:
            raise ValueError("published output is outside the known mounts")
        source = roots[mount].joinpath(*parts)
        if source.is_symlink() or source.stat().st_size != artifact["size"]:
            raise ValueError("published output differs from its history entry")
        sources["/".join((mount, *parts))] = source
    return sources


def dinkster_execution_receipt(accepted: dict[str, Any], commit: str) -> dict[str, str]:
    receipt = {
        "runId": accepted.get("runId"),
        "extensionSnapshotDigest": accepted.get("extensionSnapshotDigest"),
        "dinksterGitHead": commit,
    }
    if not all(isinstance(value, str) and value for value in receipt.values()):
        raise ValueError("Dinkster acceptance is missing execution provenance")
    return receipt


def job_outstanding(report: dict[str, Any]) -> bool:
    """Whether a submitted job has not ended, so its workers may still allocate."""
    return any("start_epoch_ns" in row and "end_epoch_ns" not in row for row in report["runs"])


def run_jobs(
    args: argparse.Namespace,
    report: dict[str, Any],
    server: OwnedServer,
    base: str,
    sampler: MemorySampler,
    observer: ObserverInstallation | None,
    mounts: dict[str, Any] | None,
) -> None:
    workload = report["workload"]
    steps = workload.get("step_progress")
    for index, seed in enumerate(workload["seeds"]):
        sampler.admit()
        graph = job_workflow(workload, index)
        body = (
            native_job_request(workload, index)
            if args.system == "dinkster"
            else {"prompt": graph, "client_id": "workflow-benchmark"}
        )
        prefix = str(index)
        row: dict[str, Any] = {
            "seed": seed,
            "phase": "cold" if index == 0 else "warm",
            "completed": False,
            "submitted_sha256": json_digest(graph),
            "submitted_file": prefix + "-submitted.json",
            "accepted_file": prefix + "-accepted.json",
            "history_file": prefix + "-history.json",
        }
        if args.system == "dinkster":
            row["native_request_sha256"] = json_digest(body)
        report["runs"].append(row)
        save(args.output / row["submitted_file"], body)
        endpoint = "/prompt" if args.system == "comfyui" else "/api/jobs"
        before = output_snapshot(args.output / "images") if mounts is None else None
        server.assert_listener(args.port)
        row["start_epoch_ns"] = time.time_ns()
        start = time.monotonic()
        row["start_monotonic_seconds"] = start
        nonce = (
            observer.begin(report["device"], require_existing=index > 0)
            if observer
            else secrets.token_hex(24)
        )
        row["allocator_window_nonce"] = nonce
        reset: dict[str, Any] | None = None
        if args.allocator_windows and args.system == "comfyui":
            reset = request(
                base,
                "/dinkster_benchmark/reset",
                {"nonce": nonce, "device": report["device"]},
            )
            assert reset is not None
            if (
                reset.get("event") != "reset_ack"
                or reset.get("nonce") != nonce
                or reset.get("device") != report["device"]
                or reset.get("physical_device_uuid") != report["device"].get("uuid")
                or not reset.get("process_instance")
            ):
                raise RuntimeError("ComfyUI did not acknowledge the allocator reset window")
        save(args.output / "report.json", report)
        accepted = request(base, endpoint, body, timeout=min(30, args.job_timeout))
        save(args.output / row["accepted_file"], accepted)
        identity = accepted["prompt_id" if args.system == "comfyui" else "jobRef"]
        if not isinstance(identity, str) or not identity:
            raise ValueError("server returned no job identity")
        row["job_id"] = identity
        if args.system == "dinkster":
            row["execution_receipt"] = dinkster_execution_receipt(
                accepted, report["sources"]["dinkster"]["commit"]
            )
        route = (
            "/history/" if args.system == "comfyui" else "/api/jobs/by-ref/"
        ) + urllib.parse.quote(identity, safe="")
        journal = (
            JournalReader(base, identity, args.output / (prefix + "-journal.json"))
            if args.system == "dinkster"
            else None
        )
        deadline = start + args.job_timeout
        while time.monotonic() < deadline:
            sampler.check()
            if server.exit_code() is not None:
                raise RuntimeError("server exited while a job was outstanding")
            response = request(base, route, timeout=min(10, max(0.01, deadline - time.monotonic())))
            received = time.monotonic()
            sampler.check()
            history = response.get(identity) if args.system == "comfyui" else response
            if history:
                save(args.output / row["history_file"], history)
                if args.system == "comfyui":
                    done, success = comfyui_history_status(history, identity, graph)
                else:
                    if history.get("jobRef") != identity:
                        raise ValueError("history belongs to another job")
                    done = history.get("state") in ("completed", "failed", "cancelled")
                    success = history.get("state") == "completed"
                if done:
                    row["client_wall_seconds"] = received - start
                    row["end_monotonic_seconds"] = received
                    row["end_epoch_ns"] = time.time_ns()
                    if not success:
                        raise RuntimeError("job failed; inspect retained history and server.log")
                    if mounts is None:
                        assert before is not None
                        sources = changed_outputs(args.output / "images", before)
                    else:
                        sources = published_outputs(history, mounts)
                    row["outputs"] = retain_outputs(args.output, index, sources)
                    if journal is not None:
                        if index == 0 and "cached" in history.get("nodeStates", {}).values():
                            raise RuntimeError(
                                "cold job reused results of an earlier run; "
                                "the first job of a report must execute every node"
                            )
                        row["journal_file"] = journal.destination.name
                        journal.finish(history.get("scope"))
                    if steps is not None:
                        node = step_node(workload, args.system)
                        if journal is not None:
                            ticks = dinkster_step_ticks(journal.records, node, steps["total"])
                        else:
                            row["step_events_file"] = prefix + "-step-events.json"
                            events = [
                                event
                                for event in request(base, "/dinkster_benchmark/state")["events"]
                                if event.get("prompt_id") == identity
                            ]
                            save(args.output / row["step_events_file"], events)
                            ticks = comfyui_step_ticks(events, identity, node, steps["total"])
                        row["steps"] = step_summary(node, steps["total"], ticks)
                    if args.allocator_windows:
                        if args.system == "dinkster":
                            assert observer is not None
                            reset_instances = {
                                str(record["process_instance"])
                                for record in observer.records()
                                if record.get("event") == "reset_ack"
                                and record.get("nonce") == nonce
                            }
                            if not reset_instances:
                                raise RuntimeError(
                                    "terminal job has no nonce-bound worker reset acknowledgements"
                                )
                            observer.command(
                                "read",
                                nonce=nonce,
                                device=report["device"],
                                expected_instances=reset_instances,
                                job_ref=identity,
                                attempt=accepted.get("attemptId"),
                            )
                            all_cached = bool(history.get("nodeStates")) and all(
                                state == "cached" for state in history["nodeStates"].values()
                            )
                            row["all_cached"] = all_cached
                            window = validate_window(
                                observer.records(),
                                nonce=nonce,
                                job_ref=identity,
                                attempt=accepted.get("attemptId"),
                                device=report["device"],
                                all_cached=all_cached,
                                source_sha256=observer.source_sha256,
                            )
                        else:
                            attempt = accepted.get("number")
                            if type(attempt) not in (int, float) or history["prompt"][0] != attempt:
                                raise RuntimeError(
                                    "ComfyUI queue attempt evidence is missing or mismatched"
                                )
                            memory = request(
                                base,
                                "/dinkster_benchmark/memory?"
                                + urllib.parse.urlencode({"nonce": nonce, "job_ref": identity}),
                            )
                            window = {
                                "nonce": nonce,
                                "job_ref": identity,
                                "attempt": attempt,
                                "status": (
                                    "acknowledged"
                                    if memory.get("event") == "read_ack"
                                    and memory.get("nonce") == nonce
                                    and memory.get("job_ref") == identity
                                    and memory.get("attempt") == attempt
                                    and reset is not None
                                    and memory.get("process_instance")
                                    == reset.get("process_instance")
                                    else "invalid"
                                ),
                                "raw_records": [reset, memory],
                                "peak_allocated_bytes": memory.get("peak_allocated_bytes"),
                                "peak_reserved_bytes": memory.get("peak_reserved_bytes"),
                                "problems": [],
                            }
                            if (
                                memory.get("device") != report["device"]
                                or memory.get("physical_device_uuid")
                                != report["device"].get("uuid")
                                or not memory.get("logical_device")
                            ):
                                window["status"] = "invalid"
                                window["problems"].append(
                                    "ComfyUI allocator acknowledgement has the wrong device mapping"
                                )
                        row["allocator_file"] = prefix + "-allocator.json"
                        save(args.output / row["allocator_file"], window)
                        row["allocator"] = window
                        if window["status"] == "invalid" or window["problems"]:
                            raise RuntimeError("allocator window evidence is invalid")
                    row["completed"] = True
                    save(args.output / "report.json", report)
                    break
            if journal is not None and steps is not None:
                # Live step ticks are gone once the run ends; read them between polls.
                journal.page(accepted.get("scope"))
            time.sleep(args.poll_interval)
        else:
            raise TimeoutError("job completion deadline exceeded")


def parse_arguments(system: str, argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "workflow",
        "workflow-provenance",
        "artifacts",
        "repo",
        "reference-root",
        "output",
    ):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument(
        "--server-python", type=Path, help="server interpreter; required without --installation"
    )
    parser.set_defaults(installation=None, supervisor_python=None, isolated_root=None)
    if system == "dinkster":
        parser.add_argument(
            "--native-jobs",
            type=Path,
            required=True,
            help="per-job native job requests: a frontend compiler export, or hand-built "
            "requests that state their origin",
        )
        parser.add_argument(
            "--installation",
            type=Path,
            help="managed installation root to start and stop through its supervisor; "
            "its mounts are used as registered and nothing is staged",
        )
        parser.add_argument(
            "--supervisor-python",
            type=Path,
            help="interpreter that imports dinkster_supervisor; required with --installation",
        )
        parser.add_argument(
            "--isolated-root",
            type=Path,
            help="directory that must hold the installation, the home directories and "
            "every writable mount; required with --installation",
        )
    parser.add_argument(
        "--reference-commit", required=True, help="exact full reference revision actually run"
    )
    parser.add_argument(
        "--family", help="diagnostic hint only; workflow and detected plans are authoritative"
    )
    parser.add_argument(
        "--seed-input", action="append", required=True, help="literal NODE_ID.INPUT to vary"
    )
    parser.add_argument("--seed", type=int, default=1064)
    parser.add_argument(
        "--changed-text",
        type=Path,
        help="JSON list with one {NODE_ID.INPUT: text} object per warm run; "
        "without it warm runs change only the seed",
    )
    parser.add_argument(
        "--warm-runs",
        type=int,
        default=5,
        help="warm runs after the initial cold run; zero records a one-shot smoke",
    )
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--startup-timeout", type=float, default=300)
    parser.add_argument("--job-timeout", type=float, default=1800)
    parser.add_argument("--poll-interval", type=float, default=0.1)
    device = parser.add_mutually_exclusive_group(required=True)
    device.add_argument("--cpu", action="store_true")
    device.add_argument("--gpu-uuid")
    parser.add_argument(
        "--sampled-memory-only",
        action="store_true",
        help="with --gpu-uuid, sample device memory without allocator windows on either system",
    )
    parser.add_argument(
        "--step-progress",
        metavar="NODE_ID=TOTAL",
        help="time steps from this node's progress ticks that count to TOTAL",
    )
    parser.add_argument(
        "--ram-qualified-rolling-limit",
        action="store_true",
        help="diagnostic: stop on pages written out by whether RAM was short, and "
        "below an available-RAM floor; the report does not validate",
    )
    parser.add_argument("--offline-check", action="store_true")
    args = parser.parse_args(argv)
    args.system = system
    managed = (args.installation, args.supervisor_python, args.isolated_root)
    if any(managed) and not all(managed):
        parser.error("--installation, --supervisor-python and --isolated-root go together")
    if (args.server_python is None) == (args.installation is None):
        parser.error("give exactly one of --server-python and --installation")
    if args.sampled_memory_only and not args.gpu_uuid:
        parser.error("--sampled-memory-only needs --gpu-uuid")
    if args.installation is not None and args.gpu_uuid and not args.sampled_memory_only:
        parser.error(
            "a managed installation takes no allocator observer; add --sampled-memory-only"
        )
    args.allocator_windows = bool(args.gpu_uuid) and not args.sampled_memory_only
    if args.step_progress is not None:
        node, _, total = args.step_progress.rpartition("=")
        if not node or not total.isdecimal() or int(total) < 2:
            parser.error("--step-progress must be NODE_ID=TOTAL with a total above one")
        args.step_progress = {"node": node, "total": int(total)}
    if len(args.reference_commit) != 40 or any(
        c not in "0123456789abcdef" for c in args.reference_commit
    ):
        parser.error("--reference-commit must be a full hexadecimal revision")
    if not 1 <= args.port <= 65535 or args.warm_runs < 0:
        parser.error("port must be valid and warm runs must be nonnegative")
    for name in ("startup_timeout", "job_timeout", "poll_interval"):
        value = getattr(args, name)
        if not math.isfinite(value) or value <= 0:
            parser.error(f"{name} must be finite and positive")
    for name in (
        "workflow",
        "workflow_provenance",
        "artifacts",
        "repo",
        "server_python",
        "reference_root",
        "output",
        "changed_text",
        "installation",
        "supervisor_python",
        "isolated_root",
    ):
        # Preserve a venv interpreter symlink; resolving it would select the base environment.
        if getattr(args, name) is not None:
            setattr(args, name, getattr(args, name).absolute())
    return args


def main(system: str, argv: Sequence[str] | None = None) -> int:
    args = parse_arguments(system, argv)
    args.output.mkdir(parents=True, exist_ok=False)
    report: dict[str, Any] = {
        "report_kind": REPORT_KIND,
        "report_version": 1 if args.cpu else 2 if args.allocator_windows else 3,
        "system": system,
        "all_ok": False,
        "cleanup_verified": False,
        "errors": [],
        "runs": [],
        "family_hint": args.family,
        "machine": {"hostname": socket.gethostname(), "platform": platform.platform()},
        "poll_interval_seconds": args.poll_interval,
        "offline_check": args.offline_check,
    }
    server = sampler = observer = log = None
    log_offset = 0
    managed = args.installation is not None
    try:
        if managed:
            report["isolation"] = isolation(args)
        report["sources"] = {
            "harness": source_identity(Path(__file__).resolve().parents[1]),
            "dinkster": source_identity(args.repo),
            "comfyui": source_identity(args.reference_root, args.reference_commit),
        }
        if (args.reference_root / "extra_model_paths.yaml").exists():
            raise ValueError(
                "reference has implicit model paths; use an isolated reference checkout"
            )
        api_bytes = args.workflow.read_bytes()
        graph = json.loads(api_bytes)
        if (
            not isinstance(graph, dict)
            or not graph
            or any(
                not isinstance(node, dict)
                or not isinstance(node.get("class_type"), str)
                or not isinstance(node.get("inputs"), dict)
                for node in graph.values()
            )
        ):
            raise ValueError("workflow must be a nonempty exported API graph")
        provenance = json.loads(args.workflow_provenance.read_text())
        if provenance.get("api_sha256") != hashlib.sha256(api_bytes).hexdigest():
            raise ValueError("workflow export digest differs from provenance")
        seeds = list(range(args.seed, args.seed + args.warm_runs + 1))
        for seed in seeds:
            seeded_workflow(graph, args.seed_input, seed)
        report["workload"] = {
            "graph": graph,
            "graph_sha256": json_digest(graph),
            "api_sha256": hashlib.sha256(api_bytes).hexdigest(),
            "provenance": provenance,
            "seed_inputs": args.seed_input,
            "seeds": seeds,
        }
        if args.changed_text is not None:
            report["workload"]["changed_text"] = json.loads(args.changed_text.read_text())
        if args.step_progress is not None:
            report["workload"]["step_progress"] = args.step_progress
        if managed:
            # A managed installation keeps its job history, so job names are new each report.
            report["workload"]["job_nonce"] = secrets.token_hex(8)
        if system == "dinkster":
            native_bytes = args.native_jobs.read_bytes()
            report["workload"]["native_jobs"] = json.loads(native_bytes)
            report["workload"]["native_jobs_sha256"] = hashlib.sha256(native_bytes).hexdigest()
            validate_workload(report["workload"])
            (args.output / "native-jobs.json").write_bytes(native_bytes)
        else:
            validate_workload(report["workload"])
        report["artifacts"], identities = authenticate_artifacts(args.artifacts)
        if managed:
            report["installation"] = installation_identity(
                args.installation, report["sources"]["dinkster"]
            )
            args.server_python = Path(report["installation"]["python"])
            gpu = ("--gpu", args.gpu_uuid) if args.gpu_uuid else ()
            command = supervisor_command(args, "start", *gpu)
            report["copied_inputs"] = []
        else:
            command, report["copied_inputs"] = server_command(args, report["artifacts"], identities)
        report["command"] = command
        report["device"] = {"kind": "cpu"} if args.cpu else {"kind": "cuda", "uuid": args.gpu_uuid}
        save(args.output / "report.json", report)
        if args.offline_check:
            report["cleanup_verified"] = True
            report["preflight_ok"] = True
            return 0
        environment = {
            key: value
            for key, value in os.environ.items()
            if (not key.startswith("DINKSTER_") or (managed and key == "DINKSTER_HOME"))
            and key not in ("PYTHONPATH", "PYTHONHOME")
        }
        environment["PYTHONNOUSERSITE"] = "1"
        if not managed:
            # The supervisor assigns a managed engine its interpreter and devices.
            environment["DINKSTER_SERVING_PYTHON"] = str(args.server_python)
            environment["DINKSTER_ACCELERATOR"] = "cpu" if args.cpu else "cuda"
            environment["CUDA_VISIBLE_DEVICES"] = "-1" if args.cpu else args.gpu_uuid
        if args.allocator_windows and system == "dinkster":
            observer = ObserverInstallation.create(args.server_python, args.output)
            environment.update(observer.environment())
            report["allocator_observer"] = {
                "source_sha256": observer.source_sha256,
                "records_file": observer.records_path.name,
            }
        cwd = (
            args.installation
            if managed
            else args.repo
            if system == "dinkster"
            else args.reference_root
        )
        report["runtime"] = runtime_identity(
            args.server_python, cwd, environment, system, installed=managed
        )
        if args.gpu_uuid:
            with NvmlDevice(args.gpu_uuid) as device:
                report["device"] = device.identity()
        with socket.socket() as reservation:
            reservation.bind(("127.0.0.1", args.port))
        base = f"http://127.0.0.1:{args.port}"
        start = time.monotonic()
        if managed:
            log = managed_log(report["installation"])
            log_offset = log.stat().st_size if log.exists() else 0
            stop = functools.partial(
                run_supervisor,
                supervisor_command(args, "stop"),
                environment,
                args.output,
                "stop",
                120,
            )
            try:
                started = run_supervisor(
                    command, environment, args.output, "start", args.startup_timeout
                )
                if started.get("url") != base:
                    raise ValueError("installation listens elsewhere than --port")
                server = OwnedServer.attach(args.port, stop)
            except BaseException:
                with contextlib.suppress(Exception):
                    stop()
                raise
        else:
            server = OwnedServer(command, cwd, environment, args.output / "server.log")
        sampler = MemorySampler(
            server,
            args.output / "memory.jsonl",
            args.gpu_uuid,
            functools.partial(job_outstanding, report),
            ram_qualified=args.ram_qualified_rolling_limit,
        )
        sampler.start()
        mounts = wait_ready(args, server, base)
        report["startup_seconds"] = time.monotonic() - start
        if managed:
            assert mounts is not None
            require_isolated_mounts(mounts, args.isolated_root, report["artifacts"])
            check_jobs(report["workload"], base, start + args.startup_timeout)
            report["owned_processes"] = sorted(process.name() for process in server.members())
            status = request(base, "/supervisor/status")
            report["engine_process"] = server.name_engine(
                status["supervisor"]["pid"], status["engine"]["pid"]
            )
        if observer is not None:
            observer.wait_for_registration("local")
        run_jobs(args, report, server, base, sampler, observer, mounts if managed else None)
        if args.allocator_windows:
            windows = [row["allocator"] for row in report["runs"]]
            report["allocator_memory"] = {
                "allocator_peak_scope": ALLOCATOR_PEAK_SCOPE,
                "allocator_peak_bytes": max(
                    (
                        row["peak_allocated_bytes"]
                        for row in windows
                        if row["peak_allocated_bytes"] is not None
                    ),
                    default=None,
                ),
                "allocator_peak_reserved_bytes": max(
                    (
                        row["peak_reserved_bytes"]
                        for row in windows
                        if row["peak_reserved_bytes"] is not None
                    ),
                    default=None,
                ),
            }
            last = report["runs"][-1]
            if system == "comfyui":
                unloaded = request(
                    base,
                    "/dinkster_benchmark/unload",
                    {
                        "nonce": last["allocator_window_nonce"],
                        "job_ref": last["job_id"],
                    },
                    timeout=40,
                )
                if unloaded.get("event") != "unload_ack":
                    raise RuntimeError("ComfyUI did not acknowledge its full free path")
                read_record = last["allocator"]["raw_records"][-1]
                if (
                    unloaded.get("nonce") != last["allocator_window_nonce"]
                    or unloaded.get("job_ref") != last["job_id"]
                    or unloaded.get("process_instance") != read_record.get("process_instance")
                    or unloaded.get("device") != report["device"]
                ):
                    raise RuntimeError("ComfyUI unload acknowledgement changed window identity")
                report["allocator_memory"].update(
                    {
                        "unload_residual_bytes": unloaded["residual_allocated_bytes"],
                        "unload_residual_reserved_bytes": unloaded["residual_reserved_bytes"],
                        "unload_record": unloaded,
                    }
                )
            else:
                assert observer is not None
                request_id = secrets.token_hex(24)
                with paused_queue(base):
                    full_free = request(base, "/memory/free", {"requestId": request_id}, timeout=40)
                    report["allocator_full_free_file"] = "allocator-full-free.json"
                    save(
                        args.output / report["allocator_full_free_file"],
                        {"request": {"requestId": request_id}, "response": full_free},
                    )
                    workers = full_free.get("workers")
                    expected_instances = {
                        str(worker["workerInstance"])
                        for worker in workers
                        if isinstance(worker, dict)
                        and isinstance(worker.get("workerInstance"), str)
                    }
                    observer.command(
                        "residue",
                        nonce=last["allocator_window_nonce"],
                        device=report["device"],
                        expected_instances=expected_instances,
                    )
                    free_evidence = validate_free_response(
                        full_free,
                        observer.records(),
                        request_id=request_id,
                        nonce=last["allocator_window_nonce"],
                        device=report["device"],
                        windows=windows,
                        source_sha256=observer.source_sha256,
                    )
                    if free_evidence["problems"]:
                        raise RuntimeError("Dinkster full-free allocator evidence is invalid")
                    report["allocator_memory"].update(
                        {
                            "unload_residual_bytes": free_evidence["residual_allocated_bytes"],
                            "unload_residual_reserved_bytes": free_evidence[
                                "residual_reserved_bytes"
                            ],
                            "unload_record": free_evidence,
                        }
                    )
        warm_samples = [row["client_wall_seconds"] for row in report["runs"][1:]]
        report["warm_summary"] = summary(warm_samples) if warm_samples else None
        for name, root in (
            ("harness", Path(__file__).resolve().parents[1]),
            ("dinkster", args.repo),
            ("comfyui", args.reference_root),
        ):
            source_identity(root, report["sources"][name]["commit"])
        if managed and report["installation"] != installation_identity(
            args.installation, report["sources"]["dinkster"]
        ):
            raise ValueError("managed installation changed during execution")
    except (Exception, KeyboardInterrupt) as error:
        failure = f"{type(error).__name__}: {error}"
        if sampler is not None and sampler.guard.stopped is not None:
            # A guard stop halts the server, so what the caller met may be its effect.
            cause = "RuntimeError: memory pressure: " + sampler.guard.stopped["reason"]
            if cause != failure:
                report["errors"].append(cause)
        report["errors"].append(failure)
    finally:
        # Sampling outlasts the server, so the record shows the memory it gave back.
        try:
            if server is not None:
                begun = time.monotonic()
                shutdown: dict[str, Any] = {
                    "start_epoch_ns": time.time_ns(),
                    "job_outstanding": job_outstanding(report),
                }
                report["shutdown"] = shutdown
                try:
                    if shutdown["job_outstanding"]:
                        server.halt()
                finally:
                    shutdown.update(server.halted())
                    report["cleanup_verified"] = server.stop()
                    shutdown["seconds"] = time.monotonic() - begun
                report["server_exit_code"] = server.exit_code()
                if log is not None:
                    with (
                        log.open("rb") as stream,
                        (args.output / "server.log").open("xb") as retained,
                    ):
                        stream.seek(log_offset)
                        shutil.copyfileobj(stream, retained)
        except Exception as error:
            report["errors"].append(f"server cleanup: {type(error).__name__}: {error}")
        finally:
            try:
                if sampler is not None:
                    report["memory"] = sampler.stop()
                    report["memory"].update(report.get("allocator_memory", {}))
                    report["errors"].extend(report["memory"]["errors"])
                    if not report["memory"]["cleanup_verified"]:
                        report["errors"].append("memory sampler still running; retain GPU claim")
            finally:
                try:
                    if observer is not None:
                        observer.close()
                except Exception as error:
                    report["errors"].append(f"observer cleanup: {type(error).__name__}: {error}")
                finally:
                    save(args.output / "report.json", report)
    if not report["errors"] and report["cleanup_verified"]:
        # Reading the inputs again fills RAM the server would have to give up, so it
        # waits until the server is gone and the sampler has stopped; a sampler still
        # running is an error above. The report saved above fails until this passes.
        try:
            if authenticate_artifacts(args.artifacts)[0] != report["artifacts"]:
                raise ValueError("artifacts changed during execution")
        except (Exception, KeyboardInterrupt) as error:
            report["errors"].append(f"{type(error).__name__}: {error}")
    report["all_ok"] = not report["errors"] and report["cleanup_verified"]
    report["validation_errors"] = list(validate_workflow_report(report))
    if not report["validation_errors"]:
        report["validation_errors"] = list(validate_workflow_files(report, args.output))
    report["all_ok"] = report["all_ok"] and not report["validation_errors"]
    save(args.output / "report.json", report)
    print(f"workflow report: {args.output / 'report.json'}")
    return 0 if report["all_ok"] else 1


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in ("dinkster", "comfyui"):
        raise SystemExit("usage: python -m tools.workflow_benchmark dinkster|comfyui OPTIONS")
    raise SystemExit(main(sys.argv[1], sys.argv[2:]))
