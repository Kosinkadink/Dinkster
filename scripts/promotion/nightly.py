"""Resolve landed Nightly producers and verify their retained inventory without publishing."""

import argparse
import hashlib
import json
import re
import subprocess
import urllib.request
import zipfile
from email.parser import BytesParser
from pathlib import Path

from packaging.requirements import Requirement
from packaging.version import Version

from scripts import build_release as release
from scripts.promotion.stable import approved_request
from scripts.staging.engine import INPUTS, editor_pin
from scripts.staging.provenance import (
    COMPILER,
    FRONTEND,
    INFERENCE,
    NIGHTLY_REF,
    REF,
    RUNTIME,
    source_identity,
    verify,
)

REPOSITORY = "Kosinkadink/Dinkster"
FRONTEND_REPOSITORY = "Kosinkadink/Dinkster-Frontend"
NIGHTLY_ROOT = "https://nightly.dinkster.org/dev/v1"
BRANCH = REF.removeprefix("refs/heads/")


def api(endpoint: str):
    return json.loads(subprocess.check_output(["gh", "api", endpoint]))


def validate_source(source: Path, commit: str) -> None:
    """Require the exact clean checkout already fetched from the landed branch."""
    if not re.fullmatch("[a-f0-9]{40}", commit):
        raise ValueError("Nightly requires a full source commit")
    origin = subprocess.check_output(
        ["git", "remote", "get-url", "origin"], cwd=source, text=True
    ).strip()
    if (
        origin.removesuffix(".git")
        not in (f"https://github.com/{REPOSITORY}", f"git@github.com:{REPOSITORY}")
        or release.git_head(source) != commit
    ):
        raise ValueError("Nightly source checkout identity differs")
    subprocess.run(["git", "diff", "--exit-code", "HEAD", "--"], cwd=source, check=True)
    subprocess.run(
        ["git", "merge-base", "--is-ancestor", commit, f"origin/{BRANCH}"],
        cwd=source,
        check=True,
    )


def workflow_run(workflow_commit: str, run: int, attempt: int) -> None:
    if not re.fullmatch("[a-f0-9]{40}", workflow_commit) or min(run, attempt) < 1:
        raise ValueError("invalid Nightly workflow identity")
    row = api(f"repos/{REPOSITORY}/actions/runs/{run}/attempts/{attempt}")
    if (
        row["id"],
        row["run_attempt"],
        row["head_sha"],
        row["head_branch"],
        row["event"],
        row["path"],
    ) != (
        run,
        attempt,
        workflow_commit,
        NIGHTLY_REF.removeprefix("refs/heads/"),
        "workflow_dispatch",
        ".github/workflows/nightly.yml",
    ):
        raise ValueError("expected the exact protected Nightly workflow invocation")


def build_proof(path: Path, role: str, expected: dict, repository: str) -> list:
    endpoint = f"repos/{repository}/attestations/sha256:{release.sha256(path)}?per_page=100"
    pages = json.loads(subprocess.check_output(["gh", "api", "--paginate", "--slurp", endpoint]))
    result = [row["bundle"] for page in pages for row in page["attestations"]]
    verify(path, role, expected, json.dumps(result).encode())
    return result


def frontend(
    role: str, output: Path, head: str, *, runtime: str | None = None, engine_api: int | None = None
) -> tuple[dict, dict | None]:
    """Choose the newest successful, attested compatible run on the landed branch."""
    endpoint = (
        f"repos/{FRONTEND_REPOSITORY}/actions/workflows/stage-{role}.yml/runs"
        f"?branch={BRANCH}&event=push&status=success&per_page=100"
    )
    pages = json.loads(subprocess.check_output(["gh", "api", "--paginate", "--slurp", endpoint]))
    runs = sorted(
        (r for page in pages for r in page["workflow_runs"]), key=lambda r: r["id"], reverse=True
    )
    failures = []
    for row in runs:
        try:
            run, attempt, commit = row["id"], row["run_attempt"], row["head_sha"]
            if (
                row["head_repository"]["full_name"],
                row["head_branch"],
                row["event"],
                row["path"],
                row["conclusion"],
            ) != (
                FRONTEND_REPOSITORY,
                BRANCH,
                "push",
                f".github/workflows/stage-{role}.yml",
                "success",
            ):
                raise ValueError("unexpected frontend run")
            comparison = api(f"repos/{FRONTEND_REPOSITORY}/compare/{commit}...{head}")
            if comparison["merge_base_commit"]["sha"] != commit:
                raise ValueError("frontend source has not landed")
            destination = output / f"{role}-{run}-{attempt}"
            destination.mkdir()
            subprocess.run(
                [
                    "gh",
                    "run",
                    "download",
                    str(run),
                    "-R",
                    FRONTEND_REPOSITORY,
                    "--pattern",
                    "editor" if role == "editor" else "runtime-*",
                    "--dir",
                    str(destination),
                ],
                check=True,
            )
            wheels = sorted(destination.rglob("*.whl"))
            names = [release.wheel_metadata(p) for p in wheels]
            if not names or len({version for _, version in names}) != 1:
                raise ValueError("inconsistent frontend wheel versions")
            version = names[0][1]
            expected_names = {FRONTEND, COMPILER} if role == "editor" else {RUNTIME}
            if {name for name, _ in names} != expected_names:
                raise ValueError("unexpected frontend wheel set")
            if role == "runtime" and (runtime != version or len(wheels) != 3):
                raise ValueError("runtime does not match compiler pin")
            if role == "runtime":
                from scripts.staging.assemble import PLATFORMS

                if {p.name for p in wheels} != {
                    f"dinkster_workflow_runtime-{version}-py3-none-{tag}.whl" for tag in PLATFORMS
                }:
                    raise ValueError("incomplete runtime platform set")
            if role == "editor" and len(wheels) != 2:
                raise ValueError("expected paired editor and compiler")
            expected = dict(commit=commit, run=run, attempt=attempt, version=version, ref=REF)
            selected_runtime = None
            proofs = []
            for wheel in wheels:
                proofs.extend(build_proof(wheel, role, expected, FRONTEND_REPOSITORY))
            (destination / f"{role}.json").write_bytes(json.dumps(proofs).encode())
            if role == "editor":
                [editor] = destination.rglob("dinkster_frontend-*.whl")
                # Download with a single artifact places the wheel in destination.
                (editor.parent / "editor.json").write_bytes(json.dumps(proofs).encode())
                pin = editor_pin(editor, expected)
                if (
                    engine_api is None
                    or not pin["engineApi"]["min"] <= engine_api <= pin["engineApi"]["max"]
                ):
                    raise ValueError("editor is incompatible with engine schema")
                [compiler] = destination.rglob("dinkster_workflow-*.whl")
                with zipfile.ZipFile(compiler) as archive:
                    [info] = [p for p in archive.namelist() if p.endswith(".dist-info/METADATA")]
                    requirements = [
                        Requirement(r)
                        for r in BytesParser()
                        .parsebytes(archive.read(info))
                        .get_all("Requires-Dist", [])
                    ]
                [runtime_pin] = [
                    str(r.specifier).removeprefix("==")
                    for r in requirements
                    if r.name == RUNTIME and str(r.specifier).startswith("==") and not r.marker
                ]
                selected_runtime, _ = frontend("runtime", destination, head, runtime=runtime_pin)
                wheels.extend(destination.glob("dinkster_workflow_runtime-*.whl"))
                (output / "runtime.json").write_bytes((destination / "runtime.json").read_bytes())
            for wheel in wheels:
                (output / wheel.name).write_bytes(wheel.read_bytes())
            (output / f"{role}.json").write_bytes(json.dumps(proofs).encode())
            return expected, selected_runtime
        except Exception as error:
            failures.append(f"{row['id']}: {error}")
    raise ValueError(f"no valid matching landed {role} build: " + "; ".join(failures))


def inference(source: Path, output: Path) -> dict:
    from tools.verify_pinned_inference import pinned_requirement

    _, version = pinned_requirement(source)
    expected = json.loads((source / "scripts/staging/inputs.json").read_bytes())["inference"]
    if (
        expected != INPUTS["inference"]
        or expected["version"] != version
        or expected.get("publisher") != "pypi"
    ):
        raise ValueError("Nightly requires the existing reviewed inference publisher pin")
    with urllib.request.urlopen(
        f"https://pypi.org/pypi/{INFERENCE}/{version}/json", timeout=60
    ) as response:
        metadata = json.load(response)
    [wheel] = [
        r
        for r in metadata["urls"]
        if r["filename"] == f"dinkster_inference-{version}-py3-none-any.whl"
    ]
    if not wheel["url"].startswith("https://files.pythonhosted.org/"):
        raise ValueError("unexpected inference wheel origin")
    with urllib.request.urlopen(wheel["url"], timeout=60) as response:
        payload = response.read()
    if hashlib.sha256(payload).hexdigest() != wheel["digests"]["sha256"]:
        raise ValueError("inference wheel digest differs")
    path = output / wheel["filename"]
    path.write_bytes(payload)
    endpoint = f"https://pypi.org/integrity/{INFERENCE}/{version}/{path.name}/provenance"
    with urllib.request.urlopen(endpoint, timeout=60) as response:
        proof = response.read()
    verify(path, "inference", expected, proof)
    (output / "inference.json").write_bytes(proof)
    return expected


def versions(source: Path, run: int) -> tuple[str, str]:
    """Advance past Stable stamps even when the checkout still names older versions."""
    projects = release.workspace_projects(source)
    engine = Version(release.project_metadata(projects["dinkster"])[1])
    tools = Version(release.project_metadata(projects["dinkster-supervisor"])[1])
    rows = subprocess.check_output(
        [
            "git",
            "for-each-ref",
            "--merged=HEAD",
            "--format=%(refname:short) %(*objectname) %(subject)",
            "refs/tags/v*",
        ],
        cwd=source,
        text=True,
    )
    for line in rows.splitlines():
        tag, commit, subject = line.split(" ", 2)
        if not re.fullmatch(r"v\d+\.\d+\.\d+", tag) or "dinkster.stable-request/1" not in subject:
            continue
        row = approved_request(json.loads(subject))["engine"]
        if row["commit"] != commit or tag != "v" + row["version"]:
            raise ValueError("inconsistent Stable release annotation")
        engine = max(engine, Version(row["version"]))
        tools = max(tools, Version(row["supervisorVersion"]))

    def stamp(base: Version) -> str:
        return f"{base.major}.{base.minor}.{base.micro + 1}.dev{run}"

    return stamp(engine), stamp(tools)


def resolve(source: Path, output: Path, workflow_commit: str, run: int, attempt: int) -> dict:
    commit = release.git_head(source)
    validate_source(source, commit)
    workflow_run(workflow_commit, run, attempt)
    output.mkdir()
    version, supervisor = versions(source, run)
    engine = dict(
        commit=commit,
        run=run,
        attempt=attempt,
        workflow_commit=workflow_commit,
        version=version,
        supervisor=supervisor,
    )
    head = api(f"repos/{FRONTEND_REPOSITORY}/branches/{BRANCH}")["commit"]["sha"]
    schema = (source / "packages/dinkster-schema/src/dinkster_schema/wire.py").read_text()
    [schema_api] = re.findall(r"(?m)^SCHEMA_WIRE_VERSION = ([0-9]+)$", schema)
    editor, runtime = frontend("editor", output, head, engine_api=int(schema_api))
    producers = dict(
        engine=engine,
        editor=editor,
        runtime=runtime,
        inference=inference(source, output),
    )
    (output / "producers.json").write_bytes(source_identity(producers))
    (output / "engine-producer.json").write_bytes(source_identity(engine))
    return producers


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    selection = commands.add_parser("resolve")
    selection.add_argument("source", type=Path)
    selection.add_argument("output", type=Path)
    selection.add_argument("--workflow-commit", required=True)
    selection.add_argument("--run", type=int, required=True)
    selection.add_argument("--attempt", type=int, required=True)
    check = commands.add_parser("verify")
    check.add_argument("cache", type=Path)
    check.add_argument("--source", type=Path, required=True)
    check.add_argument("--workflow-commit", required=True)
    check.add_argument("--run", type=int, required=True)
    check.add_argument("--attempt", type=int, required=True)
    proof = commands.add_parser("proof")
    proof.add_argument("artifacts", type=Path, nargs="+")
    proof.add_argument("--engine", type=Path, required=True)
    proof.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "resolve":
        resolve(
            args.source.resolve(),
            args.output.resolve(),
            args.workflow_commit,
            args.run,
            args.attempt,
        )
    elif args.command == "proof":
        engine = json.loads(args.engine.read_bytes())
        bundles = []
        for path in args.artifacts:
            bundles.extend(build_proof(path, "engine", engine, REPOSITORY))
        args.output.write_bytes(json.dumps(bundles).encode())
    else:
        from scripts.staging.inventory import inventory

        engine = json.loads((args.cache / "selection.json").read_bytes())["producers"]["engine"]
        if (engine["workflow_commit"], engine["run"], engine["attempt"]) != (
            args.workflow_commit,
            args.run,
            args.attempt,
        ):
            raise ValueError("inventory differs from the expected Nightly invocation")
        plan = inventory(
            args.source.resolve(), selection=args.cache / "selection.json", nightly=True
        )
        print(hashlib.sha256(source_identity(plan)).hexdigest())


if __name__ == "__main__":
    main()
