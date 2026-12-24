"""Nightly selection and proof replay at the GitHub, signing and build boundaries."""

import copy
import hashlib
import json
import subprocess
import zipfile
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
from cryptography import x509
from cryptography.hazmat.primitives.asymmetric import ed25519
from cryptography.x509.oid import NameOID, ObjectIdentifier
from dinkster_supervisor.security.signatures import canonical

try:
    VerificationError = pytest.importorskip("sigstore.errors").VerificationError

    from scripts.promotion import nightly
    from scripts.staging import assemble, engine, inventory, provenance
except ModuleNotFoundError as error:
    if error.name not in {"sigstore", "pypi_attestations"}:
        raise
    pytest.skip(
        "Nightly verification requires the publisher tooling dependencies", allow_module_level=True
    )

ENGINE = dict(
    commit="a" * 40,
    workflow_commit="b" * 40,
    run=901,
    attempt=2,
    version="0.0.24.dev901",
    supervisor="0.0.19.dev901",
)


def certificate(role, expected, **changes):
    repo = "Dinkster" if role == "engine" else "Dinkster-Frontend"
    source = f"https://github.com/Kosinkadink/{repo}"
    ref = expected.get("ref", provenance.REF)
    workflow = f"stage-{role}"
    commit = expected["commit"]
    trigger = "push"
    if role == "editor" and "ref" not in expected:
        ref = "refs/tags/node-declaration-preview-" + expected["version"]
    if role == "engine":
        ref = "refs/tags/engine-node-declaration-artifacts-" + commit
        if "workflow_commit" in expected:
            workflow, ref, trigger = "nightly", provenance.NIGHTLY_REF, "workflow_dispatch"
            commit = expected["workflow_commit"]
    fields = {
        "san": f"{source}/.github/workflows/{workflow}.yml@{ref}",
        "1": "https://token.actions.githubusercontent.com",
        "10": commit,
        "11": "github-hosted",
        "12": source,
        "13": commit,
        "14": ref,
        "20": trigger,
        "21": f"{source}/actions/runs/{expected['run']}/attempts/{expected['attempt']}",
    }
    fields.update(changes)
    key = ed25519.Ed25519PrivateKey.generate()
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "Local fixture")])
    builder = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(1)
        .not_valid_before(datetime.now(UTC) - timedelta(days=1))
        .not_valid_after(datetime.now(UTC) + timedelta(days=1))
        .add_extension(
            x509.SubjectAlternativeName([x509.UniformResourceIdentifier(fields.pop("san"))]),
            critical=False,
        )
    )
    for suffix, value in fields.items():
        encoded = value.encode()
        if suffix != "1":
            assert len(encoded) < 128
            encoded = b"\x0c" + bytes([len(encoded)]) + encoded
        builder = builder.add_extension(
            x509.UnrecognizedExtension(ObjectIdentifier("1.3.6.1.4.1.57264.1." + suffix), encoded),
            critical=False,
        )
    return builder.sign(key, None)


def proof(paths, role, expected) -> dict:
    subjects: list[dict] = [
        dict(name=p.name, digest={"sha256": engine.release.sha256(p)}) for p in paths
    ]
    if role == "engine" and "workflow_commit" in expected:
        subjects.append(
            dict(
                name=provenance.NIGHTLY_SOURCE,
                digest={"sha256": hashlib.sha256(provenance.source_identity(expected)).hexdigest()},
            )
        )
    return dict(
        role=role,
        expected=expected,
        changes={},
        statement={
            "_type": "https://in-toto.io/Statement/v1",
            "subject": subjects,
            "predicateType": "https://slsa.dev/provenance/v1",
            "predicate": {
                "buildDefinition": {"buildType": "https://actions.github.io/buildtypes/workflow/v1"}
            },
        },
    )


@pytest.fixture
def local_signing(monkeypatch):
    # Only the external signature/relog boundary is doubled. The real Sigstore
    # certificate policies and our statement/subject validation run unchanged.
    def verify_dsse(bundle, identity):
        identity.verify(certificate(bundle["role"], bundle["expected"], **bundle["changes"]))
        return "application/vnd.in-toto+json", json.dumps(bundle["statement"]).encode()

    monkeypatch.setattr(provenance.Bundle, "from_json", lambda data: json.loads(data))
    monkeypatch.setattr(
        provenance.Verifier, "production", lambda **kwargs: SimpleNamespace(verify_dsse=verify_dsse)
    )


def wheel(directory, name, version, *, tag="any", requires=(), files=None):
    path = directory / f"{name.replace('-', '_')}-{version}-py3-none-{tag}.whl"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(
            f"{name.replace('-', '_')}-{version}.dist-info/METADATA",
            f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n"
            + "".join(f"Requires-Dist: {r}\n" for r in requires),
        )
        for key, value in (files or {}).items():
            archive.writestr(key, value)
    return path


def test_nightly_proof_requires_exact_identity_and_source(tmp_path, local_signing):
    path = tmp_path / "tools-manifest.json"
    path.write_bytes(b"native tools")
    bundle = proof([path], "engine", ENGINE)
    provenance.verify(path, "engine", ENGINE, canonical(bundle))
    for field, value in {
        "san": "https://github.com/Kosinkadink/Dinkster/.github/workflows/other.yml@"
        + provenance.NIGHTLY_REF,
        "1": "https://other.example",
        "10": "c" * 40,
        "11": "self-hosted",
        "12": "https://github.com/Other/Dinkster",
        "13": ENGINE["commit"],
        "14": provenance.REF,
        "20": "schedule",
        "21": "https://github.com/Kosinkadink/Dinkster/actions/runs/901/attempts/1",
    }.items():
        wrong = copy.deepcopy(bundle)
        wrong["changes"][field] = value
        with pytest.raises(VerificationError):
            provenance.verify(path, "engine", ENGINE, canonical(wrong))
    for expected in (dict(ENGINE, commit="d" * 40), dict(ENGINE, attempt=3)):
        with pytest.raises((ValueError, VerificationError)):
            provenance.verify(path, "engine", expected, canonical(bundle))
    for subjects in (bundle["statement"]["subject"][:1], []):
        wrong = copy.deepcopy(bundle)
        wrong["statement"]["subject"] = subjects
        with pytest.raises(ValueError):
            provenance.verify(path, "engine", ENGINE, canonical(wrong))
    path.write_bytes(b"different tools")
    with pytest.raises(ValueError):
        provenance.verify(path, "engine", ENGINE, canonical(bundle))
    legacy = {k: v for k, v in ENGINE.items() if k != "workflow_commit"}
    provenance.verify(path, "engine", legacy, canonical(proof([path], "engine", legacy)))


def test_dispatch_requires_the_exact_protected_workflow_invocation(monkeypatch):
    row = dict(
        id=901,
        run_attempt=2,
        head_sha="b" * 40,
        head_branch="release/nightly",
        event="workflow_dispatch",
        path=".github/workflows/nightly.yml",
        conclusion=None,
    )
    monkeypatch.setattr(nightly, "api", lambda endpoint: row)
    nightly.workflow_run("b" * 40, 901, 2)
    for field, value in {
        "id": 900,
        "run_attempt": 1,
        "head_sha": "a" * 40,
        "head_branch": "feature/node-declaration",
        "event": "schedule",
        "path": ".github/workflows/stage-engine.yml",
    }.items():
        original = row[field]
        row[field] = value
        with pytest.raises(ValueError, match="exact protected Nightly"):
            nightly.workflow_run("b" * 40, 901, 2)
        row[field] = original


def test_next_pair_advances_past_disposable_stable_stamps(tmp_path, monkeypatch):
    for directory, name, version in (
        (tmp_path, "dinkster", "0.0.9"),
        (tmp_path / "packages/dinkster-supervisor", "dinkster-supervisor", "0.0.5"),
    ):
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "pyproject.toml").write_text(
            f'[project]\nname = "{name}"\nversion = "{version}"\n'
        )
    request = {
        "format": "dinkster.stable-request/1",
        "engine": dict(commit="a" * 40, version="0.0.10", supervisorVersion="0.1.2"),
        "frontend": dict(commit="b" * 40, version="0.2.1"),
    }
    monkeypatch.setattr(
        subprocess, "check_output", lambda *a, **kw: f"v0.0.10 {'a' * 40} {json.dumps(request)}"
    )
    assert nightly.versions(tmp_path, 47) == ("0.0.11.dev47", "0.1.3.dev47")
    request["engine"]["commit"] = "c" * 40
    with pytest.raises(ValueError, match="inconsistent Stable"):
        nightly.versions(tmp_path, 47)


def test_resolve_uses_latest_landed_compatible_attested_pair(tmp_path, monkeypatch, local_signing):
    output = tmp_path / "inputs"
    output.mkdir()
    bundles = {}

    def run_row(role, run):
        return dict(
            id=run,
            run_attempt=2,
            head_sha=f"{run:040x}",
            head_branch=nightly.BRANCH,
            event="push",
            path=f".github/workflows/stage-{role}.yml",
            conclusion="success",
            head_repository={"full_name": nightly.FRONTEND_REPOSITORY},
        )

    def check_output(command, **kwargs):
        endpoint = command[-1]
        if "/compare/" in endpoint:
            commit = endpoint.split("/compare/")[1].split("...")[0]
            return canonical(
                {"merge_base_commit": {"sha": "0" * 40 if int(commit, 16) == 105 else commit}}
            )
        if "/attestations/" in endpoint:
            digest = endpoint.split("sha256:")[1].split("?")[0]
            return canonical([{"attestations": [{"bundle": bundles[digest]}]}])
        role = "editor" if "stage-editor" in endpoint else "runtime"
        runs = [105, 104, 103, 102, 101] if role == "editor" else [202, 201]
        return canonical([{"workflow_runs": [run_row(role, r) for r in runs]}])

    def download(command, **kwargs):
        run = int(command[3])
        destination = Path(command[-1])
        role = "editor" if run < 200 else "runtime"
        version = f"0.1.1.dev{run}" if role == "editor" else "26.15.1.post1"
        expected = dict(
            commit=f"{run:040x}", run=run, attempt=2, version=version, ref=provenance.REF
        )
        if role == "editor":
            manifest = dict(
                commit=expected["commit"],
                version=version,
                workflowVersion=version,
                engineApi={"min": 2, "max": 3},
            )
            paths = [
                wheel(
                    destination,
                    provenance.FRONTEND,
                    version,
                    files={"dinkster_frontend/manifest.json": canonical(manifest)},
                ),
                wheel(
                    destination,
                    provenance.COMPILER,
                    version,
                    requires=[
                        "dinkster-workflow-runtime=="
                        + ("26.99.1.post1" if run == 103 else "26.15.1.post1")
                    ],
                ),
            ]
        else:
            tags = assemble.PLATFORMS if run == 201 else {"any", "win_amd64", "macosx_13_0_arm64"}
            paths = [wheel(destination, provenance.RUNTIME, version, tag=tag) for tag in tags]
        bundle = proof(paths, role, expected)
        if run == 104:
            bundle["changes"]["20"] = "pull_request"
        for path in paths:
            bundles[engine.release.sha256(path)] = bundle

    monkeypatch.setattr(nightly.subprocess, "check_output", check_output)
    monkeypatch.setattr(nightly.subprocess, "run", download)
    editor, runtime = nightly.frontend("editor", output, "f" * 40, engine_api=2)
    assert editor["run"] == 102
    assert runtime is not None and runtime["run"] == 201
    assert {p.name for p in output.glob("*.whl")} == {
        "dinkster_frontend-0.1.1.dev102-py3-none-any.whl",
        "dinkster_workflow-0.1.1.dev102-py3-none-any.whl",
        *(
            f"dinkster_workflow_runtime-26.15.1.post1-py3-none-{tag}.whl"
            for tag in assemble.PLATFORMS
        ),
    }


def test_nightly_inventory_replays_proofs_without_selection_commit(
    tmp_path, monkeypatch, local_signing
):
    source = tmp_path / "source"
    source.mkdir()
    subprocess.run(["git", "init", "--quiet", str(source)], check=True)
    pinned = source / inventory.INPUTS
    pinned.parent.mkdir(parents=True)
    pinned.write_bytes(canonical(engine.INPUTS))
    subprocess.run(["git", "add", "."], cwd=source, check=True)
    subprocess.run(["git", "commit", "--quiet", "-m", "Fixture source"], cwd=source, check=True)
    commit = engine.release.git_head(source)
    subprocess.run(
        ["git", "remote", "add", "origin", "https://github.com/Kosinkadink/Dinkster.git"],
        cwd=source,
        check=True,
    )
    subprocess.run(
        ["git", "update-ref", "refs/remotes/origin/" + nightly.BRANCH, commit],
        cwd=source,
        check=True,
    )
    selected = dict(ENGINE, commit=commit)
    producers = dict(engine.INPUTS, engine=selected)
    producers["editor"] = dict(producers["editor"], ref=provenance.REF)
    producers["runtime"] = dict(producers["runtime"], ref=provenance.REF)
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    editor_files = {
        "dinkster_frontend/manifest.json": canonical(
            dict(
                commit=producers["editor"]["commit"],
                workflowVersion=producers["editor"]["version"],
                engineApi={"min": 2, "max": 3},
            )
        ),
        "dinkster_frontend/static/index.html": b"editor",
    }
    paths = []
    for name, role in provenance.ROLES.items():
        producer = producers[role]
        version = producer["supervisor"] if name == "dinkster-supervisor" else producer["version"]
        files, requires = {}, []
        if name == provenance.FRONTEND:
            files = editor_files
        if name == provenance.COMPILER:
            requires = [f"dinkster-workflow-runtime=={producers['runtime']['version']}"]
        if name == "dinkster":
            files = {
                k.replace("dinkster_frontend/", "dinkster/frontend_bundle/"): v
                for k, v in editor_files.items()
            }
            requires = [
                f"{dep}=={producers[provenance.ROLES[dep]]['version']}"
                for dep in (
                    "dinkster-api",
                    "dinkster-engine",
                    provenance.COMPILER,
                    provenance.INFERENCE,
                )
            ]
            requires.append(f"dinkster-supervisor=={selected['supervisor']}")
        for tag in assemble.PLATFORMS if name == provenance.RUNTIME else {"any"}:
            paths.append(wheel(inputs, name, version, tag=tag, requires=requires, files=files))
    for role in producers:
        members = [
            p for p in paths if provenance.ROLES[engine.release.wheel_metadata(p)[0]] == role
        ]
        (inputs / f"{role}.json").write_bytes(canonical(proof(members, role, producers[role])))
    # Inference retains its existing PyPI verifier; this fixture doubles only that
    # external proof format, leaving all other producer verification unchanged.
    real_verify = provenance.verify
    monkeypatch.setattr(
        assemble, "verify", lambda p, r, e, b: None if r == "inference" else real_verify(p, r, e, b)
    )
    rows = assemble.identify(inputs, selected, producers=producers, origin=nightly.NIGHTLY_ROOT)
    cache = tmp_path / "cache"
    (cache / "objects").mkdir(parents=True)
    bodies = {}
    for row in rows:
        bodies[row["url"].removeprefix(nightly.NIGHTLY_ROOT + "/")] = (
            inputs / row["filename"]
        ).read_bytes()
    for key, page in assemble.pages(rows, origin=nightly.NIGHTLY_ROOT).items():
        bodies[key] = page
        name = json.loads(page)["name"]
        version = next(r["version"] for r in rows if r["name"] == name)
        bodies[f"versions/{name}/{version}.json"] = page
    prefix = f"snapshots/{selected['version']}/"
    for name in ("constraints.txt", "uv.lock", "pyproject.toml", "frontend.json"):
        bodies[prefix + name] = b"fixture"
    bodies[prefix + "manifest.json"] = canonical(
        dict(commit=commit, inferenceCommit=producers["inference"]["commit"])
    )
    for role in producers:
        bodies[prefix + role + ".proof.json"] = (inputs / f"{role}.json").read_bytes()
    records = {}
    for key, body in bodies.items():
        digest = hashlib.sha256(body).hexdigest()
        (cache / "objects" / digest).write_bytes(body)
        media = (
            inventory.SIMPLE
            if key.endswith("/")
            else inventory.JSON
            if key.endswith(".json")
            else inventory.BINARY
        )
        records[key] = dict(sha256=digest, size=len(body), media=media)
    plan = dict(format="dinkster.staging/1", producers=producers, objects=records)
    selection = cache / "selection.json"
    selection.write_bytes(canonical(plan))
    assert inventory.inventory(source, selection=selection, nightly=True) == plan
    assert not (source / inventory.SELECTION).exists()
    target = next(row for key, row in records.items() if key.endswith(".whl"))
    (cache / "objects" / target["sha256"]).write_bytes(b"tampered")
    with pytest.raises(ValueError, match="corrupt Nightly object"):
        inventory.inventory(source, selection=selection, nightly=True)
