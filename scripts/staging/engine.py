"""Produce paired dev wheels without a release tag or package publisher."""

import argparse
import json
import re
import subprocess
import zipfile
from pathlib import Path

from scripts import build_release as release
from scripts.staging.provenance import NIGHTLY_SOURCE, source_identity, verify

INPUTS: dict = json.loads(Path(__file__).with_name("inputs.json").read_bytes())
ROOT = Path(__file__).resolve().parents[2]


def editor_pin(path: Path, expected: dict | None = None) -> dict:
    expected = INPUTS["editor"] if expected is None else expected
    verify(path, "editor", expected, (path.parent / "editor.json").read_bytes())
    with zipfile.ZipFile(path) as archive:
        manifest = json.loads(archive.read("dinkster_frontend/manifest.json"))
    if (
        manifest["commit"] != expected["commit"]
        or manifest["workflowVersion"] != expected["version"]
    ):
        raise ValueError("editor and compiler source differ")
    return {
        "repository": "Kosinkadink/Dinkster-Frontend",
        "version": expected["version"],
        "engineApi": manifest["engineApi"],
        "size": path.stat().st_size,
        "sha256": release.sha256(path),
    }


def build(
    inputs: Path, output: Path, revision: int, *, source: Path = ROOT, producers: dict | None = None
) -> None:
    [editor] = inputs.glob("dinkster_frontend-*.whl")
    pin = editor_pin(editor, producers["editor"] if producers else None)

    if producers:
        from scripts.promotion.nightly import validate_source, versions

        validate_source(source, producers["engine"]["commit"])
        if producers["engine"]["run"] != revision:
            raise ValueError("build revision differs from workflow run")
        version, supervisor = versions(source, revision)
        if (version, supervisor) != (
            producers["engine"]["version"],
            producers["engine"]["supervisor"],
        ):
            raise ValueError("build versions differ from selected source")
    else:
        version = release.development_version(source).split(".dev")[0] + f".dev{revision}"
        supervisor = (
            release.development_version(source, "dinkster-supervisor").split(".dev")[0]
            + f".dev{revision}"
        )
    with release.versioned_sources(source, version, supervisor_version=supervisor) as staged:
        if producers:
            project = staged / "pyproject.toml"
            project.write_text(
                re.sub(
                    r"dinkster-workflow==[0-9.dev]+",
                    f"dinkster-workflow=={producers['editor']['version']}",
                    project.read_text(),
                )
            )
        release.verify_and_extract(
            editor.read_bytes(), pin, staged / "src/dinkster/frontend_bundle/static"
        )
        for project in release.PUBLISHED_PROJECTS:
            subprocess.run(
                [
                    "uv",
                    "build",
                    "--package",
                    project,
                    "--wheel",
                    "--out-dir",
                    str(output.resolve()),
                ],
                cwd=staged,
                check=True,
            )
    release.validate_engine_wheels(list(output.glob("*.whl")))
    if producers:
        (output / NIGHTLY_SOURCE).write_bytes(source_identity(producers["engine"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("revision", type=int)
    parser.add_argument("--source", type=Path, default=ROOT)
    parser.add_argument("--producers", type=Path)
    args = parser.parse_args()
    build(
        args.inputs,
        args.output,
        args.revision,
        source=args.source.resolve(),
        producers=json.loads(args.producers.read_bytes()) if args.producers else None,
    )
