"""Select independently published browser assets against the engine schema API."""

from __future__ import annotations

import json
import re
import subprocess
import tempfile
import zipfile
from pathlib import Path
from typing import cast
from urllib.parse import urlsplit

from .environment_components import validate_component_compatibility
from .environment_downloads import STAGING_ROOT, fetch_artifact, read_metadata
from .environment_state import EnvironmentError, interpreter


def _wheel_reference(value: object, distribution: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise EnvironmentError("frontend selection must be an object")
    row = cast("dict[str, object]", value)
    version, sha, size = row.get("version"), row.get("sha256"), row.get("size")
    if (
        not isinstance(version, str)
        or re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+(?:\.dev[0-9]+)?", version) is None
        or not isinstance(sha, str)
        or re.fullmatch(r"[0-9a-f]{64}", sha) is None
        or type(size) is not int
        or size <= 0
    ):
        raise EnvironmentError("frontend selection requires a version, SHA256 and positive size")
    filename = f"{distribution}-{version}-py3-none-any.whl"
    url = row.get("url")
    if not isinstance(url, str):
        raise EnvironmentError("frontend selection requires its permanent PyPI wheel URL")
    parsed = urlsplit(url)
    staged = ".dev" in version and url == f"{STAGING_ROOT}/objects/{sha}/{filename}"
    if (
        parsed.scheme != "https"
        or (not staged and parsed.hostname != "files.pythonhosted.org")
        or parsed.username
        or parsed.password
        or parsed.query
        or parsed.fragment
        or parsed.path.rsplit("/", 1)[-1] != filename
    ):
        raise EnvironmentError("frontend selection requires its permanent PyPI wheel URL")
    return row


def frontend_reference(value: object) -> dict[str, object]:
    row = _wheel_reference(value, "dinkster_frontend")
    api = row.get("engineApi")
    if not isinstance(api, dict):
        raise EnvironmentError("frontend selection requires its engine API range")
    api = cast("dict[str, object]", api)
    minimum, maximum = api.get("min"), api.get("max")
    if type(minimum) is not int or type(maximum) is not int or not 1 <= minimum <= maximum:
        raise EnvironmentError("frontend engine API range must be inclusive positive integers")
    return row


def resolve_frontend(version: str, *, engine: dict[str, object] | None = None) -> dict[str, object]:
    """Select a published wheel and read its API declaration from verified bytes."""
    embedded = select_frontend(engine) if engine is not None else None
    if embedded and str(embedded["url"]).startswith(STAGING_ROOT + "/"):
        if version != embedded["version"]:
            raise EnvironmentError("select the complete matching development release")
        return embedded
    if re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+(?:\.dev[0-9]+)?", version) is None:
        raise EnvironmentError("frontend version must be an exact published release version")
    document = json.loads(
        read_metadata("https://pypi.org/pypi/dinkster-frontend", version + "/json")
    )
    filename = f"dinkster_frontend-{version}-py3-none-any.whl"
    candidates = [
        row for row in document["urls"] if row["filename"] == filename and not row.get("yanked")
    ]
    if len(candidates) != 1:
        raise EnvironmentError(f"frontend {version} has no unique non-yanked published wheel")
    candidate = candidates[0]
    row: dict[str, object] = {
        "version": version,
        "url": candidate["url"],
        "sha256": candidate["digests"]["sha256"],
        "size": candidate["size"],
    }
    url = urlsplit(cast("str", row["url"]))
    if (
        url.scheme != "https"
        or url.netloc != "files.pythonhosted.org"
        or url.query
        or url.fragment
        or url.path.rsplit("/", 1)[-1] != filename
    ):
        raise EnvironmentError("frontend selection requires its permanent PyPI wheel URL")
    with tempfile.TemporaryDirectory(prefix="dinkster-frontend-release-") as directory:
        wheel = Path(directory) / filename
        fetch_artifact(
            (cast("str", row["url"]).rsplit("/", 1)[0],),
            filename,
            wheel,
            cast("str", row["sha256"]),
            cast("int", row["size"]),
        )
        with zipfile.ZipFile(wheel) as archive:
            manifest = json.loads(archive.read("dinkster_frontend/manifest.json"))
        row["engineApi"] = manifest.get("engineApi")
        frontend_reference(row)
        verify_frontend_wheel(wheel, row)
    return row


def select_frontend(
    engine: dict[str, object], channel: dict[str, object] | None = None
) -> dict[str, object] | None:
    selected = (channel or {}).get("frontend", engine.get("frontend"))
    if selected is None and "frontend" not in engine and "frontend" not in (channel or {}):
        if "compiler" in (channel or {}):
            raise EnvironmentError("compiler selection requires a matching editor")
        return None
    row = frontend_reference(selected)
    embedded = engine.get("frontend")
    if (
        isinstance(embedded, dict)
        and str(cast("dict[str, object]", embedded).get("url")).startswith(STAGING_ROOT + "/")
        and row != embedded
        and "compiler" not in (channel or {})
    ):
        raise EnvironmentError("staged editor and compiler must change together")
    api = engine.get("schemaApi")
    supported = cast("dict[str, int]", row["engineApi"])
    if type(api) is not int or not supported["min"] <= api <= supported["max"]:
        raise EnvironmentError(
            f"frontend {row['version']} supports engine schema API "
            f"{supported['min']} through {supported['max']}; selected engine declares {api}. "
            "Select a compatible engine or frontend release."
        )
    if channel is not None:
        select_compiler(engine, channel, frontend=row)
    return row


def select_compiler(
    engine: dict[str, object],
    channel: dict[str, object],
    *,
    frontend: dict[str, object] | None = None,
) -> dict[str, object] | None:
    """Only an authenticated channel may replace the engine's compiler lock."""
    selected = channel.get("compiler")
    if selected is None:
        if frontend is not None:
            for lock in cast(
                "dict[str, dict[str, object]]", engine.get("dependencies", {})
            ).values():
                for wheel in cast("list[dict[str, object]]", lock.get("wheels", [])):
                    if (
                        wheel.get("name") == "dinkster-workflow"
                        and wheel.get("version") != frontend["version"]
                    ):
                        raise EnvironmentError(
                            "editor selection requires its engine compiler lock companion"
                        )
        return None
    row = _wheel_reference(selected, "dinkster_workflow")
    editor = frontend or cast(
        "dict[str, object]", channel.get("frontend", engine.get("frontend", {}))
    )
    if row["version"] != editor.get("version"):
        raise EnvironmentError("editor and compiler versions differ")
    validate_component_compatibility(engine, channel, "compiler", cast("str", row["sha256"]))
    validate_component_compatibility(engine, channel, "frontend", cast("str", editor["sha256"]))
    return row


def compiler_filename(row: dict[str, object]) -> str:
    return f"dinkster_workflow-{row['version']}-py3-none-any.whl"


def verify_compiler_wheel(
    path: Path,
    engine: dict[str, object],
    channel: dict[str, object],
    bases: dict[str, dict[str, object]],
) -> None:
    """Verify the selected companion's bytes and dependencies for every supported lock."""
    from .environment_artifacts import engine_package_versions
    from .environment_constraints import validate_base_requirements
    from .environment_state import content_digest

    row = select_compiler(engine, channel)
    if (
        row is None
        or path.name != compiler_filename(row)
        or path.stat().st_size != row["size"]
        or content_digest(path) != "sha256:" + cast("str", row["sha256"])
    ):
        raise EnvironmentError("compiler wheel differs from signed selection")
    for variant, base in bases.items():
        packages = engine_package_versions(engine, variant, base)
        packages["dinkster-frontend"] = cast("str", row["version"])
        validate_base_requirements((path,), base, packages=packages)


def frontend_requirements(
    requirements: str, engine: dict[str, object], channel: dict[str, object] | None = None
) -> str:
    row = select_frontend(engine, channel)
    if row is None:
        return requirements
    compiler = select_compiler(engine, channel or {}, frontend=row)
    if compiler is not None:
        from packaging.requirements import Requirement
        from packaging.utils import canonicalize_name

        requirements = "\n".join(
            line
            for line in requirements.replace("\\\n", "").splitlines()
            if not line.strip()
            or line.lstrip().startswith("#")
            or canonicalize_name(Requirement(line.split("--hash=", 1)[0].strip()).name)
            != "dinkster-workflow"
        )
        requirements += (
            f"\ndinkster-workflow=={compiler['version']} --hash=sha256:{compiler['sha256']}\n"
        )
    return requirements + f"\ndinkster-frontend=={row['version']} --hash=sha256:{row['sha256']}\n"


def frontend_filename(row: dict[str, object]) -> str:
    return f"dinkster_frontend-{row['version']}-py3-none-any.whl"


def validate_installed_frontend(generation: Path) -> None:
    result = subprocess.run(
        [
            str(interpreter(generation)),
            "-I",
            "-B",
            "-c",
            "import importlib.util, importlib.resources, json; "
            "found = importlib.util.find_spec('dinkster_frontend'); "
            "manifest = json.loads(importlib.resources.files('dinkster_frontend')"
            ".joinpath('manifest.json').read_text()) if found else None; "
            "api = __import__('dinkster_schema.wire', fromlist=['SCHEMA_WIRE_VERSION'])"
            ".SCHEMA_WIRE_VERSION if found else None; "
            "print(json.dumps({'frontend': manifest, 'api': api}))",
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    if result.returncode:
        raise EnvironmentError(
            f"cannot inspect installed frontend compatibility: {result.stderr.strip()}"
        )
    try:
        pair = json.loads(result.stdout)
        frontend = pair["frontend"]
        if frontend is None:
            return
        supported = frontend["engineApi"]
        api = pair["api"]
        compatible = (
            type(api) is int
            and type(supported["min"]) is int
            and type(supported["max"]) is int
            and 1 <= supported["min"] <= api <= supported["max"]
        )
    except (ValueError, KeyError, TypeError) as exc:
        raise EnvironmentError("invalid installed frontend API declaration") from exc
    if not compatible:
        raise EnvironmentError(
            f"installed frontend {frontend['version']} does not support engine schema API {api}"
        )


def verify_frontend_wheel(path: Path, row: dict[str, object]) -> None:
    """Check producer metadata after the transport verified the complete wheel bytes."""
    with zipfile.ZipFile(path) as wheel:
        manifest = json.loads(wheel.read("dinkster_frontend/manifest.json"))
        if (
            manifest.get("format") != "dinkster.frontend/1"
            or manifest.get("repository") != "Kosinkadink/Dinkster-Frontend"
            or manifest.get("version") != row["version"]
            or manifest.get("engineApi") != row["engineApi"]
            or "dinkster_frontend/static/index.html" not in wheel.namelist()
        ):
            raise EnvironmentError("frontend wheel metadata differs from the selected release")
