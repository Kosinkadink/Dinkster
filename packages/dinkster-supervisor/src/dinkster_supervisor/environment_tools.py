"""Content-verified metadata for the engine-independent native tools publication."""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from datetime import datetime
from http.client import HTTPException
from pathlib import Path
from platform import machine
from typing import cast
from urllib.parse import urlsplit
from zipfile import BadZipFile

from dinkster_library.client import API_VERSION, COMMAND_ENV, helper_command
from dinkster_store import object_path, readable_label, relative_path
from filelock import FileLock
from packaging.version import InvalidVersion, Version

from .environment_archives import extract_tools
from .environment_artifacts import artifact_rows, discover_manifest, parse_metadata
from .environment_channel_signatures import verify_channel
from .environment_components import validate_component_compatibility
from .environment_downloads import fetch_artifact, read_metadata
from .environment_state import (
    Channel,
    EnvironmentError,
    interpreter,
    library_root,
    read_document,
    write_document,
)

TOOLS_ARCHIVES = frozenset(
    f"dinkster-tools-{platform}.zip"
    for platform in ("linux-x86_64", "windows-x86_64", "macos-arm64")
)
# The launcher supplies prior publishers even when the restored engine predates
# that binding. Its manifest alone cannot establish helper compatibility.
_REQUIRED = frozenset({"records.coordination", "grants.sources", "results.sources"})


@dataclass(frozen=True)
class _Helper:
    command: list[str]
    low: int
    high: int
    capabilities: frozenset[str]
    code: int
    minimum: int

    def supports(self, api: int, needed: frozenset[str]) -> bool:
        return (
            self.low <= min(api, API_VERSION) <= max(api, API_VERSION) <= self.high
            and needed <= self.capabilities
            and self.code >= max(1, self.minimum)
        )


def _describe(command: list[str], library: str) -> _Helper:
    try:
        result = subprocess.run(
            [*command, "--describe", *(["--library", library] if library else [])],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=30,
            check=True,
        )
        description = parse_metadata(result.stdout.encode("utf-8"))
        low, high = description.get("apiMin"), description.get("apiMax")
        capabilities = description.get("capabilities", [])
        if not isinstance(capabilities, list) or any(
            not isinstance(value, str) for value in cast("list[object]", capabilities)
        ):
            raise EnvironmentError("library helper capabilities must be a list of strings")
        # Older helpers describe only the wire API, not their storage compatibility.
        code = description.get("codeVersion", 0) if "minimumCode" in description else 0
        minimum = description.get("minimumCode", 0)
        if type(code) is not int or type(minimum) is not int or min(code, minimum) < 0:
            raise EnvironmentError("invalid library code requirements")
        if type(low) is int and type(high) is int and 0 < low <= high:
            return _Helper(
                command, low, high, frozenset(cast("list[str]", capabilities)), code, minimum
            )
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        raise EnvironmentError("library helper compatibility check failed") from exc
    if description.get("error") == "storage":
        raise EnvironmentError("Cannot read the library database", reason={"code": "storage"})
    raise EnvironmentError("library helper returned an invalid API range")


def _runtime_helper(runtime: Path, library: str) -> _Helper:
    return _describe([str(interpreter(runtime)), "-I", "-B", "-m", "dinkster_library"], library)


def _installed_helper(root: Path | None, library: str) -> _Helper:
    if root is not None and (selection := root / "library-tools.json").is_file():
        try:
            directory = relative_path(read_document(selection).get("directory"))
            if "/" in directory:
                raise EnvironmentError("invalid selected library tools directory")
            selected = _runtime_helper(root / "tools" / directory / "runtime", library)
        except (OSError, ValueError):
            pass  # A stale pointer must not hide a compatible bundled helper.
        else:
            if selected.supports(API_VERSION, _REQUIRED):
                return selected
    command = (
        helper_command()
        if COMMAND_ENV in os.environ
        else [sys.executable, "-I", "-B", "-m", "dinkster_library"]
    )
    return _describe(command, library)


def library_command(
    root: Path | None,
    manifest: dict[str, object],
    *,
    sources: dict[str, object] | None = None,
    expected_tools: dict[str, object] | None = None,
    acquire: bool = True,
    library: str | None = None,
) -> list[str]:
    """Check the bound library without migrating it before installation or shutdown."""
    required = manifest.get("libraryApi")
    if required is not None and (type(required) is not int or required < 1):
        raise EnvironmentError("engine libraryApi must be a positive integer")
    requested = manifest.get("libraryCapabilities", [])
    if not isinstance(requested, list) or any(
        not isinstance(value, str) for value in cast("list[object]", requested)
    ):
        raise EnvironmentError("engine libraryCapabilities must be a list of strings")
    needed = frozenset(cast("list[str]", requested))
    if needed and required is None:
        raise EnvironmentError("engine libraryCapabilities requires libraryApi")
    required = API_VERSION if required is None else required
    needed |= _REQUIRED
    if library is None:
        assert root is not None
        library = library_root(root)
    selected_channel = (sources or {}).get("channel")
    explicit: dict[str, object] | None = (
        {**tools_reference(cast("dict[str, object]", selected_channel)["tools"])}
        if isinstance(selected_channel, dict) and "tools" in selected_channel
        else None
    )
    if (
        explicit is not None
        and expected_tools is not None
        and explicit != tools_reference(expected_tools)
    ):
        raise EnvironmentError("Tools proposal changed; review a new update plan")

    def selected(helper: _Helper) -> bool:
        if not helper.supports(required, needed):
            return False
        if explicit is None:
            return True
        assert root is not None
        pointer = root / "library-tools.json"
        return (
            Path(helper.command[0]).is_relative_to(root / "tools")
            and pointer.is_file()
            and read_document(pointer).get("sha256") == explicit["sha256"]
        )

    installed = _installed_helper(root, library)
    if selected(installed):
        return installed.command
    if not acquire or root is None:
        if installed.code < installed.minimum:
            raise EnvironmentError(
                f"This library needs library code {installed.minimum} or later. "
                f"This helper carries {installed.code}. Update library tools first.",
                reason={"code": "library-code", "minimum": str(installed.minimum)},
            )
        raise EnvironmentError(
            "installed library tools cannot open this engine; update tools first"
        )
    if required < installed.low:
        raise EnvironmentError(
            f"Engine requests library API {required}; helper offers "
            f"{installed.low} to {installed.high}."
        )
    settings = sources or (
        read_document(root / "environment.json") if (root / "environment.json").is_file() else {}
    )
    mirrors = settings.get("mirrors", [])
    channel = settings.get("channel", "stable")
    if isinstance(channel, dict):
        channel = cast("dict[str, object]", channel).get("channel", "stable")
    if (
        not isinstance(mirrors, list)
        or not all(isinstance(mirror, str) and mirror for mirror in cast("list[object]", mirrors))
        or channel not in {"stable", "nightly"}
    ):
        raise EnvironmentError("invalid tools update sources")
    tools = root / "tools"
    tools.mkdir(parents=True, exist_ok=True)
    with FileLock(tools / ".update.lock"):
        installed = _installed_helper(root, library)
        if selected(installed):
            return installed.command
        try:
            row = acquire_tools(
                tuple(cast("list[str]", mirrors)),
                cast("str", channel),
                tools,
                download=True,
                expected=explicit if explicit is not None else expected_tools,
            )
        except (OSError, ValueError, HTTPException) as error:
            raise EnvironmentError(
                f"Cannot update library tools; check the update source: {error}"
            ) from error
        directory = Path(cast("str", row["archive"])).parent
        runtime = directory / "runtime"
        if not runtime.exists():
            with tempfile.TemporaryDirectory(prefix=".tools-stage-", dir=directory) as temporary:
                staged = Path(temporary) / "runtime"
                try:
                    extract_tools(Path(cast("str", row["archive"])), staged)
                except (OSError, BadZipFile) as exc:
                    raise EnvironmentError(f"tools archive extraction failed: {exc}") from exc
                staged.rename(runtime)
        candidate = _runtime_helper(runtime, library)
        missing = (installed.capabilities | needed) - candidate.capabilities
        if missing:
            raise EnvironmentError(
                "New library helper lacks capabilities: " + ", ".join(sorted(missing))
            )
        if (
            not candidate.low
            <= min(installed.low, required)
            <= max(installed.high, required)
            <= candidate.high
        ):
            raise EnvironmentError(
                f"Engine requests library API {required}; new helper offers "
                f"{candidate.low} to {candidate.high}."
            )
        if candidate.code < max(1, candidate.minimum, installed.minimum, installed.code):
            raise EnvironmentError("New library helper cannot preserve the required library code")
        write_document(
            root / "library-tools.json",
            {"directory": directory.name, "sha256": row["manifestSha256"]},
        )
        return candidate.command


def validate_tools_manifest(data: bytes, sha256: str) -> dict[str, object]:
    """Admit only a complete three-platform publication by its exact byte hash."""
    if re.fullmatch(r"[0-9a-f]{64}", sha256) is None or hashlib.sha256(data).hexdigest() != sha256:
        raise EnvironmentError("tools manifest SHA256 mismatch")
    manifest = parse_metadata(data)
    if (
        manifest.get("format") != "dinkster.tools/1"
        or manifest.get("repository") != "Kosinkadink/Dinkster"
        or re.fullmatch(r"[0-9a-f]{40}", str(manifest.get("commit"))) is None
    ):
        raise EnvironmentError("unsupported tools manifest")
    try:
        version = Version(str(manifest["version"]))
        built_at = datetime.fromisoformat(str(manifest["builtAt"]).replace("Z", "+00:00"))
    except (KeyError, ValueError, InvalidVersion) as error:
        raise EnvironmentError("invalid tools version or build date") from error
    offset = built_at.utcoffset()
    if offset is None or offset.total_seconds() != 0:
        raise EnvironmentError("tools build date must be UTC")
    if manifest.get("label") != f"{built_at.date().isoformat()}-{version.public}":
        raise EnvironmentError("tools label differs from version or build date")
    rows = artifact_rows(manifest.get("artifacts"), "name")
    if {cast("str", row["name"]) for row in rows} != set(TOOLS_ARCHIVES) or any(
        row["size"] == 0 for row in rows
    ):
        raise EnvironmentError("tools manifest must contain all three native archives")
    return manifest


def validate_tools_selection(
    engine: dict[str, object], data: bytes, channel: dict[str, object]
) -> dict[str, object]:
    """Keep same-source tools unless the signed selection authorizes compatibility."""
    reference = tools_reference(channel.get("tools"))
    manifest = validate_tools_manifest(data, reference["sha256"])
    if reference["label"] != f"{manifest['label']}-{reference['sha256'][:8]}":
        raise EnvironmentError("tools manifest identity differs from channel")
    if manifest["commit"] != engine["commit"]:
        if "componentCompatibility" not in channel:
            raise EnvironmentError("Channel tools and engine must come from the same commit")
        validate_component_compatibility(
            engine, channel, "tools", reference["sha256"], version=cast("str", manifest["version"])
        )
    return manifest


def tools_reference(value: object) -> dict[str, str]:
    """Validate the channel's documented absolute manifest and payload locations."""
    if not isinstance(value, dict):
        raise EnvironmentError("channel tools must be an object")
    value = cast("dict[str, object]", value)
    result: dict[str, str] = {}
    for field in ("manifest", "sha256", "release", "label"):
        entry = value.get(field)
        if not isinstance(entry, str) or not entry:
            raise EnvironmentError(f"channel tools must name {field}")
        result[field] = entry
    if re.fullmatch(r"[0-9a-f]{64}", result["sha256"]) is None:
        raise EnvironmentError("channel tools require a manifest SHA256")
    if (
        re.fullmatch(
            r"[0-9]{4}-[0-9]{2}-[0-9]{2}-[0-9][A-Za-z0-9._-]*-" + result["sha256"][:8],
            result["label"],
        )
        is None
    ):
        raise EnvironmentError("channel tools label must name its dated version and hash8")
    for field in ("manifest", "release"):
        location = result[field]
        if Path(location).is_absolute():
            continue
        url = urlsplit(location)
        if (
            url.scheme != "https"
            or not url.netloc
            or url.username
            or url.password
            or url.query
            or url.fragment
        ):
            raise EnvironmentError("tools inputs require absolute paths or credential-free HTTPS")
    release = Path(result["release"])
    if release.is_absolute():
        matches = (
            Path(result["manifest"]) == release / "tools-manifest.json"
            and release.name == result["label"]
            and release.parent.name == "tools"
        )
    else:
        matches = result["manifest"] == result["release"] + "/tools-manifest.json" and result[
            "release"
        ].endswith("/tools/" + result["label"])
    if not matches:
        raise EnvironmentError("channel tools locations differ from the publication label")
    return result


def select_tools(
    mirrors: tuple[str, ...],
    channel_name: str,
    expected: dict[str, object] | None = None,
) -> tuple[bytes, dict[str, str], dict[str, object]]:
    """Return the exact signed envelope only after checking its engine and tools together."""
    if channel_name not in {"nightly", "stable"}:
        raise EnvironmentError("channel must be stable or nightly")
    for mirror in mirrors:
        try:
            envelope = read_metadata(mirror, f"channels/{channel_name}.json")
            document = verify_channel(envelope, channel_name)
            channel = Channel.parse(document)
            break
        except (OSError, ValueError, HTTPException):
            continue
    else:
        raise EnvironmentError("no mirror supplied a valid trusted channel")
    reference = tools_reference(document.get("tools"))
    if expected is not None and reference != tools_reference(expected):
        raise EnvironmentError("Tools proposal changed; review a new update plan")
    data = read_metadata(reference["release"], "tools-manifest.json")
    engine, _, _ = discover_manifest(channel.engine_locations, mirrors, channel.engine_release)
    manifest = validate_tools_selection(engine, data, document)
    return envelope, reference, manifest


def acquire_tools(
    mirrors: tuple[str, ...],
    channel_name: str,
    destination: Path,
    *,
    download: bool,
    expected: dict[str, object] | None = None,
) -> dict[str, object]:
    """Resolve native tools independently of engine/base payloads, then verify transport."""
    architecture = machine().lower()
    architecture = {"amd64": "x86_64", "aarch64": "arm64"}.get(architecture, architecture)
    system = {"win32": "windows", "darwin": "macos", "linux": "linux"}.get(sys.platform)
    name = f"dinkster-tools-{system}-{architecture}.zip"
    if name not in TOOLS_ARCHIVES:
        raise EnvironmentError(f"unsupported native tools host: {sys.platform}/{architecture}")
    _, reference, manifest = select_tools(mirrors, channel_name, expected)
    label = reference["label"]
    sources = (reference["release"],)
    row = next(
        (row for row in artifact_rows(manifest.get("artifacts"), "name") if row["name"] == name),
        None,
    )
    if row is None:
        raise EnvironmentError("publication has no tools for this operating system/architecture")
    directory = object_path(
        destination,
        "sha256:" + reference["sha256"],
        label=readable_label(cast("str", manifest["label"])),
        legacy=label,
        reserve=download,
    )
    archive = directory / name
    if download:
        fetch_artifact(sources, name, archive, cast("str", row["sha256"]), cast("int", row["size"]))
    return {
        "label": directory.name,
        "release": sources[0],
        "archive": str(archive),
        "manifestSha256": reference["sha256"],
        **row,
    }
