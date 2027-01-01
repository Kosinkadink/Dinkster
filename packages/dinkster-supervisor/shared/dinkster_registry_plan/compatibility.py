"""Target-interpreter compatibility checks for registry planning."""

from __future__ import annotations

from collections.abc import Mapping
from typing import cast

from packaging.markers import default_environment
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name


def target_markers(base: Mapping[str, object]) -> dict[str, str]:
    platform = cast("dict[str, str]", base["platform"])
    system, arch = platform["os"], platform["arch"]
    python = cast("str", base["python"])
    return {
        **cast("dict[str, str]", default_environment()),
        "python_full_version": python,
        "python_version": ".".join(python.split(".")[:2]),
        "implementation_version": python,
        "implementation_name": "cpython",
        "platform_python_implementation": "CPython",
        "sys_platform": {"windows": "win32", "macos": "darwin"}.get(system, "linux"),
        "os_name": "nt" if system == "windows" else "posix",
        "platform_system": {"windows": "Windows", "macos": "Darwin"}.get(system, "Linux"),
        "platform_machine": "AMD64" if system == "windows" and arch == "x86_64" else arch,
    }


def requirement_conflicts(
    requirements: list[str],
    engine_packages: Mapping[str, str],
    markers: Mapping[str, str] | None,
) -> list[str]:
    conflicts: list[str] = []
    for text in requirements:
        try:
            requirement = Requirement(text)
        except ValueError as exc:
            raise ValueError(f"registry release has invalid Python requirement {text!r}") from exc
        if requirement.marker:
            if markers is None:
                raise ValueError(
                    "target interpreter markers are required for conditional requirements"
                )
            if not requirement.marker.evaluate(dict(markers)):
                continue
        name = canonicalize_name(requirement.name)
        # Private dependencies belong to the lock; inference is always engine-owned.
        if name not in engine_packages and name != "dinkster-inference":
            continue
        installed = engine_packages.get(name)
        if (
            installed is None
            or requirement.url is not None
            or not requirement.specifier.contains(installed, prereleases=True)
        ):
            conflicts.append(f"requires {text}; engine provides {name}=={installed or 'absent'}")
    return conflicts
