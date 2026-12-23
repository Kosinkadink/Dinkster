"""Native host identity for base, pack and tools selection."""

import os
import tomllib
from functools import cache
from pathlib import Path

RUNTIME_TAGS = {
    ("linux", "x86_64"): "manylinux_2_28_x86_64",
    ("linux", "arm64"): "manylinux_2_28_aarch64",
    ("windows", "x86_64"): "win_amd64",
    ("windows", "arm64"): "win_arm64",
    ("macos", "arm64"): "macosx_13_0_arm64",
}


@cache
def runtime_targets() -> dict[str, str]:
    variants = tomllib.loads(Path(__file__).with_name("local_variants.toml").read_text())[
        "variants"
    ]
    return {
        name: RUNTIME_TAGS[row["os"], row.get("arch", "x86_64")] for name, row in variants.items()
    }


def native_arch(machine: str) -> str:
    # An emulated Windows process can report AMD64 on an ARM64 machine.
    if os.name == "nt" and os.environ.get("PROCESSOR_ARCHITEW6432", "").upper() == "ARM64":
        return "arm64"
    arch = machine.lower()
    return {"amd64": "x86_64", "aarch64": "arm64"}.get(arch, arch)


def marker_machine(system: str, arch: str) -> str:
    if system == "windows":
        return "ARM64" if arch == "arm64" else "AMD64"
    if system == "linux" and arch == "arm64":
        return "aarch64"
    return arch
