"""Native host identity for base, pack and tools selection."""

import os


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
