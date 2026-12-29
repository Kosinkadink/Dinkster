"""Prepare a complete Desktop feed from independently approved native release assets."""

from __future__ import annotations

import hashlib
import re
import stat
from pathlib import Path

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from dinkster_supervisor import environment_channel_signatures
from dinkster_supervisor.security.signatures import (
    canonical,
    parse_signed_json,
    sign_envelope,
    verify_envelope,
)
from packaging.version import Version

from scripts.build_release import sha256

REPOSITORY = "Kosinkadink/Dinkster-Desktop"
NUMBER = r"(?:0|[1-9][0-9]*)"
VERSION = rf"{NUMBER}\.{NUMBER}\.{NUMBER}(?:-rc\.{NUMBER})?"
MAX_SAFE = 2**53 - 1


def _fields(value: object) -> dict[str, object]:
    if not isinstance(value, dict):
        raise ValueError("missing Desktop installer metadata")
    return value


def desktop_minimum(
    tag: str, channel: str, minimum: str, manual: bool, maximum: str | None
) -> Version:
    version = tag.removeprefix("desktop-v")
    bounds = [version, minimum]
    if maximum is not None:
        bounds.append(maximum)
    if (
        tag != f"desktop-v{version}"
        or channel != ("rc" if "-rc." in version else "stable")
        or any(
            len(v) > 256
            or not re.fullmatch(VERSION, v)
            or any(int(n) > MAX_SAFE for n in re.findall(r"[0-9]+", v))
            for v in bounds
        )
        or Version(minimum) > Version(version)
        or manual is not (minimum == version)
        or (maximum is not None and Version(maximum) <= Version(minimum))
    ):
        raise ValueError("invalid Desktop approval")
    return Version(minimum)


def desktop_offers(
    assets: Path,
    key: Ed25519PrivateKey,
    *,
    tag: str,
    channel: str,
    commit: str,
    release: int,
    previous_releases: dict[str, int],
    minimum_desktop: str,
    manual_baseline: bool = False,
    maximum_desktop_exclusive: str | None = None,
    notes: str,
    frontend: dict[str, object],
    tools: dict[str, object],
    windows_subject: str,
    apple_team: str,
    approved_archives: dict[str, str],
) -> dict[str, bytes]:
    """Only trusted release policy supplies the arguments; assets are untrusted data."""
    keys = environment_channel_signatures.CHANNEL_KEYS
    public = key.public_key().public_bytes_raw()
    key_id = "sha256:" + hashlib.sha256(public).hexdigest()
    if keys.get(key_id) != public:
        raise ValueError("untrusted Desktop signing authority")
    version = tag.removeprefix("desktop-v")
    previous = previous_releases.get(channel)
    desktop_minimum(tag, channel, minimum_desktop, manual_baseline, maximum_desktop_exclusive)
    frontend_version = frontend.get("version")
    frontend_sha256 = frontend.get("sha256")
    tools_sha256 = _fields(tools.get("manifest")).get("sha256")
    if (
        not re.fullmatch(r"[0-9a-f]{40}", commit)
        or type(release) is not int
        or type(previous) is not int
        or not 0 <= previous < release <= MAX_SAFE
        or len(notes.encode("utf-16-le")) > 2 * 65536
        or not isinstance(frontend_version, str)
        or not re.fullmatch(r"[a-zA-Z0-9.+_-]+", frontend_version)
        or not all(
            isinstance(h, str) and re.fullmatch(r"[0-9a-f]{64}", h)
            for h in (frontend_sha256, tools_sha256)
        )
        or not re.fullmatch(r"[^\r\n]+", windows_subject)
        or len(windows_subject.encode("utf-16-le")) > 2048
        or not re.fullmatch(r"[A-Z0-9]{10}", apple_team)
    ):
        raise ValueError("invalid Desktop approval")

    installers = (
        ("windows", "x64", "release", "-Setup.exe", "authenticode", windows_subject),
        ("linux", "x64", "linux-release", "-linux-x86_64.AppImage", "signed-offer", key_id),
        ("macos", "arm64", "macos-release", "-macos-arm64.zip", "apple-team", apple_team),
    )
    if len(approved_archives) != len(installers):
        raise ValueError("expected exactly three approved Desktop installers")
    offers: dict[str, dict[str, object]] = {}
    for platform, arch, folder, suffix, kind, identity in installers:
        directory = assets / folder
        receipt = directory / f"desktop-{folder}.json"
        name = f"Dinkster-{version}{suffix}"
        archive = directory / name
        if not all(stat.S_ISDIR(p.lstat().st_mode) for p in (assets, directory)) or not all(
            stat.S_ISREG(p.lstat().st_mode) for p in (receipt, archive)
        ):
            raise ValueError("expected regular Desktop release files")
        row = parse_signed_json(receipt.read_bytes())
        size = archive.stat().st_size
        digest = sha256(archive)
        if (
            row.get("repository") != REPOSITORY
            or row.get("commit") != commit
            or row.get("version") != version
            or row.get("archive") != name
            or type(row.get("size")) is not int
            or not 0 < size <= MAX_SAFE
            or row["size"] != size
            or row.get("sha256") != digest
            or approved_archives.get(name) != digest
        ):
            raise ValueError(f"{platform} installer differs from approved Desktop release")
        if platform == "windows":
            if row.get("publisher") != windows_subject:
                raise ValueError("Windows Authenticode subject differs from approval")
        elif row.get("platform") != {"os": platform, "arch": arch}:
            raise ValueError("Desktop installer platform differs")
        if platform == "macos":
            signer = row.get("signer")
            apple = _fields(row.get("apple"))
            if (
                row.get("signed") is not True
                or row.get("notarized") is not True
                or row.get("team") != apple_team
                or not isinstance(signer, str)
                or not re.fullmatch(rf"Developer ID Application: .+ \({apple_team}\)", signer)
                or apple.get("status") != "Accepted"
            ):
                raise ValueError("Mac approval differs from notarized installer")
        for field, pin in (("frontend", frontend), ("tools", tools)):
            if canonical(row.get(field)) != canonical(pin):
                raise ValueError(f"{platform} {field} differs from the reviewed source pin")
        offers[f"desktop-{channel}-{platform}-{arch}.json"] = {
            "format": "dinkster.desktop/1",
            "repository": REPOSITORY,
            "commit": commit,
            "release": release,
            "channel": channel,
            "version": version,
            "platform": platform,
            "arch": arch,
            "archive": name,
            "size": size,
            "sha256": digest,
            "notes": notes,
            "publisher": {"kind": kind, "identity": identity},
            "compatibility": {
                "minimumDesktop": minimum_desktop,
                "maximumDesktopExclusive": maximum_desktop_exclusive,
                "homeProtocol": 1,
                "desktopState": 1,
                "frontend": {"version": frontend_version, "sha256": frontend_sha256},
                "tools": {"manifestSha256": tools_sha256},
            },
        }

    # Check the entire triplet before signing and return nothing on partial failure.
    result = {}
    for filename, payload in offers.items():
        envelope = sign_envelope(payload, key)
        if len(envelope) > 128 * 1024 or verify_envelope(envelope, keys) != payload:
            raise ValueError("invalid Desktop update envelope")
        result[filename] = envelope
    return result
