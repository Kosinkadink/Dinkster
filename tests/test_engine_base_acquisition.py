"""Release acquisition keeps vendor wheel provenance scoped to declared bases."""

from __future__ import annotations

import hashlib
import json
import tomllib
from pathlib import Path

import pytest

from scripts.acquire_engine_bases import qualify

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    ("variant", "index", "torch_version", "vision_version", "accepted"),
    [
        ("win-amd", "https://stable.repo.amd.com/rocm/whl-next", "2.14.0", "0.29.0", True),
        ("linux-amd", "https://stable.repo.amd.com/rocm/whl-next", "2.14.0", "0.29.0", True),
        ("win-cpu", "https://stable.repo.amd.com/rocm/whl-next", "2.14.1", "0.29.1", False),
        (
            "win-amd",
            "https://stable.repo.amd.com.evil.example/rocm/whl-next",
            "2.14.0",
            "0.29.0",
            False,
        ),
        ("linux-amd", "https://download.pytorch.org/whl/rocm10.2.0", "2.14.0", "0.29.0", False),
        ("win-amd", "https://stable.repo.amd.com/rocm/whl-next", "2.14.1", "0.29.0", False),
        ("linux-amd", "https://stable.repo.amd.com/rocm/whl-next", "2.15.0", "0.29.0", False),
        ("win-amd", "https://stable.repo.amd.com/rocm/whl-next", "2.14.0", "0.29.1", False),
        ("win-cpu", "https://download.pytorch.org/whl/rocm10.2.0", "2.14.0", "0.29.0", False),
    ],
)
def test_release_acquisition_requires_declared_vendor_index(
    tmp_path: Path,
    variant: str,
    index: str,
    torch_version: str,
    vision_version: str,
    accepted: bool,
) -> None:
    release = "20261026"
    linux = variant.startswith("linux-")
    platform = "linux_x86_64" if linux else "win_amd64"
    triple = "x86_64-unknown-linux-gnu" if linux else "x86_64-pc-windows-msvc"
    filename = f"cpython-3.14.10+{release}-{triple}-install_only_stripped.tar.gz"
    boundary = ROOT / "packages/dinkster-workers/src/dinkster_workers/boundary.py"
    protocol = next(
        int(line.split("=", 1)[1])
        for line in boundary.read_text().splitlines()
        if line.startswith("PROTOCOL_VERSION = ")
    )
    versions = {
        "amd-torch-device-gfx1102": "2.14.1+rocm10.2.0",
        "torch": f"{torch_version}+rocm10.2.0",
        "torchvision": f"{vision_version}+rocm10.2.0",
        "numpy": "2.5.1",
        "opencv-contrib-python-headless": "5.0.0.93",
    }
    wheels = [
        {
            "name": name,
            "version": version,
            "filename": f"{name.replace('-', '_')}-{version}-cp314-cp314-{platform}.whl",
            "size": 1,
            "sha256": "a" * 64,
            "index": index
            if name not in ("numpy", "opencv-contrib-python-headless")
            else "https://pypi.org/simple",
            "lockedVersion": None,
            "verification": "index",
        }
        for name, version in versions.items()
    ]
    lock = tomllib.loads((ROOT / "uv.lock").read_text())
    for wheel in wheels:
        if wheel["index"] != "https://pypi.org/simple":
            continue
        package = next(p for p in lock["package"] if p["name"] == wheel["name"])
        artifact = next(
            w
            for w in package["wheels"]
            if (
                "manylinux_2_28_x86_64" in w["url"]
                if linux
                else w["url"].endswith("-win_amd64.whl")
            )
            and ("-cp314-cp314-" in w["url"] or "-abi3-" in w["url"])
        )
        wheel.update(
            filename=artifact["url"].rsplit("/", 1)[1],
            size=artifact["size"],
            sha256=artifact["hash"].removeprefix("sha256:"),
        )
    manifest = {
        "format": "dinkster.base/1",
        "variant": variant,
        "platform": {"os": "linux" if linux else "windows", "arch": "x86_64"},
        "python": "3.14.10",
        "interpreter": {
            "release": release,
            "filename": filename,
            "url": f"https://github.com/astral-sh/python-build-standalone/releases/download/{release}/{filename}",
            "size": 1,
            "sha256": "b" * 64,
            "executable": "python/bin/python3" if linux else "python/python.exe",
        },
        "wheels": wheels,
        "replaces": list(versions),
        "workerProtocol": protocol,
        "nvidia": None,
    }
    payload = dict(manifest, archive={"format": "tar+zstd"})
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("ascii")
    identity = hashlib.sha256(canonical).hexdigest()
    manifest.update(id="sha256:" + identity, archive={"format": "tar+zstd", "parts": []})
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    tag = f"base-{variant}-{identity}"
    if accepted:
        assert qualify(ROOT, path, tag)["wheels"] == wheels
    else:
        with pytest.raises(
            ValueError,
            match="source disagrees|producer package index|version disagrees",
        ):
            qualify(ROOT, path, tag)
