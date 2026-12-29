from __future__ import annotations

import argparse
import ast
import hashlib
import importlib
import importlib.metadata
import importlib.util
import re
import subprocess
import tomllib
import zipfile
from email.parser import BytesParser
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

REPO_ROOT = Path(__file__).resolve().parents[1]
REQUIREMENT_PATTERN = re.compile(r"dinkster-inference==([0-9]+\.[0-9]+\.[0-9]+(?:\.dev[0-9]+)?)")


def provider_pins(requirements: list[str]) -> dict[str, str]:
    pins = {}
    for text in requirements:
        req = Requirement(text)
        name = canonicalize_name(req.name)
        if name not in {"comfy-aimdo", "dinkster-aimdo", "comfy-kitchen"}:
            continue
        # One unconditional engine requirement must cover every supported base.
        match = re.fullmatch(r"==([0-9]+\.[0-9]+\.[0-9]+)", str(req.specifier))
        if not match or req.marker or req.extras or name in pins:
            raise ValueError(f"expected one unconditional exact {name} requirement")
        pins[name] = match[1]
    if pins.keys() not in (
        {"comfy-aimdo", "comfy-kitchen"},
        {"dinkster-aimdo", "comfy-kitchen"},
    ):
        raise ValueError("inference and engine must both require Kitchen and exactly one AIMDO")
    return pins


def verify_lock(root: Path, lock: dict) -> str:
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    expected = project["tool"]["dinkster"]["inference-sha256"]
    pins = provider_pins(project["project"]["dependencies"])
    requirement, pins["dinkster-inference"] = pinned_requirement(root)
    for name, version in pins.items():
        [package] = [p for p in lock["package"] if p["name"] == name]
        if package["version"] != version:
            raise ValueError(f"locked {name} differs from the engine requirement")
        if name == "dinkster-inference":
            [wheel] = package["wheels"]
            if not re.fullmatch("[0-9a-f]{64}", expected) or wheel["hash"] != "sha256:" + expected:
                raise ValueError("inference lock must select only the approved wheel digest")
    return f"{requirement} --hash=sha256:{expected}"


def select_wheel(root: Path, path: Path, sha256: str, *, migrate_aimdo: bool = False) -> None:
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != sha256:
            raise ValueError("inference wheel digest mismatch")
        with zipfile.ZipFile(stream) as archive:
            [info] = [n for n in archive.namelist() if n.endswith(".dist-info/METADATA")]
            metadata = BytesParser().parsebytes(archive.read(info))
    version = str(metadata["Version"])
    requirement = f"dinkster-inference=={version}"
    if (
        not REQUIREMENT_PATTERN.fullmatch(requirement)
        or canonicalize_name(str(metadata["Name"])) != "dinkster-inference"
        or path.name != f"dinkster_inference-{version}-py3-none-any.whl"
    ):
        raise ValueError("expected an inference release wheel")
    pins = provider_pins(metadata.get_all("Requires-Dist", []))
    project, lock = root / "pyproject.toml", root / "uv.lock"
    original, previous_lock = project.read_bytes(), lock.read_bytes()
    text = original.decode()
    current = tomllib.loads(text)
    old = provider_pins(current["project"]["dependencies"])
    replacements = {
        pinned_requirement(root)[0]: requirement,
        current["tool"]["dinkster"]["inference-sha256"]: sha256,
    }
    if old.keys() != pins.keys():
        if not migrate_aimdo or "comfy-aimdo" not in old or "dinkster-aimdo" not in pins:
            raise ValueError(
                "AIMDO provider changes require the explicit upstream-to-fork migration"
            )
        replacements[f"comfy-aimdo=={old['comfy-aimdo']}"] = (
            f"dinkster-aimdo=={pins['dinkster-aimdo']}"
        )
    for name, pin in pins.items():
        if name in old:
            replacements[f"{name}=={old[name]}"] = f"{name}=={pin}"
    for before, after in replacements.items():
        if text.count(f'"{before}"') != 1:
            raise ValueError(f"expected a unique pin for {before}")
        text = text.replace(f'"{before}"', f'"{after}"')
    try:
        project.write_bytes(text.encode())
        subprocess.run(["uv", "lock"], cwd=root, check=True)
        verify_lock(root, tomllib.loads(lock.read_text(encoding="utf-8")))
    except BaseException:
        project.write_bytes(original)
        lock.write_bytes(previous_lock)
        raise


def pinned_requirement(repo_root: Path = REPO_ROOT) -> tuple[str, str]:
    root_project = repo_root / "pyproject.toml"
    document = tomllib.loads(root_project.read_text(encoding="utf-8"))
    extra = document.get("project", {}).get("optional-dependencies", {}).get("inference", [])
    if len(extra) != 1 or (match := REQUIREMENT_PATTERN.fullmatch(extra[0])) is None:
        raise RuntimeError(
            "dinkster[inference] has no exact dinkster-inference release requirement"
        )
    pins: list[tuple[Path, str]] = []
    paths = {
        root_project,
        *repo_root.glob("packages/*/pyproject.toml"),
        *repo_root.glob("packages/**/*pack.toml"),
    }
    for path in sorted(paths):
        data = tomllib.loads(path.read_text(encoding="utf-8"))
        project = data.get("project", {})
        pack = data.get("pack", {})
        uv = data.get("tool", {}).get("uv", {})
        groups = [
            project.get("dependencies", []),
            *project.get("optional-dependencies", {}).values(),
            *data.get("dependency-groups", {}).values(),
            pack.get("requires", []),
            *pack.get("extra-requires", {}).values(),
            uv.get("constraint-dependencies", []),
            uv.get("override-dependencies", []),
        ]
        for group in groups:
            for text in group:
                if not isinstance(text, str):
                    continue
                requirement = Requirement(text)
                if canonicalize_name(requirement.name) == "dinkster-inference" and (
                    requirement.specifier or requirement.url
                ):
                    pins.append((path, text))
    if pins != [(root_project, match.group(0))]:
        locations = ", ".join(str(path.relative_to(repo_root)) for path, _ in pins)
        raise RuntimeError(
            f"inference must have one authored pin in dinkster[inference]: {locations}"
        )
    return match.group(0), match.group(1)


def _module_tree(package_root: Path, module: str) -> ast.Module:
    return ast.parse(
        package_root.joinpath(*module.split(".")).with_suffix(".py").read_text(encoding="utf-8")
    )


def _definition(
    tree: ast.Module,
    name: str,
    kind: type[ast.AST] | tuple[type[ast.AST], ...],
) -> ast.AST:
    for node in tree.body:
        if isinstance(node, kind) and getattr(node, "name", None) == name:
            return node
    raise RuntimeError(f"installed inference is missing {name}")


def verify_source_contracts(package_root: Path) -> None:
    sd = _module_tree(package_root, "sd")
    for name in ("load_checkpoint_guess_config", "load_diffusion_model", "load_clip"):
        _definition(sd, name, ast.FunctionDef)
    _definition(sd, "VAE", ast.ClassDef)
    sample = _module_tree(package_root, "sample")
    for name in ("sample", "prepare_noise", "fix_empty_latent_channels"):
        _definition(sample, name, ast.FunctionDef)


def verify_installed(pin: str) -> None:
    distribution = importlib.metadata.distribution("dinkster-inference")
    if distribution.version != pin:
        raise RuntimeError(
            f"installed inference version {distribution.version!r} does not match pin {pin}"
        )

    project = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    pins = provider_pins(distribution.requires or [])
    if pins != provider_pins(project["project"]["dependencies"]):
        raise RuntimeError("engine provider pins differ from the inference wheel")
    for name, version in pins.items():
        if importlib.metadata.version(name) != version:
            raise RuntimeError(f"installed {name} differs from the inference wheel")
        if importlib.util.find_spec(name.replace("-", "_")) is None:
            raise RuntimeError(f"installed {name} module is absent")
    if "dinkster-aimdo" in pins:
        control = importlib.import_module("dinkster_aimdo.control")
        if not callable(getattr(control, "trim_pool", None)):
            raise RuntimeError("installed dinkster-aimdo lacks the required trim_pool API")
    package_root = Path(distribution.locate_file("dinkster_inference"))
    verify_source_contracts(package_root)


def main() -> int:
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--print-requirement", action="store_true")
    mode.add_argument("--select-wheel", nargs=2, metavar=("WHEEL", "SHA256"))
    parser.add_argument(
        "--migrate-aimdo",
        action="store_true",
        help="allow --select-wheel to replace the upstream AIMDO pin with the fork",
    )
    args = parser.parse_args()
    if args.migrate_aimdo and not args.select_wheel:
        parser.error("--migrate-aimdo requires --select-wheel")
    if args.select_wheel:
        select_wheel(
            REPO_ROOT,
            Path(args.select_wheel[0]),
            args.select_wheel[1],
            migrate_aimdo=args.migrate_aimdo,
        )
        return 0
    requirement, pin = pinned_requirement()
    if args.print_requirement:
        print(requirement)
        return 0
    verify_lock(REPO_ROOT, tomllib.loads((REPO_ROOT / "uv.lock").read_text(encoding="utf-8")))
    verify_installed(pin)
    print(f"verified installed dinkster-inference {pin}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
