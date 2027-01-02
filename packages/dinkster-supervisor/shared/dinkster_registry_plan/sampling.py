"""Check first-party sampling contracts without importing pack code or initializing Torch."""

from __future__ import annotations

import ast
from importlib.machinery import PathFinder
from pathlib import Path

from dinkster_schema import canonical_name
from dinkster_store.primitives import read_bytes, read_text

# Unmarked releases predate the primitive contract, including the split packs.
SAMPLING_CONSUMERS = {
    "dinkster-core": "dinkster_core/sampling/standard_sampling.py",
    "dinkster-vision": "dinkster_vision/sdpose/sdpose_extract.py",
    "dinkster-sampling": "dinkster_sampling/standard_sampling.py",
    "dinkster-vision-sdpose": "dinkster_vision_sdpose/sdpose_extract.py",
}


class SamplingMismatch(ValueError):
    """A verified source can be incompatible even when its package ranges match."""


def _definitions(path: Path) -> list[ast.stmt]:
    try:
        return ast.parse(read_bytes(path), filename=str(path)).body
    except (OSError, SyntaxError) as exc:
        raise ValueError(f"cannot verify sampling compatibility in {path}: {exc}") from exc


def require_sampling_api(pack: str, root: Path, prefix: Path) -> None:
    """Check the selected worker's local installation before its inherited interpreter."""
    pack = canonical_name(pack)
    module = SAMPLING_CONSUMERS.get(pack)
    if module is None:
        return
    relative = Path(module)
    consumer = next(
        (
            path
            for path in (root / relative, root / "src" / relative, root / Path(*relative.parts[1:]))
            if path.is_file()
        ),
        None,
    )
    primitives = consumer is not None and any(
        isinstance(node, ast.Assign)
        and any(isinstance(name, ast.Name) and name.id == "SAMPLING_API" for name in node.targets)
        and isinstance(node.value, ast.Constant)
        and node.value.value == "primitives/1"
        for node in _definitions(consumer)
    )
    pose = pack in {"dinkster-vision", "dinkster-vision-sdpose"}
    required = {"samplers.KSampler"}
    if pose:
        required.add("sample.sample")  # The old wrapper itself constructs KSampler.
    if primitives:
        required = {
            "samplers.calculate_sigmas",
            "samplers.sampler_object",
            "sample.sample_custom" if pose else "samplers.CFGGuider",
        }

    # A layered worker inherits its own base, never the supervisor's Python.
    prefixes = [prefix]
    version = ""
    config = prefix / "pyvenv.cfg"
    if config.is_file():
        settings = {
            key.strip().lower(): value.strip()
            for line in read_text(config).splitlines()
            for key, _, value in [line.partition("=")]
        }
        version = settings.get("version_info", settings.get("version", ""))
        if settings.get("include-system-site-packages", "").lower() == "true":
            home = Path(settings.get("home", ""))
            if home.is_absolute():
                prefixes.append(home.parent if home.name == "bin" else home)

    # Reused environments can contain site-packages for an inactive minor.
    site = Path("Lib/site-packages")
    if (prefix / "bin/python3").is_file():
        if not version:
            versions = [
                p.parent.name.removeprefix("python") for p in prefix.glob("lib/python3.*/os.py")
            ]
            if len(versions) != 1:
                raise ValueError(f"{pack}: cannot identify Python version in {prefix}")
            version = versions[0]
        minor = ".".join(version.split(".")[:2])
        site = Path(f"lib/python{minor}/site-packages")

    # Inference is a namespace package. Resolve each module independently;
    # merely having a local directory does not shadow inherited modules.
    # PathFinder caches missing directories even after an install creates them.
    sites = [str(directory / site) for directory in prefixes if (directory / site).is_dir()]
    package = PathFinder.find_spec("dinkster_inference", sites)
    if package and package.submodule_search_locations:
        for name in {symbol.partition(".")[0] for symbol in required}:
            spec = PathFinder.find_spec(name, package.submodule_search_locations)
            if not spec or not spec.origin or not spec.origin.endswith(".py"):
                continue
            required.difference_update(
                f"{name}.{node.name}"
                for node in _definitions(Path(spec.origin))
                if isinstance(node, (ast.FunctionDef, ast.ClassDef))
            )
    if required:
        raise SamplingMismatch(
            f"{pack} requires missing dinkster-inference API: {', '.join(sorted(required))}. "
            "Select compatible pack and inference releases together."
        )
