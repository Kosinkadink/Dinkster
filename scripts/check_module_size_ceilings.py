"""Keep source modules and functions small, and make the recorded large ones shrink.

A module may hold up to MAX_MODULE_LINES lines and a function up to
MAX_FUNCTION_LINES. Units that are larger are recorded with their exact size in
module_size_ceilings.json. A recorded unit may never grow, and when it shrinks
its ceiling must be lowered with --write, so a ceiling only goes down. Adding
or raising an entry is a hand edit that a reviewer sees.
"""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CEILINGS = ROOT / "scripts/module_size_ceilings.json"
MAX_MODULE_LINES = 1800
MAX_FUNCTION_LINES = 300


class Functions(ast.NodeVisitor):
    """Measure every function under its qualified name."""

    def __init__(self) -> None:
        self.scope: list[str] = []
        self.sizes: dict[str, int] = {}

    def _enter(self, node: ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        self.scope.append(node.name)
        if not isinstance(node, ast.ClassDef):
            name = ".".join(self.scope)
            lines = (node.end_lineno or node.lineno) - node.lineno + 1
            # Redefinitions under one name (overloads, platform branches) share a ceiling.
            self.sizes[name] = max(self.sizes.get(name, 0), lines)
        self.generic_visit(node)
        self.scope.pop()

    visit_ClassDef = _enter
    visit_FunctionDef = _enter
    visit_AsyncFunctionDef = _enter


def measure(root: Path) -> dict[str, int]:
    """Sizes of every unit above its default limit, keyed `path` or `path::function`."""
    roots = [root / "src", root / "packages/dinkster-supervisor/shared"]
    roots.extend(sorted((root / "packages").glob("*/src")))
    sizes: dict[str, int] = {}
    for directory in roots:
        for path in sorted(directory.rglob("*.py")):
            relative = path.relative_to(root).as_posix()
            text = path.read_text("utf-8")
            lines = len(text.splitlines())
            if lines > MAX_MODULE_LINES:
                sizes[relative] = lines
            functions = Functions()
            functions.visit(ast.parse(text, filename=relative))
            for name, length in functions.sizes.items():
                if length > MAX_FUNCTION_LINES:
                    sizes[f"{relative}::{name}"] = length
    return sizes


def limit_for(unit: str) -> int:
    return MAX_FUNCTION_LINES if "::" in unit else MAX_MODULE_LINES


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write",
        action="store_true",
        help="lower recorded ceilings to current sizes and drop units now within the limits",
    )
    args = parser.parse_args()
    sizes = measure(ROOT)
    recorded: dict[str, int] = json.loads(CEILINGS.read_text("utf-8"))
    if args.write:
        recorded = {
            unit: min(ceiling, sizes[unit]) for unit, ceiling in recorded.items() if unit in sizes
        }
        CEILINGS.write_text(json.dumps(recorded, indent=2, sort_keys=True) + "\n", "utf-8")
    failed = False
    for unit, size in sorted(sizes.items()):
        ceiling = recorded.get(unit)
        if ceiling is None:
            print(
                f"{unit}: {size} lines exceeds the limit of {limit_for(unit)}; "
                "split it along an existing seam instead of growing one unit"
            )
            failed = True
        elif size > ceiling:
            print(
                f"{unit}: {size} lines exceeds its ceiling of {ceiling}; "
                "move the addition into a focused module or function"
            )
            failed = True
    for unit, ceiling in sorted(recorded.items()):
        size = sizes.get(unit, 0)
        if size < ceiling:
            now = f"is now {size} lines" if size else f"is within the limit of {limit_for(unit)}"
            print(
                f"{unit}: recorded ceiling {ceiling} but it {now}; "
                "run scripts/check_module_size_ceilings.py --write to lower it"
            )
            failed = True
    modules = sum("::" not in unit for unit in recorded)
    print(f"Recorded oversize units: {modules} modules, {len(recorded) - modules} functions")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
