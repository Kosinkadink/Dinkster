"""Reject HTTP application construction without the shared caller check.

Loopback callback listeners have their own one-use challenge protocols. Their
exact route sets are checked here so they cannot grow into unguarded APIs.
This structural check does not replace runtime route-permission coverage.
"""

from __future__ import annotations

import argparse
import ast
from pathlib import Path

from check_extension_factories import source_files

CALLBACK_ROUTES = {
    ("src/dinkster/provider_sign_in.py", "begin", "callback_app"): {
        ("add_get", "/oauth/callback/huggingface"),
    },
    ("packages/dinkster-server/src/dinkster_server/local_uploads.py", "listener", "private"): {
        ("add_post", "/prove"),
        ("add_options", "/prove"),
    },
}


def owner(node: ast.AST, parents: dict[ast.AST, ast.AST]) -> ast.AST:
    while node in parents:
        node = parents[node]
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            return node
    return node


def violations(root: Path) -> list[str]:
    errors: list[str] = []
    for path in source_files(root):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        parents = {
            child: parent for parent in ast.walk(tree) for child in ast.iter_child_nodes(parent)
        }

        calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)]
        for call in calls:
            name = (
                call.func.attr
                if isinstance(call.func, ast.Attribute)
                else (call.func.id if isinstance(call.func, ast.Name) else "")
            )
            if name != "Application":
                continue
            assignment = parents.get(call)
            variable = (
                assignment.targets[0].id
                if isinstance(assignment, ast.Assign)
                and len(assignment.targets) == 1
                and isinstance(assignment.targets[0], ast.Name)
                else None
            )
            function = owner(call, parents)
            peers = [peer for peer in calls if owner(peer, parents) is function]
            guarded = variable is not None and any(
                isinstance(peer.func, ast.Name)
                and peer.func.id == "install_auth"
                and peer.args
                and isinstance(peer.args[0], ast.Name)
                and peer.args[0].id == variable
                for peer in peers
            )
            relative = path.relative_to(root).as_posix()
            callback = CALLBACK_ROUTES.get(
                (relative, getattr(function, "name", ""), variable or "")
            )
            if callback is not None:
                routes: list[tuple[str, str | None]] = []
                for peer in peers:
                    func = peer.func
                    if not (
                        isinstance(func, ast.Attribute)
                        and isinstance(func.value, ast.Attribute)
                        and func.value.attr == "router"
                        and isinstance(func.value.value, ast.Name)
                        and func.value.value.id == variable
                    ):
                        continue
                    route = peer.args[0] if peer.args else None
                    routes.append(
                        (
                            func.attr,
                            route.value
                            if isinstance(route, ast.Constant) and isinstance(route.value, str)
                            else None,
                        )
                    )
                guarded = len(routes) == len(callback) and set(routes) == callback
            if not guarded:
                errors.append(
                    f"{relative}:{call.lineno}: HTTP application {variable or '<unnamed>'} "
                    "must install the shared caller check; callback routes must stay exact"
                )
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    errors = violations(parser.parse_args().root)
    for error in errors:
        print(error)
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
