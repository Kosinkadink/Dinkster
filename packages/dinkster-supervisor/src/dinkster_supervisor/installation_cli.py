"""Manage Home installations independently of the station's installs.toml."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from uuid import uuid4

from .environment_development import source_identity
from .environment_removal import removal_facts, remove_installation
from .environment_runtime import installation_pack_metadata
from .environment_sandbox import pack_internet, read_sandbox_settings, set_sandbox_switch
from .environment_state import dinkster_home
from .environment_stores import display_name, installation_name
from .home import (
    installation_project_impact,
    installation_rows,
    known_installations,
    system_open_folder,
)
from .home_context import installation_context, resolve_installation_root


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="dinkster installation", description=__doc__)
    commands = parser.add_subparsers(dest="operation", required=True)
    commands.add_parser("list", help="list registered installations and their editors")
    for command, help_text in (
        ("usage", "list projects using this installation"),
        ("rename", "change the installation name"),
        ("open-folder", "show the installation in the system file manager"),
        ("packs", "inspect pack permissions for the next start"),
        ("sandbox", "read or set pack sandboxing for the next start"),
        ("internet", "read or change a pack's internet addresses"),
        ("remove-software", "review removal; apply only with the reviewed digest"),
    ):
        sub = commands.add_parser(command, help=help_text, allow_abbrev=False)
        sub.add_argument("--root", type=Path, required=True)
        if command in ("packs", "internet"):
            sub.add_argument("--engine", default="main")
        if command == "rename":
            sub.add_argument("name")
        elif command == "sandbox":
            sub.add_argument("--set", choices=("on", "off"))
        elif command == "internet":
            sub.add_argument("pack")
            change = sub.add_mutually_exclusive_group()
            change.add_argument("--allow", metavar="ADDRESS")
            change.add_argument("--deny", metavar="ADDRESS")
        elif command == "remove-software":
            sub.add_argument("--approve", metavar="DIGEST")
    args = parser.parse_args(argv)
    try:
        result = _run(args)
    except (LookupError, OSError, RuntimeError, ValueError) as error:
        print(json.dumps({"error": str(error)}), file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2))
    return int(bool(result.get("refusal")) or result.get("available") is False)


def _run(args: argparse.Namespace) -> dict[str, object]:
    known = known_installations()
    if args.operation == "list":
        return {"installations": installation_rows(known)}
    root = args.root.expanduser()
    if args.operation != "remove-software":
        root = resolve_installation_root(root)
    if root not in known:
        raise ValueError("Choose a registered installation root from dinkster installation list.")
    if args.operation == "usage":
        return {"root": str(root), **installation_project_impact(root)}
    if args.operation == "rename":
        if not display_name(args.name):
            raise ValueError("Enter a name.")
        return {"root": str(root), "name": installation_name(root, name=args.name)}
    if args.operation == "open-folder":
        opener = system_open_folder()
        if opener is None or not root.is_dir():
            raise ValueError("The installation folder or system file manager is unavailable.")
        asyncio.run(opener(root))
        return {"folder": str(root)}
    if args.operation == "packs":
        return installation_pack_metadata(root, args.engine)
    if args.operation == "sandbox":
        if args.set is not None:
            return set_sandbox_switch(root, args.set == "on")
        return {"root": str(root), "sandboxPacks": read_sandbox_settings(root)["sandboxPacks"]}
    if args.operation == "internet":
        allow = args.allow is not None
        return pack_internet(
            root, args.engine, args.pack, args.allow if allow else args.deny, allow
        )
    if args.operation != "remove-software":
        raise ValueError("Unknown installation operation")
    facts = removal_facts(root)
    if facts["refusal"]:
        return facts
    approval = source_identity(facts)
    if args.approve is None:
        return {**facts, "approval": approval}
    if args.approve != approval:
        raise ValueError("The removal changed. Review a new plan.")
    context = installation_context(root)
    home = context.windows_path("/home/dinkster/.dinkster") if context else dinkster_home()
    progress = home / "setup-jobs" / f"{uuid4().hex}.json"
    try:
        return remove_installation(root, facts, progress)
    finally:
        progress.unlink(missing_ok=True)
