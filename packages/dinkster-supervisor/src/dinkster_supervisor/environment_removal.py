"""Guarded installation removal, with reversible quarantine before deletion commits."""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import tomllib
from contextlib import ExitStack, closing
from pathlib import Path
from typing import cast

from filelock import FileLock

from .environment_progress import PreparationCancelled, observe_preparation, preparation_progress
from .environment_runtime import engine_assignments, generation_runtime_lock, stop_engine
from .environment_state import (
    EnvironmentError,
    Generation,
    content_digest,
    dinkster_home,
    durable_rename,
    library_root,
    read_current,
    read_document,
    write_document,
    writer_lock,
)
from .environment_stores import registered_stores, registry_path, store_projects
from .home_context import installation_context


class RemovalRefused(EnvironmentError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def _unlinked(path: Path) -> None:
    if not path.is_absolute() or ".." in path.parts:
        raise RemovalRefused(
            "invalid-record", f"Removal requires a canonical absolute path: {path}"
        )
    if any(p.is_symlink() or p.is_junction() for p in (path, *path.parents)):
        raise RemovalRefused("linked-path", f"Removal refuses a linked path: {path}")


def _generations(root: Path) -> list[Path]:
    _unlinked(root)
    _unlinked(root / "current")
    builds = root / "builds"
    _unlinked(builds)
    trees: list[Path] = []
    for tree in sorted(builds.iterdir()):
        _unlinked(tree)
        try:
            _unlinked(tree / "build.json")
            recorded = Generation.read(tree / "build.json")
            if str(recorded.number) != tree.name:
                raise EnvironmentError("snapshot directory and recorded number disagree")
            _unlinked(tree / "constraints.txt")
            if content_digest(tree / "constraints.txt") != recorded.constraints:
                raise EnvironmentError("snapshot constraints do not match their record")
        except (OSError, ValueError) as error:
            raise RemovalRefused("invalid-record", str(error)) from error
        trees.append(tree)
    current = read_current(root)
    if current is None or builds / str(current) not in trees:
        raise RemovalRefused("managed-roots-unavailable", "The active snapshot is not recorded.")
    return trees


def _paths(value: object, base: Path) -> list[Path]:
    """Folder preference records keep physical locations in path fields."""
    result: list[Path] = []
    if isinstance(value, dict):
        for key, child in cast("dict[str, object]", value).items():
            if key == "path":
                if not isinstance(child, str) or not child:
                    raise RemovalRefused(
                        "invalid-record", "A configured folder path is unreadable."
                    )
                result.append((base / child).resolve())
            else:
                result.extend(_paths(child, base))
    elif isinstance(value, list):
        for child in cast("list[object]", value):
            result.extend(_paths(child, base))
    return result


def _user_paths(root: Path) -> list[Path]:
    library = Path(library_root(root))
    result = [
        library.resolve(),
        dinkster_home().resolve(),
        (root / "engine-state").resolve(),
        (Path.home() / "Dinkster/Models").resolve(),
    ]
    for directory, names in (
        (dinkster_home(), ("model-settings.json",)),
        (library, ("mounts.toml", "project-folders.json", "settings.json")),
    ):
        for name in names:
            path = directory / name
            if path.exists():
                _unlinked(path)
                value = (
                    tomllib.loads(path.read_text(encoding="utf-8"))
                    if path.suffix == ".toml"
                    else read_document(path)
                )
                result.extend(_paths(value, root))
    for path, query in (
        (dinkster_home() / "model-settings.sqlite", "SELECT document FROM preferences"),
        (library / "records.sqlite", "SELECT document FROM settings_records"),
    ):
        if path.exists():
            _unlinked(path)
            with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
                for (document,) in db.execute(query):
                    result.extend(_paths(json.loads(document), root))
    for path in (root / "builds").glob("*/development-sources.json"):
        _unlinked(path)
        selection = read_document(path)
        for row in cast("list[dict[str, object]]", selection.get("sources", [])):
            if row.get("live"):
                result.extend(_paths(row, root))
    return result


def _tree_size(tree: Path) -> int | None:
    size = 0
    try:
        for directory, dirs, files in os.walk(tree, followlinks=False, onerror=_walk_error):
            for name in (*dirs, *files):
                path = Path(directory) / name
                if path.is_symlink() or path.is_junction():
                    if not path.resolve().is_relative_to(tree.parent.parent):
                        raise RemovalRefused(
                            "linked-path", f"Software links outside its installation: {path}"
                        )
                elif path.is_file():
                    size += path.stat().st_size
        return size
    except OSError:
        return None


def _guard_tree(tree: Path, root: Path) -> None:
    _unlinked(tree)
    if not tree.exists():
        return
    for directory, dirs, files in os.walk(tree, followlinks=False, onerror=_walk_error):
        for name in (*dirs, *files):
            path = Path(directory) / name
            if (path.is_symlink() or path.is_junction()) and not path.resolve().is_relative_to(
                root
            ):
                raise RemovalRefused(
                    "linked-path", f"Software links outside its installation: {path}"
                )


def _walk_error(error: OSError) -> None:
    raise error


def _parked(root: Path, tree: Path) -> Path:
    return root / ".removal" / (tree.parent.name + "-" + tree.name)


def _removal_record(root: Path) -> dict[str, object] | None:
    path = root / "removal.json"
    _unlinked(path)
    if not path.exists():
        return None
    value = read_document(path)
    roots = value.get("roots")
    if (
        value.get("format") != "dinkster.removal/1"
        or value.get("stage") not in {"preparing", "deleting", "complete", "rolled-back"}
        or not isinstance(roots, list)
        or not roots
        or any(
            not isinstance(name, str)
            or len(Path(name).parts) != 2
            or Path(name).parts[0] not in {"builds", "scratch"}
            or not Path(name).parts[1].isdecimal()
            or str(int(Path(name).parts[1])) != Path(name).parts[1]
            for name in cast("list[object]", roots)
        )
    ):
        raise RemovalRefused("invalid-record", "The removal recovery record is invalid.")
    return value


def _rollback(root: Path, record: dict[str, object]) -> None:
    for name in cast("list[str]", record["roots"]):
        tree = root / name
        parked = _parked(root, tree)
        _unlinked(tree)
        _unlinked(parked)
        if parked.exists():
            if tree.exists():
                raise RemovalRefused(
                    "removal-needs-repair", "Both original and quarantined software exist."
                )
            durable_rename(parked, tree)
    quarantine = root / ".removal"
    if quarantine.exists():
        quarantine.rmdir()
    record["stage"] = "rolled-back"
    write_document(root / "removal.json", record)


def require_complete_installation(root: Path) -> None:
    """Runtime callers must not start partially removed software after an interruption."""
    if not os.path.lexists(root / "removal.json"):
        return
    record = _removal_record(root)
    if record is not None and record["stage"] != "rolled-back":
        raise RemovalRefused(
            "removal-needs-repair",
            "Review and retry Remove installation to recover the recorded removal.",
        )


def removal_facts(root: Path) -> dict[str, object]:
    if (context := installation_context(root)) is not None:
        facts = cast("dict[str, object]", context.call(root, "removal-facts"))
        facts["root"] = str(root)
        return facts
    facts: dict[str, object] = {
        "operation": "remove",
        "root": str(root),
        "sizeBytes": None,
        "deletedManagedSoftware": [],
        "retainedUserFiles": [],
        "retainedSharedSoftware": [],
        "folder": {"path": str(root), "removeIfEmpty": True},
        "refusal": None,
    }
    try:
        _unlinked(root)
        _unlinked(root / "environment.json")
        _unlinked(registry_path())
        record: dict[str, object] | None = _removal_record(root)
        pending = record is not None and record["stage"] in {"preparing", "deleting", "complete"}
        if pending:
            assert record is not None
            trees = [root / name for name in cast("list[str]", record["roots"])]
            facts["recovery"] = {
                "stage": record["stage"],
                "journalDigest": content_digest(root / "removal.json"),
            }
        else:
            trees = _generations(root)
            trees.extend(
                root / "scratch" / tree.name
                for tree in tuple(trees)
                if (root / "scratch" / tree.name).exists()
            )
        users = _user_paths(root)
        pointer = root / "store"
        _unlinked(pointer)
        store = Path(pointer.read_text(encoding="utf-8").strip())
        if not store.is_absolute() or ".." in store.parts:
            raise RemovalRefused("invalid-record", "The store path must be absolute.")
        _unlinked(store)
        _unlinked(store / "projects.json")
        if store.is_relative_to(root) or root.is_relative_to(store):
            raise RemovalRefused("invalid-record", "The store and installation must be separate.")
        peers: list[dict[str, str]] = []
        references = store_projects(store)
        if str(root) not in references:
            raise RemovalRefused("unknown-installation", "The installation is not registered.")
        all_references = {
            name: Path(registered)
            for registered in registered_stores().values()
            for name in store_projects(Path(registered))
        }
        for name, peer_store in all_references.items():
            peer = Path(name)
            if peer == root:
                continue
            try:
                _unlinked(peer)
                _unlinked(peer / "environment.json")
                settings = read_document(peer / "environment.json")
                _unlinked(peer / "store")
                if (peer / "store").read_text(encoding="utf-8").strip() != str(peer_store):
                    raise EnvironmentError("peer store reference disagrees")
                _generations(peer)
                users.extend(_user_paths(peer))
                if peer_store == store:
                    peers.append({"root": name, "name": str(settings.get("name") or peer.name)})
            except (OSError, ValueError, sqlite3.Error) as error:
                raise RemovalRefused("peer-reference-unreadable", str(error)) from error
        for tree in trees:
            _unlinked(tree)
            _unlinked(_parked(root, tree))
            if any(
                user.is_relative_to(tree) or user.is_relative_to(_parked(root, tree))
                for user in users
            ):
                raise RemovalRefused(
                    "user-location-inside-software", f"A configured user location is inside {tree}."
                )
            _guard_tree(_parked(root, tree) if pending and not tree.exists() else tree, root)
        deleted = [
            {
                "path": str(tree),
                "sizeBytes": _tree_size(
                    _parked(root, tree) if pending and not tree.exists() else tree
                ),
            }
            for tree in trees
        ]
        facts["deletedManagedSoftware"] = deleted
        facts["sizeBytes"] = (
            sum(cast("int", row["sizeBytes"]) for row in deleted)
            if all(row["sizeBytes"] is not None for row in deleted)
            else None
        )
        facts["retainedUserFiles"] = [
            {"path": str(path), "reason": "outside-managed-software"}
            for path in sorted(root.iterdir())
            if path.name not in {"builds", ".removal"}
        ]
        facts["retainedUserFiles"] = [
            *cast("list[dict[str, object]]", facts["retainedUserFiles"]),
            *(
                {"path": str(path), "reason": "configured-user-location"}
                for path in sorted(set(users))
                if not path.is_relative_to(root)
            ),
        ]
        facts["retainedSharedSoftware"] = [
            {"path": str(store), "reason": "shared-store", "installations": peers}
        ]
    except (OSError, ValueError, sqlite3.Error) as error:
        facts["refusal"] = {
            "code": getattr(error, "code", "managed-roots-unavailable"),
            "message": str(error),
        }
    return facts


def remove_installation(
    root: Path, reviewed: dict[str, object], progress: Path
) -> dict[str, object]:
    """Keep registration until destructive work succeeds; journals survive all failures."""
    if (context := installation_context(root)) is not None:
        result = cast(
            "dict[str, object]",
            context.call(root, "remove-installation", reviewed, context.guest_path(str(progress))),
        )
        if result.get("status") == "error":
            raise RemovalRefused(cast("str", result["errorCode"]), cast("str", result["message"]))
        return result

    def observe(stage: str, completed: int, total: int) -> None:
        if stage != "deleting-software" and progress.with_name(progress.name + ".cancel").exists():
            raise PreparationCancelled("Removal cancelled")
        write_document(progress, {"stage": stage, "completed": completed, "total": total})

    with observe_preparation(observe), ExitStack() as locks:
        _unlinked(root)
        locks.enter_context(writer_lock(registry_path().parent))
        stores = sorted({Path(value) for value in registered_stores().values()})
        for store in stores:
            _unlinked(store)
            locks.enter_context(writer_lock(store))
        peers = {Path(name) for store in stores for name in store_projects(store)}
        for peer in sorted(peers | {root}):
            _unlinked(peer)
            locks.enter_context(writer_lock(peer))
        locks.enter_context(generation_runtime_lock(root))
        current = removal_facts(root)
        if current["refusal"] is not None:
            refusal = cast("dict[str, str]", current["refusal"])
            raise RemovalRefused(refusal["code"], refusal["message"])
        if any(
            current.get(key) != reviewed.get(key)
            for key in ("deletedManagedSoftware", "retainedSharedSoftware", "recovery")
        ):
            raise RemovalRefused("plan-changed", "The removal changed. Review a new plan.")
        trees = [
            Path(cast("str", row["path"]))
            for row in cast("list[dict[str, object]]", current["deletedManagedSoftware"])
        ]
        record: dict[str, object] | None = _removal_record(root)
        if record is not None and record["stage"] == "preparing":
            _rollback(root, record)
        deleting = record is not None and record["stage"] in {"deleting", "complete"}
        try:
            for tree in trees:
                if tree.parent.name != "builds":
                    continue
                for engine in engine_assignments(root, int(tree.name)):
                    preparation_progress("stopping-engines")
                    stop_engine(root, cast("str", engine["name"]), generation=int(tree.name))
                if any(row["running"] for row in engine_assignments(root, int(tree.name))):
                    raise EnvironmentError("An engine is still running")
        except (OSError, ValueError) as error:
            raise RemovalRefused("stop-refused", str(error)) from error
        if dinkster_home().exists():
            locks.enter_context(
                FileLock(
                    dinkster_home() / "model-settings.lock", timeout=3, preserve_lock_file=True
                )
            )
        libraries = {Path(library_root(peer)) for peer in peers | {root}}
        for database in sorted(
            {
                dinkster_home() / "model-settings.sqlite",
                *(library / "records.sqlite" for library in libraries),
            }
        ):
            if database.exists():
                _unlinked(database)
                connection = locks.enter_context(
                    closing(sqlite3.connect(database.as_uri() + "?mode=rw", uri=True, timeout=3))
                )
                connection.execute("BEGIN IMMEDIATE")
        # Engines may save preferences while stopping; recheck after their confirmed exit.
        checked = removal_facts(root)
        if checked["refusal"] is not None:
            reason = cast("dict[str, str]", checked["refusal"])
            raise RemovalRefused(reason["code"], reason["message"])
        journal = root / "removal.json"
        quarantine = root / ".removal"
        _unlinked(quarantine)
        if quarantine.exists() and not deleting:
            raise RemovalRefused("removal-needs-repair", "The removal quarantine already exists.")
        if not deleting:
            record = {
                "format": "dinkster.removal/1",
                "stage": "preparing",
                "roots": [str(p.relative_to(root)) for p in trees],
            }
            write_document(journal, record)
            quarantine.mkdir()
            try:
                for index, tree in enumerate(trees):
                    preparation_progress("preparing-removal", index, len(trees))
                    _unlinked(tree)
                    durable_rename(tree, _parked(root, tree))
                    _guard_tree(_parked(root, tree), root)
                preparation_progress("preparing-removal", len(trees), len(trees))
            except BaseException:
                _rollback(root, record)
                raise
        assert record is not None
        record["stage"] = "deleting"
        write_document(journal, record)
        # Cancellation ends at this durable boundary; deleted software cannot be rolled back.
        for index, tree in enumerate(trees):
            preparation_progress("deleting-software", index, len(trees))
            parked = _parked(root, tree)
            if parked.exists():
                shutil.rmtree(parked)
        if quarantine.exists():
            quarantine.rmdir()
        store = Path((root / "store").read_text(encoding="utf-8").strip())
        record["stage"] = "complete"
        write_document(journal, record)
        result: dict[str, object] = {
            "status": "applied",
            "retainedUserFiles": [
                {"path": str(path), "reason": "outside-managed-software"}
                for path in sorted(root.iterdir())
            ],
        }
        write_document(
            store / "projects.json",
            {
                "format": "dinkster.store/1",
                "projects": [name for name in store_projects(store) if name != str(root)],
            },
        )
        return result
