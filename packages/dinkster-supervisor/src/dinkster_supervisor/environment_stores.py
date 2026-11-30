"""One registered data directory per project volume, with explicit project references."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import cast

from .environment_state import (
    EnvironmentError,
    atomic_write,
    durable_unlink,
    read_document,
    write_document,
)


def registry_path() -> Path:
    if os.name == "nt":
        parent = Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData/Local")))
    else:
        parent = Path(os.environ.get("XDG_DATA_HOME", str(Path.home() / ".local/share")))
    if not parent.is_absolute():
        raise EnvironmentError("user data directory must be absolute")
    return parent / "dinkster" / "stores.json"


def volume(path: Path) -> str:
    parent = path.resolve()
    while not parent.exists():
        parent = parent.parent
    return str(parent.stat().st_dev)


def registered_stores(path: Path | None = None) -> dict[str, str]:
    path = path or registry_path()
    if not path.exists():
        return {}
    document = read_document(path)
    if document.get("format") != "dinkster.stores/1" or not isinstance(
        document.get("volumes"), dict
    ):
        raise EnvironmentError("invalid store registry")
    entries = cast("dict[str, object]", document["volumes"])
    if any(
        not key.isdecimal() or not isinstance(value, str) or not Path(value).is_absolute()
        for key, value in entries.items()
    ):
        raise EnvironmentError("store registry requires volume ids and absolute paths")
    return cast("dict[str, str]", entries)


def select_store(root: Path, requested: Path | None) -> Path:
    """Read-only selection; the caller rechecks under the registry writer lock."""
    device = volume(root)
    registered = registered_stores().get(device)
    missing = None
    if registered is not None and not Path(registered).exists():
        missing = registered
        registered = None
    if requested is not None and not requested.is_absolute():
        raise EnvironmentError("--data must be absolute")
    selected = requested or (Path(registered) if registered else root.parent / "dinkster-data")
    selected = selected.resolve()
    root = root.resolve()
    if registered is not None and selected != Path(registered).resolve():
        raise EnvironmentError(f"volume already uses store {registered}")
    if volume(selected) != device:
        raise EnvironmentError("environment and wheel store must be on the same volume")
    if selected.is_relative_to(root) or root.is_relative_to(selected):
        raise EnvironmentError("environment and wheel store must not contain each other")
    if missing is not None:
        print(f"replacing missing registered store {missing} with {selected}", file=sys.stderr)
    return selected


def store_projects(store: Path) -> list[str]:
    path = store / "projects.json"
    if not path.exists():
        return []
    document = read_document(path)
    projects = document.get("projects")
    if document.get("format") != "dinkster.store/1" or not isinstance(projects, list):
        raise EnvironmentError("invalid store environment references")
    values = cast("list[object]", projects)
    if any(not isinstance(value, str) or not Path(value).is_absolute() for value in values):
        raise EnvironmentError("store environment references must be absolute")
    return sorted(set(cast("list[str]", values)))


def store_installations(store: Path) -> dict[str, list[str]]:
    """Stable current-environment pointers and all roots retained for each installation."""
    path = store / "installations.json"
    if not path.exists():
        return {}
    document = read_document(path)
    entries = document.get("installations")
    if document.get("format") != "dinkster.installations/1" or not isinstance(entries, dict):
        raise EnvironmentError("invalid store installations")
    members: set[str] = set()
    for pointer, roots in cast("dict[str, object]", entries).items():
        if (
            not Path(pointer).is_absolute()
            or not isinstance(roots, list)
            or any(
                not isinstance(root, str) or not Path(root).is_absolute()
                for root in cast("list[object]", roots)
            )
        ):
            raise EnvironmentError("installation pointers and environments must be absolute")
        names = cast("list[str]", roots)
        if members.intersection(names):
            raise EnvironmentError("environment belongs to more than one installation")
        members.update(names)
    return cast("dict[str, list[str]]", entries)


def register_installation(store: Path, pointer: Path, roots: list[Path]) -> None:
    """Caller holds the store lock; the release owner switches the pointer atomically."""
    if not pointer.is_absolute():
        raise EnvironmentError("installation pointer must be absolute")
    # Do not resolve the pointer: its identity must survive update and rollback.
    pointer = Path(os.path.abspath(pointer))
    entries = store_installations(store)
    projects = set(store_projects(store))
    members = (set(entries.get(str(pointer), ())) & projects) | {
        str(root.resolve()) for root in roots
    }
    if any(members.intersection(others) for key, others in entries.items() if key != str(pointer)):
        raise EnvironmentError("environment already belongs to another installation")
    if not members.issubset(projects):
        raise EnvironmentError("installation environments must be registered in the same store")
    entries[str(pointer)] = sorted(members)
    write_document(
        store / "installations.json",
        {"format": "dinkster.installations/1", "installations": entries},
    )


def installation_roots(store: Path) -> set[Path]:
    """Unmarked roots stay independent; marked roots follow their active pointer, not age."""
    projects = {Path(root).resolve() for root in store_projects(store)}
    entries = store_installations(store)
    retained = {Path(root).resolve() for roots in entries.values() for root in roots}
    current = {
        selected
        for pointer, roots in entries.items()
        if (selected := Path(pointer).resolve()) in {Path(root).resolve() for root in roots}
    }
    return (projects - retained) | (projects & current)


def register_project(root: Path, store: Path, *, installation: Path | None = None) -> None:
    """Caller holds registry, store and project locks, after journal publication."""
    if select_store(root, store) != store:
        raise EnvironmentError("store selection changed after planning")
    projects = store_projects(store)
    projects.append(str(root.resolve()))
    write_document(
        store / "projects.json", {"format": "dinkster.store/1", "projects": sorted(set(projects))}
    )
    if installation is not None:
        register_installation(store, installation, [root])
    entries = registered_stores()
    entries[volume(root)] = str(store)
    write_document(registry_path(), {"format": "dinkster.stores/1", "volumes": entries})


def unregister_project(root: Path, store: Path) -> None:
    """Caller holds the store lock; a reused path must not inherit release ownership."""
    projects = [project for project in store_projects(store) if project != str(root)]
    installations = store_installations(store)
    changed = {
        pointer: [member for member in members if member != str(root)]
        for pointer, members in installations.items()
    }
    changed = {pointer: members for pointer, members in changed.items() if members}
    if changed != installations:
        write_document(
            store / "installations.json",
            {"format": "dinkster.installations/1", "installations": changed},
        )
    write_document(store / "projects.json", {"format": "dinkster.store/1", "projects": projects})


def setup_registration(root: Path, store: Path) -> dict[str, object]:
    """Snapshot only this setup's metadata ownership while all writer locks are held."""
    registry = registry_path()
    return {
        "store": str(store),
        "registry": str(registry),
        "project": (root / "environment.json").read_bytes().decode("utf-8")
        if (root / "environment.json").exists()
        else None,
        "pointer": (root / "store").read_bytes().decode("utf-8")
        if (root / "store").exists()
        else None,
        "addedProject": str(root) not in store_projects(store),
        "addedVolume": volume(root) not in registered_stores(),
        "previousVolume": registered_stores().get(volume(root)),
        "hadProjects": (store / "projects.json").exists(),
        "hadRegistry": registry.exists(),
    }


def restore_setup_registration(root: Path, snapshot: dict[str, object]) -> None:
    """Undo this setup's additions without restoring stale shared-document snapshots."""
    store = Path(cast("str", snapshot["store"]))
    registry = Path(cast("str", snapshot["registry"]))
    projects = store_projects(store)
    if snapshot["addedProject"]:
        unregister_project(root, store)
        projects = store_projects(store)
        if not projects and not snapshot["hadProjects"]:
            durable_unlink(store / "projects.json")
    entries = registered_stores(registry)
    device = volume(root)
    if snapshot["addedVolume"] and not projects and entries.get(device) == str(store):
        del entries[device]
    elif not projects and entries.get(device) == str(store):
        previous = snapshot.get("previousVolume")
        if isinstance(previous, str):
            entries[device] = previous
    if entries or snapshot["hadRegistry"]:
        write_document(registry, {"format": "dinkster.stores/1", "volumes": entries})
    else:
        durable_unlink(registry)
    for key, name in (("project", "environment.json"), ("pointer", "store")):
        previous = snapshot[key]
        if previous is None:
            durable_unlink(root / name)
        else:
            atomic_write(root / name, cast("str", previous))
