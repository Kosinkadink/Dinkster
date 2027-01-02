"""Journaled generation activation and deterministic interruption recovery."""

from __future__ import annotations

import json
import re
import shutil
import socket
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import cast

from dinkster_store.library_lock import engine_lock
from dinkster_store.primitives import filesystem_path, read_bytes

from .environment_history import prepare_entry, publish_entry, record_failed_restore
from .environment_runtime import (
    check_library_compatibility,
    check_sampling_compatibility,
    engine_assignments,
    preserve_stopped_engine,
    require_idle,
    start_engine,
    stop_engine,
    validate_assignment,
)
from .environment_sandbox import read_sandbox_settings
from .environment_state import (
    EnvironmentError,
    Generation,
    Journal,
    atomic_write,
    durable_rename,
    durable_unlink,
    journal_paths,
    read_current,
    read_document,
    set_current,
)
from .environment_stores import restore_setup_registration


def next_generation(root: Path) -> int:
    """Never reuse the number of a successfully published tree after collection."""
    numbers = [int(path.name) for path in (root / "builds").glob("*") if path.name.isdecimal()]
    for path in journal_paths(root):
        journal = Journal.read(path)
        if journal.stage == "complete":
            numbers.append(journal.target)
    return max(numbers, default=0) + 1


def previous_activation(root: Path, current: int) -> Journal | None:
    """Find the actual successful predecessor, ignoring collection and failed attempts."""
    for path in sorted(journal_paths(root), reverse=True):
        journal = Journal.read(path)
        if (
            journal.operation in {"update", "rollback", "repair", "restore"}
            and journal.stage == "complete"
            and journal.target == current
            and journal.previous is not None
        ):
            return journal
    return None


def activation_status(root: Path) -> dict[str, object]:
    """Describe the last activation without recovering or changing software."""
    for path in sorted(journal_paths(root), reverse=True):
        journal = Journal.read(path)
        if journal.operation not in {"setup", "update", "rollback", "repair", "restore"}:
            continue
        if journal.stage == "complete":
            state, action = "applied", "Inspect the selected snapshot before starting new work."
        elif journal.stage == "rolled-back":
            state = (
                "cancelled"
                if journal.error in {"pack preparation cancelled", "setup cancelled"}
                else "failed"
            )
            action = "Current selection was restored; request and approve a new repair plan."
        else:
            state, action = "interrupted", "Run an explicit environment repair before retrying."
        return {
            "state": state,
            "operation": journal.operation,
            "previous": journal.previous,
            "target": journal.target,
            "current": read_current(root),
            "error": journal.error,
            "action": action,
        }
    return {"state": "not-attempted", "action": "Preview a repair before approving any change."}


def begin_setup(
    root: Path,
    target: int,
    port: int,
    gpus: tuple[str, ...] = (),
    *,
    name: str = "main",
    registration: dict[str, object] | None = None,
    start: bool = True,
) -> Path:
    """Record the initial binding before construction; caller holds the writer lock."""
    if read_current(root) is not None:
        raise EnvironmentError("environment already has an active snapshot")
    if any(Journal.read(path).incomplete for path in journal_paths(root)):
        raise EnvironmentError("incomplete environment operation requires recovery first")
    if (root / "builds" / str(target)).exists():
        raise EnvironmentError("new snapshot target already exists")
    validate_assignment(target, name, port, gpus)
    require_idle(root)
    binding: dict[str, object] = {
        "name": name,
        "port": port,
        "targetPort": port,
        "gpus": list(gpus),
        "running": start,
    }
    path = root / "journal" / f"{time.time_ns()}.json"
    Journal(
        "setup", None, target, "planned", bindings=(binding,), setup_registration=registration
    ).write(path)
    return path


def begin_activation(
    root: Path,
    target: int,
    operation: str,
    *,
    project_settings: dict[str, str] | None = None,
    restored_from: int | None = None,
) -> Path:
    """Persist prior bindings before building; caller holds the project writer lock."""
    if operation not in {"update", "rollback", "repair", "restore"}:
        raise EnvironmentError("activation requires update, restore previous, repair or restore")
    previous = read_current(root)
    if previous is None or previous == target:
        raise EnvironmentError("activation requires distinct previous and target snapshots")
    if any(Journal.read(path).incomplete for path in journal_paths(root)):
        raise EnvironmentError("incomplete environment operation requires recovery first")
    target_root = root / "builds" / str(target)
    if target_root.exists():
        raise EnvironmentError("new snapshot target already exists")
    require_idle(root)
    bindings = engine_assignments(root, previous)
    stopped_ports = {binding["port"] for binding in bindings if not binding["running"]}
    sockets: list[socket.socket] = []
    try:
        for binding in bindings:
            if not binding["running"]:
                binding["targetPort"] = binding["port"]
                continue
            while True:
                sock = socket.socket()
                sockets.append(sock)
                sock.bind(("127.0.0.1", 0))
                if sock.getsockname()[1] not in stopped_ports:
                    break
            binding["targetPort"] = sock.getsockname()[1]
        path = root / "journal" / f"{time.time_ns()}.json"
        Journal(
            operation,
            previous,
            target,
            "planned",
            bindings=tuple(bindings),
            project_settings=project_settings,
            restored_from=restored_from,
        ).write(path)
        Journal.read(path)
        return path
    finally:
        for sock in sockets:
            sock.close()


def _handoff_state(state: Path, journal: Path, *, restore: bool) -> None:
    """Keep the original files until the replacement commits at the same working path."""
    saved = state / f".handoff-{journal.stem}"
    marker = (saved if restore else state) / "state.json"
    if any(p.is_symlink() or p.is_junction() for p in (state.parent, state, saved, marker)):
        raise EnvironmentError("engine state handoff must not follow links")
    if not marker.is_file():
        return
    with engine_lock(state, "managed state selection", timeout=3):
        directory = read_document(marker).get("directory")
        if not isinstance(directory, str) or not re.fullmatch(r"working-[a-f0-9]{32}", directory):
            raise EnvironmentError("invalid engine state selection")
        working, original = state / directory, saved / directory
        if any(p.is_symlink() or p.is_junction() for p in (working, original)):
            raise EnvironmentError("engine working state must not be linked")
        if restore and not original.is_dir():
            # A prior recovery may already have restarted the predecessor.
            return
        with engine_lock(state, "managed working state", filename=f".{directory}.lock"):
            if restore:
                atomic_write(state / "state.json", read_bytes(marker))
                if working.exists():
                    durable_rename(working, saved / "failed", replace_existing=False)
                durable_rename(original, working, replace_existing=False)
            else:
                from .environment_move import copy_tree, sync_tree

                saved.mkdir(mode=0o700)
                # Never expose a partial copy as a usable checkpoint.
                try:
                    copy_tree(working, original)
                    sync_tree(original)
                    atomic_write(saved / "state.json", read_bytes(marker))
                except OSError:
                    shutil.rmtree(filesystem_path(saved), ignore_errors=True)
                    raise


def activate(root: Path, path: Path, *, revalidate: Callable[[], None]) -> None:
    """Check helper-era candidates beside the old engine; recover on failure."""
    journal = Journal.read(path)
    if not journal.incomplete or journal.operation not in {
        "setup",
        "update",
        "rollback",
        "repair",
        "restore",
    }:
        raise EnvironmentError("journal does not describe a pending snapshot activation")
    if read_current(root) != journal.previous:
        raise EnvironmentError("current changed after activation was planned")
    try:
        target_root = root / "builds" / str(journal.target)
        generation = Generation.read(target_root / "build.json")
        if generation.number != journal.target or generation.drift(target_root):
            raise EnvironmentError("target snapshot is incomplete or has drift")
        sandbox = (root / "pack-sandbox.json").exists() and read_sandbox_settings(root)[
            "sandboxPacks"
        ]
        check_sampling_compatibility(target_root, generation, sandbox=sandbox)
        from .environment_tools import library_command

        manifest = target_root / "engine-manifest.json"
        target_manifest = read_document(manifest) if manifest.is_file() else {}
        provenance = target_root / "artifact-sources.json"
        channel: object = read_document(provenance).get("channel") if provenance.is_file() else None
        library_command(
            root,
            target_manifest,
            sources=json.loads(journal.project_settings["target"])
            if journal.project_settings is not None
            else None,
            expected_tools=cast(
                "dict[str, object] | None", cast("dict[str, object]", channel).get("tools")
            )
            if isinstance(channel, dict)
            else None,
        )
        previous_manifest = root / "builds" / str(journal.previous) / "engine-manifest.json"
        target_capabilities = target_manifest.get("capabilities", [])
        previous_capabilities: object = (
            read_document(previous_manifest).get("capabilities", [])
            if previous_manifest.is_file()
            else []
        )
        # Earlier helper engines still take the library's exclusive lifetime lock.
        overlap = (
            isinstance(target_capabilities, list)
            and "library-helper/1" in target_capabilities
            and "library-overlap/1" in target_capabilities
            and "library-move-health/2" in target_capabilities
            and isinstance(previous_capabilities, list)
            and "library-helper/1" in previous_capabilities
            and "library-overlap/1" in previous_capabilities
        )
        if journal.history_entry is None:
            journal = replace(
                journal,
                history_entry=prepare_entry(
                    root, target_root, operation=path.stem, reason=journal.operation
                ),
            )
        check_library_compatibility(root, journal.target)
        require_idle(root)
        journal = replace(journal, stage="starting")
        journal.write(path)

        def start_running(journal: Journal, *, probe: bool) -> Journal:
            for binding in journal.bindings:
                if not binding["running"]:
                    continue
                start_engine(
                    root,
                    journal.target,
                    cast("str", binding["name"]),
                    cast("int", binding["targetPort"]),
                    tuple(cast("list[str]", binding["gpus"])),
                    activation_journal=path,
                    replacing_generation=journal.previous,
                    sandbox_packs=binding.get("sandboxPacks") is True,
                    move_health=probe,
                )
                journal = Journal.read(path)
            return journal

        if overlap:
            # Keep clients on the previous engine until the isolated probe passes.
            journal = start_running(journal, probe=True)
            revalidate()
            for binding in journal.bindings:
                if binding["running"]:
                    stop_engine(root, cast("str", binding["name"]), generation=journal.target)
            require_idle(root)
        for binding in journal.bindings:
            if journal.previous is None:
                continue
            if binding["running"]:
                stop_engine(root, cast("str", binding["name"]), generation=journal.previous)
                if overlap:
                    _handoff_state(
                        root / "engine-state" / str(binding["name"]), path, restore=False
                    )
            else:
                preserve_stopped_engine(
                    root,
                    cast("str", binding["name"]),
                    journal.previous,
                    journal.target,
                    cast("int", binding["targetPort"]),
                )
        journal = start_running(journal, probe=False)
        if not overlap:
            revalidate()
        require_idle(root)
        journal = replace(journal, stage="switching")
        journal.write(path)
        if journal.project_settings is not None:
            atomic_write(root / "environment.json", journal.project_settings["target"])
        set_current(root, journal.target)
        replace(journal, stage="complete").write(path)
    except Exception as exc:
        replace(Journal.read(path), error=str(exc)).write(path)
        recover_activation(root, path)
        raise
    assert journal.history_entry is not None
    _discard_handoffs(root, path, journal)
    publish_entry(root, journal.history_entry)


def _discard_handoffs(root: Path, path: Path, journal: Journal) -> None:
    for binding in journal.bindings:
        if binding["running"] and journal.previous is not None:
            state = root / "engine-state" / str(binding["name"])
            saved = state / f".handoff-{path.stem}"
            if any(p.is_symlink() or p.is_junction() for p in (state.parent, state, saved)):
                continue
            if (saved / "state.json").is_file():
                shutil.rmtree(filesystem_path(saved), ignore_errors=True)


def recover_activation(root: Path, path: Path) -> None:
    """Restore state; caller holds project and any recorded registry/store locks."""
    journal = Journal.read(path)
    if not journal.incomplete:
        if journal.stage == "complete" and journal.history_entry is not None:
            _discard_handoffs(root, path, journal)
            publish_entry(root, journal.history_entry)
        return
    if journal.operation not in {"setup", "update", "rollback", "repair", "restore"}:
        raise EnvironmentError("journal operation does not support activation recovery")
    if (journal.previous is None) != (journal.operation == "setup"):
        raise EnvironmentError("journal previous snapshot does not match its operation")
    if read_current(root) not in {journal.previous, journal.target}:
        raise EnvironmentError("current does not match interrupted activation")
    if journal.project_settings is not None and journal.stage == "switching":
        actual = read_bytes(root / "environment.json").decode("utf-8")
        if actual not in journal.project_settings.values():
            raise EnvironmentError("environment settings changed during interrupted selection")
    for binding in journal.bindings:
        stop_engine(root, cast("str", binding["name"]), generation=journal.target)
    if journal.project_settings is not None and journal.stage == "switching":
        atomic_write(root / "environment.json", journal.project_settings["previous"])
    if journal.previous is None:
        durable_unlink(root / "current")
    else:
        set_current(root, journal.previous)
    for binding in journal.bindings:
        if binding["running"] and journal.previous is not None:
            _handoff_state(root / "engine-state" / str(binding["name"]), path, restore=True)
            start_engine(
                root,
                journal.previous,
                cast("str", binding["name"]),
                cast("int", binding["port"]),
                tuple(cast("list[str]", binding["gpus"])),
                replacing_generation=journal.previous,
                sandbox_packs=binding.get("sandboxPacks") is True,
            )
    target_root = root / "builds" / str(journal.target)
    if target_root.exists() and (
        journal.operation != "rollback" or journal.restored_from is not None
    ):
        shutil.rmtree(filesystem_path(target_root))
    if journal.setup_registration is not None:
        restore_setup_registration(root, journal.setup_registration)
    if journal.restored_from is not None:
        record_failed_restore(
            root,
            path.stem,
            journal.restored_from,
            journal.error or "restore interrupted before successful activation",
        )
    replace(journal, stage="rolled-back").write(path)
    _discard_handoffs(root, path, journal)
