"""Local selection for the internal CPU image probe. No listener or default grant."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast
from uuid import UUID, uuid4

from .environment_runtime import engine_provenance
from .environment_state import (
    Generation,
    content_digest,
    interpreter,
    read_current,
    read_document,
    update_selection_identity,
)
from .environment_stores import installation_id
from .home import known_installations
from .home_context import installation_context

if TYPE_CHECKING:
    from pathlib import Path

    from .home import Home


class HomeCpuSelection:
    """Pin one explicitly approved selection. Run blocking checks off the Home loop."""

    def __init__(self, home: Home, identity: str, owner: str) -> None:
        record = home.enrollment.active(identity)
        target = home.target
        if not record or record["subject"] != owner or not target or target.engine != "main":
            raise PermissionError
        self._home = home
        self._record = record
        self._target = target
        self._epoch = home.selection_epoch
        root = target.root
        if installation_context(root) is not None or root not in known_installations():
            raise PermissionError
        self._number = read_current(root)
        if self._number is None:
            raise PermissionError
        self._build = root / "builds" / str(self._number)
        self._manifest = self._build / "pack-sources/dinkster-nodes-dev/dinkster-pack.toml"
        self._selection = update_selection_identity(root)
        self._pointer = installation_id(root)
        self._runtime = engine_provenance(root, target.engine, owner=home.home_id)
        # Only these opaque, selection-local handles leave the host.
        self._handles = uuid4(), uuid4()
        self._withdrawn = False
        if not self._runtime or self.eligible(UUID(record["id"])) is None:
            raise PermissionError

    def eligible(self, enrollment: UUID) -> tuple[UUID, UUID] | None:
        if self._withdrawn or str(enrollment) != self._record["id"]:
            return None
        try:
            if self._current():
                return self._handles
        except (OSError, ValueError):
            pass
        # Restoring a removed registration must not revive an observed withdrawal.
        self._withdrawn = True
        return None

    def _current(self) -> bool:
        home, root = self._home, self._target.root
        if home.target != self._target or home.selection_epoch != self._epoch:
            return False
        if root not in known_installations() or installation_id(root) != self._pointer:
            return False
        build = self._build
        snapshot = Generation.read(build / "build.json")
        if snapshot.number != self._number or snapshot.variant not in {"linux-cpu", "win-cpu"}:
            return False
        files = dict(snapshot.files)
        pack = self._manifest.parent
        lock = read_document(build / "dinkster.lock")
        entries = lock.get("packs")
        if lock.get("format") != "dinkster.lock/1" or not isinstance(entries, list):
            return False
        rows = cast("list[object]", entries)
        if len(rows) != 1 or not isinstance(rows[0], dict):
            return False
        entry = cast("dict[str, object]", rows[0])
        if (
            entry.get("pack") != pack.name
            or entry.get("publisher") != "dinkster"
            or entry.get("claims") != ["dev"]
        ):
            return False
        source = pack / "src/dinkster_nodes_dev"
        required = (
            self._manifest,
            pack / "settings.schema.json",
            source / "image.py",
            source / "__init__.py",
        )
        prefix = pack.relative_to(build).as_posix() + "/"
        recorded = {build / name for name in files if name.startswith(prefix)}
        if not recorded.issuperset(required) or not recorded.issuperset(source.glob("*.py")):
            return False
        for path in (interpreter(build), build / "dinkster.lock", *recorded):
            expected = files.get(path.relative_to(build).as_posix())
            if (
                not expected
                or path.resolve(strict=True) != path
                or content_digest(path) != expected
            ):
                return False
        return (
            engine_provenance(root, self._target.engine, owner=home.home_id) == self._runtime
            and update_selection_identity(root) == self._selection
            and read_current(root) == self._number
            and home.enrollment.permits(self._record)
            and home.link.state == "ready"
            and home.target == self._target
            and home.selection_epoch == self._epoch
        )

    def probe_files(self, enrollment: UUID, handles: tuple[UUID, UUID]) -> tuple[Path, Path]:
        current = self.eligible(enrollment)
        if current is None or current != handles:
            raise PermissionError
        return interpreter(self._build), self._manifest
