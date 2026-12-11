"""Machine authority resolved at the public entry, separate from project grants."""

from __future__ import annotations

import json
import re
import sqlite3
from collections.abc import Mapping
from contextlib import closing
from pathlib import Path

from dinkster_security.principals import Principal

MACHINE_PERMISSIONS = frozenset(
    {"manage-storage", "manage-software", "control-engine", "see-machine-details", "manage-access"}
)
ACCESS_LEVELS = frozenset({"locked", "this-computer-only", "signed-in-people", "open"})


class MachineAccessPolicy:
    """Startup level and explicit grants bound to an issuer and person."""

    def __init__(
        self,
        level: str = "this-computer-only",
        *,
        grants: Mapping[tuple[str | None, str], frozenset[str]] | None = None,
        path: Path | None = None,
    ) -> None:
        if level not in ACCESS_LEVELS:
            raise ValueError("unknown machine access level")
        self.level = level
        self._path = path
        self._grants: dict[tuple[str | None, str], frozenset[str]] = {}
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            with closing(sqlite3.connect(path)) as database, database:
                database.execute(
                    "CREATE TABLE IF NOT EXISTS machine_permissions ("
                    "issuer TEXT NOT NULL, principal_id TEXT NOT NULL, permission TEXT NOT NULL, "
                    "PRIMARY KEY (issuer, principal_id, permission))"
                )
        for (issuer, principal_id), permissions in (grants or {}).items():
            self.set_permissions(issuer, principal_id, permissions)

    def set_permissions(
        self, issuer: str | None, principal_id: str, permissions: frozenset[str]
    ) -> None:
        if not principal_id or not permissions <= MACHINE_PERMISSIONS:
            raise ValueError("invalid machine permission grant")
        if self._path is not None:
            with closing(sqlite3.connect(self._path)) as database, database:
                database.execute(
                    "DELETE FROM machine_permissions WHERE issuer = ? AND principal_id = ?",
                    (json.dumps(issuer), principal_id),
                )
                database.executemany(
                    "INSERT INTO machine_permissions (issuer, principal_id, permission) "
                    "VALUES (?, ?, ?)",
                    [(json.dumps(issuer), principal_id, permission) for permission in permissions],
                )
            return
        self._grants[issuer, principal_id] = frozenset(permissions)

    def permissions_for(
        self, principal: Principal, *, local_to_machine: bool, authenticated: bool
    ) -> frozenset[str]:
        if (
            self.level == "locked"
            or principal.kind != "human"
            or principal.delegation_id is not None
        ):
            return frozenset()
        if self.level == "open" or local_to_machine:
            return MACHINE_PERMISSIONS
        if self.level == "signed-in-people" and authenticated:
            if self._path is not None:
                with closing(sqlite3.connect(self._path)) as database:
                    rows = database.execute(
                        "SELECT permission FROM machine_permissions "
                        "WHERE issuer = ? AND principal_id = ?",
                        (json.dumps(principal.issuer), principal.principal_id),
                    ).fetchall()
                return frozenset(row[0] for row in rows)
            return self._grants.get((principal.issuer, principal.principal_id), frozenset())
        return frozenset()


_MANAGER_ROUTES = {
    ("GET", "/supervisor/status"): "see-machine-details",
    ("GET", "/supervisor/installs"): "see-machine-details",
    ("POST", "/supervisor/restart"): "control-engine",
    ("POST", "/supervisor/shutdown"): "control-engine",
    ("GET", "/supervisor/folders/places"): "manage-storage",
    ("GET", "/supervisor/folders"): "manage-storage",
    ("POST", "/supervisor/folders/create"): "manage-storage",
    ("GET", "/supervisor/installations"): "see-machine-details",
    ("PUT", "/supervisor/installations/name"): "manage-software",
    ("GET", "/supervisor/installations/facts"): "see-machine-details",
    ("GET", "/supervisor/installations/space"): "see-machine-details",
    ("GET", "/supervisor/installations/git-refs"): "manage-software",
    ("POST", "/supervisor/installations/move/plan"): "manage-software",
    ("POST", "/supervisor/installations/move"): "manage-software",
    ("POST", "/supervisor/installations/remove/plan"): "manage-software",
    ("POST", "/supervisor/installations/remove"): "manage-software",
    ("POST", "/supervisor/installations/development/plan"): "manage-software",
    ("POST", "/supervisor/installations/development"): "manage-software",
    ("GET", "/supervisor/installations/usage"): "see-machine-details",
    ("POST", "/supervisor/installations/folder"): "manage-storage",
    ("GET", "/supervisor/installations/history"): "see-machine-details",
    ("GET", "/supervisor/installations/packs"): "see-machine-details",
    ("GET", "/supervisor/installations/sandbox"): "see-machine-details",
    ("PUT", "/supervisor/installations/sandbox"): "manage-software",
    ("GET", "/supervisor/installations/sandbox/readiness"): "see-machine-details",
    ("GET", "/supervisor/installations/packs/internet"): "see-machine-details",
    ("POST", "/supervisor/installations/packs/internet"): "manage-software",
    ("DELETE", "/supervisor/installations/packs/internet"): "manage-software",
    ("POST", "/supervisor/engine"): "control-engine",
    ("POST", "/supervisor/engine/restart"): "control-engine",
    ("POST", "/supervisor/engine/stop"): "control-engine",
    ("GET", "/supervisor/engine/log"): "see-machine-details",
    ("GET", "/supervisor/setup"): "manage-software",
    ("GET", "/supervisor/installations/update"): "manage-software",
    ("POST", "/supervisor/installations/update"): "manage-software",
    ("GET", "/supervisor/installations/check"): "manage-software",
    ("POST", "/supervisor/installations/check"): "manage-software",
    ("GET", "/supervisor/installations/cleanup"): "manage-storage",
    ("POST", "/supervisor/installations/cleanup"): "manage-storage",
    ("GET", "/supervisor/installations/restore"): "manage-software",
    ("POST", "/supervisor/installations/restore"): "manage-software",
    ("POST", "/supervisor/setup"): "manage-software",
    ("GET", "/supervisor/setup/active"): "see-machine-details",
}
_MANAGER_ROUTE_PATTERNS = {
    ("POST", r"/supervisor/installs/[^/]+/start"): "control-engine",
    ("POST", r"/supervisor/installs/[^/]+/stop"): "control-engine",
    ("POST", r"/supervisor/installs/[^/]+/restart"): "control-engine",
    ("POST", r"/supervisor/projects/[^/]+/folder"): "manage-storage",
    ("GET", r"/supervisor/setup/[^/]+"): "see-machine-details",
    ("DELETE", r"/supervisor/setup/[^/]+"): "manage-software",
    ("GET", r"/supervisor/installations/jobs/[^/]+"): "see-machine-details",
    ("DELETE", r"/supervisor/installations/jobs/[^/]+"): "manage-software",
}


def required_machine_permission(method: str, path: str) -> str | None:
    """Classify manager actions without inferring authority from project settings."""
    method = "GET" if method == "HEAD" else method
    permission = _MANAGER_ROUTES.get((method, path))
    if permission is not None:
        return permission
    return next(
        (
            permission
            for (verb, pattern), permission in _MANAGER_ROUTE_PATTERNS.items()
            if verb == method and re.fullmatch(pattern, path)
        ),
        None,
    )
