"""Machine authority resolved at the public entry, separate from project grants."""

from __future__ import annotations

import re
from collections.abc import Mapping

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
    ) -> None:
        if level not in ACCESS_LEVELS:
            raise ValueError("unknown machine access level")
        self.level = level
        self._grants: dict[tuple[str | None, str], frozenset[str]] = {}
        for (issuer, principal_id), permissions in (grants or {}).items():
            self.set_permissions(issuer, principal_id, permissions)

    def set_permissions(
        self, issuer: str | None, principal_id: str, permissions: frozenset[str]
    ) -> None:
        if not principal_id or not permissions <= MACHINE_PERMISSIONS:
            raise ValueError("invalid machine permission grant")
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
            return self._grants.get((principal.issuer, principal.principal_id), frozenset())
        return frozenset()


def required_machine_permission(method: str, path: str) -> str | None:
    """Classify manager actions without inferring authority from project settings."""
    if method in {"GET", "HEAD"} and path in {"/supervisor/status", "/supervisor/installs"}:
        return "see-machine-details"
    if method == "POST" and (
        path in {"/supervisor/restart", "/supervisor/shutdown"}
        or re.fullmatch(r"/supervisor/installs/[^/]+/(?:start|stop|restart)", path)
    ):
        return "control-engine"
    return None
