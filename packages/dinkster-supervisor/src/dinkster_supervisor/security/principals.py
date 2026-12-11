"""Request identities shared by the public listener and its engine."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType


@dataclass(frozen=True, slots=True)
class Principal:
    """An authenticated identity with immutable capabilities per scope."""

    principal_id: str
    grants: Mapping[str, frozenset[str]]
    kind: str = "human"
    expires_at: float | None = None
    delegation_id: str | None = None
    session_id: str | None = None
    display_name: str | None = None
    local: bool = False
    verified_jwt: bool = False
    authorization_error: str | None = None
    browser_session_id: str | None = None
    issuer: str | None = None
    """The identity issuer that verified ``principal_id``; None when an operator named it."""
    machine_permissions: frozenset[str] = frozenset()
    machine_key_id: str | None = None

    def __post_init__(self) -> None:
        if not self.principal_id:
            raise ValueError("principal_id must be non-empty")
        if self.kind not in {"human", "agent"}:
            raise ValueError("kind must be 'human' or 'agent'")
        frozen = {scope: frozenset(capabilities) for scope, capabilities in self.grants.items()}
        object.__setattr__(self, "grants", MappingProxyType(frozen))
        object.__setattr__(self, "machine_permissions", frozenset(self.machine_permissions))

    def allows(self, capability: str) -> bool:
        """Authorize a route when any scope grants the capability."""
        return any(capability in capabilities for capabilities in self.grants.values())

    @property
    def is_operator(self) -> bool:
        """Only a nondelegated human with settings authority can manage local storage."""
        return self.kind == "human" and self.delegation_id is None and self.allows("settings:write")

    def allows_in(self, scope: str, capability: str) -> bool:
        """Authorize one capability against one resource scope."""
        if self.local:
            return self.allows(capability)
        return capability in self.grants.get(scope, ())

    def scopes_for(self, capability: str) -> frozenset[str]:
        """Every scope granting a capability."""
        return frozenset(
            scope for scope, capabilities in self.grants.items() if capability in capabilities
        )
