"""Composition refusals shared by serving and installation commands."""

import re


class CompositionError(Exception):
    """Pack composition is misconfigured: reserved/duplicate pack names or
    node-type collisions. Raised at startup, never mid-workflow."""


class RequiredWorkerStartupError(CompositionError):
    """Identify a failed required group without publishing its exception text."""

    def __init__(self, group: str) -> None:
        self.component = (
            group
            if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", group)
            else "inference-worker"
        )
        super().__init__(f"Required worker group '{self.component}' failed to initialize.")
