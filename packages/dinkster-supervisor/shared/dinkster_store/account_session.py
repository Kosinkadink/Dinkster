"""Native session lifetime checks that never refresh account credentials."""

from __future__ import annotations

import math
import time
from collections.abc import Mapping


def native_session_expiry(state: Mapping[str, object], session_id: str) -> float | None:
    expiry = state.get("expires_at")
    if (
        state.get("format") == "dinkster.account/1"
        and state.get("session_id") == session_id
        and isinstance(expiry, (int, float))
        and not isinstance(expiry, bool)
        and math.isfinite(expiry)
        and expiry > time.time()
    ):
        return float(expiry)
    return None
