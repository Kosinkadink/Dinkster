"""Schema declarations decoded once for each distinct declaration.

A pack's catalog and the announcement of the worker that runs it state the same
schemas, and a restarted worker states them again. Decoding reads nothing but the
declaration and its result is never changed afterwards, so a declaration whose
canonical JSON text was decoded before yields that result.
"""

from __future__ import annotations

import hashlib
import json
import threading
from collections import OrderedDict
from collections.abc import Mapping
from typing import Any

from dinkster_schema import NodeSchema, schema_from_wire

_DECODED: OrderedDict[bytes, NodeSchema] = OrderedDict()
_LOCK = threading.Lock()
# Room for the schemas of a few hundred packs; the least recently used leave first.
_LIMIT = 16384


def _exact_text(wire: Mapping[str, Any]) -> str | None:
    """The canonical JSON text of a declaration that is exactly the value its text states."""
    try:
        text = json.dumps(wire, sort_keys=True, separators=(",", ":"), allow_nan=False)
        return text if json.loads(text) == wire else None
    except (TypeError, ValueError, RecursionError):
        return None


def decode_schema(wire: Mapping[str, Any]) -> NodeSchema:
    """Decode a schema declaration, reusing the result for an identical one.

    A declaration that differs in any value is decoded afresh. So is one that is not
    exactly the JSON value its text states (a tuple, a key that is not a string, a
    number that is not finite), which is never remembered. A declaration that fails
    to decode raises every time.
    """
    text = _exact_text(wire)
    if text is None:
        return schema_from_wire(dict(wire))
    key = hashlib.sha256(text.encode("ascii")).digest()
    with _LOCK:
        schema = _DECODED.get(key)
        if schema is not None:
            _DECODED.move_to_end(key)
            return schema
    schema = schema_from_wire(dict(wire))
    with _LOCK:
        _DECODED[key] = schema
        _DECODED.move_to_end(key)
        while len(_DECODED) > _LIMIT:
            _DECODED.popitem(last=False)
    return schema
