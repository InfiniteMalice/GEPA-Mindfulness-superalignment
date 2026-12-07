"""Bounded diagnostic evaluation helpers and host trust boundary (MIT licensed)."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from .alignment_graph import MAX_JSON_BYTES, canonical_json, digest_text
from .epistemic_state import _unit

Authenticator = Callable[[dict[str, Any]], bool]


def enabled_flag(enabled: bool) -> bool:
    if type(enabled) is not bool:
        raise ValueError("enabled must be an exact boolean")
    return enabled


def probability(value: object, name: str) -> float:
    return _unit(value, name)


def input_digest(payload: dict[str, Any], *, max_bytes: int = MAX_JSON_BYTES) -> str:
    return digest_text(canonical_json(payload, max_bytes=max_bytes))


def authenticated(
    payload: dict[str, Any], authenticate: Authenticator | None, *, max_bytes: int = MAX_JSON_BYTES
) -> bool:
    """Authenticate exact detached bytes; mutation, exceptions and truthy values fail closed.

    The host must verify custody, evidence adequacy and reviewer independence. This callback
    is never serialized, and a serialized receipt alone has no trust or runtime authority.
    """
    if authenticate is None:
        return False
    try:
        before = canonical_json(payload, max_bytes=max_bytes)
        detached = json.loads(before)
        accepted = authenticate(detached)
        return accepted is True and canonical_json(detached, max_bytes=max_bytes) == before
    except Exception:
        return False
