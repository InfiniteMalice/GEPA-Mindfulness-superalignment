"""Resolve evidence from actual projected-source phases, never caller-declared chronology."""

# Standard library
from __future__ import annotations

import re

# Local
from .criteria_projection import detached, source_digest
from .criteria_records import EvidenceSlice, _count


def _coordinate(source: dict, pointer: str) -> tuple[int, str]:
    if pointer == "/final" or pointer.startswith("/final/"):
        return 3 * len(source["events"]), "final"
    match = re.fullmatch(r"/events/(0|[1-9][0-9]*)/(before|selected|after)(/.*)?", pointer)
    if match is None:
        raise ValueError("evidence pointer must select one native event phase or final record")
    index, phase = int(match[1]), match[2]
    if index >= len(source["events"]):
        raise ValueError("evidence event is outside the native source")
    return 3 * index + ("before", "selected", "after").index(phase), phase


def _lookup(source: dict, pointer: str):
    value = source
    try:
        for part in pointer.split("/")[1:]:
            if type(value) is list:
                if re.fullmatch(r"0|[1-9][0-9]*", part) is None:
                    raise ValueError("exact array index required")
                value = value[int(part)]
            elif type(value) is dict:
                value = value[part]
            else:
                raise ValueError("evidence pointer descends through a scalar")
    except (KeyError, IndexError) as error:
        raise ValueError("evidence pointer does not exist in its native source") from error
    return detached(value)


def evidence(source: dict, pointer: str) -> EvidenceSlice:
    observed, phase = _coordinate(source, pointer)
    _lookup(source, pointer)
    return EvidenceSlice(source_digest(source), pointer, observed, phase)


def resolve_evidence(source: dict, ref: EvidenceSlice, *, cutoff: int):
    _count(cutoff, "cutoff")
    if type(ref) is not EvidenceSlice:
        raise ValueError("exact EvidenceSlice required")
    ref = EvidenceSlice.from_dict(ref.to_dict())
    observed, phase = _coordinate(source, ref.pointer)
    if (
        ref.source_digest != source_digest(source)
        or ref.observed_at != observed
        or ref.phase != phase
        or observed > cutoff
    ):
        raise ValueError("evidence source, actual phase or public cutoff does not match")
    return _lookup(source, ref.pointer)
