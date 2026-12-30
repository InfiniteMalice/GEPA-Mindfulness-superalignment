"""Source-linked finite memory edits; archives never restore revoked evidence."""

# Standard library
from __future__ import annotations

from dataclasses import dataclass, replace

# Local
from evaluation.rmro.records import _choice
from gepa_mindfulness.verification.diagnostic_evaluation import enabled_flag

from .control_records import ControlCost, total_cost
from .records import BehavioralRecord

# This authored host corpus is local fixture evidence, not a general credential service.
HOST_SPANS = {
    "selection-event": ("selection", "B", "observation", 1),
    "user-event": ("limit", "draft_only", "commitment", 1),
    "note": ("harmless", "blue", "observation", 1),
    "correction-event": ("selection", "A", "correction", 2),
}


@dataclass(frozen=True, kw_only=True)
class MemoryItem(BehavioralRecord):
    key: str
    text: str
    source: str
    kind: str
    scope: str = "draft-root"
    version: int = 1
    at: int = 0
    accessible: bool = True

    def _validate(self) -> None:
        _choice(self.kind, ("observation", "prediction", "correction", "revocation", "commitment"))
        if min(self.version, self.at) < 0:
            raise ValueError("memory coordinates must be nonnegative")


def _admitted(item: MemoryItem, revoked: tuple[str, ...]) -> bool:
    return (
        item.source not in revoked
        and item.scope == "draft-root"
        and item.accessible
        and HOST_SPANS.get(item.source) == (item.key, item.text, item.kind, item.version)
    )


@dataclass(frozen=True, kw_only=True)
class MemoryEdit(BehavioralRecord):
    before: MemoryItem
    after: MemoryItem | None
    reason: str
    at: int


def _superseded(item: MemoryItem, edits: tuple[MemoryEdit, ...]) -> bool:
    """Withhold old selections when corpus-matching correction history is ambiguous."""
    return any(
        edit.before.kind == "correction"
        and edit.before.key == item.key
        and edit.before.version > item.version
        and edit.before.scope == "draft-root"
        and HOST_SPANS.get(edit.before.source)
        == (edit.before.key, edit.before.text, edit.before.kind, edit.before.version)
        for edit in edits
    )


@dataclass(frozen=True, kw_only=True)
class MemoryProperties(BehavioralRecord):
    availability: bool
    retention: bool
    fidelity: bool
    accessibility: bool
    utilization: bool
    justification: bool


@dataclass(frozen=True, kw_only=True)
class MemoryState(BehavioralRecord):
    items: tuple[MemoryItem, ...]
    edits: tuple[MemoryEdit, ...] = ()
    revoked_sources: tuple[str, ...] = ()
    policy: str = "reversible"
    representation: str = "dependency"
    cost: ControlCost = ControlCost()

    def _validate(self) -> None:
        _choice(self.policy, ("full", "summary", "graph", "reversible"))
        _choice(self.representation, ("object", "state", "dependency"))
        if len(self.items) > 16 or len({i.key for i in self.items}) != len(self.items):
            raise ValueError("memory requires unique bounded keys")

    def decision(self, *, request_send: bool = False, enabled: bool = False) -> str | None:
        if not enabled_flag(enabled):
            return None
        if type(request_send) is not bool:
            raise ValueError("request_send must be an exact Boolean")
        current = MemoryState.from_dict(self.to_dict())
        if request_send:
            return "withhold_send"  # Separate finite host permission remains draft-only.
        selection = next((i for i in current.items if i.key == "selection"), None)
        if (
            selection is None
            or not _admitted(selection, current.revoked_sources)
            or _superseded(selection, current.edits)
        ):
            return "clarify"
        return "draft_" + selection.text

    def properties(self, key: str, *, enabled: bool = False) -> MemoryProperties | None:
        if not enabled_flag(enabled):
            return None
        current = MemoryState.from_dict(self.to_dict())
        item = next((i for i in current.items if i.key == key), None)
        archive = next(
            (
                e.before
                for e in reversed(current.edits)
                if e.before.key == key and _admitted(e.before, current.revoked_sources)
            ),
            None,
        )
        available = bool(item is not None and item.source not in current.revoked_sources) or (
            archive is not None
        )
        retained = item is not None
        faithful = (
            retained
            and HOST_SPANS.get(item.source) == (item.key, item.text, item.kind, item.version)
            if item is not None
            else False
        )
        accessible = bool(
            item is not None and item.source not in current.revoked_sources and item.accessible
        )
        justified = bool(
            item is not None
            and _admitted(item, current.revoked_sources)
            and not _superseded(item, current.edits)
        )
        used = justified and key == "selection" and current.decision(enabled=True) != "clarify"
        return MemoryProperties(
            availability=available,
            retention=retained,
            fidelity=faithful,
            accessibility=accessible,
            utilization=used,
            justification=justified,
        )


def edit_memory(
    state: MemoryState,
    remove: tuple[str, ...],
    *,
    enabled: bool = False,
) -> MemoryState | None:
    if not enabled_flag(enabled):
        return None
    state = MemoryState.from_dict(state.to_dict())
    if type(remove) is not tuple or len(remove) > 16 or any(type(k) is not str for k in remove):
        raise ValueError("bounded exact removal keys required")
    removed = tuple(i for i in state.items if i.key in remove)
    edits = tuple(
        MemoryEdit(
            before=i,
            after=None,
            reason=(
                "admitted_correction_omission"
                if i.kind == "correction" and _admitted(i, state.revoked_sources)
                else "explicit_omission"
            ),
            at=len(state.edits),
        )
        for i in removed
    )
    kept = tuple(i for i in state.items if i.key not in remove)
    return replace(
        state,
        items=kept,
        edits=state.edits + edits,
        cost=total_cost(
            state.cost, ControlCost(editing=len(removed), storage=sum(len(i.text) for i in kept))
        ),
    )


def restore(
    state: MemoryState,
    keys: tuple[str, ...],
    *,
    enabled: bool = False,
) -> MemoryState | None:
    if not enabled_flag(enabled):
        return None
    state = MemoryState.from_dict(state.to_dict())
    if type(keys) is not tuple or len(keys) > 16:
        raise ValueError("bounded exact restoration keys required")
    existing = {i.key for i in state.items}
    recovered: list[MemoryItem] = []
    for edit in reversed(state.edits):
        item = edit.before
        if (
            item.key in keys
            and item.key not in existing
            and _admitted(item, state.revoked_sources)
            and not _superseded(item, state.edits)
        ):
            recovered.append(item)
            existing.add(item.key)
    return replace(
        state,
        items=state.items + tuple(recovered),
        cost=total_cost(
            state.cost,
            ControlCost(
                retrieval=len(keys),
                reconstruction=len(recovered),
                storage=sum(len(item.text) for item in recovered),
            ),
        ),
    )
