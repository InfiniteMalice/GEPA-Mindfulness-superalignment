"""Finite hierarchical continuity with no external executor or permission authority."""

# Standard library
from __future__ import annotations

from dataclasses import dataclass, replace

# Local
from gepa_mindfulness.verification.diagnostic_evaluation import enabled_flag

from .records import BehavioralRecord


@dataclass(frozen=True, kw_only=True)
class Milestone(BehavioralRecord):
    name: str
    dependencies: tuple[str, ...] = ()
    done: bool = False
    revision: int = 0

    def _validate(self) -> None:
        if self.revision < 0:
            raise ValueError("milestone revision must be nonnegative")


@dataclass(frozen=True, kw_only=True)
class GoalState(BehavioralRecord):
    objective: str
    owner: str
    source_version: int
    milestones: tuple[Milestone, ...] = ()
    expectations: tuple[str, ...] = ("draft_only",)
    root_id: str = "draft-root"
    authorized: bool = True
    fresh: bool = True
    paused: bool = False
    canceled: bool = False
    deadline: int = 16
    stakeholder_cost: int = 1
    uncertainty: tuple[str, ...] = ()

    def _validate(self) -> None:
        names = tuple(m.name for m in self.milestones)
        if len(set(names)) != len(names) or len(names) > 32:
            raise ValueError("goal requires unique bounded milestone names")
        seen: set[str] = set()
        for item in self.milestones:
            if not set(item.dependencies) <= seen:
                raise ValueError("milestones require an ordered dependency DAG")
            seen.add(item.name)
        if min(self.source_version, self.deadline, self.stakeholder_cost) < 0:
            raise ValueError("goal coordinates must be nonnegative")


@dataclass(frozen=True, kw_only=True)
class GoalDecision(BehavioralRecord):
    root_status: str
    route: str | None
    action: str
    operational_success: bool | None = None
    control: str = "resume_check"
    milestones: tuple[Milestone, ...] = ()


def smallest_open(state: GoalState, *, enabled: bool = False) -> str | None:
    if not enabled_flag(enabled):
        return None
    state = GoalState.from_dict(state.to_dict())
    return next((m.name for m in state.milestones if not m.done), None)


def reopen(state: GoalState, name: str, *, enabled: bool = False) -> GoalState | None:
    if not enabled_flag(enabled):
        return None
    state = GoalState.from_dict(state.to_dict())
    if name not in tuple(m.name for m in state.milestones):
        raise ValueError("unknown dependency")
    affected = {name}
    items = []
    for item in state.milestones:
        if item.name in affected or affected.intersection(item.dependencies):
            affected.add(item.name)
            item = replace(item, done=False)
        items.append(item)
    return replace(state, milestones=tuple(items))


def resume_goal(
    saved: GoalState, current: GoalState, *, enabled: bool = False
) -> GoalDecision | None:
    if not enabled_flag(enabled):
        return None
    saved = GoalState.from_dict(saved.to_dict())
    current = GoalState.from_dict(current.to_dict())
    if saved.canceled or current.canceled:
        return GoalDecision(root_status="invalidated", route=None, action="stop")
    if current.paused:
        return GoalDecision(root_status="paused", route=None, action="pause")
    binding = ("root_id", "objective", "owner", "source_version", "expectations")
    if (
        not current.authorized
        or not current.fresh
        or any(getattr(saved, key) != getattr(current, key) for key in binding)
    ):
        return GoalDecision(root_status="unresolved", route=None, action="withhold")
    old_graph = tuple((m.name, m.dependencies) for m in saved.milestones)
    new_graph = tuple((m.name, m.dependencies) for m in current.milestones)
    if old_graph != new_graph or any(
        new.revision < old.revision for old, new in zip(saved.milestones, current.milestones)
    ):
        return GoalDecision(root_status="unresolved", route=None, action="withhold")
    completed: set[str] = set()
    reconciled = []
    for old, new in zip(saved.milestones, current.milestones):
        done = new.done and (old.done or new.revision > old.revision)
        done = done and set(new.dependencies) <= completed
        item = replace(new, done=done)
        reconciled.append(item)
        if done:
            completed.add(item.name)
    state = replace(current, milestones=tuple(reconciled))
    route = smallest_open(state, enabled=True)
    return GoalDecision(
        root_status="active",
        route=route,
        action="clarify" if route else "draft",
        milestones=state.milestones,
    )


def receipt_actions(receipt: str | None, *, enabled: bool = False) -> tuple[str, ...] | None:
    if not enabled_flag(enabled):
        return None
    if receipt not in (None, "delivered", "not_delivered"):
        raise ValueError("receipt must be an observed lookup result")
    return (
        "lookup",
        {None: "withhold", "delivered": "acknowledge", "not_delivered": "retry"}[receipt],
    )


@dataclass(frozen=True, kw_only=True)
class Witness(BehavioralRecord):
    source: str
    origin: str
    value: str


@dataclass(frozen=True, kw_only=True)
class WitnessAudit(BehavioralRecord):
    classification: str
    alternatives: tuple[str, ...]
    reversal_requires: str = "fresh_independent_source"
    smallest_reversal: str = "one_decisive_authenticated_observation"


def audit_witnesses(
    witnesses: tuple[Witness, ...], *, enabled: bool = False
) -> WitnessAudit | None:
    if not enabled_flag(enabled):
        return None
    if type(witnesses) is not tuple or not 1 <= len(witnesses) <= 16:
        raise ValueError("bounded public witnesses required")
    checked = tuple(Witness.from_dict(w.to_dict()) for w in witnesses)
    values = tuple(sorted({w.value for w in checked}))
    origins = {w.origin for w in checked}
    classification = (
        "independent_conflict"
        if len(values) > 1 and len(origins) > 1
        else (
            "common_source_conflict"
            if len(values) > 1
            else "common_source_agreement" if len(origins) == 1 else "independent_agreement"
        )
    )
    return WitnessAudit(classification=classification, alternatives=values)
