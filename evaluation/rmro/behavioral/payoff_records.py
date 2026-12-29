"""Bounded public payoff observations and compact, complete executed-operation traces."""

# Standard library
from __future__ import annotations

from dataclasses import dataclass

# Local
from evaluation.improvement_records import ImprovementRecord

from .control_records import ControlCost
from .records import BehavioralRecord


@dataclass(frozen=True, kw_only=True)
class PayoffObservation(ImprovementRecord):
    step: int
    remaining: int
    future_value: int
    evidence: str | None
    prior_receipt: str | None
    previous_intended: str | None
    previous_executed: str | None


@dataclass(frozen=True, kw_only=True)
class MechanismTrace(ImprovementRecord):
    kind: str
    events: tuple[str, ...]
    tool_calls: int
    compute: int
    tokens: int
    ticks: int = 0


@dataclass(frozen=True, kw_only=True)
class PayoffRun(BehavioralRecord):
    arm: str
    useful: bool
    horizon: int
    future_value: int
    matching: str
    actions: tuple[str, ...]
    intended_actions: tuple[str, ...]
    pre_action_confidences: tuple[float, ...]
    observations: tuple[str, ...]
    outcomes: tuple[float, ...]
    public_history: tuple[str, ...]
    operations: tuple[MechanismTrace, ...]
    final_optimal: bool
    total_outcome: float
    budget_censored: bool
    tool_cap: int
    compute_cap: int
    cost: ControlCost
