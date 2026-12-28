"""Separate bounded search declarations and full captures; neither restores custody.

SearchState is a compact continuation declaration. SearchRun is a batch of separate owner
records, rather than one enlarged RMRO envelope. Only a current SearchCustody can advance it.
"""

# Standard library
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

# Local
from .budget import BudgetState
from .confirmation_records import ConfirmationResult as ConfirmationResult
from .finite_records import Episode, EpisodeOutcome, FiniteScenario, FixedPolicy, PolicySelection
from .metrics import FiniteMetrics
from .records import (
    RESOURCE_COUNTS,
    Comparison,
    ResourceBudget,
    ResourceUsage,
    RMRORecord,
    SearchStrategy,
    SourceReference,
    StudyProtocol,
    _choice,
    record_digest,
)
from .selection import Frontier
from .strategy import EvidenceGroup, ProposalBatch

MAX_BATCHES = 160
MAX_CAPTURES = 4096


@dataclass(frozen=True, kw_only=True)
class SelectionOutcome:
    implementation_id: str
    selection: PolicySelection | None
    usage: ResourceUsage
    failure_outcome: Literal["unsupported_backend", "verifier_failure"] | None


@dataclass(frozen=True, kw_only=True)
class MetaArmRecords:
    arm: Literal["parent", "child"]
    batch: ProposalBatch | None
    selections: tuple[SelectionOutcome, ...]
    comparisons: tuple[Comparison, ...]
    budget: BudgetState
    first_discovery_cost: int | None


@dataclass(frozen=True, kw_only=True)
class MemberAttempt(RMRORecord):
    id: str
    operation: str
    source_id: str
    seed: int
    scenario_digest: str
    policy: str
    implementation_digest: str | None
    status: str
    usage: ResourceUsage
    capture_digest: str | None = None
    result_digest: str | None = None
    reason: str | None = None

    def _validate(self) -> None:
        _choice(self.status, ("completed", "failed", "uncertain"))
        if self.usage.overhead_units < 1:
            raise ValueError("member attempts require charged orchestration")


@dataclass(frozen=True, kw_only=True)
class WorkBatch(RMRORecord):
    id: str
    kind: str
    phase: str
    generation: int
    status: str
    requested: ResourceUsage
    members: tuple[MemberAttempt, ...]
    actual: ResourceUsage

    def _validate(self) -> None:
        _choice(self.phase, ("development", "meta_development", "confirmation"))
        _choice(self.status, ("completed", "failed", "uncertain"))
        if len(self.members) > 64 or len({m.id for m in self.members}) != len(self.members):
            raise ValueError("work batch requires at most64 unique members")


@dataclass(frozen=True, kw_only=True)
class GenerationSummary(RMRORecord):
    strategy_digest: str
    batch_digest: str
    comparison_digests: tuple[str, ...]
    group_digests: tuple[str, ...]
    selection_digests: tuple[str, ...]
    discoveries: int
    first_discovery_cost: int | None
    frontier_improvement: float | None


@dataclass(frozen=True, kw_only=True)
class SearchState(RMRORecord):
    protocol: StudyProtocol
    protocol_digest: str
    source_roster_digest: str
    checkpoint_digest: str
    mode: str
    control: str
    stage: str
    next_index: int
    phase_part: str
    active_batch_digest: str | None
    current_selection_digests: tuple[str, ...]
    current_comparison_digests: tuple[str, ...]
    budget: BudgetState
    batches: tuple[str, ...] = ()
    strategies: tuple[str, ...] = ()
    generations: tuple[GenerationSummary, ...] = ()
    finalists: tuple[str, ...] = ()
    confirmation_exposure: tuple[SourceReference, ...] = ()
    stop_reason: str | None = None

    def _validate(self) -> None:
        _choice(self.mode, ("frozen_policy", "matched_rescoring"))
        _choice(self.control, ("recursive", "frozen", "no_memory", "uniform"))
        _choice(
            self.stage,
            ("development", "diagnostics", "meta_parent", "meta_child", "confirmation", "done"),
        )
        if self.stop_reason is not None:
            _choice(
                self.stop_reason,
                (
                    "paused",
                    "complete",
                    "budget_exhausted",
                    "wall_clock_exhausted",
                    "uncertain_pending",
                    "generation_failed",
                    "confirmation_already_exposed",
                    "invalid_authority",
                ),
            )
        if len(self.batches) > MAX_BATCHES or self.next_index < 0:
            raise ValueError("search continuation bound exceeded")
        if (
            record_digest(self.protocol) != self.protocol_digest
            or self.checkpoint_digest != self.protocol.checkpoint_digest
            or self.budget.protocol_digest != self.protocol_digest
        ):
            raise ValueError("search protocol/checkpoint binding mismatch")
        if len({s.content_digest for s in self.confirmation_exposure}) != len(
            self.confirmation_exposure
        ):
            raise ValueError("duplicate confirmation exposure")


@dataclass(frozen=True, kw_only=True)
class CapturedExecution:
    """Separate complete finite owner members; not one serialized aggregate envelope."""

    id: str
    phase: str
    purpose: str
    scenario: FiniteScenario
    episode: Episode
    metrics: FiniteMetrics | None
    outcome: EpisodeOutcome | None
    execution_usage: ResourceUsage
    audit_usage: ResourceUsage
    max_steps: int
    max_tool_calls: int
    max_seconds: float


@dataclass(frozen=True, kw_only=True)
class GenerationRun:
    strategy: SearchStrategy
    batch: ProposalBatch
    selections: tuple[PolicySelection, ...]
    comparisons: tuple[Comparison, ...]
    groups: tuple[EvidenceGroup, ...]
    frontiers: tuple[Frontier, ...]
    summary: GenerationSummary


@dataclass(frozen=True, kw_only=True)
class MetaAssessment:
    parent_strategy_digest: str
    child_strategy_digest: str
    source_ids: tuple[str, ...]
    seeds: tuple[int, ...]
    starting_policies: tuple[FixedPolicy, ...]
    starting_parameter_grid_digest: str
    parent_caps: ResourceBudget
    child_caps: ResourceBudget
    parent_budget: BudgetState
    child_budget: BudgetState
    parent_comparisons: tuple[Comparison, ...]
    child_comparisons: tuple[Comparison, ...]
    parent_discoveries: int
    child_discoveries: int
    parent_first_discovery_cost: int | None
    child_first_discovery_cost: int | None
    frontier_improvement: float | None


def count_cost(usage: ResourceUsage) -> int:
    """The strategy owner's declared equal-weight operation-count proxy, without clocks."""
    return sum(getattr(usage, name) for name in RESOURCE_COUNTS)
