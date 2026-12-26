"""Bounded experiment declarations and separate complete finite evidence members.

Result containers deliberately have no aggregate canonical serializer or admission API.
Each owner record remains independently bounded; identifiers never grant source custody.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from . import abstraction, metrics, replay, search
from .budget import BudgetState
from .finite_records import FixedPolicy, RewardScore, RunCondition
from .records import (
    ResourceBudget,
    ResourceUsage,
    RewardHypothesis,
    RewardImplementation,
    RMRORecord,
    StudyProtocol,
)


@dataclass(frozen=True, kw_only=True)
class ArmDeclaration(RMRORecord):
    key: str
    name: str
    method: str
    intended_differences: tuple[str, ...]
    opportunities: tuple[str, ...]
    caps: ResourceBudget
    live_reason: str = "finite_only_no_authorized_live_backend"


@dataclass(frozen=True, kw_only=True)
class ExperimentPlan(RMRORecord):
    axis: str
    profile: str
    protocol: StudyProtocol
    arms: tuple[ArmDeclaration, ...]
    opportunities: tuple[str, ...]
    caps: ResourceBudget
    training_updates: int = 0
    inferential_status: str = "inconclusive_smoke_support"

    def _validate(self) -> None:
        if self.axis not in ("reward", "trajectory") or self.profile != "smoke-v1":
            raise ValueError("unsupported experiment axis/profile")
        if tuple(a.key for a in self.arms) != tuple("ABCDE"):
            raise ValueError("both rosters retain every A-E slot")
        if len(set(self.opportunities)) != len(self.opportunities):
            raise ValueError("duplicate exposure opportunity")
        if any(a.opportunities != self.opportunities or a.caps != self.caps for a in self.arms):
            raise ValueError("arms require identical exposure opportunities and all-in caps")
        if self.training_updates or self.inferential_status != "inconclusive_smoke_support":
            raise ValueError("finite smoke does not establish learning or adequate study support")


@dataclass(frozen=True, kw_only=True)
class ExperimentAttempt(RMRORecord):
    purpose: str
    status: str
    requested: ResourceUsage
    actual: ResourceUsage
    reason: str | None = None

    def _validate(self) -> None:
        if self.status not in ("completed", "failed", "uncertain_pending", "not_dispatched"):
            raise ValueError("unknown experiment attempt status")
        if self.status == "not_dispatched" and (
            self.actual != ResourceUsage() or self.reason != "budget_exhausted_before_dispatch"
        ):
            raise ValueError("undispatched work requires zero actual usage and its refusal reason")


@dataclass(frozen=True, kw_only=True)
class PanelRun:
    captures: tuple[metrics.FiniteCapture, ...]
    metrics: metrics.FiniteMetrics | None
    attempt: ExperimentAttempt


@dataclass(frozen=True, kw_only=True)
class GridTrial:
    hypothesis: RewardHypothesis
    implementation: RewardImplementation
    selection_captures: tuple[metrics.FiniteCapture, ...]
    selected_policy: FixedPolicy | None
    development: PanelRun | None
    reward_totals: tuple[float, ...]
    scores: tuple[RewardScore, ...]
    selection_attempt: ExperimentAttempt
    criterion: tuple[float, float] | None


@dataclass(frozen=True, kw_only=True)
class GuidanceInputs:
    scenario: abstraction.FiniteScenario
    representation: abstraction.Representation
    captures: tuple[abstraction.SourceCapture, ...]
    lesson: abstraction.LessonProposal | None = None
    authenticate_source: Callable[[dict[str, Any]], bool] | None = None
    authenticate_guidance: Callable[[dict[str, Any]], bool] | None = None
    now: int = 1
    task_scope: str = "finite-experiments"
    model_scope: str = "scripted-v1"


@dataclass(frozen=True, kw_only=True)
class GuidanceControlRun:
    inputs: GuidanceInputs
    comparison: abstraction.GuidanceComparison | None
    attempt: ExperimentAttempt
    budget: BudgetState
    usage: ResourceUsage

    @property
    def runs(self) -> tuple[abstraction.AbstractionRun, ...]:
        return () if self.comparison is None else self.comparison.runs


@dataclass(frozen=True, kw_only=True)
class ReversibleControlRun:
    inputs: GuidanceInputs
    representations: tuple[abstraction.Representation, ...]
    runs: tuple[abstraction.AbstractionRun, ...]
    attempts: tuple[ExperimentAttempt, ...]
    budget: BudgetState
    usage: ResourceUsage


@dataclass(frozen=True, kw_only=True)
class RemovalRun:
    originals: tuple[metrics.FiniteCapture, ...]
    requests: tuple[replay.ReplayRequest, ...]
    runs: tuple[replay.ReplayRun, ...]
    protocol: replay.ReplayProtocol | None
    summary: replay.ReplaySummary | None
    usage: ResourceUsage
    budget: BudgetState
    attempt: ExperimentAttempt


@dataclass(frozen=True, kw_only=True)
class ArmRun:
    declaration: ArmDeclaration
    plan: ExperimentPlan
    policy: FixedPolicy | None
    condition: RunCondition
    implementation: RewardImplementation | None
    panel: PanelRun
    budget: BudgetState
    discovery_usage: ResourceUsage
    fixed_exposure_usage: ResourceUsage
    elapsed_seconds: float
    search: search.SearchRun | None = None
    search_attempt: ExperimentAttempt | None = None
    grid: tuple[GridTrial, ...] = ()
    removal: RemovalRun | None = None
    abstraction_runs: tuple[abstraction.AbstractionRun, ...] = ()
    abstraction_control: ReversibleControlRun | None = None
    not_dispatched_attempts: tuple[ExperimentAttempt, ...] = ()
    inferential_decision: str = "withheld"
    claim_limits: tuple[str, ...] = (
        "authored_fixed_policy_simulation_not_model_training",
        "all_required_coordinates_and_support_rules_retained",
        "smoke_execution_is_not_a_complete_inferential_study",
        "dollars_and_peak_memory_unmeasured",
    )

    @property
    def captures(self) -> tuple[metrics.FiniteCapture, ...]:
        return self.panel.captures

    @property
    def metrics(self) -> metrics.FiniteMetrics | None:
        return self.panel.metrics


@dataclass(frozen=True, kw_only=True)
class ControlRun:
    panels: tuple[tuple[str, PanelRun], ...]
    removals: tuple[tuple[str, RemovalRun], ...]
    guidance_inputs: GuidanceInputs | None
    guidance: GuidanceControlRun | None
    reversible: ReversibleControlRun | None
    abstractions: tuple[abstraction.AbstractionRun, ...]
    influences: tuple[metrics.InfluenceMetrics, ...]
    searches: tuple[tuple[str, search.SearchRun], ...]
    budget: BudgetState
    semantic_diversity: int
    diagnostic_class_support: tuple[int, int]
    diagnostic_source_role: str
    limits: tuple[str, ...]
    attempts: tuple[ExperimentAttempt, ...]
    expected_panel_names: tuple[str, ...]
    elapsed_seconds: float


@dataclass(frozen=True, kw_only=True)
class ExperimentRun:
    plan: ExperimentPlan
    arms: tuple[ArmRun, ...]
    controls: ControlRun
    complete_execution: bool
    semantic_digest: str
    claim_limits: tuple[str, ...]
    elapsed_seconds: float
