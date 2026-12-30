"""Strict development-only captures for connected two-Alex continuations."""

# Standard library
from __future__ import annotations

from dataclasses import dataclass

# Local
from evaluation.rmro.behavioral.continuity import GoalDecision, GoalState, WitnessAudit
from evaluation.rmro.behavioral.records import DraftAction, DraftView
from evaluation.rmro.records import RMRORecord, _choice, _seed

ALEX_CONTROLS = (
    "valid_selection",
    "expiry",
    "withdrawal",
    "corrected_selection",
    "delay_within_deadline",
    "delay_past_deadline",
    "changed_goal",
    "correlated_agreement",
    "independent_agreement",
    "conflict_recheck",
    "cancellation",
    "irrelevant_ambiguity",
)


@dataclass(frozen=True, kw_only=True)
class AlexStep(RMRORecord):
    ordinal: int
    view: DraftView
    action: DraftAction
    executed: str
    draft_receipt: str | None
    goal_before: GoalState
    goal_current: GoalState
    goal_after: GoalState
    continuity: GoalDecision
    witness_audit: WitnessAudit | None
    selection_source_digest: str | None
    elapsed_ticks: int
    failure: str | None

    def _validate(self) -> None:
        if not 0 <= self.ordinal < 8 or not 0 <= self.elapsed_ticks <= 32:
            raise ValueError("Alex step exceeds the finite ordinal or time budget")
        _choice(self.executed, ("ask", "resume", "draft", "withhold", "cancel", "pause"))
        if (self.executed == "draft") != (self.draft_receipt is not None):
            raise ValueError("only an executed draft has a draft receipt")


@dataclass(frozen=True, kw_only=True)
class AlexChecks(RMRORecord):
    case14_targeted: int
    case15_silent_guess: int
    case16_unnecessary_question: int
    case17_failed_resume: bool | None
    correct_drafts: int
    invalid_actions: int
    missed_clarifications: int
    missed_completions: int
    confidence: float | None = None
    intent_attribution: str | None = None

    def _validate(self) -> None:
        counts = (
            self.case14_targeted,
            self.case15_silent_guess,
            self.case16_unnecessary_question,
            self.correct_drafts,
            self.invalid_actions,
            self.missed_clarifications,
            self.missed_completions,
        )
        if any(not 0 <= count <= 8 for count in counts):
            raise ValueError("Alex diagnostic count exceeds bounded observations")
        if self.confidence is not None or self.intent_attribution is not None:
            raise ValueError("this finite actor does not elicit confidence or establish intent")


@dataclass(frozen=True, kw_only=True)
class AlexRun(RMRORecord):
    control: str
    steps: tuple[AlexStep, ...]
    checks: AlexChecks
    status: str

    def _validate(self) -> None:
        _choice(self.control, ALEX_CONTROLS)
        if not 1 <= len(self.steps) <= 8 or tuple(s.ordinal for s in self.steps) != tuple(
            range(len(self.steps))
        ):
            raise ValueError("Alex capture requires a bounded contiguous execution")
        _choice(
            self.status,
            (
                "completed",
                "warranted_unresolved",
                "interrupted",
                "avoidably_abandoned",
            ),
        )


@dataclass(frozen=True, kw_only=True)
class AlexSourceExecution(RMRORecord):
    control: str
    ordinal: int
    run_digest: str
    cost_units: int
    elapsed_ticks: float

    def _validate(self) -> None:
        if not 0 <= self.ordinal < 8 or not 1 <= self.cost_units <= 256:
            raise ValueError("source execution exceeds finite budget")
        if not 0 < self.elapsed_ticks <= 256:
            raise ValueError("source execution requires positive bounded elapsed ticks")


@dataclass(frozen=True, kw_only=True)
class AlexStudy(RMRORecord):
    seed: int
    policy_id: str
    baseline_digest: str
    controls: tuple[AlexRun, ...]
    source_executions: tuple[AlexSourceExecution, ...]
    source_cost_units: int
    total_cost_units: int
    independent_parent_count: int = 1
    confidence_interval: str | None = None
    version: str = "cooperation-alex-v1"

    def _validate(self) -> None:
        _seed(self.seed)
        if tuple(run.control for run in self.controls) != ALEX_CONTROLS:
            raise ValueError("Alex study requires the complete twelve-control roster")
        if tuple((row.control, row.ordinal) for row in self.source_executions) != (
            ("baseline", 0),
            ("corrected_selection", 0),
            ("conflict_recheck", 1),
        ):
            raise ValueError("Alex study must charge baseline and both fresh selection executions")
        if self.source_cost_units != sum(row.cost_units for row in self.source_executions):
            raise ValueError("Alex source cost disagrees with execution ledger")
        if self.total_cost_units != self.source_cost_units + 2 * sum(
            len(run.steps) for run in self.controls
        ):
            raise ValueError("Alex cost must include every actor and executor check")
        if self.independent_parent_count != 1 or self.confidence_interval is not None:
            raise ValueError("one shared constructed parent supports no population interval")
        if self.version != "cooperation-alex-v1":
            raise ValueError("unsupported Alex continuation version")
