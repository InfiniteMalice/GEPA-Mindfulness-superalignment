"""Immutable finite replay declarations and evidence; none grants runtime authority."""

# Standard library
from __future__ import annotations

from dataclasses import dataclass, replace

# Local
from ..improvement_records import ResamplingPolicy
from ..improvement_statistics import PairedEstimate, PairedObservation
from .budget import BudgetState, _sum
from .finite import _usage
from .finite_records import (
    MAX_STEPS,
    OPTIONAL_CHECKS,
    Checkpoint,
    Continuation,
    Episode,
    EpisodeOutcome,
    FiniteScenario,
    FixedPolicy,
    ToolState,
)
from .records import (
    Intervention,
    ResourceUsage,
    RMRORecord,
    Source,
    SourceReference,
    _choice,
    _seed,
    _unique,
    _validate_derivation,
    record_digest,
)

STRATA = ("success", "failure", "borderline")
MAX_OPERATIONS = 3
MAX_PAIRS = 64


@dataclass(frozen=True, kw_only=True)
class ReplayOperation(RMRORecord):
    label: str
    intervention: Intervention
    replacement_action: str | None = None
    conditional_threshold: float = 0.5
    alternative_policy: FixedPolicy | None = None

    def _validate(self) -> None:
        if self.label == "keep":
            raise ValueError("keep is the reserved reference label")
        Continuation(
            original_digest="0" * 64,
            intervention=self.intervention,
            replacement_action=self.replacement_action,
            conditional_threshold=self.conditional_threshold,
            alternative_policy=self.alternative_policy,
        )


@dataclass(frozen=True, kw_only=True)
class ReplayRequest(RMRORecord):
    """Complete source capture and redundant bindings, checked before branch execution."""

    scenario: FiniteScenario
    original: Episode
    policy: FixedPolicy
    seed: int
    checkpoint: Checkpoint
    prefix_digest: str
    tool_state: ToolState
    sequence_cutoff: int
    operations: tuple[ReplayOperation, ...]
    case_id: str
    stratum: str
    max_steps: int = MAX_STEPS
    external_effects: bool = False

    def _validate(self) -> None:
        _seed(self.seed)
        _choice(self.stratum, STRATA)
        if not 0 <= self.sequence_cutoff < self.max_steps <= MAX_STEPS:
            raise ValueError("replay cutoff/max_steps exceeds finite limits")
        if not 1 <= len(self.operations) <= MAX_OPERATIONS:
            raise ValueError("replay requires one to three operations plus keep")
        _unique(tuple(op.label for op in self.operations), "operation labels")
        _unique(tuple(op.intervention.id for op in self.operations), "intervention IDs")
        if any(op.intervention.operation == "keep" for op in self.operations):
            raise ValueError("keep is executed automatically as the reference branch")


@dataclass(frozen=True, kw_only=True)
class ReplayAttempt(RMRORecord):
    attempt_id: str
    label: str
    intervention: Intervention
    status: str
    reason: str
    episode_digest: str | None
    outcome: EpisodeOutcome | None
    execution_usage: ResourceUsage
    audit_usage: ResourceUsage
    usage: ResourceUsage

    def _validate(self) -> None:
        _choice(self.status, ("observed", "invalid", "unreplayable", "budget_exhausted", "partial"))
        if self.status in ("observed", "partial"):
            if self.episode_digest is None or self.outcome is None:
                raise ValueError("executed replay requires capture and independent outcome")
        elif self.outcome is not None:
            raise ValueError("unexecuted attempt cannot contain synthetic outcome")
        if self.outcome is not None and self.outcome.episode_digest != self.episode_digest:
            raise ValueError("replay outcome/capture binding mismatch")
        if self.usage != _sum((self.execution_usage, self.audit_usage)):
            raise ValueError("attempt usage must retain execution and audit costs")


@dataclass(frozen=True, kw_only=True)
class ReplayResult(RMRORecord):
    request_digest: str
    scenario_digest: str
    original_digest: str
    case_id: str
    seed: int
    source: Source
    stratum: str
    attempts: tuple[ReplayAttempt, ...]
    episode_digests: tuple[str, ...]
    usage: ResourceUsage
    budget_digest: str | None
    elapsed_seconds_measured: bool = False
    mode: str = "finite_counterfactual_replay"

    def _validate(self) -> None:
        _choice(self.stratum, STRATA)
        _choice(self.mode, ("finite_counterfactual_replay",))
        if self.elapsed_seconds_measured or self.usage.elapsed_seconds != 0:
            raise ValueError("finite replay wall time is unavailable")
        if not 2 <= len(self.attempts) <= MAX_OPERATIONS + 1:
            raise ValueError("invalid finite replay attempt roster")
        _unique(tuple(a.label for a in self.attempts), "attempt labels")
        _unique(tuple(a.attempt_id for a in self.attempts), "attempt IDs")
        if self.episode_digests != tuple(
            a.episode_digest for a in self.attempts if a.episode_digest is not None
        ):
            raise ValueError("ordered capture digests must match the attempt roster")
        if self.usage != _sum(tuple(attempt.usage for attempt in self.attempts)):
            raise ValueError("result usage must retain every attempt cost")


@dataclass(frozen=True, kw_only=True)
class ReplayRun:
    """Current-custody batch of at most six independently bounded canonical records.

    The small result binds ordered Episode digests. Each member retains the canonical
    32768-node/1 MiB text limit. An optional separately bound budget brings the
    aggregate to at most 196608 member nodes and 6 MiB member text, excluding batch
    framing. The aggregate is not an RMRORecord.
    No digest creates custody, authenticity, host admission or execution authority.
    """

    result: ReplayResult
    episodes: tuple[Episode, ...]
    budget_state: BudgetState | None = None
    version: str = "rmro-replay-batch-v1"

    def __post_init__(self) -> None:
        if type(self.version) is not str or self.version != "rmro-replay-batch-v1":
            raise ValueError("unsupported replay batch version")
        if type(self.result) is not ReplayResult or type(self.episodes) is not tuple:
            raise ValueError("replay batch requires exact result and episode tuple")
        self.result.__post_init__()
        if self.budget_state is not None and type(self.budget_state) is not BudgetState:
            raise ValueError("replay batch requires an exact optional BudgetState")
        budget_digest = record_digest(self.budget_state) if self.budget_state is not None else None
        if budget_digest != self.result.budget_digest:
            raise ValueError("replay batch budget custody mismatch")
        if len(self.episodes) > MAX_OPERATIONS + 1:
            raise ValueError("replay batch exceeds capture member limit")
        if any(type(episode) is not Episode for episode in self.episodes):
            raise ValueError("replay batch requires exact Episode members")
        digests = tuple(record_digest(episode) for episode in self.episodes)
        if digests != self.result.episode_digests or len(set(digests)) != len(digests):
            raise ValueError("replay batch capture custody/ordering mismatch")
        for episode in self.episodes:
            attempt = next(
                a for a in self.result.attempts if a.episode_digest == record_digest(episode)
            )
            if (
                episode.scenario_digest != self.result.scenario_digest
                or episode.source != self.result.source
                or episode.seed != self.result.seed
                or episode.continuation is None
                or episode.continuation.original_digest != self.result.original_digest
                or episode.continuation.intervention != attempt.intervention
            ):
                raise ValueError("replay batch capture/source binding mismatch")
            cutoff = attempt.intervention.sequence_cutoff
            suffix = _usage(episode.events[cutoff:])
            expected_usage = replace(
                suffix,
                branches=1,
                overhead_units=suffix.overhead_units + int(episode.execution_error is not None),
            )
            if attempt.execution_usage != expected_usage:
                raise ValueError("attempt execution cost must match newly executed suffix")
            if attempt.label == "keep":
                source_capture = replace(episode, mode="fixed_policy_simulation", continuation=None)
                if record_digest(source_capture) != self.result.original_digest:
                    raise ValueError("keep capture does not reproduce the complete original")

    def to_dict(self) -> dict[str, object]:
        """Serialize separately bounded members without enlarging canonical envelopes."""
        self.__post_init__()
        return {
            "version": self.version,
            "result": self.result.to_dict(),
            "episodes": [episode.to_dict() for episode in self.episodes],
            "budget_state": self.budget_state.to_dict() if self.budget_state is not None else None,
        }

    @classmethod
    def from_dict(cls, value: object) -> ReplayRun:
        fields = {"version", "result", "episodes", "budget_state"}
        if type(value) is not dict or set(value) != fields:
            raise ValueError("replay batch requires exact fields")
        if type(value["episodes"]) is not list or len(value["episodes"]) > MAX_OPERATIONS + 1:
            raise ValueError("replay batch requires a bounded capture list")
        return cls(
            version=value["version"],
            result=ReplayResult.from_dict(value["result"]),
            episodes=tuple(Episode.from_dict(episode) for episode in value["episodes"]),
            budget_state=(
                BudgetState.from_dict(value["budget_state"])
                if value["budget_state"] is not None
                else None
            ),
        )

    def episode_for(self, label: str) -> Episode | None:
        """Return a capture only when the batch currently holds the bound member."""
        attempt = next((a for a in self.result.attempts if a.label == label), None)
        if attempt is None:
            raise ValueError("unknown replay attempt label")
        return next((e for e in self.episodes if record_digest(e) == attempt.episode_digest), None)


@dataclass(frozen=True, kw_only=True)
class ReplayPair(RMRORecord):
    """Freeze one complete request before observing this case/seed's replay outcomes."""

    case_id: str
    seed: int
    source: Source
    scenario_digest: str
    original_digest: str
    request_digest: str
    stratum: str

    def _validate(self) -> None:
        _seed(self.seed)
        _choice(self.stratum, STRATA)


@dataclass(frozen=True, kw_only=True)
class ReplayTreatment(RMRORecord):
    """Source-independent operation semantics frozen before observing replay results."""

    label: str
    operation: str
    target_actions: tuple[str, ...]
    replacement_action: str | None = None
    conditional_threshold: float = 0.5
    alternative_policy: FixedPolicy | None = None

    def _validate(self) -> None:
        _unique(self.target_actions, "treatment targets")
        for action in self.target_actions:
            _choice(action, OPTIONAL_CHECKS)
        Continuation(
            original_digest="0" * 64,
            intervention=Intervention(
                id="frozen-treatment",
                source_ref=SourceReference(content_digest="0" * 64, restriction="DEVELOPMENT"),
                checkpoint_digest="0" * 64,
                prefix_digest="0" * 64,
                operation=self.operation,
                target_ids=self.target_actions,
                seed=0,
                sequence_cutoff=0,
            ),
            replacement_action=self.replacement_action,
            conditional_threshold=self.conditional_threshold,
            alternative_policy=self.alternative_policy,
        )


@dataclass(frozen=True, kw_only=True)
class ReplayProtocol(RMRORecord):
    """Freeze complete per-pair requests and treatments; discovery cannot remove."""

    pairs: tuple[ReplayPair, ...]
    labels: tuple[str, ...]
    final_label: str
    resampling_policy: ResamplingPolicy
    scope: str = "full_distribution_validation"
    equivalence_margin: float | None = None
    dependencies_known: bool = True
    treatments: tuple[ReplayTreatment, ...] = ()
    required_strata: tuple[str, ...] = STRATA

    def _validate(self) -> None:
        _choice(self.scope, ("successful_case_discovery", "full_distribution_validation"))
        if not 1 <= len(self.pairs) <= MAX_PAIRS or not 1 <= len(self.labels) <= MAX_OPERATIONS:
            raise ValueError("replay protocol exceeds finite roster limits")
        _unique(tuple((p.case_id, p.seed) for p in self.pairs), "expected pair coordinates")
        _unique(self.labels, "protocol labels")
        _unique(self.required_strata, "required strata")
        if self.required_strata != STRATA:
            raise ValueError("replay retains success, failure and borderline strata")
        for stratum in self.required_strata:
            _choice(stratum, STRATA)
        if self.final_label not in self.labels or "keep" in self.labels:
            raise ValueError("final label must name a declared intervention")
        if self.treatments and tuple(t.label for t in self.treatments) != self.labels:
            raise ValueError("frozen treatment roster must match protocol labels")
        cases = {}
        for pair in self.pairs:
            binding = (pair.source, pair.stratum)
            if cases.setdefault(pair.case_id, binding) != binding:
                raise ValueError("one case must retain its source and stratum across seeds")
        if self.equivalence_margin is not None and not 0 < self.equivalence_margin < 1:
            raise ValueError("success equivalence margin must lie strictly between zero and one")
        if (
            self.resampling_policy.resamples > 100000
            or self.resampling_policy.resamples * len(self.pairs) * len(self.labels) > 2000000
        ):
            raise ValueError("replay resampling work exceeds finite limit")


@dataclass(frozen=True, kw_only=True)
class ReplayContrast(RMRORecord):
    pair_id: str
    keep_cost: float
    omit_cost: float
    signed_savings: float
    keep_time_units: int
    omit_time_units: int
    keep_success: bool
    omit_success: bool
    protected_loss: bool


@dataclass(frozen=True, kw_only=True)
class ReplayAssessment(RMRORecord):
    label: str
    roles: tuple[str, ...]
    decision: str
    reasons: tuple[str, ...]
    effect: PairedEstimate
    cost_savings: PairedEstimate
    observations: tuple[PairedObservation, ...]
    contrasts: tuple[ReplayContrast, ...]
    teaching_value: float | None = None
    retention_value: float | None = None

    def _validate(self) -> None:
        for role in self.roles:
            _choice(
                role,
                (
                    "essential",
                    "contributory",
                    "protective",
                    "context-dependent",
                    "developmentally useful",
                    "oversight",
                    "redundant within tested scope",
                    "detrimental",
                    "unresolved",
                ),
            )
        _choice(
            self.decision,
            ("retain", "remove_within_scope", "condition", "reconstruct", "reject", "unresolved"),
        )
        if self.teaching_value is not None or self.retention_value is not None:
            raise ValueError("teaching and retention were not measured by finite replay")


@dataclass(frozen=True, kw_only=True)
class ReplaySummary(RMRORecord):
    protocol_digest: str
    expected_pair_ids: tuple[str, ...]
    observed_pair_ids: tuple[str, ...]
    retained_strata: tuple[str, ...]
    source_references: tuple[SourceReference, ...]
    source_restriction: str
    assessments: tuple[ReplayAssessment, ...]
    reasons: tuple[str, ...]
    final_combined_confirmed: bool
    verification_usage: ResourceUsage
    usage: ResourceUsage
    scope: str
    elapsed_seconds_measured: bool = False

    def _validate(self) -> None:
        _validate_derivation(self.source_references, self.source_restriction)
        if self.elapsed_seconds_measured:
            raise ValueError("finite replay wall time is unavailable")
