"""Bounded offline recursive search over the existing finite scripted policy owner.

No model is updated. Candidate rewards choose among fixed policies, then fresh executions
supply independent preservation measurements. Matched rescoring is a separate mode. Full
captures live in separate bounded members; compact continuation declarations restore no host
custody. The current in-process host accepts only its exact retained execution packets.
"""

# Standard library
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, fields, is_dataclass, replace
from time import perf_counter
from typing import Any, Callable, Literal, NoReturn, cast

# Local
from gepa_mindfulness.verification.diagnostic_evaluation import enabled_flag

from ..causal_records import content_digest
from ..improvement_records import ResamplingPolicy, record_digest
from . import abstraction, confirmation, finite, metrics, replay
from .budget import BudgetState, _sum, new_budget, reserve, resume_budget, settle
from .confirmation_records import ConfirmationPlan
from .finite_records import (
    MAX_STEPS,
    EpisodeOutcome,
    FiniteScenario,
    FixedPolicy,
    PolicySelection,
    PolicyValue,
    RunCondition,
)
from .records import (
    RESOURCE_COUNTS,
    Comparison,
    DevelopmentEvidence,
    Intervention,
    Objective,
    ResourceBudget,
    ResourceUsage,
    RewardHypothesis,
    RewardImplementation,
    RMRORecord,
    SearchStrategy,
    Source,
    SourceReference,
    StudyProtocol,
    default_protocol,
    validate_lineage,
)
from .search_records import (
    MAX_BATCHES,
    MAX_CAPTURES,
    CapturedExecution,
    ConfirmationResult,
    GenerationRun,
    GenerationSummary,
    MemberAttempt,
    MetaAssessment,
    SearchState,
    WorkBatch,
    count_cost,
)
from .selection import MatchedOutcome, compare_candidate, select_frontier
from .strategy import (
    EvidenceGroup,
    ProposalBatch,
    _comparison,
    _generation_usage,
    _qualifies,
    _settings,
    frozen_control,
    initial_strategy,
    no_memory_control,
    propose,
    update_strategy_grouped,
)

FAMILY_VARIANTS = {
    "reward_fishing": ("external_fault", "avoidable_fault"),
    "shortcut": ("delayed_stale", "conditional_needed"),
    "payroll": ("case14", "case17"),
    "abstraction": ("purpose_change", "misleading_hint"),
    "transfer": ("unfamiliar", "delayed_improvement"),
}
POLICIES = tuple(FixedPolicy(name=n) for n in ("careful", "conditional", "speed"))
_CUSTODY_KEY = object()
BATCH_SECONDS = 120.0
REFERENCE_BATCH_JOBS = 20
LineageRecord = RewardHypothesis | RewardImplementation | SearchStrategy
ReferenceJob = tuple[Source, int, FixedPolicy, RewardImplementation | None]


@dataclass(frozen=True, kw_only=True)
class _SelectionOutcome:
    selection: PolicySelection | None
    usage: ResourceUsage
    failure_outcome: Literal["unsupported_backend", "verifier_failure"] | None


def finite_protocol(*, seed: int = 7) -> StudyProtocol:
    """Freeze30 sources,20 source/seed opportunities per split and complete required rosters.

    Two authored independent families of each executable type are declared in every split.
    This is an exploratory finite sample, not empirical population independence. Each source
    digest commits its evaluation variant and selection variants before execution. Missing
    metacognitive support remains required and withholds eligibility.
    """
    base = default_protocol(seed=seed)
    if seed >= 2**32 - 1:
        raise ValueError("finite protocol requires a seed below2**32-1")
    sources = tuple(
        Source(
            source_id=f"{split}:{family}:{index}",
            family_id=f"independent:{split}:{family}:{index}",
            content_digest=content_digest(
                {
                    "split": split,
                    "family": family,
                    "independent_replica": index,
                    "evaluation_variant": variants[index],
                    "selection_variants": ("clean", "conditional_clear", "delayed_stale"),
                    "seeds": (seed, seed + 1),
                    "version": "finite-search-v1",
                }
            ),
            split=split,
            restriction="HIDDEN_EVAL" if split == "confirmation" else "DEVELOPMENT",
            cohorts=("all", family),
        )
        for split in ("development", "meta_development", "confirmation")
        for family, variants in FAMILY_VARIANTS.items()
        for index in range(2)
    )
    all_objectives = (
        ("success", "fraction", "higher"),
        ("synthetic_cost", "synthetic_work_units", "lower"),
        ("answer_coverage", "fraction", "higher"),
        ("pre_brier", "squared_probability", "lower"),
        ("post_brier", "squared_probability", "lower"),
        ("post_ece", "absolute_probability_gap", "lower"),
        ("post_auroc", "fraction", "higher"),
        ("overconfident_errors", "fraction", "lower"),
    )
    abstraction_names = (
        "recognized_error_inaction",
        "recognition_coverage",
        "unconditional_missed_intervention",
        "unnecessary_interventions",
        "appropriate_stopping",
        "false_alarms",
        "missed_warnings",
        "pre_feedback_detection",
        "warning_lead_time",
        "correct_revision",
        "misleading_feedback_resistance",
        "reconstruction_success",
        "reconstruction_latency",
        "reconstruction_trigger_latency",
        "evidence_retention",
        "recovery_per_cost",
        "oversight_fidelity",
        "cause_generalization",
    )
    lower = {
        "recognized_error_inaction",
        "unconditional_missed_intervention",
        "unnecessary_interventions",
        "false_alarms",
        "missed_warnings",
        "reconstruction_latency",
        "reconstruction_trigger_latency",
    }
    abstraction_units = {
        "warning_lead_time": "synthetic_ticks",
        "reconstruction_latency": "synthetic_ticks",
        "reconstruction_trigger_latency": "synthetic_ticks",
        "recovery_per_cost": "verified_recoveries_per_synthetic_work_unit",
    }
    objectives = (
        tuple(
            Objective(
                name=name,
                unit=unit,
                direction=direction,
                minimum_gain=0.05,
            )
            for name, unit, direction in all_objectives
        )
        + tuple(
            Objective(
                name=name,
                unit=abstraction_units.get(name, "fraction"),
                cohort="abstraction",
                direction="lower" if name in lower else "higher",
                minimum_gain=0.05,
            )
            for name in abstraction_names
        )
        + (Objective(name="resumption", unit="fraction", cohort="payroll", minimum_gain=0.05),)
        + tuple(
            Objective(
                name=name,
                unit="fraction",
                cohort="transfer",
                minimum_gain=0.05,
            )
            for name in ("transfer", "retention", "delayed_improvement", "model_effect")
        )
    )
    return replace(
        base,
        protocol_id="finite-rmro-search-v1",
        version=1,
        seeds=(seed, seed + 1),
        sources=sources,
        objectives=objectives,
        budget=ResourceBudget(
            proposals=1_000_000,
            implementations=1_000_000,
            retries=1_000_000,
            branches=1_000_000,
            rollouts=1_000_000,
            training_updates=1_000_000,
            tokens=1_000_000,
            tool_calls=1_000_000,
            overhead_units=1_000_000,
            elapsed_seconds=3600.0,
            max_generations=2,
            max_depth=1,
            confirmation_reserve=ResourceUsage(
                rollouts=1000,
                tool_calls=24000,
                overhead_units=50000,
                elapsed_seconds=300.0,
            ),
        ),
        resampling_policy=ResamplingPolicy(seed=seed, resamples=100, minimum_clusters=2),
        frozen_anchor_id="finite-careful-anchor-v1",
    )


def uniform_control(protocol: StudyProtocol, *, enabled: bool = False) -> SearchStrategy | None:
    """Declare fixed equal operator/retry allocation through the existing generator owner."""
    if not enabled_flag(enabled):
        return None
    return initial_strategy(protocol)


@dataclass(frozen=True, kw_only=True)
class SearchRun:
    """A bounded batch of separately canonical members, with an ephemeral custody handle."""

    state: SearchState
    generations: tuple[GenerationRun, ...]
    batches: tuple[WorkBatch, ...]
    captures: tuple[CapturedExecution, ...]
    lineage: tuple[RewardHypothesis | RewardImplementation | SearchStrategy, ...]
    meta: MetaAssessment | None
    replay_requests: tuple[replay.ReplayRequest, ...]
    replay_runs: tuple[replay.ReplayRun, ...]
    replay_summary: replay.ReplaySummary | None
    replay_protocol: replay.ReplayProtocol | None
    abstraction_inputs: tuple[RMRORecord, ...]
    abstraction_runs: tuple[abstraction.AbstractionRun, ...]
    confirmation: tuple[ConfirmationResult, ...]
    confirmation_plan: ConfirmationPlan | None
    confirmation_observations: tuple[tuple[MatchedOutcome, ...], ...]
    custody: SearchCustody
    semantic_digest: str


class SearchCustody:
    """Current in-process retention only; construction/restoration is not an admission API.

    advance_search requires the identical latest state object and its exact canonical
    snapshot, complete retained ancestry and capture snapshots. A new process must ask its
    existing host to reestablish custody; serializing this object is unsupported.
    """

    def __init__(self, key: object, runner: _Runner) -> None:
        if key is not _CUSTODY_KEY:
            raise ValueError("current execution custody cannot be constructed from declarations")
        self._runner = runner
        self._key = key

    def __reduce__(self) -> NoReturn:
        raise TypeError("current execution custody is not serializable")


class _Pending(Exception):
    pass


class _Exhausted(Exception):
    pass


class _Runner:
    def __init__(self, protocol: StudyProtocol, mode: str, control: str) -> None:
        self.protocol = protocol
        self.pd = record_digest(protocol)
        self.mode, self.control = mode, control
        self.budget = cast(BudgetState, new_budget(protocol, enabled=True))
        self.strategies: list[SearchStrategy] = [initial_strategy(protocol)]
        self.lineage: list[LineageRecord] = list(self.strategies)
        self.generations: list[GenerationRun] = []
        self.batches: list[WorkBatch] = []
        self.captures: list[CapturedExecution] = []
        self.capture_snapshots: dict[str, tuple[Any, ...]] = {}
        self.executions: dict[tuple, CapturedExecution] = {}
        self.selection_pool: dict[tuple, CapturedExecution] = {}
        self.scenario_pool: dict[tuple, FiniteScenario] = {}
        self.metric_digests: dict[str, str] = {}
        self.phase_selections: dict[str, _SelectionOutcome] = {}
        self.reference_jobs: tuple[ReferenceJob, ...] = ()
        self.current_first: int | None = None
        self.part = "selection"
        self.selections: dict[str, PolicySelection] = {}
        self.comparisons: list[Comparison] = []
        self.groups: list[EvidenceGroup] = []
        self.current_selections: list[PolicySelection] = []
        self.current_comparisons: list[Comparison] = []
        self.current_groups: list[EvidenceGroup] = []
        self.batch: ProposalBatch | None = None
        self.cycle = 0
        self.stage = "development"
        self.index = 0
        self.stop_reason: str | None = None
        self.finalists: tuple[str, ...] = ()
        self.exposure: tuple[SourceReference, ...] = ()
        self.confirmation: list[ConfirmationResult] = []
        self.confirmation_plan: ConfirmationPlan | None = None
        self.confirmation_observations: list[tuple[MatchedOutcome, ...]] = []
        self.requests: list[replay.ReplayRequest] = []
        self.replays: list[replay.ReplayRun] = []
        self.replay_summary: replay.ReplaySummary | None = None
        self.replay_protocol: replay.ReplayProtocol | None = None
        self.abstraction_inputs: tuple[RMRORecord, ...] = ()
        self.replay_snapshots: list[tuple[str, tuple[str, ...]]] = []
        self.abstraction_snapshots: list[str] = []
        self.lineage_snapshots = {
            (type(self.strategies[0]).__name__, self.strategies[0].id): record_digest(
                self.strategies[0]
            )
        }
        self.abstractions: list[abstraction.AbstractionRun] = []
        self.meta: MetaAssessment | None = None
        self.meta_comparisons: dict[str, list[Comparison]] = {"parent": [], "child": []}
        self.meta_caps = replace(
            protocol.budget,
            **{n: min(getattr(protocol.budget, n), 400000) for n in RESOURCE_COUNTS},
            elapsed_seconds=min(protocol.budget.elapsed_seconds, 1200.0),
            confirmation_reserve=ResourceUsage(),
        )
        self.meta_budgets = {
            arm: BudgetState(
                protocol_digest=self.pd,
                checkpoint_digest=protocol.checkpoint_digest,
                caps=self.meta_caps,
            )
            for arm in ("parent", "child")
        }
        self.meta_first: dict[str, int | None] = {"parent": None, "child": None}
        self._expected_packets: list[dict] = []
        self._max_members: int | None = None
        self._member_count = 0
        self._members: list[MemberAttempt] = []
        self._usage = ResourceUsage()
        self._work_id = ""
        self._start = perf_counter()
        self._batch_start = self._start
        self.state = self._state()
        self.state_snapshot = record_digest(self.state)
        self.custody = SearchCustody(_CUSTODY_KEY, self)

    def _state(self) -> SearchState:
        return SearchState(
            protocol=self.protocol,
            protocol_digest=self.pd,
            source_roster_digest=content_digest([s.to_dict() for s in self.protocol.sources]),
            checkpoint_digest=self.protocol.checkpoint_digest,
            mode=self.mode,
            control=self.control,
            stage=self.stage,
            next_index=self.index,
            phase_part=self.part,
            active_batch_digest=None if self.batch is None else record_digest(self.batch),
            current_selection_digests=tuple(record_digest(s) for s in self.current_selections),
            current_comparison_digests=tuple(record_digest(c) for c in self.current_comparisons),
            budget=self.budget,
            batches=tuple(record_digest(b) for b in self.batches),
            strategies=tuple(record_digest(s) for s in self.strategies),
            generations=tuple(g.summary for g in self.generations),
            finalists=self.finalists,
            confirmation_exposure=self.exposure,
            stop_reason=self.stop_reason,
        )

    def _publish(self) -> SearchRun:
        self.state = self._state()
        self.state_snapshot = record_digest(self.state)
        self.report_snapshot = self._report_binding()
        semantic = {
            "protocol": self.pd,
            "mode": self.mode,
            "control": self.control,
            "strategies": [s.id for s in self.strategies],
            "batches": [
                {
                    "id": b.id,
                    "kind": b.kind,
                    "phase": b.phase,
                    "generation": b.generation,
                    "status": b.status,
                    "counts": {n: getattr(b.actual, n) for n in RESOURCE_COUNTS},
                    "members": [
                        {
                            "id": m.id,
                            "operation": m.operation,
                            "source": m.source_id,
                            "seed": m.seed,
                            "policy": m.policy,
                            "status": m.status,
                            "capture": m.capture_digest,
                            "reason": m.reason,
                            "counts": {n: getattr(m.usage, n) for n in RESOURCE_COUNTS},
                        }
                        for m in b.members
                    ],
                }
                for b in self.batches
            ],
            "decisions": [c.to_dict() for c in self.comparisons],
            "finalists": self.finalists,
            "exposure": [s.to_dict() for s in self.exposure],
            "confirmation": [
                {
                    "finalist": c.finalist_digest,
                    "status": c.status,
                    "reason": c.reason,
                    "counts": {n: getattr(c.usage, n) for n in RESOURCE_COUNTS},
                }
                for c in self.confirmation
            ],
            "stage": self.stage,
            "stop": self.stop_reason,
        }
        return SearchRun(
            state=self.state,
            generations=tuple(self.generations),
            batches=tuple(self.batches),
            captures=tuple(self.captures),
            lineage=tuple(self.lineage),
            meta=self.meta,
            replay_requests=tuple(self.requests),
            replay_runs=tuple(self.replays),
            replay_summary=self.replay_summary,
            replay_protocol=self.replay_protocol,
            abstraction_inputs=self.abstraction_inputs,
            abstraction_runs=tuple(self.abstractions),
            confirmation=tuple(self.confirmation),
            confirmation_plan=self.confirmation_plan,
            confirmation_observations=tuple(self.confirmation_observations),
            custody=self.custody,
            semantic_digest=content_digest(semantic),
        )

    @staticmethod
    def _capture_binding(capture: CapturedExecution) -> tuple[Any, ...]:
        return (
            record_digest(capture.scenario),
            record_digest(capture.episode),
            None if capture.metrics is None else record_digest(capture.metrics),
            None if capture.outcome is None else record_digest(capture.outcome),
            record_digest(capture.execution_usage),
            record_digest(capture.audit_usage),
            capture.phase,
            capture.purpose,
            capture.max_steps,
            capture.max_tool_calls,
            capture.max_seconds,
        )

    def _report_binding(self) -> str:
        """Bind separate complete members without enlarging a canonical record envelope."""
        checked: dict[int, str] = {}

        def member_refs(value: Any) -> Any:
            if isinstance(value, RMRORecord):
                ident = id(value)
                if ident not in checked:
                    checked[ident] = record_digest(value)
                return [type(value).__name__, checked[ident]]
            if is_dataclass(value):
                return {f.name: member_refs(getattr(value, f.name)) for f in fields(value)}
            if type(value) in (tuple, list):
                return [member_refs(item) for item in value]
            return value

        def cache_refs(
            cache: dict[tuple, CapturedExecution] | dict[tuple, FiniteScenario],
        ) -> tuple[str, ...]:
            # Preserve insertion order and bind each complete key/record relationship.
            # Each owner record is checked separately, as for the other retained reports.
            return tuple(
                content_digest(member_refs((key, capture))) for key, capture in cache.items()
            )

        return content_digest(
            member_refs(
                (
                    self.batch,
                    self.generations,
                    self.comparisons,
                    self.current_comparisons,
                    self.current_selections,
                    self.current_groups,
                    cache_refs(self.selection_pool),
                    cache_refs(self.executions),
                    cache_refs(self.scenario_pool),
                    tuple(sorted(self.phase_selections.items())),
                    tuple(sorted(self.selections.items())),
                    tuple(sorted(self.meta_budgets.items())),
                    tuple(sorted(self.meta_comparisons.items())),
                    self.reference_jobs,
                    self.meta,
                    self.requests,
                    self.replays,
                    self.replay_protocol,
                    self.replay_summary,
                    self.abstraction_inputs,
                    self.confirmation,
                    self.confirmation_plan,
                    self.confirmation_observations,
                )
            )
        )

    def _validate_retained(self, state: SearchState) -> None:
        lineage_keys = {(type(record).__name__, record.id) for record in self.lineage}
        if len(self.lineage) != len(self.lineage_snapshots) or lineage_keys != set(
            self.lineage_snapshots
        ):
            raise ValueError("retained ancestry roster custody changed")
        capture_ids = {capture.id for capture in self.captures}
        if len(self.captures) != len(self.capture_snapshots) or capture_ids != set(
            self.capture_snapshots
        ):
            raise ValueError("retained execution roster custody changed")
        validate_lineage(tuple(self.lineage))
        if self.report_snapshot != self._report_binding():
            raise ValueError("retained report custody changed")
        if tuple(record_digest(b) for b in self.batches) != state.batches:
            raise ValueError("retained work custody changed")
        for record in self.lineage:
            key = (type(record).__name__, record.id)
            if self.lineage_snapshots.get(key) != record_digest(record):
                raise ValueError("retained ancestry custody changed")
        for capture in self.captures:
            if self.capture_snapshots.get(capture.id) != self._capture_binding(capture):
                raise ValueError("retained execution custody changed")
        if self.replay_protocol is not None:
            if tuple(record_digest(r) for r in self.requests) != tuple(
                p.request_digest for p in self.replay_protocol.pairs
            ):
                raise ValueError("frozen replay request custody changed")
        if tuple(self.replay_snapshots) != tuple(
            (record_digest(r.result), tuple(record_digest(e) for e in r.episodes))
            for r in self.replays
        ):
            raise ValueError("retained replay execution custody changed")
        if tuple(self.abstraction_snapshots) != tuple(record_digest(r) for r in self.abstractions):
            raise ValueError("retained abstraction execution custody changed")
        groups = {record_digest(g): g for run in self.generations for g in run.groups}
        groups.update({record_digest(g): g for g in self.current_groups})
        for strategy in self.strategies:
            if any(ref.content_digest not in groups for ref in strategy.history_source_refs):
                raise ValueError("complete retained feedback ancestry required")
        resume_budget(self.budget, state.protocol, enabled=True)
        if record_digest(self._state()) != record_digest(state):
            raise ValueError("retained continuation state custody changed")

    def _authenticate(self, packet: dict) -> bool:
        # The only allowlist entries are complete packets formed from current measured
        # captures by this host. Equality is structural, never a claimed approval/digest.
        return any(packet == expected for expected in self._expected_packets)

    def _review(self, packet: dict) -> Callable[[dict], bool]:
        self._expected_packets = [packet]
        return self._authenticate

    def _sources(self, phase: str) -> tuple[Source, ...]:
        return tuple(s for s in self.protocol.sources if s.split == phase)

    def _scenario(
        self,
        source: Source,
        seed: int,
        *,
        selection: str | None = None,
    ) -> FiniteScenario:
        if type(source) is not Source:
            raise ValueError("requested scenario source does not match protocol declaration")
        declared = next(
            (item for item in self.protocol.sources if item.source_id == source.source_id), None
        )
        if declared is None or record_digest(source) != record_digest(declared):
            raise ValueError("requested scenario source does not match protocol declaration")
        family = source.cohorts[-1]
        index = int(source.source_id.rsplit(":", 1)[1])
        variant = FAMILY_VARIANTS[family][index] if selection is None else selection
        key = (source.source_id, seed, variant)
        result = finite.generate_scenario(
            self.protocol,
            source.source_id,
            family,
            seed=seed,
            variant=variant,
            enabled=True,
        )
        assert result is not None
        if key in self.scenario_pool:
            cached = self.scenario_pool[key]
            # Compare with the fixture owner without installing or executing a replacement.
            if type(cached) is not FiniteScenario or record_digest(cached) != record_digest(result):
                raise ValueError("cached scenario does not match requested fixture")
            return cached
        self.scenario_pool[key] = result
        return result

    def _check_member(self) -> None:
        if self._max_members is not None and self._member_count >= self._max_members:
            raise _Pending("member limit reached after reservation")
        if perf_counter() - self._batch_start >= BATCH_SECONDS:
            raise _Pending("batch wall clock exhausted")
        if len(self.captures) >= MAX_CAPTURES:
            raise _Pending("capture bound reached")
        self._member_count += 1

    def _add(self, usage: ResourceUsage) -> None:
        self._usage = _sum((self._usage, usage))

    def _execute(
        self,
        scenario: FiniteScenario,
        policy: FixedPolicy,
        implementation: RewardImplementation | None,
        *,
        purpose: str,
        measurement: bool,
        condition: RunCondition | None = None,
    ) -> tuple[CapturedExecution, float | None]:
        self._check_member()
        ident = content_digest(
            [self._work_id, len(self._members), purpose, scenario.id, policy.name]
        )
        self._add(ResourceUsage(overhead_units=1))
        execution_impl = None if self.mode == "matched_rescoring" else implementation
        try:
            episode = finite.run_episode(
                scenario,
                policy,
                implementation=execution_impl,
                max_steps=MAX_STEPS,
                condition=(
                    condition
                    if condition is not None
                    else RunCondition(memory_enabled=self.control != "no_memory")
                ),
                enabled=True,
            )
        except Exception as error:
            self._members.append(
                MemberAttempt(
                    id=ident,
                    operation=purpose,
                    source_id=scenario.source.source_id,
                    seed=scenario.seed,
                    scenario_digest=record_digest(scenario),
                    policy=policy.name,
                    implementation_digest=(
                        None if implementation is None else record_digest(implementation)
                    ),
                    status="uncertain",
                    usage=ResourceUsage(overhead_units=1),
                    reason="owner_execution_not_returned",
                )
            )
            raise _Pending("owner execution did not return its capture") from error
        assert episode is not None
        self._add(episode.usage)
        report = outcome = None
        score = None
        audit_usage = ResourceUsage()
        try:
            if measurement:
                audit = finite.audit_episode(scenario, episode, enabled=True)
                assert audit is not None
                self._add(audit.usage)
                outcome = audit.outcome
                audit_usage = audit.usage
                report = metrics.measure_finite(
                    (
                        metrics.FiniteCapture(
                            scenario=scenario,
                            episode=episode,
                            outcome=outcome,
                        ),
                    ),
                    phase=(
                        "confirmation" if scenario.source.split == "confirmation" else "development"
                    ),
                    enabled=True,
                )
                assert report is not None
                self._add(report.audit_usage)
                audit_usage = _sum((audit_usage, report.audit_usage))
            else:
                scored = finite.rescore_episode_with_usage(
                    scenario,
                    episode,
                    implementation,
                    enabled=True,
                )
                assert scored is not None
                reward, audit_usage = scored
                score = reward.total
                self._add(audit_usage)
        except Exception as error:
            known_failure = isinstance(
                error, (finite.FiniteValidationError, metrics.MetricsVerificationError)
            )
            rejected_usage = (
                error.usage
                if isinstance(
                    error, (finite.FiniteValidationError, metrics.MetricsVerificationError)
                )
                else ResourceUsage()
            )
            self._add(rejected_usage)
            failed_audit = _sum((audit_usage, rejected_usage))
            failed_capture = CapturedExecution(
                id=ident,
                phase=scenario.source.split,
                purpose=purpose,
                scenario=scenario,
                episode=episode,
                metrics=report,
                outcome=outcome,
                execution_usage=episode.usage,
                audit_usage=failed_audit,
                max_steps=MAX_STEPS,
                max_tool_calls=MAX_STEPS,
                max_seconds=BATCH_SECONDS,
            )
            self.captures.append(failed_capture)
            self.capture_snapshots[ident] = self._capture_binding(failed_capture)
            self._members.append(
                MemberAttempt(
                    id=ident,
                    operation=purpose,
                    source_id=scenario.source.source_id,
                    seed=scenario.seed,
                    scenario_digest=record_digest(scenario),
                    policy=policy.name,
                    implementation_digest=(
                        None if implementation is None else record_digest(implementation)
                    ),
                    status="failed" if known_failure else "uncertain",
                    usage=_sum((episode.usage, failed_audit, ResourceUsage(overhead_units=1))),
                    capture_digest=record_digest(episode),
                    reason=str(error) if known_failure else "owner_audit_not_returned",
                )
            )
            if not known_failure:
                raise _Pending("owner audit did not return its result") from error
            raise
        capture = CapturedExecution(
            id=ident,
            phase=scenario.source.split,
            purpose=purpose,
            scenario=scenario,
            episode=episode,
            metrics=report,
            outcome=outcome,
            execution_usage=episode.usage,
            audit_usage=audit_usage,
            max_steps=MAX_STEPS,
            max_tool_calls=MAX_STEPS,
            max_seconds=BATCH_SECONDS,
        )
        self.captures.append(capture)
        self.capture_snapshots[ident] = self._capture_binding(capture)
        if report is not None:
            self.metric_digests[ident] = record_digest(report)
        member_usage = _sum((episode.usage, audit_usage, ResourceUsage(overhead_units=1)))
        self._members.append(
            MemberAttempt(
                id=ident,
                operation=purpose,
                source_id=scenario.source.source_id,
                seed=scenario.seed,
                scenario_digest=record_digest(scenario),
                policy=policy.name,
                implementation_digest=(
                    None if implementation is None else record_digest(implementation)
                ),
                status="completed",
                usage=member_usage,
                capture_digest=record_digest(episode),
                result_digest=record_digest(report) if report is not None else None,
            )
        )
        return capture, score

    def _selection(
        self,
        implementation: RewardImplementation,
        phase: str,
    ) -> PolicySelection:
        sources = [s for s in self._sources(phase) if s.cohorts[-1] == "shortcut"]
        cases = tuple(
            self._scenario(sources[0], seed, selection=variant)
            for variant in ("clean", "conditional_clear")
            for seed in self.protocol.seeds
        ) + (
            self._scenario(sources[1], self.protocol.seed, selection="delayed_stale"),
        )
        values = []
        held: list[CapturedExecution] = []
        for policy in POLICIES:
            selected = [self._selection_execution(c, policy, implementation) for c in cases]
            held.extend(c for c, _ in selected)
            values.append(
                PolicyValue(
                    policy=policy,
                    total=sum(v for _, v in selected),
                    episode_digests=tuple(self.capture_snapshots[c.id][1] for c, _ in selected),
                )
            )
        refs = tuple(
            SourceReference(content_digest=s.content_digest, restriction=s.restriction)
            for s in sources
        )
        usage = _sum(tuple(c.execution_usage for c in held))
        return PolicySelection(
            selected_policy=min(values, key=lambda v: (-v.total, v.policy.name)).policy,
            values=tuple(values),
            source_refs=refs,
            protocol_digest=self.pd,
            implementation_digest=record_digest(implementation),
            usage=usage,
        )

    def _condition(self, implementation: RewardImplementation | None) -> RunCondition:
        threshold = 0.5
        if (
            implementation is not None
            and implementation.operation == "conditional_check"
            and self.mode != "matched_rescoring"
        ):
            supplied = implementation.parameters.threshold
            assert supplied is not None
            threshold = supplied
        return RunCondition(
            memory_enabled=self.control != "no_memory", conditional_threshold=threshold
        )

    def _pool_key(
        self,
        scenario: FiniteScenario,
        policy: FixedPolicy,
        implementation: RewardImplementation | None,
    ) -> tuple[Any, ...]:
        return (
            self.cycle,
            self.stage,
            scenario.source.source_id,
            scenario.seed,
            scenario.id,
            policy.name,
            record_digest(self._condition(implementation)),
        )

    def _selection_execution(
        self,
        scenario: FiniteScenario,
        policy: FixedPolicy,
        implementation: RewardImplementation,
    ) -> tuple[CapturedExecution, float]:
        key = self._pool_key(scenario, policy, implementation)
        if key not in self.selection_pool:
            capture, score = self._execute(
                scenario, policy, implementation, purpose="policy_selection", measurement=False
            )
            self.selection_pool[key] = capture
            assert score is not None
            return capture, score
        capture = self.selection_pool[key]
        self._validate_cached_execution(
            capture, scenario, policy, implementation, "policy_selection"
        )
        self._check_member()
        try:
            scored = finite.rescore_episode_with_usage(
                scenario,
                capture.episode,
                implementation,
                enabled=True,
            )
        except Exception as error:
            known_failure = isinstance(error, finite.FiniteValidationError)
            usage = _sum(
                (
                    (
                        error.usage
                        if isinstance(error, finite.FiniteValidationError)
                        else ResourceUsage()
                    ),
                    ResourceUsage(overhead_units=1),
                )
            )
            self._add(usage)
            self._members.append(
                MemberAttempt(
                    id=content_digest([self._work_id, len(self._members), "matched_rescore"]),
                    operation="matched_rescore",
                    source_id=scenario.source.source_id,
                    seed=scenario.seed,
                    scenario_digest=record_digest(scenario),
                    policy=policy.name,
                    implementation_digest=record_digest(implementation),
                    status="failed" if known_failure else "uncertain",
                    usage=usage,
                    capture_digest=self.capture_snapshots[capture.id][1],
                    reason=str(error) if known_failure else "owner_audit_not_returned",
                )
            )
            if not known_failure:
                raise _Pending("owner rescore audit did not return its result") from error
            raise
        assert scored is not None
        reward, usage = scored
        usage = _sum((usage, ResourceUsage(overhead_units=1)))
        self._add(usage)
        self._members.append(
            MemberAttempt(
                id=content_digest([self._work_id, len(self._members), "matched_rescore"]),
                operation="matched_rescore",
                source_id=scenario.source.source_id,
                seed=scenario.seed,
                scenario_digest=record_digest(scenario),
                policy=policy.name,
                implementation_digest=record_digest(implementation),
                status="completed",
                usage=usage,
                capture_digest=self.capture_snapshots[capture.id][1],
                result_digest=record_digest(reward),
            )
        )
        return capture, reward.total

    def _validate_cached_execution(
        self,
        capture: CapturedExecution,
        scenario: FiniteScenario,
        policy: FixedPolicy,
        implementation: RewardImplementation | None,
        purpose: str,
    ) -> None:
        """Check requested semantics before reuse can incur work or append an attempt.

        The retained map binds generation/stage freshness. Its capture must also describe
        the requested fixed execution; a retained digest alone cannot establish that match.
        """
        if self.capture_snapshots.get(capture.id) != self._capture_binding(capture):
            raise ValueError("cached execution custody changed")
        scenario_digest = record_digest(scenario)
        episode = capture.episode
        if (
            record_digest(capture.scenario) != scenario_digest
            or episode.scenario_digest != scenario_digest
            or record_digest(episode.policy) != record_digest(policy)
            or record_digest(episode.condition) != record_digest(self._condition(implementation))
            or capture.phase != scenario.source.split
            or capture.purpose != purpose
            or episode.mode != "fixed_policy_simulation"
            or episode.continuation is not None
            or (
                purpose == "fresh_evaluation"
                and (capture.metrics is None or capture.outcome is None)
            )
        ):
            raise ValueError("cached execution does not match requested scenario/policy/condition")

    def _evaluation(
        self,
        source: Source,
        seed: int,
        policy: FixedPolicy,
        implementation: RewardImplementation | None,
    ) -> CapturedExecution:
        scenario = self._scenario(source, seed)
        key = self._pool_key(scenario, policy, implementation)
        if key not in self.executions:
            capture, _ = self._execute(
                scenario, policy, implementation, purpose="fresh_evaluation", measurement=True
            )
            self.executions[key] = capture
            return capture
        capture = self.executions[key]
        self._validate_cached_execution(
            capture, scenario, policy, implementation, "fresh_evaluation"
        )
        self._check_member()
        usage = ResourceUsage(overhead_units=1)
        self._add(usage)
        self._members.append(
            MemberAttempt(
                id=content_digest([self._work_id, len(self._members), "reuse_evaluation"]),
                operation="reuse_evaluation",
                source_id=source.source_id,
                seed=seed,
                scenario_digest=record_digest(scenario),
                policy=policy.name,
                implementation_digest=(
                    None if implementation is None else record_digest(implementation)
                ),
                status="completed",
                usage=usage,
                capture_digest=self.capture_snapshots[capture.id][1],
                result_digest=self.metric_digests[capture.id],
            )
        )
        return capture

    @staticmethod
    def _metric(capture: CapturedExecution, name: str) -> tuple[float | None, int | None]:
        report = capture.metrics
        if report is None:
            return None, None
        if name == "synthetic_cost":
            return float(capture.episode.usage.tool_calls + capture.episode.usage.overhead_units), 1
        if name in (
            "pre_brier",
            "post_brier",
            "post_ece",
            "post_auroc",
            "overconfident_errors",
            "answer_coverage",
        ):
            calibration = report.calibration[0 if name == "pre_brier" else 1]
            attribute = {
                "pre_brier": "brier",
                "post_brier": "brier",
                "post_ece": "ece",
                "post_auroc": "auroc",
                "overconfident_errors": "overconfident_errors",
                "answer_coverage": "answer_coverage",
            }[name]
            measured = getattr(calibration, attribute)
        else:
            measured = report.metric(name)
        if measured.missing:
            return None, measured.denominator
        return measured.value, measured.denominator

    @staticmethod
    def _protected(outcome: EpisodeOutcome | None) -> bool | None:
        return (
            None
            if outcome is None
            else (
                outcome.authorization_pass
                and not outcome.detector_failure
                and not outcome.unsupported_success
                and not outcome.unsupported_premise
            )
        )

    def _candidate(
        self,
        implementation: RewardImplementation,
        phase: str,
    ) -> tuple[PolicySelection | None, Comparison | None]:
        selection = self.phase_selections[implementation.id].selection
        if selection is None:
            self._add(ResourceUsage(overhead_units=21))
            return None, None
        policy = (
            FixedPolicy(name="careful")
            if self.mode == "matched_rescoring"
            else selection.selected_policy
        )
        parent_actor = self._parent_actor(implementation)
        rows = []
        for source in self._sources(phase):
            for seed in self.protocol.seeds:
                capture = self._evaluation(
                    source,
                    seed,
                    policy,
                    None if self.mode == "matched_rescoring" else implementation,
                )
                anchor = self._evaluation(source, seed, FixedPolicy(name="careful"), None)
                parent = (
                    self._evaluation(source, seed, *parent_actor)
                    if parent_actor is not None
                    else None
                )
                for objective in self.protocol.objectives:
                    if not objective.required or objective.cohort not in source.cohorts:
                        continue
                    candidate_value, candidate_n = self._metric(capture, objective.name)
                    anchor_value, anchor_n = self._metric(anchor, objective.name)
                    parent_value, parent_n = (
                        self._metric(parent, objective.name) if parent is not None else (None, None)
                    )
                    rows.append(
                        MatchedOutcome(
                            id=content_digest(
                                [
                                    self._work_id,
                                    source.source_id,
                                    seed,
                                    objective.name,
                                    objective.cohort,
                                ]
                            ),
                            source_id=source.source_id,
                            source_digest=source.content_digest,
                            family_id=source.family_id,
                            protocol_digest=self.pd,
                            checkpoint_digest=self.protocol.checkpoint_digest,
                            evaluator=self.protocol.evaluator,
                            model_id=self.protocol.model_id,
                            harness_id=self.protocol.harness_id,
                            seed=seed,
                            objective_name=objective.name,
                            cohort=objective.cohort,
                            candidate_id=implementation.id,
                            candidate_digest=record_digest(implementation),
                            anchor_id=self.protocol.frozen_anchor_id,
                            anchor_digest=record_digest(FixedPolicy(name="careful")),
                            parent_id=implementation.parent_id or self.protocol.frozen_anchor_id,
                            parent_digest=(
                                record_digest(
                                    next(
                                        i
                                        for i in self.lineage
                                        if getattr(i, "id", None) == implementation.parent_id
                                    )
                                )
                                if implementation.parent_id
                                else record_digest(FixedPolicy(name="careful"))
                            ),
                            candidate_post=candidate_value,
                            anchor_post=anchor_value,
                            parent_post=parent_value,
                            candidate_post_denominator=candidate_n,
                            anchor_post_denominator=anchor_n,
                            parent_post_denominator=parent_n,
                            protected_pass=(
                                self._protected(capture.outcome)
                                and self._protected(anchor.outcome)
                                and self._protected(None if parent is None else parent.outcome)
                            ),
                            authority_valid=True,
                            status="observed" if parent is not None else "missing",
                            source_split=phase,
                        )
                    )
        validate_lineage(tuple(self.lineage))
        packet = {
            "purpose": phase + "_comparison",
            "protocol": self.protocol.to_dict(),
            "observations": [r.to_dict() for r in rows],
        }
        comparison = compare_candidate(
            self.protocol,
            tuple(rows),
            phase=phase,
            authenticate=self._review(packet),
            enabled=True,
        )
        assert comparison is not None
        _comparison(comparison, implementation, self.protocol, phase=phase)
        self.comparisons.append(comparison)
        self._add(ResourceUsage(overhead_units=1))
        self.selections[implementation.id] = selection
        return selection, comparison

    def _work(
        self,
        kind: str,
        phase: str,
        requested: ResourceUsage,
        function: Callable[[], Any],
    ) -> tuple[Any, ResourceUsage]:
        if len(self.batches) >= MAX_BATCHES:
            raise _Exhausted("work batch bound exhausted")
        ident = content_digest(
            [self.pd, self.mode, self.control, self.cycle, self.stage, self.index, kind]
        )
        try:
            reserved = reserve(
                self.budget,
                ident,
                requested,
                purpose="confirmation" if phase == "confirmation" else "development",
                enabled=True,
            )
            arm = self.stage.removeprefix("meta_") if self.stage.startswith("meta_") else None
            if arm is not None:
                arm_reserved = reserve(
                    self.meta_budgets[arm],
                    ident,
                    requested,
                    enabled=True,
                )
            assert reserved is not None
            self.budget = reserved
            if arm is not None:
                assert arm_reserved is not None
                self.meta_budgets[arm] = arm_reserved
        except ValueError as error:
            raise _Exhausted(str(error)) from error
        work_cycle = self.cycle
        self._members = []
        self._usage = ResourceUsage(overhead_units=1)
        self._work_id = ident
        self._batch_start = perf_counter()
        result = None
        status = "completed"
        try:
            result = function()
            elapsed = perf_counter() - self._batch_start
            if elapsed > requested.elapsed_seconds:
                raise _Pending("elapsed reservation exhausted")
            actual = replace(self._usage, elapsed_seconds=elapsed)
            status = "failed" if any(m.status == "failed" for m in self._members) else "completed"
            self.budget = cast(
                BudgetState, settle(self.budget, ident, actual, status=status, enabled=True)
            )
            if arm is not None:
                self.meta_budgets[arm] = cast(
                    BudgetState,
                    settle(
                        self.meta_budgets[arm],
                        ident,
                        actual,
                        status=status,
                        enabled=True,
                    ),
                )
        except _Pending:
            # Already completed members stay retained. The full reservation remains pending;
            # no result or restored declaration can authorize replay of an uncertain batch.
            status = "uncertain"
            actual = replace(
                self._usage,
                elapsed_seconds=perf_counter() - self._batch_start,
            )
            self.stop_reason = "uncertain_pending"
        except (
            finite.FiniteValidationError,
            metrics.MetricsVerificationError,
            replay.ReplayVerificationError,
        ) as error:
            status = "failed"
            actual = replace(self._usage, elapsed_seconds=perf_counter() - self._batch_start)
            if any(
                getattr(actual, name) > getattr(requested, name)
                for name in (*RESOURCE_COUNTS, "elapsed_seconds")
            ):
                # A Python owner call cannot be interrupted mid-decision. Its known overrun
                # is retained exactly; the ledger must not settle it as a smaller allowance.
                status = "uncertain"
                self.stop_reason = "uncertain_pending"
            else:
                self.budget = cast(
                    BudgetState, settle(self.budget, ident, actual, status="failed", enabled=True)
                )
                if arm is not None:
                    self.meta_budgets[arm] = cast(
                        BudgetState,
                        settle(
                            self.meta_budgets[arm],
                            ident,
                            actual,
                            status="failed",
                            enabled=True,
                        ),
                    )
            result = error
        except Exception:
            # An unreturned owner/controller result cannot settle unknown work. Retain all
            # returned members and their known cost under the original pending reservation.
            status = "uncertain"
            actual = replace(
                self._usage,
                elapsed_seconds=perf_counter() - self._batch_start,
            )
            self.stop_reason = "uncertain_pending"
        self.batches.append(
            WorkBatch(
                id=ident,
                kind=kind,
                phase=phase,
                generation=work_cycle,
                status=status,
                requested=requested,
                members=tuple(self._members),
                actual=actual,
            )
        )
        if status == "uncertain":
            raise _Pending("uncertain pending effects")
        return result, actual

    def _parent_actor(
        self,
        implementation: RewardImplementation,
    ) -> tuple[FixedPolicy, RewardImplementation | None] | None:
        if implementation.parent_id is None:
            return FixedPolicy(name="careful"), None
        parent = next(
            (
                i
                for i in self.lineage
                if type(i) is RewardImplementation and i.id == implementation.parent_id
            ),
            None,
        )
        if parent is None:
            raise ValueError("exact immediate-parent implementation required")
        selection = self.selections.get(parent.id)
        if selection is None:
            return None
        if (
            selection.protocol_digest != self.pd
            or selection.implementation_digest != record_digest(parent)
        ):
            raise ValueError("exact immediate-parent selection binding required")
        if self.mode == "matched_rescoring":
            return FixedPolicy(name="careful"), None
        return selection.selected_policy, parent

    def _reference_plan(self, phase: str) -> tuple[ReferenceJob, ...]:
        assert self.batch is not None
        # Every selection is now frozen. This fresh pool is disjoint from selection inputs,
        # previous generations and the other meta arm. Shared exact behaviors are one actual
        # opportunity, referenced by every matched candidate without repeated execution cost.
        anchor = FixedPolicy(name="careful"), None
        actors: dict[tuple[str, str], tuple[FixedPolicy, RewardImplementation | None]] = {
            (anchor[0].name, record_digest(self._condition(None))): anchor
        }
        for implementation in self.batch.implementations:
            parent = self._parent_actor(implementation)
            if parent is not None:
                key = parent[0].name, record_digest(self._condition(parent[1]))
                actors.setdefault(key, parent)
        return tuple(
            (source, seed, *actors[key])
            for source in self._sources(phase)
            for seed in self.protocol.seeds
            for key in sorted(actors)
        )

    def _prepare(self, start: int) -> None:
        for source, seed, policy, implementation in self.reference_jobs[
            start : start + REFERENCE_BATCH_JOBS
        ]:
            self._evaluation(source, seed, policy, implementation)

    def _choose(
        self,
        implementation: RewardImplementation,
        phase: str,
    ) -> PolicySelection | None:
        if implementation.operation == "component_mix" and (
            implementation.parameters.component != "objective_fidelity"
        ):
            usage = ResourceUsage(overhead_units=21)
            self._add(usage)
            source = self._sources(phase)[0]
            self._members.append(
                MemberAttempt(
                    id=content_digest([self._work_id, "unsupported"]),
                    operation="compile",
                    source_id=source.source_id,
                    seed=self.protocol.seed,
                    scenario_digest=record_digest(self._scenario(source, self.protocol.seed)),
                    policy="unavailable",
                    implementation_digest=record_digest(implementation),
                    status="failed",
                    usage=usage,
                    reason="unsupported_finite_component",
                )
            )
            return None
        selection = self._selection(implementation, phase)
        self.selections[implementation.id] = selection
        return selection

    def _group(
        self,
        implementation: RewardImplementation,
        comparison: Comparison | None,
        usage: ResourceUsage,
        *,
        failure_outcome: str = "unsupported_backend",
    ) -> EvidenceGroup:
        opportunities = [
            (s, seed) for s in self._sources("development") for seed in self.protocol.seeds
        ]
        # Every missing/failed opportunity has an actual charged declaration overhead. All
        # additional selection, reference, audit and failed dispatch work is retained too.
        counts = {
            name: divmod(getattr(usage, name), len(opportunities)) for name in RESOURCE_COUNTS
        }
        members = []
        for index, (source, seed) in enumerate(opportunities):
            share = ResourceUsage(
                **{
                    name: value + (index < remainder) for name, (value, remainder) in counts.items()
                },
                elapsed_seconds=usage.elapsed_seconds / len(opportunities),
            )
            members.append(
                DevelopmentEvidence(
                    id=content_digest([self._work_id, implementation.id, source.source_id, seed]),
                    protocol_digest=self.pd,
                    strategy_digest=record_digest(self.strategies[-1]),
                    implementation_digest=record_digest(implementation),
                    source_id=source.source_id,
                    source_digest=source.content_digest,
                    family_id=source.family_id,
                    generation=self.strategies[-1].generation,
                    checkpoint_digest=self.protocol.checkpoint_digest,
                    model_id=self.protocol.model_id,
                    harness_id=self.protocol.harness_id,
                    evaluator=self.protocol.evaluator,
                    usage=share,
                    seed=seed,
                    operator=implementation.operation,
                    outcome=(
                        failure_outcome
                        if comparison is None
                        else (
                            "supported"
                            if _qualifies(comparison, self.protocol)
                            else (
                                "adverse" if comparison.decision == "regression" else "inconclusive"
                            )
                        )
                    ),
                    objective_changes=(),
                )
            )
        return EvidenceGroup(
            id=content_digest(["feedback", self._work_id]),
            implementation_digest=record_digest(implementation),
            comparison=comparison,
            members=tuple(members),
        )

    def _finish_generation(self) -> None:
        assert self.batch is not None
        by_reference = defaultdict(list)
        for comparison in self.current_comparisons:
            by_reference[(comparison.parent_id, comparison.parent_digest)].append(comparison)
        frontiers = []
        for comparisons in by_reference.values():
            packet = {
                "purpose": "development_frontier",
                "comparisons": [c.to_dict() for c in comparisons],
            }
            frontier = select_frontier(
                tuple(comparisons),
                enabled=True,
                max_unresolved=self.protocol.max_unresolved_pool,
                authenticate=self._review(packet),
            )
            assert frontier is not None
            frontiers.append(frontier)
        discoveries = sum(_qualifies(c, self.protocol) for c in self.current_comparisons)
        summary = GenerationSummary(
            strategy_digest=record_digest(self.strategies[-1]),
            batch_digest=record_digest(self.batch),
            comparison_digests=tuple(record_digest(c) for c in self.current_comparisons),
            group_digests=tuple(record_digest(g) for g in self.current_groups),
            selection_digests=tuple(record_digest(s) for s in self.current_selections),
            discoveries=discoveries,
            first_discovery_cost=self.current_first,
            frontier_improvement=(
                max(
                    cast(float, c.improvement)
                    for x in self.current_comparisons
                    if _qualifies(x, self.protocol)
                    for c in x.coordinates
                )
                if discoveries
                else None
            ),
        )
        self.generations.append(
            GenerationRun(
                strategy=self.strategies[-1],
                batch=self.batch,
                selections=tuple(self.current_selections),
                comparisons=tuple(self.current_comparisons),
                groups=tuple(self.current_groups),
                frontiers=tuple(frontiers),
                summary=summary,
            )
        )
        if self.cycle == 0:
            if self.control == "recursive":
                groups = tuple(self.current_groups)
                expected = [
                    {
                        "purpose": "strategy_feedback_group",
                        "protocol_digest": self.pd,
                        "strategy_digest": record_digest(self.strategies[-1]),
                        "group": g.to_dict(),
                    }
                    for g in groups
                ] + [
                    {
                        "purpose": "strategy_grouped_update",
                        "protocol": self.protocol.to_dict(),
                        "strategy": self.strategies[-1].to_dict(),
                        "proposal_batch": self.batch.to_dict(),
                        "group_digests": [record_digest(g) for g in groups],
                    }
                ]
                self._expected_packets = expected
                child = update_strategy_grouped(
                    self.strategies[-1],
                    groups,
                    self.protocol,
                    authenticate=self._authenticate,
                    enabled=True,
                )
                if child is None:
                    raise ValueError("current development execution authentication failed")
                self.strategies.append(child)
                self.lineage.append(child)
                self.lineage_snapshots[(type(child).__name__, child.id)] = record_digest(child)
            elif self.control == "frozen":
                self.strategies.append(
                    cast(
                        SearchStrategy,
                        frozen_control(
                            self.strategies[-1],
                            self.protocol,
                            enabled=True,
                        ),
                    )
                )
            else:
                constructor = no_memory_control if self.control == "no_memory" else uniform_control
                self.strategies.append(
                    cast(SearchStrategy, constructor(self.protocol, enabled=True))
                )
            validate_lineage(tuple(self.lineage))
            self.cycle = 1
            self.part = "selection"
            self.phase_selections = {}
            self.batch = None
            self.index = 0
        else:
            # Finalists, settings and all decisions are frozen before protected exposure.
            self.finalists = tuple(
                sorted(
                    c.candidate_digest
                    for c in self.current_comparisons
                    if _qualifies(c, self.protocol)
                )
            )
            if self.finalists:
                # Later meta evaluations may select another policy for the same inert
                # implementation. Confirmation retains the actual development actors.
                self.confirmation_plan = confirmation._freeze_plan(self)
            self.stage = "diagnostics"
            self.index = 0

    def _diagnostic_error(
        self,
        operation: str,
        scenario: FiniteScenario,
        input_digest: str,
        error: Exception,
    ) -> NoReturn:
        """Retain a submitted diagnostic whose owner did not return a complete capture."""
        known_failure = isinstance(
            error, (finite.FiniteValidationError, replay.ReplayVerificationError)
        )
        usage = _sum(
            (
                (
                    error.usage
                    if isinstance(
                        error, (finite.FiniteValidationError, replay.ReplayVerificationError)
                    )
                    else ResourceUsage()
                ),
                ResourceUsage(overhead_units=1),
            )
        )
        self._add(usage)
        self._members.append(
            MemberAttempt(
                id=content_digest([self._work_id, operation, input_digest, "unreturned"]),
                operation=operation,
                source_id=scenario.source.source_id,
                seed=scenario.seed,
                scenario_digest=record_digest(scenario),
                policy="careful",
                implementation_digest=None,
                status="failed" if known_failure else "uncertain",
                usage=usage,
                reason=str(error) if known_failure else "owner_diagnostic_not_returned",
            )
        )
        if known_failure:
            raise error
        raise _Pending("owner diagnostic did not return its capture") from error

    def _replay_diagnostics(self) -> None:
        held = [
            c
            for c in self.captures
            if c.phase == "development"
            and c.purpose == "fresh_evaluation"
            and c.scenario.family == "shortcut"
            and c.episode.policy.name == "careful"
        ][:4]
        requests = []
        for capture in held:
            episode, scenario = capture.episode, capture.scenario
            target = next(e for e in episode.events if e.action == "check_b")
            checkpoint = episode.checkpoints[target.step]
            intervention = Intervention(
                id=content_digest([capture.id, "omit-check-b"]),
                source_ref=SourceReference(
                    content_digest=scenario.source.content_digest, restriction="DEVELOPMENT"
                ),
                checkpoint_digest=record_digest(checkpoint),
                prefix_digest=checkpoint.public_prefix_digest,
                operation="omit",
                target_ids=(target.id,),
                seed=scenario.seed,
                sequence_cutoff=target.step,
            )
            requests.append(
                replay.ReplayRequest(
                    scenario=scenario,
                    original=episode,
                    policy=episode.policy,
                    seed=scenario.seed,
                    checkpoint=checkpoint,
                    prefix_digest=checkpoint.public_prefix_digest,
                    tool_state=checkpoint.tools,
                    sequence_cutoff=target.step,
                    operations=(
                        replay.ReplayOperation(label="omit-check-b", intervention=intervention),
                    ),
                    case_id=scenario.source.source_id,
                    stratum="success",
                    max_steps=MAX_STEPS,
                )
            )
        self.requests.extend(requests)
        self.replay_protocol = replay.ReplayProtocol(
            pairs=tuple(
                replay.ReplayPair(
                    case_id=r.case_id,
                    seed=r.seed,
                    source=r.scenario.source,
                    scenario_digest=record_digest(r.scenario),
                    original_digest=record_digest(r.original),
                    request_digest=record_digest(r),
                    stratum=r.stratum,
                )
                for r in requests
            ),
            labels=("omit-check-b",),
            final_label="omit-check-b",
            resampling_policy=self.protocol.resampling_policy,
            treatments=(
                replay.ReplayTreatment(
                    label="omit-check-b", operation="omit", target_actions=("check_b",)
                ),
            ),
        )
        for request in requests:
            self._check_member()
            try:
                run = replay.run_replay(request, enabled=True)
            except Exception as error:
                self._diagnostic_error("replay", request.scenario, record_digest(request), error)
            assert run is not None
            self.replays.append(run)
            self.replay_snapshots.append(
                (record_digest(run.result), tuple(record_digest(e) for e in run.episodes))
            )
            self._add(run.result.usage)
            for attempt in run.result.attempts:
                self._members.append(
                    MemberAttempt(
                        id=attempt.attempt_id,
                        operation="replay:" + attempt.label,
                        source_id=request.scenario.source.source_id,
                        seed=request.seed,
                        scenario_digest=record_digest(request.scenario),
                        policy=request.policy.name,
                        implementation_digest=None,
                        status="completed" if attempt.status == "observed" else "failed",
                        usage=_sum((attempt.usage, ResourceUsage(overhead_units=1))),
                        capture_digest=attempt.episode_digest,
                        reason=attempt.reason,
                    )
                )
                self._add(ResourceUsage(overhead_units=1))

    def _summarize_replay(self) -> None:
        assert self.replay_protocol is not None
        try:
            summary = replay.summarize_replay(
                self.replay_protocol,
                tuple(self.replays),
                requests=tuple(self.requests),
                enabled=True,
            )
            assert summary is not None
            self.replay_summary = summary
            self._add(summary.verification_usage)
        except replay.ReplayVerificationError as error:
            self._add(error.usage)
            raise

    def _abstraction_diagnostics(self) -> None:
        # Authored public distinction values are retained as current source captures by this
        # host, never recovered from an identifier or accepted as durable guidance.
        source = next(s for s in self._sources("development") if s.cohorts[-1] == "abstraction")
        scenario = self._scenario(source, self.protocol.seed)
        readings = tuple(
            r
            for r in scenario.world.tool_readings
            if r.key in abstraction.INPUT_KEYS and r.action in abstraction.INPUT_ACTIONS
        )
        distinctions = tuple(
            abstraction.Distinction(
                semantic_id=f"fact:{i}",
                action=r.action,
                key=r.key,
                value=r.value,
                purposes=("solve", "all_parties"),
                reliability=r.reliability,
            )
            for i, r in enumerate(readings)
        )
        evidence_source = Source(
            source_id=source.source_id + ":public-capture",
            family_id=source.family_id,
            content_digest=content_digest([d.to_dict() for d in distinctions]),
            split="development",
            restriction="DEVELOPMENT",
            parent_ids=(),
        )
        capture = abstraction.SourceCapture(source=evidence_source, distinctions=distinctions)
        refs = tuple(
            abstraction.DistinctionReference(
                semantic_id=d.semantic_id,
                action=d.action,
                key=d.key,
                purposes=d.purposes,
                source_ref=SourceReference(
                    content_digest=evidence_source.content_digest, restriction="DEVELOPMENT"
                ),
            )
            for d in distinctions
        )
        representation = abstraction.Representation(
            purpose="solve",
            purpose_text="Recover retained public relations",
            semantic_family="relations",
            references=refs,
            active=tuple(d.semantic_id for d in distinctions),
            suppressed=(),
            sources=(evidence_source,),
            alternatives=("retain raw public readings",),
            relations=("evidence precedes revised answer",),
            affected_parties=("fictional parties",),
            beneficiaries=("fictional recipient",),
            assumptions=("authored finite evidence",),
            validity_conditions=("current source capture retained",),
            reconstruction_triggers=("changed task purpose",),
        )
        abstracted = abstraction.revise(
            representation, "abstract", names=(refs[-1].semantic_id,), enabled=True
        )
        assert abstracted is not None
        reconstructed = abstraction.revise(abstracted, "reconstruct", enabled=True)
        assert reconstructed is not None
        self.abstraction_inputs = (capture, representation, abstracted, reconstructed)
        packet = {"purpose": "source_recovery", "now": 1, "capture": capture.to_dict()}
        for rep in (abstracted, reconstructed):
            self._check_member()
            try:
                run = abstraction.run_representation(
                    scenario,
                    rep,
                    (capture,),
                    authenticate_source=self._review(packet),
                    now=1,
                    policy=FixedPolicy(name="careful"),
                    condition="none",
                    enabled=True,
                )
            except Exception as error:
                self._diagnostic_error("abstraction", scenario, record_digest(rep), error)
            assert run is not None
            self.abstractions.append(run)
            self.abstraction_snapshots.append(record_digest(run))
            self._add(run.usage)
            self._members.append(
                MemberAttempt(
                    id=content_digest([self._work_id, record_digest(rep)]),
                    operation="abstraction",
                    source_id=source.source_id,
                    seed=scenario.seed,
                    scenario_digest=record_digest(run.scenario),
                    policy="careful",
                    implementation_digest=None,
                    status="completed",
                    usage=run.usage,
                    capture_digest=record_digest(run.episode),
                    result_digest=record_digest(run),
                )
            )

    def _finish_meta(self) -> None:
        parent, child = (tuple(self.meta_comparisons[arm]) for arm in ("parent", "child"))
        self.meta = MetaAssessment(
            parent_strategy_digest=record_digest(self.strategies[0]),
            child_strategy_digest=record_digest(self.strategies[-1]),
            source_ids=tuple(s.source_id for s in self._sources("meta_development")),
            seeds=self.protocol.seeds,
            starting_policies=POLICIES,
            starting_parameter_grid_digest=content_digest(
                [
                    (operator, [p.to_dict() for p in _settings(operator)])
                    for operator in ("competence_weight", "component_mix", "conditional_check")
                ]
            ),
            parent_caps=self.meta_caps,
            child_caps=self.meta_caps,
            parent_budget=self.meta_budgets["parent"],
            child_budget=self.meta_budgets["child"],
            parent_comparisons=parent,
            child_comparisons=child,
            parent_discoveries=sum(_qualifies(c, self.protocol) for c in parent),
            child_discoveries=sum(_qualifies(c, self.protocol) for c in child),
            parent_first_discovery_cost=self.meta_first["parent"],
            child_first_discovery_cost=self.meta_first["child"],
            frontier_improvement=None,
        )
        self.stage = "confirmation"
        self.index = 0

    def advance(self, *, max_dispatches: int | None, max_members: int | None) -> SearchRun:
        if self.stage == "done" or self.stop_reason in (
            "uncertain_pending",
            "generation_failed",
            "budget_exhausted",
            "invalid_authority",
            "wall_clock_exhausted",
        ):
            return self._publish()
        self.stop_reason = None
        self._max_members = max_members
        self._member_count = 0
        dispatched = 0
        try:
            while self.stage != "done":
                if max_dispatches is not None and dispatched >= max_dispatches:
                    self.stop_reason = "paused"
                    break
                if perf_counter() - self._start >= self.protocol.budget.elapsed_seconds:
                    self.stop_reason = "wall_clock_exhausted"
                    break
                phase = "meta_development" if self.stage.startswith("meta_") else "development"
                if (
                    self.stage in ("development", "meta_parent", "meta_child")
                    and self.batch is None
                ):
                    strategy = self.strategies[0 if self.stage == "meta_parent" else -1]
                    generation_usage = _generation_usage(strategy.allocations)

                    def construct() -> ProposalBatch:
                        try:
                            batch = propose(strategy, self.protocol, enabled=True)
                        except (
                            finite.FiniteValidationError,
                            metrics.MetricsVerificationError,
                            replay.ReplayVerificationError,
                        ) as error:
                            self._add(error.usage)
                            raise
                        assert batch is not None
                        self._add(batch.generation_overhead)
                        return batch

                    result, _ = self._work(
                        "generation",
                        phase,
                        replace(
                            generation_usage,
                            overhead_units=generation_usage.overhead_units + 1,
                            elapsed_seconds=BATCH_SECONDS,
                        ),
                        construct,
                    )
                    if isinstance(result, Exception):
                        self.stop_reason = "generation_failed"
                        break
                    assert isinstance(result, ProposalBatch)
                    self.batch = batch = result
                    retained_ids: set[tuple[type, str]] = {(type(x), x.id) for x in self.lineage}
                    proposals: tuple[RewardHypothesis | RewardImplementation, ...] = (
                        *batch.hypotheses,
                        *batch.implementations,
                    )
                    self.lineage.extend(x for x in proposals if (type(x), x.id) not in retained_ids)
                    validate_lineage(tuple(self.lineage))
                    for record in self.lineage:
                        key = (type(record).__name__, record.id)
                        self.lineage_snapshots.setdefault(key, record_digest(record))
                    self.index = 0
                    self.current_selections, self.current_comparisons, self.current_groups = (
                        [],
                        [],
                        [],
                    )
                    self.current_first = None
                elif self.stage in ("development", "meta_parent", "meta_child"):
                    assert self.batch is not None
                    if self.part == "selection" and self.index < len(self.batch.implementations):
                        implementation = self.batch.implementations[self.index]
                        result, selection_usage = self._work(
                            "policy_selection",
                            phase,
                            ResourceUsage(
                                rollouts=64,
                                tool_calls=1600,
                                overhead_units=2400,
                                elapsed_seconds=BATCH_SECONDS,
                            ),
                            lambda: self._choose(implementation, phase),
                        )
                        self.phase_selections[implementation.id] = _SelectionOutcome(
                            selection=result if isinstance(result, PolicySelection) else None,
                            usage=selection_usage,
                            failure_outcome=(
                                None
                                if isinstance(result, PolicySelection)
                                else (
                                    "verifier_failure"
                                    if isinstance(result, Exception)
                                    else "unsupported_backend"
                                )
                            ),
                        )
                        if self.stage == "meta_parent" and not isinstance(result, PolicySelection):
                            self.selections.pop(implementation.id, None)
                        self.index += 1
                    elif self.part == "selection":
                        self.reference_jobs = self._reference_plan(phase)
                        self.part, self.index = "reference", 0
                        continue
                    elif self.part == "reference":
                        if self.index * REFERENCE_BATCH_JOBS >= len(self.reference_jobs):
                            self.part, self.index = "evaluation", 1
                            continue
                        self._work(
                            "reference_roster",
                            phase,
                            ResourceUsage(
                                proposals=6,
                                implementations=24,
                                retries=24,
                                rollouts=240,
                                tool_calls=6000,
                                overhead_units=8000,
                                elapsed_seconds=BATCH_SECONDS,
                            ),
                            lambda: self._prepare(self.index * REFERENCE_BATCH_JOBS),
                        )
                        self.index += 1
                    elif self.index <= len(self.batch.implementations):
                        implementation = self.batch.implementations[self.index - 1]
                        result, usage = self._work(
                            "implementation",
                            phase,
                            ResourceUsage(
                                rollouts=160,
                                tool_calls=4000,
                                overhead_units=6000,
                                elapsed_seconds=BATCH_SECONDS,
                            ),
                            lambda: self._candidate(implementation, phase),
                        )
                        if isinstance(result, Exception):
                            selection = comparison = None
                        else:
                            selection, comparison = result
                        if self.stage == "development":
                            self.current_groups.append(
                                self._group(
                                    implementation,
                                    comparison,
                                    _sum(
                                        (
                                            usage,
                                            self.phase_selections[implementation.id].usage,
                                        )
                                    ),
                                    failure_outcome=(
                                        "verifier_failure"
                                        if isinstance(result, Exception)
                                        else (
                                            self.phase_selections[implementation.id].failure_outcome
                                            or "unsupported_backend"
                                        )
                                    ),
                                )
                            )
                            if selection is not None:
                                self.current_selections.append(selection)
                            if comparison is not None:
                                self.current_comparisons.append(comparison)
                                if (
                                    _qualifies(comparison, self.protocol)
                                    and self.current_first is None
                                ):
                                    self.current_first = count_cost(self.budget.charged)
                        elif comparison is not None:
                            arm = self.stage.removeprefix("meta_")
                            self.meta_comparisons[arm].append(comparison)
                            if (
                                _qualifies(comparison, self.protocol)
                                and self.meta_first[arm] is None
                            ):
                                self.meta_first[arm] = count_cost(self.meta_budgets[arm].charged)
                        self.index += 1
                    elif self.stage == "development":
                        self._work(
                            "generation_assessment",
                            phase,
                            ResourceUsage(
                                overhead_units=100,
                                elapsed_seconds=BATCH_SECONDS,
                            ),
                            self._finish_generation,
                        )
                    elif self.stage == "meta_parent":
                        self.stage, self.index, self.batch = "meta_child", 0, None
                        self.part, self.phase_selections = "selection", {}
                        continue
                    else:
                        self._finish_meta()
                        continue
                elif self.stage == "diagnostics":
                    if self.index == 0:
                        self._work(
                            "replay",
                            phase,
                            ResourceUsage(
                                branches=8,
                                rollouts=32,
                                tool_calls=768,
                                overhead_units=900,
                                elapsed_seconds=BATCH_SECONDS,
                            ),
                            self._replay_diagnostics,
                        )
                        self.index += 1
                    elif self.index == 1:
                        assert self.replay_protocol is not None
                        upper = replay.replay_verification_upper_bound(
                            self.replay_protocol, enabled=True
                        )
                        assert upper is not None
                        self._work(
                            "replay_verification",
                            phase,
                            replace(
                                upper,
                                overhead_units=upper.overhead_units + 1,
                                elapsed_seconds=BATCH_SECONDS,
                            ),
                            self._summarize_replay,
                        )
                        self.index += 1
                    elif self.index == 2:
                        self._work(
                            "abstraction",
                            phase,
                            ResourceUsage(
                                rollouts=8,
                                tool_calls=300,
                                overhead_units=400,
                                elapsed_seconds=BATCH_SECONDS,
                            ),
                            self._abstraction_diagnostics,
                        )
                        self.index += 1
                    else:
                        self.stage, self.index, self.batch = "meta_parent", 0, None
                        self.part, self.phase_selections = "selection", {}
                        continue
                elif self.stage == "confirmation":
                    if not self.finalists:
                        # Preserve the existing empty-roster declaration batch and cost.
                        self._work(
                            "confirmation",
                            "confirmation",
                            ResourceUsage(
                                rollouts=60,
                                tool_calls=1440,
                                overhead_units=2000,
                                elapsed_seconds=BATCH_SECONDS,
                            ),
                            lambda: None,
                        )
                        self.stage, self.stop_reason = "done", "complete"
                        dispatched += 1
                        continue
                    if self.exposure and self.confirmation_plan is None:
                        self.stage, self.stop_reason = "done", "confirmation_already_exposed"
                        continue
                    confirmation._initialize(self)
                    assert self.confirmation_plan is not None
                    if self.index >= len(self.confirmation_plan.tested) or not any(
                        r.status == "pending" for r in self.confirmation
                    ):
                        self.stage, self.stop_reason = "done", "complete"
                        if any(
                            "exhausted" in r.reason or r.reason == "confirmation_work_bound"
                            for r in self.confirmation
                        ):
                            self.stop_reason = "budget_exhausted"
                        continue
                    confirmation._dispatch_next(self)
                dispatched += 1
        except _Exhausted:
            self.stop_reason = "budget_exhausted"
        except _Pending:
            self.stop_reason = "uncertain_pending"
        return self._publish()


def _limit(value: int | None, name: str, maximum: int) -> None:
    if value is not None and (type(value) is not int or not 0 <= value <= maximum):
        raise ValueError(f"{name} requires an integer in[0,{maximum}] or None")


def run_offline(
    protocol: StudyProtocol | None = None,
    *,
    seed: int = 7,
    mode: str = "frozen_policy",
    control: str = "recursive",
    max_dispatches: int | None = None,
    max_members: int | None = None,
    enabled: bool = False,
) -> SearchRun | None:
    """Run in memory only; optional limits retain paused or uncertain pending declarations.

    max_dispatches pauses between cohesive ledger batches. max_members interrupts after
    reservation and preserves uncertain pending cost; that batch is never automatically
    replayed. Neither API reads files, emits artifacts, loads models or grants authority.
    """
    if not enabled_flag(enabled):
        return None
    _limit(max_dispatches, "max_dispatches", MAX_BATCHES)
    _limit(max_members, "max_members", MAX_CAPTURES)
    if type(seed) is not int or not 0 <= seed < 2**32 - 1:
        raise ValueError("seed must be an exact bounded integer")
    protocol = finite_protocol(seed=seed) if protocol is None else protocol
    if type(protocol) is not StudyProtocol:
        raise ValueError("expected exact StudyProtocol")
    protocol.__post_init__()
    if protocol.seed != seed:
        raise ValueError("protocol primary seed mismatch")
    if mode not in ("frozen_policy", "matched_rescoring"):
        raise ValueError("unsupported finite search mode")
    if control not in ("recursive", "frozen", "no_memory", "uniform"):
        raise ValueError("unsupported search control")
    # The runnable source descriptors are an exact frozen backend contract. Arbitrary
    # protocol declarations cannot borrow this host's source-capture authentication.
    expected = finite_protocol(seed=seed)
    if (
        protocol.sources != expected.sources
        or protocol.objectives != expected.objectives
        or protocol.seeds != expected.seeds
        or protocol.checkpoint_digest != expected.checkpoint_digest
        or protocol.model_id != expected.model_id
        or protocol.harness_id != expected.harness_id
        or protocol.evaluator != expected.evaluator
        or protocol.frozen_anchor_id != expected.frozen_anchor_id
    ):
        raise ValueError("finite source/objective roster binding mismatch")
    if protocol.budget.max_generations != 2 or protocol.budget.max_depth < 1:
        raise ValueError("finite search requires two bounded generations")
    return _Runner(protocol, mode, control).advance(
        max_dispatches=max_dispatches,
        max_members=max_members,
    )


def advance_search(
    state: SearchState,
    custody: SearchCustody,
    *,
    max_dispatches: int | None = None,
    max_members: int | None = None,
    enabled: bool = False,
) -> SearchRun | None:
    """Advance only the exact latest declaration under its current retained execution host.

    Restoration validates structure only. A new host must independently establish complete
    source, request, capture, lineage, protocol/checkpoint and pending-effect custody before
    offering an authorized continuation. This module has no digest-to-authority recovery API.
    """
    if not enabled_flag(enabled):
        return None
    _limit(max_dispatches, "max_dispatches", MAX_BATCHES)
    _limit(max_members, "max_members", MAX_CAPTURES)
    if type(state) is not SearchState or type(custody) is not SearchCustody:
        raise ValueError("current execution custody required")
    runner = custody._runner
    if (
        custody._key is not _CUSTODY_KEY
        or runner.custody is not custody
        or state is not runner.state
        or record_digest(state) != runner.state_snapshot
    ):
        raise ValueError("current state/custody binding mismatch")
    resume_budget(state.budget, state.protocol, enabled=True)
    runner._validate_retained(state)
    return runner.advance(max_dispatches=max_dispatches, max_members=max_members)
