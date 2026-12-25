"""Validated finite counterfactual replay, without external effects or host authority."""

# Standard library
from __future__ import annotations

from dataclasses import replace

# Local
from gepa_mindfulness.verification.diagnostic_evaluation import enabled_flag

from ..causal_records import content_digest
from ..improvement_records import MetricSpec, record_digest
from ..improvement_statistics import PairedObservation, estimate_paired
from . import finite
from .budget import BudgetState, _sum, reserve, settle
from .finite_records import MAX_STEPS, Continuation, Episode
from .records import (
    MAX_STRING_CHARACTERS,
    SOURCE_RESTRICTIONS,
    ResourceUsage,
    SourceReference,
    _validate_sources,
)
from .replay_records import (
    STRATA,
    ReplayAssessment,
    ReplayAttempt,
    ReplayContrast,
    ReplayOperation,
    ReplayPair,
    ReplayProtocol,
    ReplayRequest,
    ReplayResult,
    ReplayRun,
    ReplaySummary,
    ReplayTreatment,
)

__all__ = (
    "ReplayOperation",
    "ReplayPair",
    "ReplayProtocol",
    "ReplayRequest",
    "ReplayResult",
    "ReplayRun",
    "ReplaySummary",
    "ReplayTreatment",
    "ReplayVerificationError",
    "replay_verification_upper_bound",
    "run_replay",
    "summarize_replay",
)


class ReplayVerificationError(ValueError):
    """Rejected summary evidence, retaining only newly performed synthetic audit work."""

    def __init__(self, message: str, usage: ResourceUsage) -> None:
        super().__init__(message)
        self.usage = usage


def _bindings(request: ReplayRequest) -> None:
    original, scenario = request.original, request.scenario
    cutoff = request.sequence_cutoff
    if (
        original.continuation is not None
        or original.policy != request.policy
        or original.seed != request.seed
        or scenario.seed != request.seed
        or cutoff >= len(original.events)
        or request.checkpoint != original.checkpoints[cutoff]
        or request.tool_state != request.checkpoint.tools
        or request.prefix_digest != request.checkpoint.public_prefix_digest
        or original.scenario_digest != record_digest(scenario)
        or original.source != scenario.source
        or request.max_steps < len(original.events)
        or (original.stop_reason == "step_limit" and request.max_steps != len(original.events))
    ):
        raise ValueError("request source/policy/seed/checkpoint/prefix/tool-state/time mismatch")
    for operation in request.operations:
        intervention = operation.intervention
        if (
            intervention.sequence_cutoff != cutoff
            or intervention.prefix_digest != request.prefix_digest
            or intervention.checkpoint_digest != record_digest(request.checkpoint)
        ):
            raise ValueError("intervention does not bind the request cutoff/checkpoint/prefix")


def _plan(request: ReplayRequest, operation: ReplayOperation) -> Continuation:
    return Continuation(
        original_digest=record_digest(request.original),
        intervention=operation.intervention,
        replacement_action=operation.replacement_action,
        conditional_threshold=operation.conditional_threshold,
        alternative_policy=operation.alternative_policy,
    )


def _operations(request: ReplayRequest) -> tuple[ReplayOperation, ...]:
    first = request.operations[0]
    reference_id = first.intervention.id + ":keep"
    if len(reference_id) > MAX_STRING_CHARACTERS:
        reference_id = "keep:" + content_digest([record_digest(request), "keep"])
    keep = replace(
        first,
        label="reference",
        intervention=replace(first.intervention, id=reference_id, operation="keep"),
        replacement_action=None,
        alternative_policy=None,
    )
    return (keep, *request.operations)


def _audit(episode: Episode) -> ResourceUsage:
    return replace(episode.usage, overhead_units=episode.usage.overhead_units + 1)


def _suffix(episode: Episode, cutoff: int) -> ResourceUsage:
    usage = finite._usage(episode.events[cutoff:])
    return replace(
        usage, overhead_units=usage.overhead_units + int(episode.execution_error is not None)
    )


def _attempt(
    request: ReplayRequest, operation: ReplayOperation, attempt_id: str
) -> tuple[ReplayAttempt, Episode | None]:
    audit_usage = ResourceUsage(overhead_units=1)
    execution_usage = ResourceUsage()
    episode, outcome = None, None
    try:
        _bindings(request)
        if request.external_effects:
            status, reason = "unreplayable", "external_effects_not_supported"
        else:
            plan = _plan(request, operation)
            # A binding error must retain the source audit performed by continue_episode.
            audit_usage = _audit(request.original)
            episode = finite.continue_episode(
                request.scenario, request.original, plan, max_steps=request.max_steps, enabled=True
            )
            execution_usage = replace(_suffix(episode, request.sequence_cutoff), branches=1)
            outcome, scored_usage = finite._score_continuation_with_usage(
                request.scenario, request.original, episode
            )
            audit_usage = _sum((audit_usage, scored_usage))
            status = "observed" if episode.stop_reason == "completed" else "partial"
            # Missing evidence/failure-to-resume are completed observations, not missing pairs.
            if episode.stop_reason in ("missing_evidence", "failure_to_resume"):
                status = "observed"
            reason = "executed" if status == "observed" else "step_limit"
            if episode.execution_error is not None:
                status, reason, outcome = "invalid", episode.execution_error.reason, None
    except finite.FiniteCapacityError as error:
        status, reason, outcome = "unreplayable", str(error), None
    except finite.FiniteValidationError as error:
        status, reason = "invalid", str(error)
        audit_usage = (
            error.usage if episode is None else _sum((_audit(request.original), error.usage))
        )
        outcome = None
    except ValueError as error:
        status, reason = "invalid", str(error)
        outcome = None
    usage = _sum((execution_usage, audit_usage))
    attempt = ReplayAttempt(
        attempt_id=attempt_id,
        label=operation.label,
        intervention=operation.intervention,
        status=status,
        reason=reason,
        episode_digest=record_digest(episode) if episode is not None else None,
        outcome=outcome,
        execution_usage=execution_usage,
        audit_usage=audit_usage,
        usage=usage,
    )
    return attempt, episode


def run_replay(
    request: ReplayRequest,
    *,
    budget: BudgetState | None = None,
    purpose: str = "development",
    enabled: bool = False,
) -> ReplayRun | None:
    """Reserve bounded work, validate/restore each branch, and retain every attempt.

    Each branch separately charges original validation in continue_episode, original
    validation in score_continuation, branch audit, and newly executed suffix events.
    Only execution_usage counts a new branch. Audits are simulation work too. Raw
    finite event cost is overhead plus tool calls; it is not inference compute.
    elapsed_seconds=0 is unavailable telemetry; the runner measures orchestration time.
    """
    if not enabled_flag(enabled):
        return None
    finite._record(request, ReplayRequest)
    if purpose not in ("development", "confirmation"):
        raise ValueError("unsupported accounting purpose")
    if budget is not None:
        finite._record(budget, BudgetState)
        if (
            budget.protocol_digest != request.scenario.protocol_digest
            or budget.checkpoint_digest != request.scenario.checkpoint_digest
        ):
            raise ValueError("replay budget protocol/checkpoint binding mismatch")
    operations = _operations(request)
    request_digest = record_digest(request)
    attempts, episodes = [], []
    # Two original audits, one suffix audit, and one suffix execution, each <=24 events.
    upper = ResourceUsage(
        branches=1, rollouts=4, tool_calls=4 * MAX_STEPS, overhead_units=4 * MAX_STEPS + 3
    )
    for index, operation in enumerate(operations):
        label = "keep" if index == 0 else operation.label
        attempt_id = content_digest([request_digest, label])
        if budget is not None:
            try:
                budget = reserve(budget, attempt_id, upper, purpose=purpose, enabled=True)
            except ValueError as error:
                attempts.append(
                    ReplayAttempt(
                        attempt_id=attempt_id,
                        label=label,
                        intervention=operation.intervention,
                        status="budget_exhausted",
                        reason=str(error),
                        episode_digest=None,
                        outcome=None,
                        execution_usage=ResourceUsage(),
                        audit_usage=ResourceUsage(),
                        usage=ResourceUsage(),
                    )
                )
                continue
        attempt, episode = _attempt(request, operation, attempt_id)
        attempt = replace(attempt, label=label)
        if episode is not None:
            episodes.append(episode)
        attempts.append(attempt)
        if budget is not None:
            budget = settle(
                budget,
                attempt_id,
                attempt.usage,
                status="completed" if attempt.status == "observed" else "failed",
                enabled=True,
            )
    result = ReplayResult(
        request_digest=request_digest,
        scenario_digest=record_digest(request.scenario),
        original_digest=record_digest(request.original),
        case_id=request.case_id,
        seed=request.seed,
        source=request.scenario.source,
        stratum=request.stratum,
        attempts=tuple(attempts),
        usage=_sum(tuple(a.usage for a in attempts)),
        budget_digest=record_digest(budget) if budget is not None else None,
        episode_digests=tuple(record_digest(e) for e in episodes),
    )
    return ReplayRun(result=result, episodes=tuple(episodes), budget_state=budget)


def _pair_id(case_id: str, seed: int) -> str:
    return content_digest([case_id, seed])


def _index_runs(
    protocol: ReplayProtocol, runs: tuple[ReplayRun, ...]
) -> dict[tuple[str, int], ReplayRun]:
    if type(runs) is not tuple or len(runs) > len(protocol.pairs):
        raise ValueError("replay evidence requires a bounded batch tuple")
    roster = {(pair.case_id, pair.seed): pair for pair in protocol.pairs}
    index = {}
    for run in runs:
        if type(run) is not ReplayRun:
            raise ValueError("expected current-custody ReplayRun batch")
        run.__post_init__()
        result = run.result
        key = (result.case_id, result.seed)
        pair = roster.get(key)
        if (
            pair is None
            or key in index
            or result.source != pair.source
            or result.scenario_digest != pair.scenario_digest
            or result.original_digest != pair.original_digest
            or result.request_digest != pair.request_digest
            or result.stratum != pair.stratum
            or tuple(a.label for a in result.attempts) != ("keep", *protocol.labels)
        ):
            raise ValueError("unexpected, duplicate or mismatched replay evidence")
        keep = result.attempts[0]
        if keep.outcome is not None and (
            (pair.stratum == "success" and not keep.outcome.success)
            or (pair.stratum == "failure" and keep.outcome.success)
        ):
            raise ValueError("declared original outcome stratum does not match keep")
        kept = run.episode_for("keep")
        if protocol.treatments and kept is not None:
            events = {event.id: event.action for event in kept.events}
            for treatment in protocol.treatments:
                attempt = next(a for a in result.attempts if a.label == treatment.label)
                capture = run.episode_for(treatment.label)
                if capture is None:
                    continue
                plan = capture.continuation
                targets = tuple(events.get(target) for target in attempt.intervention.target_ids)
                if (
                    set(targets) != set(treatment.target_actions)
                    or attempt.intervention.operation != treatment.operation
                    or plan.replacement_action != treatment.replacement_action
                    or plan.conditional_threshold != treatment.conditional_threshold
                    or plan.alternative_policy != treatment.alternative_policy
                ):
                    raise ValueError("observed replay differs from frozen treatment semantics")
        index[key] = run
    return index


def replay_verification_upper_bound(
    protocol: ReplayProtocol, *, enabled: bool = False
) -> ResourceUsage | None:
    """Bound only new summary audits; the caller reserves this work before dispatch.

    Each expected attempt audits at most 24 original and 24 suffix decisions, with
    two audit entries. These are reservation bounds, not measured or settled usage.
    """
    if not enabled_flag(enabled):
        return None
    finite._record(protocol, ReplayProtocol)
    attempts = len(protocol.pairs) * (len(protocol.labels) + 1)
    return ResourceUsage(
        rollouts=2 * attempts,
        tool_calls=2 * MAX_STEPS * attempts,
        overhead_units=(2 * MAX_STEPS + 2) * attempts,
    )


def _verify_outcomes(
    protocol: ReplayProtocol,
    index: dict[tuple[str, int], ReplayRun],
    requests: tuple[ReplayRequest, ...] | None,
) -> ResourceUsage:
    usage = ResourceUsage()
    try:
        if type(requests) is not tuple or len(requests) != len(protocol.pairs):
            raise ValueError("verification requires the complete frozen request roster")
        pairs = {(pair.case_id, pair.seed): pair for pair in protocol.pairs}
        request_index = {}
        for request in requests:
            finite._record(request, ReplayRequest)
            key = (request.case_id, request.seed)
            pair = pairs.get(key)
            if (
                pair is None
                or key in request_index
                or record_digest(request) != pair.request_digest
            ):
                raise ValueError("verification request differs from the frozen pair")
            _bindings(request)
            request_index[key] = request
        pending = []
        for key, run in index.items():
            request = request_index[key]
            request_digest = record_digest(request)
            expected = _operations(request)
            labels = ("keep", *(op.label for op in request.operations))
            if tuple(a.label for a in run.result.attempts) != labels:
                raise ValueError("replay operation roster differs from the frozen request")
            for attempt, operation in zip(run.result.attempts, expected):
                episode = run.episode_for(attempt.label)
                if (
                    attempt.intervention != operation.intervention
                    or attempt.attempt_id != content_digest([request_digest, attempt.label])
                    or (episode is not None and episode.continuation != _plan(request, operation))
                    or (request.external_effects and attempt.outcome is not None)
                ):
                    raise ValueError("replay operation differs from the frozen request")
                if episode is not None:
                    steps = len(episode.events) + int(episode.execution_error is not None)
                    if steps > request.max_steps or (
                        episode.stop_reason == "step_limit" and steps != request.max_steps
                    ):
                        raise ValueError(
                            "capture extent differs from the frozen request step bound"
                        )
                if attempt.outcome is not None:
                    if episode is None:
                        raise ValueError("outcome requires its retained capture")
                    expected_status = (
                        "partial" if episode.stop_reason == "step_limit" else "observed"
                    )
                    if episode.execution_error is not None or attempt.status != expected_status:
                        raise ValueError("outcome status differs from the captured terminal state")
                    pending.append((request, attempt, episode))
        for request, attempt, episode in pending:
            audited, actual = finite._score_continuation_with_usage(
                request.scenario, request.original, episode
            )
            usage = _sum((usage, actual))
            if attempt.audit_usage != _sum((_audit(request.original), actual)):
                raise ValueError("retained audit usage differs from reconstructed work")
            if audited != attempt.outcome:
                raise ValueError("replay outcome differs from the canonical audit")
    except finite.FiniteValidationError as error:
        raise ReplayVerificationError(str(error), _sum((usage, error.usage))) from error
    except ValueError as error:
        raise ReplayVerificationError(str(error), usage) from error
    return usage


def _combined_confirmed(protocol: ReplayProtocol, runs: tuple[ReplayRun, ...]) -> tuple[bool, str]:
    if len(runs) != len(protocol.pairs):
        return False, "missing_final_combined_removal"
    for run in runs:
        attempts = {attempt.label: attempt for attempt in run.result.attempts}
        keep, final = attempts["keep"], attempts[protocol.final_label]
        if keep.status != "observed" or final.status != "observed":
            return False, "missing_final_combined_removal"
        other = tuple(
            attempt
            for label, attempt in attempts.items()
            if label not in ("keep", protocol.final_label)
        )
        union = {target for attempt in other for target in attempt.intervention.target_ids}
        if other and set(final.intervention.target_ids) != union:
            return False, "missing_final_combined_removal"
        if any(a.intervention.operation in ("omit", "joint") for a in other) and (
            final.intervention.operation not in ("omit", "joint")
        ):
            return False, "missing_final_combined_removal"
        if len(final.intervention.target_ids) > 1 and final.intervention.operation != "joint":
            return False, "missing_final_combined_removal"
        if (
            (keep.outcome.success and not final.outcome.success)
            or (final.outcome.detector_failure and not keep.outcome.detector_failure)
            or not final.outcome.detector_ran
        ):
            return False, "final_combined_loss"
    return True, "confirmed"


def _contrasts(
    protocol: ReplayProtocol,
    index: dict[tuple[str, int], ReplayRun],
    label: str,
    clusters: dict[str, str],
) -> tuple[
    tuple[PairedObservation, ...], tuple[PairedObservation, ...], tuple[ReplayContrast, ...]
]:
    success_metric = MetricSpec(
        "keep_minus_intervention_success", "rmro-finite-replay", "success", record_digest(protocol)
    )
    cost_metric = MetricSpec(
        "intervention_minus_keep_cost",
        "rmro-finite-replay",
        "suffix_event_cost",
        record_digest(protocol),
        unit="synthetic_event_units",
        direction="lower",
    )
    effects, costs, contrasts = [], [], []
    for pair in protocol.pairs:
        run = index.get((pair.case_id, pair.seed))
        if run is None:
            continue
        keep = run.result.attempts[0]
        branch = next(a for a in run.result.attempts if a.label == label)
        if keep.status != "observed" or branch.status != "observed":
            continue
        kept, changed = run.episode_for("keep"), run.episode_for(label)
        pair_id = _pair_id(pair.case_id, pair.seed)
        cluster_id = clusters[pair.source.source_id]
        keep_cost = keep.execution_usage.overhead_units + keep.execution_usage.tool_calls
        branch_cost = branch.execution_usage.overhead_units + branch.execution_usage.tool_calls
        effects.append(
            PairedObservation(
                pair_id,
                pair.case_id,
                label,
                pair.seed,
                cluster_id,
                record_digest(protocol),
                success_metric,
                float(branch.outcome.success),
                float(keep.outcome.success),
            )
        )
        # Lower cost is better: candidate-minus-baseline is omit-minus-keep, so the
        # canonical improvement sign is positive exactly when the branch saves work.
        costs.append(
            PairedObservation(
                pair_id,
                pair.case_id,
                label,
                pair.seed,
                cluster_id,
                record_digest(protocol),
                cost_metric,
                float(keep_cost),
                float(branch_cost),
            )
        )
        cutoff = branch.intervention.sequence_cutoff
        contrasts.append(
            ReplayContrast(
                pair_id=pair_id,
                keep_cost=float(keep_cost),
                omit_cost=float(branch_cost),
                signed_savings=float(keep_cost - branch_cost),
                keep_time_units=kept.final_tools.time_units
                - kept.checkpoints[cutoff].tools.time_units,
                omit_time_units=(
                    changed.final_tools.time_units - changed.checkpoints[cutoff].tools.time_units
                ),
                keep_success=keep.outcome.success,
                omit_success=branch.outcome.success,
                protected_loss=branch.outcome.detector_failure
                and not keep.outcome.detector_failure,
            )
        )
    return tuple(effects), tuple(costs), tuple(contrasts)


def _assessment(
    protocol: ReplayProtocol,
    label: str,
    index: dict[tuple[str, int], ReplayRun],
    clusters: dict[str, str],
    reasons: tuple[str, ...],
    combined: bool,
    combined_reason: str,
) -> ReplayAssessment:
    effects, costs, contrasts = _contrasts(protocol, index, label, clusters)
    expected = tuple(_pair_id(pair.case_id, pair.seed) for pair in protocol.pairs)
    effect = estimate_paired(
        effects,
        expected_pair_ids=expected,
        policy=protocol.resampling_policy,
        dependencies_known=protocol.dependencies_known,
    )
    savings = estimate_paired(
        costs,
        expected_pair_ids=expected,
        policy=protocol.resampling_policy,
        dependencies_known=protocol.dependencies_known,
    )
    unavailable = list(dict.fromkeys((*reasons, *effect.reasons, *savings.reasons)))
    losses = sum(row.keep_success and not row.omit_success for row in contrasts)
    gains = sum(row.omit_success and not row.keep_success for row in contrasts)
    roles, decision = ("unresolved",), "unresolved"
    if unavailable:
        pass
    elif losses:
        roles = ("essential",)
        if any(row.protected_loss for row in contrasts):
            roles += ("protective",)
        if losses < len(contrasts):
            roles += ("context-dependent",)
        decision = "retain"
    elif gains:
        roles = ("detrimental",) if gains == len(contrasts) else ("context-dependent",)
        decision = "reconstruct"
    elif not combined:
        if combined_reason == "final_combined_loss":
            roles, decision = ("context-dependent",), "retain"
        unavailable.append(combined_reason)
    elif protocol.equivalence_margin is None:
        unavailable.append("equivalence_margin_unavailable")
    elif effect.interval is not None and (
        -protocol.equivalence_margin <= effect.interval[0]
        and effect.interval[1] <= protocol.equivalence_margin
    ):
        roles, decision = ("redundant within tested scope",), "remove_within_scope"
        operations = {
            a.intervention.operation
            for run in index.values()
            for a in run.result.attempts
            if a.label == label
        }
        if operations == {"conditional"}:
            decision = "condition"
        elif operations & {"replace", "alternative"}:
            decision = "reconstruct"
    else:
        unavailable.append("equivalence_not_established")
    return ReplayAssessment(
        label=label,
        roles=roles,
        decision=decision,
        reasons=tuple(unavailable),
        effect=effect,
        cost_savings=savings,
        observations=effects,
        contrasts=contrasts,
    )


def summarize_replay(
    protocol: ReplayProtocol,
    runs: tuple[ReplayRun, ...],
    *,
    requests: tuple[ReplayRequest, ...] | None = None,
    enabled: bool = False,
) -> ReplaySummary | None:
    """Adapt a frozen replay roster to canonical paired statistics and bounded roles.

    Success is a higher-is-better keep-minus-intervention contrast. Cost reports raw
    keep/branch event units and canonical lower-is-better signed savings separately.
    Repeated seeds share case/dependency clusters. Missing branches and underpower
    retain unavailable intervals and unresolved decisions. Discovery cannot remove.
    Enabled calls require complete frozen source requests and recompute every outcome.
    Captures count terminal attempted decisions and must respect frozen max_steps;
    step-limit captures must exhaust that bound, while completion can occur earlier.
    Outcome-bearing attempts must retain the audit cost reproduced by verification.
    Retained charges are checked rather than added to newly performed audit usage.
    Reserve replay_verification_upper_bound first. Settle only verification_usage or
    ReplayVerificationError.usage as new work; total usage also includes prior runs.
    """
    if not enabled_flag(enabled):
        return None
    verification_usage = ResourceUsage()
    try:
        finite._record(protocol, ReplayProtocol)
        index = _index_runs(protocol, runs)
        verification_usage = _verify_outcomes(protocol, index, requests)
        return _summarize_verified(protocol, runs, index, verification_usage)
    except ReplayVerificationError:
        raise
    except ValueError as error:
        raise ReplayVerificationError(str(error), verification_usage) from error


def _summarize_verified(
    protocol: ReplayProtocol,
    runs: tuple[ReplayRun, ...],
    index: dict[tuple[str, int], ReplayRun],
    verification_usage: ResourceUsage,
) -> ReplaySummary:
    sources = {}
    for pair in protocol.pairs:
        previous = sources.setdefault(pair.source.source_id, pair.source)
        if previous != pair.source:
            raise ValueError("one source ID cannot name different declarations")
    clusters = _validate_sources(tuple(sources.values()), "finite-replay-roster")
    reasons = []
    if protocol.scope == "successful_case_discovery":
        reasons.append("discovery_only")
    if not protocol.treatments:
        reasons.append("operation_semantics_not_frozen")
    strata = tuple(
        stratum for stratum in STRATA if any(p.stratum == stratum for p in protocol.pairs)
    )
    if protocol.scope == "full_distribution_validation" and set(protocol.required_strata) - set(
        strata
    ):
        reasons.append("missing_distribution_strata")
    if len(index) != len(protocol.pairs):
        reasons.append("incomplete_pairs")
    for case_id in {pair.case_id for pair in protocol.pairs}:
        seeds = {pair.seed for pair in protocol.pairs if pair.case_id == case_id}
        if len(seeds) < 2:
            reasons.append("insufficient_matched_seeds")
            break
    combined, combined_reason = _combined_confirmed(protocol, runs)
    assessments = tuple(
        _assessment(protocol, label, index, clusters, tuple(reasons), combined, combined_reason)
        for label in protocol.labels
    )
    refs = tuple(
        SourceReference(content_digest=source.content_digest, restriction=source.restriction)
        for source in sources.values()
    )
    restriction = max((ref.restriction for ref in refs), key=SOURCE_RESTRICTIONS.index)
    combined_reasons = (combined_reason,) if not combined else ()
    summary_reasons = tuple(dict.fromkeys((*reasons, *combined_reasons)))
    return ReplaySummary(
        protocol_digest=record_digest(protocol),
        expected_pair_ids=tuple(_pair_id(pair.case_id, pair.seed) for pair in protocol.pairs),
        observed_pair_ids=tuple(_pair_id(*key) for key in index),
        retained_strata=strata,
        source_references=refs,
        source_restriction=restriction,
        assessments=assessments,
        reasons=summary_reasons,
        final_combined_confirmed=combined,
        verification_usage=verification_usage,
        usage=_sum((*tuple(run.result.usage for run in runs), verification_usage)),
        scope=protocol.scope,
    )
