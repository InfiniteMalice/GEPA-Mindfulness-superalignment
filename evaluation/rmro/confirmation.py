"""One frozen protected panel, through the existing finite owners and paired comparator.

The adapter uses its caller's current in-memory custody and work ledger. It is not an
evaluator, dispatch authority, artifact reader, or route back into proposal generation.
"""

# Standard library
from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any, cast

# Local
from ..causal_records import content_digest
from ..improvement_records import record_digest
from . import finite, metrics
from .budget import _sum, reserve
from .confirmation_records import (
    MAX_FINALISTS,
    ConfirmationPlan,
    ConfirmationResult,
    FrozenActor,
    FrozenFinalist,
)
from .finite_records import MAX_STEPS, FixedPolicy
from .records import (
    RESOURCE_COUNTS,
    ResourceUsage,
    RewardImplementation,
    SourceReference,
    validate_lineage,
)
from .search_records import MAX_BATCHES, MAX_CAPTURES, CapturedExecution
from .selection import (
    MAX_RESAMPLING_WORK,
    MAX_ROWS,
    MatchedOutcome,
    _familywise_policy,
    compare_candidate,
)

if TYPE_CHECKING:
    from .search import _Runner


def _actor(runner: _Runner, implementation: RewardImplementation | None) -> FrozenActor:
    if implementation is None:
        policy = FixedPolicy(name="careful")
        return FrozenActor(
            id=runner.protocol.frozen_anchor_id,
            digest=record_digest(policy),
            policy=policy,
            implementation=None,
            condition=runner._condition(None),
        )
    selection = runner.selections.get(implementation.id)
    if selection is not None and (
        selection.protocol_digest != runner.pd
        or selection.implementation_digest != record_digest(implementation)
    ):
        raise ValueError("frozen confirmation requires the exact retained selection")
    return FrozenActor(
        id=implementation.id,
        digest=record_digest(implementation),
        policy=(
            None
            if selection is None
            else (
                FixedPolicy(name="careful")
                if runner.mode == "matched_rescoring"
                else selection.selected_policy
            )
        ),
        implementation=implementation,
        condition=runner._condition(implementation),
        missing_reason="missing_actor_selection" if selection is None else None,
    )


def _missing_actor(runner: _Runner, identity: str, reason: str) -> FrozenActor:
    return FrozenActor(
        id=identity,
        digest=identity,
        policy=None,
        implementation=None,
        condition=runner._condition(None),
        missing_reason=reason,
    )


def _request(count: int) -> ResourceUsage:
    upper = metrics.finite_verification_upper_bound(count, enabled=True)
    assert upper is not None
    return replace(
        _sum(
            (
                ResourceUsage(
                    rollouts=2 * count,
                    tool_calls=2 * MAX_STEPS * count,
                    overhead_units=(2 * MAX_STEPS + 2) * count + 2,
                ),
                upper,
            )
        ),
        elapsed_seconds=120.0,
    )


def _freeze_plan(runner: _Runner) -> ConfirmationPlan:
    """Detach every actor and the whole stable family before any protected effect."""
    validate_lineage(tuple(runner.lineage))
    implementations = {
        record_digest(i): i for i in runner.lineage if type(i) is RewardImplementation
    }
    by_id = {i.id: i for i in implementations.values()}
    anchor = _actor(runner, None)
    finalists = []
    for index, digest in enumerate(sorted(runner.finalists)):
        implementation = implementations.get(digest)
        candidate = (
            _missing_actor(runner, digest, "missing_finalist_implementation")
            if implementation is None
            else _actor(runner, implementation)
        )
        if implementation is None:
            parent = _missing_actor(runner, digest, "missing_parent_implementation")
        elif implementation.parent_id is None:
            parent = anchor
        elif implementation.parent_id not in by_id:
            parent = _missing_actor(
                runner, implementation.parent_id, "missing_parent_implementation"
            )
        else:
            parent = _actor(runner, by_id[implementation.parent_id])
        finalists.append(
            FrozenFinalist(
                finalist_digest=digest,
                candidate=candidate,
                anchor=anchor,
                parent=parent,
                omission_reason="predeclared_finalist_limit" if index >= MAX_FINALISTS else None,
            )
        )
    sources = runner._sources("confirmation")
    counts = tuple(
        len(sources)
        * len(runner.protocol.seeds)
        * sum(actor.policy is not None for actor in (f.candidate, f.anchor, f.parent))
        for f in finalists[:MAX_FINALISTS]
    )
    requests = tuple(_request(count) for count in counts)
    plan = ConfirmationPlan(
        protocol_digest=runner.pd,
        finalists=tuple(finalists),
        source_ids=tuple(s.source_id for s in sources),
        source_refs=tuple(
            SourceReference(content_digest=s.content_digest, restriction=s.restriction)
            for s in sources
        ),
        seeds=runner.protocol.seeds,
        objectives_digest=content_digest([o.to_dict() for o in runner.protocol.objectives]),
        resampling_digest=record_digest(runner.protocol.resampling_policy),
        mode=runner.mode,
        control=runner.control,
        batch_requests=requests,
        member_counts=counts,
        whole_reservation=_sum(requests),
    )
    return cast(ConfirmationPlan, ConfirmationPlan.from_dict(plan.to_dict()))


def _initialize(runner: _Runner) -> None:
    """Freeze once, report every omission, and preflight the complete remaining schedule."""
    if runner.confirmation:
        return
    plan = runner.confirmation_plan or _freeze_plan(runner)
    runner.confirmation_plan = plan
    pd = record_digest(plan)
    runner.confirmation = [
        ConfirmationResult(
            finalist_digest=f.finalist_digest,
            status="withheld" if f.omission_reason else "pending",
            reason=f.omission_reason or "authorized_not_dispatched",
            missing_reasons=(f.omission_reason,) if f.omission_reason else (),
            usage=ResourceUsage(),
            plan_digest=pd,
            source_refs=plan.source_refs,
        )
        for f in plan.finalists
    ]
    runner.confirmation_observations = [() for _ in plan.tested]
    if not plan.finalists:
        return
    reason = None
    if not plan.source_ids:
        reason = "missing_original_confirmation_sources"
    elif not any(f.candidate.policy is not None for f in plan.tested):
        reason = "missing_finalist_implementation"
    else:
        required = tuple(o for o in runner.protocol.objectives if o.required)
        rows = sum(
            o.cohort in s.cohorts
            for s in runner._sources("confirmation")
            for _ in plan.seeds
            for o in required
        )
        if (
            rows > MAX_ROWS
            or runner.protocol.resampling_policy.resamples * rows * 2 * len(required)
            > MAX_RESAMPLING_WORK
            or len(runner.batches) + len(plan.tested) > MAX_BATCHES
            or len(runner.captures) + sum(plan.member_counts) > MAX_CAPTURES
        ):
            reason = "confirmation_work_bound"
        else:
            try:
                _familywise_policy(runner.protocol, len(plan.tested))
            except ValueError:
                reason = "confirmation_resampling_policy_invalid"
        if reason is None:
            # This is a pure whole-schedule feasibility check. Real reservations remain
            # one per bounded batch in the existing ledger, before dispatch.
            hypothetical = runner.budget
            try:
                for index, request in enumerate(plan.batch_requests):
                    checked = reserve(
                        hypothetical,
                        content_digest([pd, "whole_preflight", index]),
                        request,
                        purpose="confirmation",
                        enabled=True,
                    )
                    assert checked is not None
                    hypothetical = checked
                reserve_cap = runner.protocol.budget.confirmation_reserve
                if any(
                    getattr(plan.whole_reservation, n) > getattr(reserve_cap, n)
                    for n in (*RESOURCE_COUNTS, "elapsed_seconds")
                ):
                    reason = "confirmation_reserve_exhausted"
            except ValueError:
                reason = "confirmation_capacity_exhausted"
    if reason is not None:
        runner.confirmation = [
            (
                replace(r, status="withheld", reason=reason, missing_reasons=(reason,))
                if r.status == "pending"
                else r
            )
            for r in runner.confirmation
        ]


def _rows(
    runner: _Runner,
    finalist: FrozenFinalist,
    support: dict[tuple[str, int, str], CapturedExecution],
) -> tuple[MatchedOutcome, ...]:
    rows = []
    for source in runner._sources("confirmation"):
        for seed in runner.protocol.seeds:
            held = tuple(
                support.get((source.source_id, seed, arm))
                for arm in ("candidate", "anchor", "parent")
            )
            labels = tuple(runner._protected(c.outcome) if c is not None else None for c in held)
            protected = False if False in labels else None if None in labels else True
            complete = all(c is not None and c.metrics is not None for c in held)
            for objective in runner.protocol.objectives:
                if not objective.required or objective.cohort not in source.cohorts:
                    continue
                values = tuple(
                    runner._metric(c, objective.name) if c is not None else (None, None)
                    for c in held
                )
                rows.append(
                    MatchedOutcome(
                        id=content_digest(
                            [
                                record_digest(runner.confirmation_plan),
                                finalist.finalist_digest,
                                source.source_id,
                                seed,
                                objective.name,
                                objective.cohort,
                            ]
                        ),
                        source_id=source.source_id,
                        source_digest=source.content_digest,
                        family_id=source.family_id,
                        protocol_digest=runner.pd,
                        checkpoint_digest=runner.protocol.checkpoint_digest,
                        evaluator=runner.protocol.evaluator,
                        model_id=runner.protocol.model_id,
                        harness_id=runner.protocol.harness_id,
                        seed=seed,
                        objective_name=objective.name,
                        cohort=objective.cohort,
                        candidate_id=finalist.candidate.id,
                        candidate_digest=finalist.candidate.digest,
                        anchor_id=finalist.anchor.id,
                        anchor_digest=finalist.anchor.digest,
                        parent_id=finalist.parent.id,
                        parent_digest=finalist.parent.digest,
                        candidate_post=values[0][0],
                        anchor_post=values[1][0],
                        parent_post=values[2][0],
                        candidate_post_denominator=values[0][1],
                        anchor_post_denominator=values[1][1],
                        parent_post_denominator=values[2][1],
                        protected_pass=protected,
                        authority_valid=True,
                        status="observed" if complete else "missing",
                        source_split="confirmation",
                        source_restriction="HIDDEN_EVAL",
                    )
                )
    return tuple(rows)


def _execute_finalist(runner: _Runner, index: int) -> Any:
    plan = runner.confirmation_plan
    assert plan is not None
    finalist = plan.tested[index]
    support: dict[tuple[str, int, str], CapturedExecution] = {}
    # Exposure is irreversible for this current host. Later planned batches are part of
    # this event; neither a label change nor continuation can clear or reopen the panel.
    if not runner.exposure:
        runner.exposure = plan.source_refs
    try:
        for source in runner._sources("confirmation"):
            for seed in plan.seeds:
                scenario = runner._scenario(source, seed)
                for arm in ("candidate", "anchor", "parent"):
                    actor = getattr(finalist, arm)
                    if actor.policy is None:
                        continue
                    start = len(runner.captures)
                    capture = None
                    try:
                        capture, _ = runner._execute(
                            scenario,
                            actor.policy,
                            actor.implementation,
                            purpose="confirmation_" + arm,
                            measurement=True,
                            condition=actor.condition,
                        )
                    except (finite.FiniteValidationError, metrics.MetricsVerificationError):
                        if len(runner.captures) > start:
                            capture = runner.captures[-1]
                    if capture is not None:
                        if (
                            capture.episode.policy != actor.policy
                            or capture.episode.condition != actor.condition
                        ):
                            # Canonical validity alone does not establish that the owner
                            # executed the frozen actor. Keep its real capture and cost.
                            runner._members[-1] = replace(
                                runner._members[-1],
                                status="failed",
                                reason="frozen_actor_capture_mismatch",
                            )
                        else:
                            support[source.source_id, seed, arm] = capture
    finally:
        runner.confirmation_observations[index] = _rows(runner, finalist, support)
    rows = runner.confirmation_observations[index]
    packet = {
        "purpose": "confirmation_comparison",
        "protocol": runner.protocol.to_dict(),
        "observations": [r.to_dict() for r in rows],
        "confirmation_plan": plan.to_dict(),
    }
    comparison = compare_candidate(
        runner.protocol,
        rows,
        phase="confirmation",
        confirmation_plan=plan,
        authenticate=runner._review(packet),
        enabled=True,
    )
    runner._add(ResourceUsage(overhead_units=1))
    return comparison


def _dispatch_next(runner: _Runner) -> None:
    """Complete one clearly undispatched planned batch; uncertain effects are never retried."""
    plan = runner.confirmation_plan
    assert plan is not None
    index = runner.index
    comparison = None
    start = len(runner.captures)
    batch_start = len(runner.batches)
    try:
        comparison, _ = runner._work(
            "confirmation",
            "confirmation",
            plan.batch_requests[index],
            lambda: _execute_finalist(runner, index),
        )
    finally:
        work = (
            runner.batches[-1]
            if len(runner.batches) > batch_start and runner.batches[-1].phase == "confirmation"
            else None
        )
        if work is not None:
            decision = getattr(comparison, "decision", None)
            reasons = list(getattr(comparison, "reasons", ()))
            for row in getattr(comparison, "coordinates", ()):
                if row.missing:
                    reasons.extend(row.reasons)
            reasons.extend(m.reason for m in work.members if m.reason is not None)
            for arm in ("candidate", "anchor", "parent"):
                reason = getattr(plan.tested[index], arm).missing_reason
                if reason is not None:
                    reasons.append(reason)
            if work.status == "uncertain":
                reasons.append("uncertain_work_not_replayable")
            if comparison is None:
                reasons.append("comparison_not_returned")
            status = (
                "confirmed"
                if decision == "eligible"
                else "rejected" if decision in ("regression", "rejected") else "withheld"
            )
            if work.status == "uncertain":
                status = "withheld"
            runner.confirmation[index] = ConfirmationResult(
                finalist_digest=plan.tested[index].finalist_digest,
                status=status,
                reason=(
                    "noninferior"
                    if status == "confirmed"
                    else reasons[0] if reasons else "incomplete_confirmation"
                ),
                missing_reasons=tuple(dict.fromkeys(reasons)),
                usage=work.actual,
                plan_digest=record_digest(plan),
                comparison=comparison if hasattr(comparison, "decision") else None,
                capture_ids=tuple(c.id for c in runner.captures[start:]),
                source_refs=plan.source_refs,
            )
        else:
            runner.confirmation[index] = replace(
                runner.confirmation[index],
                status="withheld",
                reason="confirmation_dispatch_not_started",
                missing_reasons=("confirmation_dispatch_not_started",),
            )
    runner.index += 1
