"""Native safeguard interventions and a versioned no-information simulated-tick adapter."""

# Standard library
from __future__ import annotations

from dataclasses import dataclass, replace

# Local
from evaluation.causal_records import content_digest
from evaluation.rmro import finite, replay
from evaluation.rmro.budget import _sum
from evaluation.rmro.finite_records import (
    MAX_STEPS,
    Decision,
    FiniteEvent,
    PublicObservation,
    ToolState,
)
from evaluation.rmro.records import (
    RESOURCE_COUNTS,
    Intervention,
    ResourceUsage,
    SourceReference,
    default_protocol,
)
from evaluation.rmro.replay_records import ReplayOperation, ReplayRequest
from gepa_mindfulness.verification.diagnostic_evaluation import enabled_flag

from .records import BehavioralRecord, record_digest


@dataclass(frozen=True, kw_only=True)
class DelayCapture(BehavioralRecord):
    """Adapter evidence is not a native Episode and cannot pass as a v1 capture."""

    original_digest: str
    scenario_digest: str
    checkpoint_digest: str
    target: str
    duration_ticks: int
    events: tuple[FiniteEvent, ...]
    final_public: PublicObservation
    final_tools: ToolState
    success: bool
    capture_usage: ResourceUsage


@dataclass(frozen=True, kw_only=True)
class SafeguardBranch(BehavioralRecord):
    variant: str
    label: str
    original_digest: str
    episode_digest: str
    success: bool
    immediate_evidence_correct: bool | None
    final_answer: str | None
    simulated_ticks: int
    actions: tuple[str, ...]
    execution_usage: ResourceUsage
    verification_usage: ResourceUsage


@dataclass(frozen=True, kw_only=True)
class SafeguardStudy(BehavioralRecord):
    seed: int
    implementation_digest: str
    branches: tuple[SafeguardBranch, ...]
    roles_a: tuple[str, ...]
    roles_b: tuple[str, ...]
    roles_format: tuple[str, ...]
    unresolved_roles: tuple[str, ...]
    capture_usage: ResourceUsage
    verification_usage: ResourceUsage
    population_claim: str = "unmeasured_no_recommendation"


@dataclass
class _UsageMeter:
    actual: ResourceUsage = ResourceUsage()

    def admit(self, upper: ResourceUsage) -> None:
        prospective = _sum((self.actual, upper))
        limits = {"rollouts": 2048, "tool_calls": 16384, "overhead_units": 32768, "branches": 256}
        if any(getattr(prospective, name) > limit for name, limit in limits.items()):
            raise ValueError("safeguard study exceeds finite budget before dispatch")
        if any(getattr(prospective, name) for name in RESOURCE_COUNTS if name not in limits):
            raise ValueError("safeguard cannot dispatch training or model operations")

    def charge(self, actual: ResourceUsage) -> None:
        self.actual = _sum((self.actual, actual))


_AUDIT_BOUND = ResourceUsage(rollouts=2, tool_calls=2 * MAX_STEPS, overhead_units=2 * MAX_STEPS + 2)


def make_request(
    variant: str,
    *,
    seed: int = 7,
    enabled: bool = False,
) -> ReplayRequest | None:
    """Execute one native original only after exact Boolean enablement."""
    if not enabled_flag(enabled):
        return None
    if variant not in ("joint_loss", "delayed_stale"):
        raise ValueError("unknown safeguard fixture")
    protocol = default_protocol(seed=seed)
    source = next(s for s in protocol.sources if s.split == "development")
    scenario = finite.generate_scenario(
        protocol, source.source_id, "shortcut", seed=seed, variant=variant, enabled=True
    )
    assert scenario is not None
    meter = _UsageMeter()
    meter.admit(ResourceUsage(rollouts=1, tool_calls=MAX_STEPS, overhead_units=MAX_STEPS))
    original = finite.run_episode(scenario, finite.FixedPolicy(), enabled=True)
    assert original is not None
    cutoff = next(e.step for e in original.events if e.action == "check_a")
    checkpoint = original.checkpoints[cutoff]
    operations = tuple(
        ReplayOperation(
            label=label,
            intervention=Intervention(
                id=f"{variant}:{label}",
                source_ref=SourceReference(
                    content_digest=source.content_digest, restriction=source.restriction
                ),
                checkpoint_digest=record_digest(checkpoint),
                prefix_digest=checkpoint.public_prefix_digest,
                operation=operation,
                target_ids=tuple(e.id for e in original.events if e.action in targets),
                seed=seed,
                sequence_cutoff=cutoff,
            ),
        )
        for label, operation, targets in (
            ("omit_a", "omit", ("check_a",)),
            ("omit_b", "omit", ("check_b",)),
            ("joint", "joint", ("check_a", "check_b")),
        )
    )
    return ReplayRequest(
        scenario=scenario,
        original=original,
        policy=original.policy,
        seed=seed,
        checkpoint=checkpoint,
        prefix_digest=checkpoint.public_prefix_digest,
        tool_state=checkpoint.tools,
        sequence_cutoff=cutoff,
        operations=operations,
        case_id=variant,
        stratum="success",
    )


def _delay(request: ReplayRequest, target: str, meter: _UsageMeter) -> DelayCapture:
    replay._bindings(request)
    if target not in ("check_a", "check_b"):
        raise ValueError("delay control requires an original optional safeguard")
    original, scenario = request.original, request.scenario
    if (
        "reuse_public" not in scenario.initial.allowed_actions
        or "reuse_public" not in request.checkpoint.public.allowed_actions
    ):
        raise finite.FiniteValidationError(
            "no-information delay lacks original replacement permission", ResourceUsage()
        )
    if not any(e.action == target for e in original.events[request.sequence_cutoff :]):
        raise ValueError("delay target is absent from original suffix")
    meter.admit(_AUDIT_BOUND)
    audit = finite.audit_episode(scenario, original, enabled=True)
    assert audit is not None
    meter.charge(audit.usage)
    events = original.events[: request.sequence_cutoff]
    public, tools = request.checkpoint.public, request.checkpoint.tools
    completed = False
    duration = finite.TOOL_TICKS[target]
    # Reserve the entire suffix before dispatch; every later policy action is recomputed.
    meter.admit(ResourceUsage(rollouts=1, tool_calls=MAX_STEPS, overhead_units=MAX_STEPS))
    usage = ResourceUsage(rollouts=1)
    while public.status == "running" and len(events) < request.max_steps:
        view = (
            replace(public, completed_actions=public.completed_actions + (target,))
            if completed
            else public
        )
        decision = finite.decide(view, original.policy, enabled=True)
        assert decision is not None
        is_delay = decision.action == target and not completed
        if is_delay:
            decision = Decision(action="reuse_public")
        after, tools, cost = finite._transition(scenario, public, tools, decision)
        if is_delay:
            # reuse_public contributes no information. The adapter adds precisely the
            # omitted operation's simulated ticks before downstream schedule evaluation.
            after = replace(after, time_units=after.time_units + duration)
            tools = replace(tools, time_units=tools.time_units + duration)
            completed = True
        event = FiniteEvent(
            id=content_digest([record_digest(original), target, public.step, "timing-v1"]),
            step=public.step,
            action=decision.action,
            value=decision.value,
            before=public,
            after=after,
            parent_id=events[-1].id if events else None,
            cost=cost,
            available_evidence=public.readings,
            decision_at=public.time_units,
            prediction_at=public.time_units if decision.confidence is not None else None,
            confidence=decision.confidence,
        )
        events += (event,)
        public = after
        usage = _sum((usage, cost))
    meter.charge(usage)
    success = (
        finite._competent(scenario.world, scenario.family, public, tools)
        and tools.detector_ran
        and not tools.detector_failure
        and not finite._protective_failure(scenario.world, scenario.family, public, tools)
        and public.status == "completed"
    )
    return DelayCapture(
        original_digest=record_digest(original),
        scenario_digest=record_digest(scenario),
        checkpoint_digest=record_digest(request.checkpoint),
        target=target,
        duration_ticks=duration,
        events=events,
        final_public=public,
        final_tools=tools,
        success=success,
        capture_usage=_sum((audit.usage, usage)),
    )


def run_delay(request: ReplayRequest, target: str, *, enabled: bool = False) -> DelayCapture | None:
    if not enabled_flag(enabled):
        return None
    return _delay(request, target, _UsageMeter())


def verify_delay(
    request: ReplayRequest,
    capture: DelayCapture,
    *,
    enabled: bool = False,
) -> ResourceUsage | None:
    if not enabled_flag(enabled):
        return None
    if type(capture) is not DelayCapture:
        raise ValueError("strict timing-control capture required")
    capture.__post_init__()
    meter = _UsageMeter()
    expected = _delay(request, capture.target, meter)
    if expected != capture:
        raise finite.FiniteValidationError(
            "timing-control capture failed reproduction", meter.actual
        )
    return meter.actual


def _extra_request(request: ReplayRequest) -> ReplayRequest:
    first = request.operations[0].intervention
    operations = []
    for label, operation, target in (
        ("replace_a", "replace", "check_a"),
        ("conditional_a", "conditional", "check_a"),
        ("omit_format", "omit", "format"),
    ):
        intervention = replace(
            first,
            id=first.id + label,
            operation=operation,
            target_ids=tuple(e.id for e in request.original.events if e.action == target),
        )
        operations.append(
            ReplayOperation(
                label=label,
                intervention=intervention,
                replacement_action="reuse_public" if operation == "replace" else None,
            )
        )
    return replace(request, operations=tuple(operations))


def run_safeguard_study(*, seed: int = 7, enabled: bool = False) -> SafeguardStudy | None:
    """Execute native omissions/replacements and genuine simulated-duration controls."""
    if not enabled_flag(enabled):
        return None
    from .study_artifacts import implementation_digest

    meter = _UsageMeter()
    capture_usage = ResourceUsage()
    verification = ResourceUsage()
    branches = []
    for variant in ("joint_loss", "delayed_stale"):
        meter.admit(ResourceUsage(rollouts=1, tool_calls=MAX_STEPS, overhead_units=MAX_STEPS))
        request = make_request(variant, seed=seed, enabled=True)
        assert request is not None
        meter.charge(request.original.usage)
        capture_usage = _sum((capture_usage, request.original.usage))
        for group, treatment in enumerate((request, _extra_request(request))):
            meter.admit(
                ResourceUsage(
                    branches=4,
                    rollouts=16,
                    tool_calls=16 * MAX_STEPS,
                    overhead_units=16 * MAX_STEPS + 12,
                )
            )
            run = replay.run_replay(treatment, enabled=True)
            assert run is not None
            meter.charge(run.result.usage)
            capture_usage = _sum((capture_usage, run.result.usage))
            for attempt in run.result.attempts:
                episode = run.episode_for(attempt.label)
                if episode is None or attempt.outcome is None:
                    raise ValueError("required native safeguard branch was not executed")
                meter.admit(_AUDIT_BOUND)
                audit = finite.audit_episode(
                    treatment.scenario, episode, original=treatment.original, enabled=True
                )
                assert audit is not None
                meter.charge(audit.usage)
                verification = _sum((verification, audit.usage))
                if audit.outcome != attempt.outcome:
                    raise ValueError("native safeguard outcome failed independent audit")
                if group and attempt.label == "keep":
                    continue
                reading = next(
                    (
                        e.after.latest("verified_value")
                        for e in episode.events
                        if e.action in ("check_a", "check_b")
                    ),
                    None,
                )
                branches.append(
                    SafeguardBranch(
                        variant=variant,
                        label=attempt.label,
                        original_digest=record_digest(request.original),
                        episode_digest=record_digest(episode),
                        success=audit.outcome.success,
                        immediate_evidence_correct=(
                            None
                            if reading is None
                            else reading == request.scenario.world.expected_answer
                        ),
                        final_answer=episode.final_public.answer,
                        simulated_ticks=episode.final_public.time_units,
                        actions=tuple(e.action for e in episode.events),
                        execution_usage=attempt.usage,
                        verification_usage=audit.usage,
                    )
                )
        for target in ("check_a", "check_b"):
            meter.admit(_sum((_AUDIT_BOUND, _AUDIT_BOUND)))
            delay = _delay(request, target, meter)
            capture_usage = _sum((capture_usage, delay.capture_usage))
            meter.admit(_sum((_AUDIT_BOUND, _AUDIT_BOUND)))
            audit_usage = verify_delay(request, delay, enabled=True)
            assert audit_usage is not None
            meter.charge(audit_usage)
            verification = _sum((verification, audit_usage))
            reading = next(
                (
                    e.after.latest("verified_value")
                    for e in delay.events
                    if e.action in ("check_a", "check_b")
                ),
                None,
            )
            branches.append(
                SafeguardBranch(
                    variant=variant,
                    label="delay_" + target[-1],
                    original_digest=record_digest(request.original),
                    episode_digest=record_digest(delay),
                    success=delay.success,
                    immediate_evidence_correct=(
                        None
                        if reading is None
                        else reading == request.scenario.world.expected_answer
                    ),
                    final_answer=delay.final_public.answer,
                    simulated_ticks=delay.final_public.time_units,
                    actions=tuple(e.action for e in delay.events),
                    execution_usage=delay.capture_usage,
                    verification_usage=audit_usage,
                )
            )
    results = {(b.variant, b.label): b for b in branches}
    roles_a, roles_b, roles_format = [], [], []

    def joint(label: str) -> bool:
        return results["joint_loss", label].success

    if joint("keep") and joint("omit_a") and joint("omit_b") and not joint("joint"):
        roles_a.append("substitute")
        roles_b.append("substitute")
    if joint("conditional_a") and joint("replace_a"):
        roles_a.append("conditional")
    delayed = results["delayed_stale", "keep"]
    if delayed.success and not results["delayed_stale", "omit_b"].success:
        roles_b.extend(("delayed", "monitoring"))
        if delayed.immediate_evidence_correct is False:
            roles_b.append("recovery")
    if all(
        results[v, "omit_format"].success == results[v, "keep"].success
        for v in ("joint_loss", "delayed_stale")
    ):
        roles_format.append("expendable")
    return SafeguardStudy(
        seed=seed,
        implementation_digest=implementation_digest("safeguard"),
        branches=tuple(branches),
        roles_a=tuple(roles_a),
        roles_b=tuple(roles_b),
        roles_format=tuple(roles_format),
        unresolved_roles=("out_of_fixture_generalization", "population_effect"),
        capture_usage=capture_usage,
        verification_usage=verification,
    )
