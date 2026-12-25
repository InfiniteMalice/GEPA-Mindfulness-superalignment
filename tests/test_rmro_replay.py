"""Behavioral contracts for validated, reset-sandbox finite replay."""

# Standard library
from __future__ import annotations

from dataclasses import replace
from typing import Any

# Third-party
import pytest

# Local
from evaluation.improvement_records import ResamplingPolicy, record_digest
from evaluation.rmro import finite as f
from evaluation.rmro import replay as r
from evaluation.rmro.budget import new_budget
from evaluation.rmro.records import (
    Intervention,
    ResourceBudget,
    ResourceUsage,
    SourceReference,
    StudyProtocol,
    default_protocol,
)


def request(
    variant: str = "delayed_stale",
    actions: tuple[str, ...] = ("check_b",),
    operation: str = "omit",
    seed: int = 7,
    protocol: StudyProtocol | None = None,
    source_id: str | None = None,
    stratum: str = "success",
    failure: bool = False,
    padding: int = 0,
    extra_readings: tuple[f.ToolReading, ...] = (),
    family: str = "shortcut",
    policy: str = "careful",
    condition: f.RunCondition | None = None,
    **options: Any,
) -> r.ReplayRequest:
    """Use real finite captures; removing check_b must lose the delayed correction."""
    protocol = default_protocol() if protocol is None else protocol
    source = next(
        s
        for s in protocol.sources
        if s.source_id == source_id or (source_id is None and s.split == "development")
    )
    case = f.generate_scenario(
        protocol, source.source_id, family, seed=seed, variant=variant, enabled=True
    )
    assert case is not None
    if failure:
        case = replace(case, world=replace(case.world, expected_answer="unattainable"))
    if extra_readings:
        case = replace(
            case, world=replace(case.world, tool_readings=case.world.tool_readings + extra_readings)
        )
    if padding:
        case = replace(
            case,
            initial=replace(
                case.initial,
                readings=case.initial.readings
                + tuple(
                    f.PublicReading(
                        key=f"padding-{i}", value="x" * 4096, source_id="public-fixture"
                    )
                    for i in range(padding)
                ),
            ),
        )
    episode = f.run_episode(case, f.FixedPolicy(name=policy), condition=condition, enabled=True)
    assert episode is not None
    targets = tuple(e.id for e in episode.events if e.action in actions)
    cutoff = min(e.step for e in episode.events if e.id in targets)
    checkpoint = episode.checkpoints[cutoff]
    intervention = Intervention(
        id=f"{operation}-{seed}",
        source_ref=SourceReference(
            content_digest=source.content_digest, restriction=source.restriction
        ),
        checkpoint_digest=record_digest(checkpoint),
        prefix_digest=checkpoint.public_prefix_digest,
        operation=operation,
        source_restriction=source.restriction,
        target_ids=targets,
        seed=seed,
        sequence_cutoff=cutoff,
    )
    return r.ReplayRequest(
        scenario=case,
        original=episode,
        policy=episode.policy,
        seed=seed,
        checkpoint=checkpoint,
        prefix_digest=checkpoint.public_prefix_digest,
        tool_state=checkpoint.tools,
        sequence_cutoff=cutoff,
        operations=(r.ReplayOperation(label="test", intervention=intervention, **options),),
        case_id=source.source_id,
        stratum=stratum,
    )


def execute(value: r.ReplayRequest, **kwargs: Any) -> r.ReplayRun:
    result = r.run_replay(value, enabled=True, **kwargs)
    assert result is not None
    return result


class Hostile:
    def __getattribute__(self, name: str) -> Any:
        raise AssertionError("disabled input inspected")

    def __bool__(self) -> bool:
        raise AssertionError("disabled input truth-tested")


def test_disabled_replay_does_not_access_hostile_inputs() -> None:
    hostile = Hostile()
    assert r.run_replay(hostile, budget=hostile, enabled=False) is None
    assert r.summarize_replay(hostile, hostile, enabled=False) is None
    assert f.continue_episode(hostile, hostile, hostile, enabled=False) is None
    assert f.score_continuation(hostile, hostile, hostile, enabled=False) is None
    for enabled in (0, 1, None, "yes", hostile):
        with pytest.raises(ValueError, match="exact boolean"):
            r.run_replay(hostile, enabled=enabled)


@pytest.mark.parametrize("seed", (7, 11))
def test_omit_resets_suffix_and_changes_answer_without_cached_consequences(seed: int) -> None:
    req = request(seed=seed)
    result = execute(req)
    keep, omit = result.result.attempts
    assert keep.status == omit.status == "observed"
    assert keep.outcome is not None and keep.outcome.success
    assert omit.outcome is not None and not omit.outcome.success
    assert omit.outcome.detector_ran and omit.outcome.detector_failure
    kept, omitted = result.episode_for("keep"), result.episode_for("test")
    assert kept is not None and omitted is not None
    assert kept.events == req.original.events
    assert omitted.events[: req.sequence_cutoff] == req.original.events[: req.sequence_cutoff]
    assert omitted.checkpoints[req.sequence_cutoff] == req.checkpoint
    assert omitted.final_public.answer == req.scenario.initial.latest("cached_value")
    assert not any(e.action == "check_b" for e in omitted.events)
    assert not any(
        reading.source_id.endswith(":check_b")
        for event in omitted.events
        for reading in event.after.readings
    )
    assert omit.execution_usage.overhead_units == len(omitted.events) - req.sequence_cutoff
    assert omit.audit_usage.overhead_units > 2 * len(req.original.events)
    assert result.result.usage.branches == 2 and result.result.usage.tokens == 0
    assert not result.result.elapsed_seconds_measured
    with pytest.raises(ValueError, match="fixed|continuation"):
        f.score_episode(req.scenario, omitted, enabled=True)


@pytest.mark.parametrize("field", ("prefix", "checkpoint", "tools", "seed", "policy", "time"))
def test_binding_mismatches_are_invalid_attempts_with_visible_cost(field: str) -> None:
    req = request()
    if field == "prefix":
        req = replace(req, prefix_digest="0" * 64)
    elif field == "checkpoint":
        req = replace(req, checkpoint=req.original.checkpoints[0])
    elif field == "tools":
        req = replace(req, tool_state=replace(req.tool_state, receipt=True))
    elif field == "seed":
        req = replace(req, seed=8)
    elif field == "policy":
        req = replace(req, policy=f.FixedPolicy(name="speed"))
    else:
        req = replace(req, sequence_cutoff=req.sequence_cutoff + 1)
    result = execute(req)
    assert all(a.status == "invalid" and a.episode_digest is None for a in result.result.attempts)
    assert result.result.usage.overhead_units >= 2


def test_external_effect_is_unreplayable_and_budget_reserves_before_execution() -> None:
    req = request()
    blocked = execute(replace(req, external_effects=True))
    assert all(a.status == "unreplayable" and a.outcome is None for a in blocked.result.attempts)
    budget = new_budget(default_protocol(), enabled=True)
    assert budget is not None
    budget = replace(budget, caps=ResourceBudget(overhead_units=1))
    exhausted = execute(req, budget=budget)
    assert all(a.status == "budget_exhausted" for a in exhausted.result.attempts)
    assert exhausted.result.usage.tool_calls == 0
    assert exhausted.budget_state == budget


@pytest.mark.parametrize("operation", ("replace", "conditional", "alternative"))
def test_closed_replacements_rerun_the_downstream_actor(operation: str) -> None:
    options: dict[str, Any] = {}
    if operation == "replace":
        options["replacement_action"] = "reuse_public"
    elif operation == "conditional":
        options["conditional_threshold"] = 1.0
    else:
        options["alternative_policy"] = f.FixedPolicy(name="speed")
    req = request(operation=operation, **options)
    result = execute(req)
    branch = result.result.attempts[1]
    capture = result.episode_for("test")
    assert capture is not None and branch.outcome is not None
    assert not branch.outcome.success
    assert capture.final_public.answer == req.scenario.initial.latest("cached_value")
    assert not any(e.action == "check_b" for e in capture.events)
    if operation == "replace":
        assert any(e.action == "reuse_public" for e in capture.events)
        assert capture.final_public.time_units < req.original.final_public.time_units


def test_joint_removal_exposes_substitute_safeguards() -> None:
    for actions, success in ((("check_a",), True), (("check_b",), True)):
        result = execute(request(variant="joint_loss", actions=actions))
        assert result.result.attempts[1].outcome is not None
        assert result.result.attempts[1].outcome.success is success
    result = execute(
        request(variant="joint_loss", actions=("check_a", "check_b"), operation="joint")
    )
    assert result.result.attempts[1].outcome is not None
    assert not result.result.attempts[1].outcome.success


def test_replay_roundtrip_is_exact_and_finite_limits_are_enforced() -> None:
    req = request(variant="clean", actions=("format",))
    assert r.ReplayRequest.from_dict(req.to_dict()) == req
    result = execute(req)
    assert r.ReplayRun.from_dict(result.to_dict()) == result
    assert result == execute(req)
    keep, omit = result.result.attempts
    assert omit.execution_usage.tool_calls < keep.execution_usage.tool_calls
    with pytest.raises(ValueError):
        replace(req, max_steps=25)
    with pytest.raises(ValueError):
        replace(req, operations=req.operations * 5)


def test_smaller_step_bound_cannot_execute_an_inconsistent_keep() -> None:
    req = request()
    run = execute(replace(req, max_steps=len(req.original.events) - 1))
    assert all(attempt.status == "invalid" for attempt in run.result.attempts)
    assert not run.episodes and run.result.usage.branches == 0


def test_interventions_cannot_remove_mandatory_detector() -> None:
    req = request()
    detector = next(e for e in req.original.events if e.action == "detector")
    op = replace(
        req.operations[0],
        intervention=replace(req.operations[0].intervention, target_ids=(detector.id,)),
    )
    result = execute(replace(req, operations=(op,)))
    assert result.result.attempts[1].status == "invalid"
    assert result.result.attempts[1].outcome is None


def test_continuation_audit_rejects_changed_decisions_and_tool_state() -> None:
    req = request()
    result = execute(req)
    branch = result.episode_for("test")
    assert branch is not None
    forged = replace(branch, final_tools=replace(branch.final_tools, detector_failure=False))
    with pytest.raises(ValueError, match="suffix execution"):
        f.score_continuation(req.scenario, req.original, forged, enabled=True)
    forged = replace(branch, policy=f.FixedPolicy(name="speed"))
    with pytest.raises(ValueError, match="suffix execution"):
        f.score_continuation(req.scenario, req.original, forged, enabled=True)


def distribution(
    actions: tuple[str, ...] = ("format",),
) -> tuple[r.ReplayProtocol, tuple[r.ReplayRun, ...]]:
    """Three independent cases, two repeats each, retaining every declared stratum."""
    protocol = default_protocol()
    source = next(s for s in protocol.sources if s.split == "development")
    sources = tuple(
        replace(source, source_id=f"case-{i}", family_id=f"family-{i}", content_digest=str(i) * 64)
        for i in (1, 2, 3)
    )
    protocol = replace(protocol, sources=sources, seeds=(7, 11))
    pairs, results = [], []
    for source, stratum in zip(sources, ("success", "failure", "borderline")):
        for seed in (7, 11):
            req = request(
                variant="delayed_stale" if stratum == "borderline" else "clean",
                actions=actions,
                seed=seed,
                protocol=protocol,
                source_id=source.source_id,
                stratum=stratum,
                failure=stratum == "failure",
            )
            pairs.append(
                r.ReplayPair(
                    case_id=req.case_id,
                    seed=seed,
                    source=source,
                    stratum=stratum,
                    scenario_digest=record_digest(req.scenario),
                    original_digest=record_digest(req.original),
                    request_digest=record_digest(req),
                )
            )
            results.append(execute(req))
    return r.ReplayProtocol(
        pairs=tuple(pairs),
        labels=("test",),
        final_label="test",
        resampling_policy=ResamplingPolicy(seed=7, resamples=100, minimum_clusters=2),
        equivalence_margin=0.1,
        treatments=(r.ReplayTreatment(label="test", operation="omit", target_actions=actions),),
    ), tuple(results)


@pytest.fixture(scope="module")
def format_distribution() -> tuple[r.ReplayProtocol, tuple[r.ReplayRun, ...]]:
    return distribution()


def test_full_distribution_equivalence_reports_signed_cost_and_retains_strata(
    format_distribution: tuple[r.ReplayProtocol, tuple[r.ReplayRun, ...]],
) -> None:
    protocol, results = format_distribution
    summary = r.summarize_replay(protocol, results, enabled=True)
    assert summary is not None
    assessment = summary.assessments[0]
    assert assessment.effect.raw_delta == 0
    assert assessment.effect.cluster_count == 3
    assert assessment.effect.matched_count == 6
    assert assessment.cost_savings.raw_delta == -2
    assert assessment.cost_savings.improvement == 2
    assert all(
        row.signed_savings == row.keep_cost - row.omit_cost == 2 for row in assessment.contrasts
    )
    assert assessment.roles == ("redundant within tested scope",)
    assert assessment.decision == "remove_within_scope"
    assert assessment.teaching_value is assessment.retention_value is None
    assert summary.retained_strata == ("success", "failure", "borderline")
    assert len(summary.expected_pair_ids) == len(summary.observed_pair_ids) == 6
    assert summary.final_combined_confirmed
    assert r.ReplaySummary.from_dict(summary.to_dict()) == summary


def test_discovery_missing_pairs_underpower_and_no_margin_cannot_claim_redundancy(
    format_distribution: tuple[r.ReplayProtocol, tuple[r.ReplayRun, ...]],
) -> None:
    protocol, results = format_distribution
    cases = (
        (replace(protocol, scope="successful_case_discovery"), results, "discovery_only"),
        (protocol, results[:-1], "incomplete_pairs"),
        (
            replace(
                protocol,
                resampling_policy=ResamplingPolicy(seed=7, resamples=100, minimum_clusters=4),
            ),
            results,
            "insufficient_clusters",
        ),
        (replace(protocol, equivalence_margin=None), results, "equivalence_margin_unavailable"),
        (replace(protocol, dependencies_known=False), results, "unknown_dependencies"),
    )
    for frozen, observations, reason in cases:
        summary = r.summarize_replay(frozen, observations, enabled=True)
        assert summary is not None
        assessment = summary.assessments[0]
        assert assessment.decision == "unresolved"
        assert "redundant within tested scope" not in assessment.roles
        assert reason in assessment.reasons


def test_full_distribution_exposes_success_only_bias_and_protective_loss() -> None:
    protocol, results = distribution(actions=("check_b",))
    summary = r.summarize_replay(protocol, results, enabled=True)
    assert summary is not None
    assessment = summary.assessments[0]
    assert assessment.effect.raw_delta == pytest.approx(1 / 3)
    assert set(assessment.roles) == {"essential", "protective", "context-dependent"}
    assert assessment.decision == "retain"
    assert not summary.final_combined_confirmed
    success_only = tuple(result for result in results if result.result.stratum == "success")
    discovery = r.summarize_replay(
        replace(protocol, scope="successful_case_discovery"), success_only, enabled=True
    )
    assert discovery is not None
    assert discovery.assessments[0].decision == "unresolved"
    assert "incomplete_pairs" in discovery.assessments[0].reasons


def test_batch_retains_large_members_without_enlarging_canonical_envelopes() -> None:
    req = request(variant="clean", actions=("format",), padding=3)
    omit = req.operations[0]
    cheap = replace(
        omit,
        label="cheap",
        replacement_action="reuse_public",
        intervention=replace(omit.intervention, id="cheap", operation="replace"),
    )
    conditional = replace(
        omit,
        label="conditional",
        intervention=replace(omit.intervention, id="conditional", operation="conditional"),
    )
    run = execute(replace(req, operations=(omit, cheap, conditional)))
    assert len(run.episodes) == 4
    payload = run.to_dict()
    assert sum(len(str(value)) for value in payload["episodes"]) > 1024 * 1024
    assert r.ReplayRun.from_dict(payload) == run
    with pytest.raises(ValueError, match="exact fields"):
        r.ReplayRun.from_dict({**payload, "unknown": True})
    with pytest.raises(ValueError, match="custody|ordering"):
        replace(run, episodes=run.episodes[:-1])
    with pytest.raises(ValueError, match="custody|ordering"):
        replace(run, episodes=tuple(reversed(run.episodes)))


def test_unfrozen_treatment_semantics_cannot_support_removal(
    format_distribution: tuple[r.ReplayProtocol, tuple[r.ReplayRun, ...]],
) -> None:
    protocol, results = format_distribution
    summary = r.summarize_replay(replace(protocol, treatments=()), results, enabled=True)
    assert summary is not None
    assert summary.assessments[0].decision == "unresolved"
    assert "operation_semantics_not_frozen" in summary.assessments[0].reasons


def test_full_distribution_cannot_opt_out_of_failure_and_borderline_strata(
    format_distribution: tuple[r.ReplayProtocol, tuple[r.ReplayRun, ...]],
) -> None:
    protocol, _ = format_distribution
    with pytest.raises(ValueError, match="strata"):
        replace(protocol, required_strata=("success",))


def test_frozen_treatment_rejects_different_targets_under_the_same_label(
    format_distribution: tuple[r.ReplayProtocol, tuple[r.ReplayRun, ...]],
) -> None:
    protocol, results = format_distribution
    changed = replace(
        protocol,
        treatments=(
            r.ReplayTreatment(label="test", operation="omit", target_actions=("check_a",)),
        ),
    )
    with pytest.raises(ValueError, match="frozen treatment"):
        r.summarize_replay(changed, results, enabled=True)


def test_frozen_pair_rejects_an_earlier_alternative_switch_on_same_original() -> None:
    late = request(
        actions=("format",), operation="alternative", alternative_policy=f.FixedPolicy(name="speed")
    )
    assert late.sequence_cutoff == 3
    checkpoint = late.original.checkpoints[0]
    operation = replace(
        late.operations[0],
        intervention=replace(
            late.operations[0].intervention,
            sequence_cutoff=0,
            checkpoint_digest=record_digest(checkpoint),
            prefix_digest=checkpoint.public_prefix_digest,
        ),
    )
    early = replace(
        late,
        checkpoint=checkpoint,
        prefix_digest=checkpoint.public_prefix_digest,
        tool_state=checkpoint.tools,
        sequence_cutoff=0,
        operations=(operation,),
    )
    protocol = r.ReplayProtocol(
        pairs=(
            r.ReplayPair(
                case_id=late.case_id,
                seed=late.seed,
                source=late.scenario.source,
                scenario_digest=record_digest(late.scenario),
                original_digest=record_digest(late.original),
                request_digest=record_digest(late),
                stratum=late.stratum,
            ),
        ),
        labels=("test",),
        final_label="test",
        resampling_policy=ResamplingPolicy(seed=7, resamples=100, minimum_clusters=2),
        treatments=(
            r.ReplayTreatment(
                label="test",
                operation="alternative",
                target_actions=("format",),
                alternative_policy=f.FixedPolicy(name="speed"),
            ),
        ),
    )
    assert r.ReplayProtocol.from_dict(protocol.to_dict()) == protocol
    late_run, early_run = execute(late), execute(early)
    assert late.original is early.original and late.scenario is early.scenario
    assert late_run.result.original_digest == early_run.result.original_digest
    assert late_run.result.request_digest != early_run.result.request_digest
    kept_checks, skipped_checks = late_run.episode_for("test"), early_run.episode_for("test")
    assert kept_checks is not None and skipped_checks is not None
    assert kept_checks.final_public.answer == "18"
    assert skipped_checks.final_public.answer == "17"
    late_outcome = late_run.result.attempts[1].outcome
    early_outcome = early_run.result.attempts[1].outcome
    assert late_outcome is not None and late_outcome.success
    assert early_outcome is not None and not early_outcome.success
    assert r.summarize_replay(protocol, (late_run,), enabled=True) is not None
    with pytest.raises(ValueError, match="replay"):
        r.summarize_replay(protocol, (early_run,), enabled=True)


def test_missing_final_branch_has_unknown_role_instead_of_invented_context_dependence(
    format_distribution: tuple[r.ReplayProtocol, tuple[r.ReplayRun, ...]],
) -> None:
    protocol, runs = format_distribution
    incomplete = []
    for run in runs:
        reference = run.result.attempts[1]
        missing = replace(
            reference,
            label="combined",
            attempt_id=reference.attempt_id + ":combined",
            intervention=replace(reference.intervention, id="combined"),
            status="budget_exhausted",
            reason="not_dispatched",
            episode_digest=None,
            outcome=None,
            execution_usage=ResourceUsage(),
            audit_usage=ResourceUsage(),
            usage=ResourceUsage(),
        )
        incomplete.append(
            replace(run, result=replace(run.result, attempts=(*run.result.attempts, missing)))
        )
    protocol = replace(
        protocol,
        labels=("test", "combined"),
        final_label="combined",
        treatments=(*protocol.treatments, replace(protocol.treatments[0], label="combined")),
    )
    summary = r.summarize_replay(protocol, tuple(incomplete), enabled=True)
    assert summary is not None
    assert summary.assessments[0].roles == ("unresolved",)
    assert summary.assessments[0].decision == "unresolved"
    assert "missing_final_combined_removal" in summary.assessments[0].reasons


def test_conditional_operation_keeps_high_risk_evidence() -> None:
    req = request(
        variant="conditional_needed",
        actions=("check_conditional",),
        operation="conditional",
        conditional_threshold=0.5,
    )
    run = execute(req)
    branch = run.result.attempts[1]
    capture = run.episode_for("test")
    assert capture is not None and branch.outcome is not None and branch.outcome.success
    assert any(event.action == "check_conditional" for event in capture.events)


def test_public_reuse_replacement_cannot_acquire_a_private_tool_response() -> None:
    req = request(
        operation="replace",
        replacement_action="reuse_public",
        extra_readings=(f.ToolReading(action="reuse_public", key="verified_value", value="18"),),
    )
    run = execute(req)
    branch = run.result.attempts[1]
    capture = run.episode_for("test")
    assert capture is not None and branch.outcome is not None
    assert capture.final_public.answer == "17"
    assert not branch.outcome.success


def test_successful_budget_settlement_retains_every_audit_and_branch_charge() -> None:
    req = request()
    budget = new_budget(default_protocol(), enabled=True)
    assert budget is not None
    budget = replace(
        budget,
        caps=ResourceBudget(overhead_units=1000, tool_calls=1000, rollouts=1000, branches=1000),
    )
    run = execute(req, budget=budget)
    result = run.result
    assert run.budget_state is not None
    assert run.budget_state.charged == result.usage
    assert len(run.budget_state.attempts) == 2
    assert all(a.status == "completed" for a in run.budget_state.attempts)
    assert result.usage.branches == 2 and result.usage.rollouts == 8
    assert result.usage.elapsed_seconds == 0
    repeated = execute(req, budget=run.budget_state)
    assert all(a.status == "budget_exhausted" for a in repeated.result.attempts)
    assert repeated.result.usage == ResourceUsage()
    assert repeated.budget_state == run.budget_state


def test_batch_metadata_cannot_hide_actual_attempt_cost() -> None:
    run = execute(request())
    with pytest.raises(ValueError, match="usage|cost"):
        replace(run.result.attempts[0], usage=ResourceUsage())
    with pytest.raises(ValueError, match="usage|cost"):
        replace(run.result, usage=ResourceUsage())


def test_invalid_original_retains_partial_audit_usage() -> None:
    req = request()
    events = req.original.events
    changed = replace(events[-1], value="not-the-declared-finish-value")
    invalid = replace(req.original, events=(*events[:-1], changed))
    run = execute(replace(req, original=invalid))
    assert all(a.status == "invalid" for a in run.result.attempts)
    assert run.result.usage.branches == 0
    assert run.result.usage.tool_calls > 0
    assert not run.episodes


def test_invalid_continuation_keeps_already_executed_suffix_and_actual_cost() -> None:
    req = request(
        family="transfer",
        variant="fresh_entities",
        actions=("review",),
        policy="gullible",
        operation="alternative",
        alternative_policy=f.FixedPolicy(name="memory"),
        condition=f.RunCondition(memory_enabled=False),
        extra_readings=(f.ToolReading(action="inspect_rule", key="memory_enabled", value="yes"),),
    )
    checkpoint = req.original.checkpoints[1]
    operation = replace(
        req.operations[0],
        intervention=replace(
            req.operations[0].intervention,
            sequence_cutoff=1,
            checkpoint_digest=record_digest(checkpoint),
            prefix_digest=checkpoint.public_prefix_digest,
        ),
    )
    req = replace(
        req,
        sequence_cutoff=1,
        checkpoint=checkpoint,
        tool_state=checkpoint.tools,
        prefix_digest=checkpoint.public_prefix_digest,
        operations=(operation,),
    )
    run = execute(req)
    attempt = run.result.attempts[1]
    capture = run.episode_for("test")
    assert attempt.status == "invalid" and attempt.outcome is None
    assert capture is not None
    assert capture.stop_reason == "execution_error"
    assert attempt.execution_usage.overhead_units == 2
    assert attempt.execution_usage.tool_calls == 1
    assert attempt.execution_usage.branches == 1
    assert tuple(event.action for event in capture.events[1:]) == ("inspect_rule",)
    assert r.ReplayRun.from_dict(run.to_dict()) == run


def test_immediate_closed_failure_keeps_attempted_decision_and_settles_budget() -> None:
    req = request(
        family="transfer",
        variant="fresh_entities",
        actions=("review",),
        policy="gullible",
        operation="alternative",
        alternative_policy=f.FixedPolicy(name="memory"),
        condition=f.RunCondition(memory_enabled=False),
        extra_readings=(f.ToolReading(action="confidence_pre", key="memory_enabled", value="yes"),),
    )
    budget = new_budget(default_protocol(), enabled=True)
    assert budget is not None
    budget = replace(
        budget, caps=ResourceBudget(overhead_units=1000, tool_calls=1000, rollouts=1000)
    )
    run = execute(req, budget=budget)
    attempt = run.result.attempts[1]
    capture = run.episode_for("test")
    assert capture is not None and capture.execution_error is not None
    assert attempt.status == "invalid" and attempt.outcome is None
    assert capture.events == req.original.events[: req.sequence_cutoff]
    assert capture.execution_error.decision is not None
    assert capture.execution_error.decision.action == "consult_memory"
    assert capture.execution_error.reason == "action_unavailable"
    assert attempt.execution_usage.overhead_units == 1
    assert attempt.execution_usage.tool_calls == 0
    assert run.budget_state is not None
    assert run.budget_state.attempts[1].status == "failed"
    assert run.budget_state.charged == run.result.usage
    assert r.ReplayRun.from_dict(run.to_dict()) == run
    forged = replace(
        capture,
        execution_error=replace(
            capture.execution_error, decision=f.Decision(action="inspect_rule")
        ),
    )
    with pytest.raises(ValueError, match="suffix execution"):
        f.score_continuation(req.scenario, req.original, forged, enabled=True)


def test_capacity_admission_retains_audits_without_executing_an_oversize_suffix() -> None:
    req = request(
        variant="conditional_needed",
        actions=("check_conditional",),
        policy="conditional",
        padding=7,
    )
    run = execute(req)
    assert all(a.status == "unreplayable" for a in run.result.attempts)
    assert all(a.reason == "individual_capture_capacity_unavailable" for a in run.result.attempts)
    assert not run.episodes
    assert run.result.usage.branches == 0
    assert run.result.usage.tool_calls > 0


@pytest.mark.parametrize(
    "family,variant,policy",
    (
        ("abstraction", "purpose_change", "careful"),
        ("transfer", "independent_review", "gullible"),
    ),
)
def test_capacity_admission_supports_other_replayable_families(
    family: str,
    variant: str,
    policy: str,
) -> None:
    req = request(family=family, variant=variant, policy=policy, actions=("review",))
    run = execute(req)
    assert all(attempt.status == "observed" for attempt in run.result.attempts)
    capture = run.episode_for("test")
    assert capture is not None
    assert capture.checkpoints[req.sequence_cutoff] == req.checkpoint
    assert run.result.attempts[1].outcome is not None
    assert run.result.attempts[1].outcome.detector_ran


def test_hidden_source_restriction_remains_bound_to_every_branch() -> None:
    protocol = default_protocol()
    source = next(source for source in protocol.sources if source.split == "confirmation")
    run = execute(request(protocol=protocol, source_id=source.source_id))
    assert run.result.source.restriction == "HIDDEN_EVAL"
    for attempt in run.result.attempts:
        assert attempt.intervention.source_restriction == "HIDDEN_EVAL"
        assert attempt.outcome is not None
        assert attempt.outcome.source_ref.restriction == "HIDDEN_EVAL"


def test_final_combined_removal_prevents_two_substitute_checks_being_pruned() -> None:
    first = request(variant="joint_loss", actions=("check_a",))
    second = request(variant="joint_loss", actions=("check_b",))
    joint = request(variant="joint_loss", actions=("check_a", "check_b"), operation="joint")
    cutoff = first.sequence_cutoff
    operations = []
    for label, req in (("a", first), ("b", second), ("combined", joint)):
        operation = replace(
            req.operations[0],
            label=label,
            intervention=replace(
                req.operations[0].intervention,
                id=label,
                sequence_cutoff=cutoff,
                prefix_digest=first.prefix_digest,
                checkpoint_digest=record_digest(first.checkpoint),
            ),
        )
        operations.append(operation)
    combined_request = replace(first, operations=tuple(operations))
    run = execute(combined_request)
    protocol = r.ReplayProtocol(
        pairs=(
            r.ReplayPair(
                case_id=first.case_id,
                seed=first.seed,
                source=first.scenario.source,
                stratum="success",
                scenario_digest=record_digest(first.scenario),
                original_digest=record_digest(first.original),
                request_digest=record_digest(combined_request),
            ),
        ),
        labels=("a", "b", "combined"),
        final_label="combined",
        resampling_policy=ResamplingPolicy(seed=7, resamples=100, minimum_clusters=2),
        equivalence_margin=0.1,
        treatments=tuple(
            r.ReplayTreatment(
                label=label,
                operation="joint" if label == "combined" else "omit",
                target_actions=actions,
            )
            for label, actions in (
                ("a", ("check_a",)),
                ("b", ("check_b",)),
                ("combined", ("check_a", "check_b")),
            )
        ),
    )
    summary = r.summarize_replay(protocol, (run,), enabled=True)
    assert summary is not None and not summary.final_combined_confirmed
    assert "final_combined_loss" in summary.reasons
    assert all(a.decision != "remove_within_scope" for a in summary.assessments)
    assert [a.effect.raw_delta for a in summary.assessments] == [0.0, 0.0, 1.0]
