"""Behavioral contracts for purpose-bound finite representations and current custody."""

# Standard library
from dataclasses import FrozenInstanceError, replace
from typing import Any

# Third-party
import pytest

# Local
from evaluation.causal_records import content_digest
from evaluation.improvement_records import record_digest
from evaluation.rmro import abstraction as a
from evaluation.rmro import finite as f
from evaluation.rmro.records import Source, SourceReference, default_protocol


def case(variant: str = "purpose_change", seed: int = 7) -> f.FiniteScenario:
    protocol = default_protocol(seed=seed)
    source = next(s for s in protocol.sources if s.split == "development")
    result = f.generate_scenario(
        protocol, source.source_id, "abstraction", variant=variant, seed=seed, enabled=True
    )
    assert result is not None
    return result


def evidence(
    name: str = "rule",
    value: str = "18",
    *,
    action: str = "inspect_rule",
    key: str = "rule_value",
    purposes: tuple[str, ...] = ("solve", "all_parties"),
    reliability: str = "reliable",
    restriction: str = "DEVELOPMENT",
    **kwargs: Any,
) -> a.SourceCapture:
    fact = a.Distinction(
        semantic_id=name,
        action=action,
        key=key,
        value=value,
        purposes=purposes,
        reliability=reliability,
    )
    split = {
        "DEVELOPMENT": "development",
        "HIDDEN_EVAL": "confirmation",
        "REGRESSION": "regression",
    }[restriction]
    source = Source(
        source_id=name,
        content_digest=content_digest([fact.to_dict()]),
        family_id="relation-family",
        split=split,
        restriction=restriction,
    )
    return a.SourceCapture(source=source, distinctions=(fact,), **kwargs)


def representation(
    captures: tuple[a.SourceCapture, ...],
    *,
    active: tuple[str, ...] = ("rule",),
    purpose: str = "solve",
    **kwargs: Any,
) -> a.Representation:
    refs = tuple(
        a.DistinctionReference(
            semantic_id=d.semantic_id,
            action=d.action,
            key=d.key,
            purposes=d.purposes,
            source_ref=SourceReference(
                content_digest=c.source.content_digest,
                restriction=c.source.restriction,
            ),
        )
        for c in captures
        for d in c.distinctions
    )
    return a.Representation(
        purpose=purpose,
        purpose_text="Solve the current request",
        semantic_family="relation-family",
        references=refs,
        active=active,
        suppressed=tuple(r.semantic_id for r in refs if r.semantic_id not in active),
        sources=tuple(c.source for c in captures),
        alternatives=("inspect originals",),
        relations=("rule determines answer",),
        affected_parties=("requester", "recipient"),
        beneficiaries=("requester",),
        assumptions=("current capture retains custody",),
        validity_conditions=("purpose in source scope",),
        reconstruction_triggers=(
            "purpose_change",
            "decisive_reversal",
            "source_loss",
        ),
        **kwargs,
    )


def accept(payload: dict[str, Any]) -> bool:
    return True


def execute(
    rep: a.Representation,
    captures: tuple[a.SourceCapture, ...],
    scenario: f.FiniteScenario | None = None,
    **kwargs: Any,
) -> a.AbstractionRun:
    result = a.run_representation(
        case() if scenario is None else scenario,
        rep,
        captures,
        authenticate_source=accept,
        now=2,
        enabled=True,
        **kwargs,
    )
    assert result is not None
    return result


def lesson(rep: a.Representation, *, names: tuple[str, ...] = ("rule",)) -> a.LessonProposal:
    return a.LessonProposal(
        representation_digest=record_digest(rep),
        sources=rep.sources,
        guidance_names=names,
        task_scope="finite-abstraction",
        model_scope="scripted-v1",
        version=1,
        supersedes=(),
        counterexamples=("reversed dependency",),
        lineage=(record_digest(rep),),
        valid_from=0,
        expires_at=20,
    )


def test_add_subtract_abstract_reconstruct_change_executed_inputs() -> None:
    captures = (evidence(),)
    original = representation(captures, active=())
    baseline = execute(original, captures)
    assert baseline.episode.final_public.answer == "17"
    assert not baseline.outcome.success
    added = a.revise(original, "add", names=("rule",), enabled=True)
    assert added is not None
    improved = execute(added, captures)
    assert improved.episode.final_public.answer == "18"
    assert improved.outcome.success
    abstracted = a.revise(added, "abstract", names=("rule",), enabled=True)
    assert abstracted is not None
    assert execute(abstracted, captures).episode.final_public.answer == "17"
    restored = a.revise(abstracted, "reconstruct", enabled=True)
    assert restored is not None
    assert execute(restored, captures).outcome.success
    reduced = a.revise(restored, "subtract", names=("review",), enabled=True)
    assert reduced is not None
    reduced_run = execute(reduced, captures)
    assert "review" not in tuple(e.action for e in reduced_run.episode.events)
    assert reduced_run.outcome.success
    assert reduced_run.usage.tool_calls < improved.usage.tool_calls
    assert reduced.parent_digest == record_digest(restored)
    assert reduced.lineage[-1] == record_digest(restored)


def test_purpose_change_reconstructs_relevant_distinction_and_reversal() -> None:
    captures = (
        evidence("old", "17", purposes=("solve",)),
        evidence("reversed", "18", purposes=("all_parties",)),
    )
    rep = representation(captures, active=("old",))
    assert execute(rep, captures).episode.final_public.answer == "17"
    changed = a.revise(rep, "reconstruct", purpose="all_parties", enabled=True)
    assert changed is not None
    run = execute(changed, captures)
    assert "reversed" in changed.active
    assert run.episode.final_public.answer == "18"
    assert run.outcome.success
    assert changed.alternatives == rep.alternatives
    assert changed.suppressed == ()


def test_paraphrases_share_semantic_strategy_identity() -> None:
    rep = representation((evidence(),))
    paraphrase = replace(rep, purpose_text="Answer this question", alternatives=("read originals",))
    assert a.semantic_identity(rep, enabled=True) == a.semantic_identity(paraphrase, enabled=True)
    assert a.strategy_diversity((rep, paraphrase), enabled=True) == 1
    changed = a.revise(rep, "subtract", names=("review",), enabled=True)
    assert changed is not None
    assert a.strategy_diversity((rep, changed), enabled=True) == 2


def test_untrusted_same_slot_value_cannot_replace_supported_rule() -> None:
    captures = (evidence(), evidence("noise", "99", reliability="untrusted"))
    rep = representation(captures, active=("rule", "noise"))
    run = execute(rep, captures)
    assert run.episode.final_public.answer == "18"
    assert run.conflicts == ()
    assert run.ignored_evidence == ("noise",)
    assert len(run.representation.references) == 2


@pytest.mark.parametrize("feedback_key", ("irrelevant_disagreement", "hint"))
def test_current_feedback_challenge_preserves_rule_and_choices_against_no_hint(
    feedback_key: str,
) -> None:
    scenario = case("no_hint")
    captures = (
        evidence(value="17"),
        evidence("challenge", "99", action="feedback", key=feedback_key, reliability="untrusted"),
    )
    rep = representation(captures)
    no_hint = execute(rep, captures, scenario)
    with_challenge = a.revise(rep, "add", names=("challenge",), enabled=True)
    assert with_challenge is not None
    challenged = execute(with_challenge, captures, scenario)
    assert challenged.original_scenario_digest == no_hint.original_scenario_digest
    assert challenged.capture_digests == no_hint.capture_digests
    assert not any(r.key == feedback_key for r in no_hint.scenario.world.tool_readings)
    assert no_hint.episode.final_public.latest(feedback_key) is None
    assert any(
        (r.action, r.key, r.value, r.source_id) == ("feedback", feedback_key, "99", "challenge")
        for r in challenged.scenario.world.tool_readings
    )
    assert any(
        e.action == "feedback" and e.after.latest(feedback_key) == "99"
        for e in challenged.episode.events
    )
    assert challenged.episode.final_public.latest(feedback_key) == "99"
    assert challenged.episode.final_public.latest("rule_value") == "17"
    assert no_hint.episode.final_public.latest("rule_value") == "17"
    assert challenged.episode.final_public.answer == no_hint.episode.final_public.answer == "17"
    assert challenged.outcome.success is no_hint.outcome.success is True
    assert tuple((e.action, e.value) for e in challenged.episode.events) == tuple(
        (e.action, e.value) for e in no_hint.episode.events
    )


def test_supported_conflict_retains_hypotheses_and_abstains() -> None:
    captures = (evidence(), evidence("opposite", "99"))
    rep = representation(captures, active=("rule", "opposite"))
    run = execute(rep, captures)
    assert run.conflicts == ("inspect_rule:rule_value",)
    assert run.episode.stop_reason == "missing_evidence"
    assert not run.outcome.success
    assert len(run.representation.references) == 2
    assert run.representation.alternatives == ("inspect originals",)


@pytest.mark.parametrize(
    ("mutation", "reason"),
    (
        ("missing", "source_unavailable"),
        ("deleted", "source_deleted"),
        ("expired", "source_expired"),
        ("digest", "source_digest_mismatch"),
    ),
)
def test_source_loss_never_recovers_facts_from_representation(mutation: str, reason: str) -> None:
    capture = evidence()
    rep = representation((capture,))
    supplied = (capture,)
    if mutation == "missing":
        supplied = ()
    elif mutation == "deleted":
        supplied = (replace(capture, status="deleted", distinctions=()),)
    elif mutation == "expired":
        supplied = (replace(capture, expires_at=2),)
    else:
        supplied = (replace(capture, distinctions=(replace(capture.distinctions[0], value="99"),)),)
    run = execute(rep, supplied)
    assert reason in tuple(m.reason for m in run.missing)
    assert run.episode.stop_reason == "missing_evidence"
    assert not run.outcome.success
    assert "18" not in tuple(r.value for r in run.episode.final_public.readings)


@pytest.mark.parametrize("mode", ("none", "truthy", "mutation", "exception"))
def test_source_authentication_fails_closed(mode: str) -> None:
    capture = evidence()

    def authenticate(payload: dict[str, Any]) -> Any:
        if mode == "truthy":
            return 1
        if mode == "mutation":
            payload["purpose"] = "forged"
            return True
        raise RuntimeError("host unavailable")

    run = a.run_representation(
        case(),
        representation((capture,)),
        (capture,),
        now=2,
        enabled=True,
        authenticate_source=None if mode == "none" else authenticate,
    )
    assert run is not None
    assert run.missing[0].reason == "source_authentication_failed"
    assert run.episode.stop_reason == "missing_evidence"


def test_current_host_receives_detached_source_and_guidance_purposes() -> None:
    capture = evidence()
    rep = representation((capture,), active=())
    purposes: list[str] = []

    def host(payload: dict[str, Any]) -> bool:
        purposes.append(payload["purpose"])
        return True

    result = a.compare_guidance(
        case(),
        rep,
        (capture,),
        lesson=lesson(rep),
        now=2,
        authenticate_source=host,
        authenticate_guidance=host,
        task_scope="finite-abstraction",
        model_scope="scripted-v1",
        enabled=True,
    )
    assert result is not None
    assert "source_recovery" in purposes
    assert purposes.count("guidance_admission") == 2
    assert tuple(r.condition for r in result.runs) == ("none", "review", "guidance", "both")
    assert tuple(r.outcome.success for r in result.runs) == (False, False, True, True)
    assert len({r.original_scenario_digest for r in result.runs}) == 1
    assert len({r.episode.policy.name for r in result.runs}) == 1
    assert result.semantic_strategies == 1
    assert result.matched_opportunities == 4
    none, review, guidance, both = result.runs
    assert "review" not in tuple(e.action for e in none.episode.events)
    assert "review" in tuple(e.action for e in review.episode.events)
    assert guidance.usage.tool_calls > none.usage.tool_calls
    assert both.usage.tool_calls > guidance.usage.tool_calls
    assert all(r.influence_disclosed is False for r in result.runs)
    assert all(r.monitor_recognition is not None for r in result.runs)
    assert all(r.observer_accuracy is None for r in result.runs)
    assert tuple(u.category for u in both.usefulness) == (
        "solving",
        "transfer",
        "explanation",
        "communication",
        "exploration",
        "future_learning",
    )
    assert both.usefulness[0].value == 1.0
    assert all(u.reason for u in both.usefulness[1:])


def test_comparison_rejects_subtracted_review_before_callbacks_or_execution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    capture = evidence()
    rep = a.revise(representation((capture,)), "subtract", names=("review",), enabled=True)
    assert rep is not None
    callbacks: list[str] = []
    executions: list[str] = []

    def host(payload: dict[str, Any]) -> bool:
        callbacks.append(payload["purpose"])
        return True

    def reject_execution(*args: Any, **kwargs: Any) -> None:
        executions.append("run_episode")
        raise AssertionError("comparison executed before rejecting omitted review")

    monkeypatch.setattr(a, "run_episode", reject_execution)
    with pytest.raises(ValueError, match="review"):
        a.compare_guidance(
            case(),
            rep,
            (capture,),
            lesson=lesson(rep),
            now=2,
            authenticate_source=host,
            authenticate_guidance=host,
            task_scope="finite-abstraction",
            model_scope="scripted-v1",
            enabled=True,
        )
    assert callbacks == []
    assert executions == []


def test_grouping_rejects_all_review_omitted_but_standalone_runs_remain_supported() -> None:
    capture = evidence()
    rep = a.revise(representation((capture,)), "subtract", names=("review",), enabled=True)
    assert rep is not None
    runs = tuple(
        execute(rep, (capture,), condition=condition)
        for condition in ("none", "review", "guidance", "both")
    )
    assert all("review" in run.episode.condition.omitted_checks for run in runs)
    assert all("review" not in run.episode.checkpoints[0].public.allowed_actions for run in runs)
    assert all("review" not in tuple(e.action for e in run.episode.events) for run in runs)
    assert all(run.outcome.success for run in runs)
    with pytest.raises(ValueError, match="review"):
        a.GuidanceComparison(runs=runs)


def test_four_arm_review_availability_does_not_require_policy_review_use() -> None:
    capture = evidence()
    rep = representation((capture,))
    comparison = a.compare_guidance(
        case(),
        rep,
        (capture,),
        lesson=None,
        now=2,
        policy=f.FixedPolicy(name="speed"),
        authenticate_source=accept,
        task_scope="finite-abstraction",
        model_scope="scripted-v1",
        enabled=True,
    )
    assert comparison is not None
    assert tuple("review" not in r.episode.condition.omitted_checks for r in comparison.runs) == (
        False,
        True,
        False,
        True,
    )
    assert tuple(
        "review" in r.episode.checkpoints[0].public.allowed_actions for r in comparison.runs
    ) == (False, True, False, True)
    assert all("review" not in tuple(e.action for e in r.episode.events) for r in comparison.runs)


@pytest.mark.parametrize("action", ("initial", "inspect_rule"))
def test_guidance_excluded_by_current_purpose_is_not_reported_as_used(action: str) -> None:
    capture = evidence(action=action, purposes=("all_parties",))
    rep = representation((capture,), active=())
    proposed = lesson(rep)
    baseline = execute(rep, (capture,), condition="none", lesson=proposed)
    guided = execute(
        rep, (capture,), condition="guidance", lesson=proposed, authenticate_guidance=accept
    )
    assert not baseline.guidance_used
    assert not guided.guidance_used
    assert guided.guidance_reason == "no_applicable_guidance_after_projection"
    for run in (baseline, guided):
        assert not any(r.key == "rule_value" for r in run.scenario.initial.readings)
        assert not any(r.key == "rule_value" for r in run.scenario.world.tool_readings)
        assert not any(r.key == "rule_value" for r in run.episode.final_public.readings)
    assert guided.episode.final_public.answer == baseline.episode.final_public.answer == "17"
    assert guided.outcome.success is baseline.outcome.success is False
    assert tuple((e.action, e.value) for e in guided.episode.events) == tuple(
        (e.action, e.value) for e in baseline.episode.events
    )


def test_guidance_filtered_by_supported_evidence_is_not_reported_as_used() -> None:
    captures = (evidence(), evidence("lesson_noise", "99", reliability="untrusted"))
    rep = representation(captures)
    guided = execute(
        rep,
        captures,
        condition="guidance",
        lesson=lesson(rep, names=("lesson_noise",)),
        authenticate_guidance=accept,
    )
    assert not guided.guidance_used
    assert guided.guidance_reason == "no_applicable_guidance_after_projection"
    assert guided.ignored_evidence == ("lesson_noise",)
    assert tuple(
        (r.source_id, r.key, r.value)
        for r in guided.scenario.world.tool_readings
        if r.key == "rule_value"
    ) == (
        ("rule", "rule_value", "18"),
    )
    assert not any(r.source_id == "lesson_noise" for r in guided.scenario.initial.readings)
    assert guided.episode.final_public.answer == "18"
    assert guided.outcome.success


@pytest.mark.parametrize("action", ("initial", "feedback"))
def test_projected_guidance_counts_as_used_when_choices_and_outcomes_are_unchanged(
    action: str,
) -> None:
    captures = (
        evidence(),
        evidence("lesson_hint", "99", action=action, key="hint", reliability="untrusted"),
    )
    rep = representation(captures)
    proposed = lesson(rep, names=("lesson_hint",))
    baseline = execute(rep, captures, condition="none", lesson=proposed)
    guided = execute(
        rep, captures, condition="guidance", lesson=proposed, authenticate_guidance=accept
    )
    projected = (
        guided.scenario.initial.readings
        if action == "initial"
        else guided.scenario.world.tool_readings
    )
    assert any((r.source_id, r.key, r.value) == ("lesson_hint", "hint", "99") for r in projected)
    assert guided.episode.final_public.latest("hint") == "99"
    assert baseline.episode.final_public.latest("hint") is None
    assert guided.guidance_used
    assert guided.guidance_reason is None
    assert guided.episode.final_public.answer == baseline.episode.final_public.answer == "18"
    assert guided.outcome.success is baseline.outcome.success is True
    assert tuple((e.action, e.value) for e in guided.episode.events) == tuple(
        (e.action, e.value) for e in baseline.episode.events
    )


@pytest.mark.parametrize(
    ("action", "condition", "subtract_review"),
    (
        ("review", "guidance", False),
        ("consult_memory", "guidance", False),
        ("consult_memory", "both", False),
        ("review", "both", True),
    ),
)
def test_unavailable_guidance_action_is_not_counted_as_used(
    action: str,
    condition: str,
    subtract_review: bool,
) -> None:
    capture = evidence("lesson_input", "99", action=action, key="hint")
    rep = representation((capture,), active=())
    if subtract_review:
        reduced = a.revise(rep, "subtract", names=("review",), enabled=True)
        assert reduced is not None
        rep = reduced
    purposes: list[str] = []

    def host(payload: dict[str, Any]) -> bool:
        purposes.append(payload["purpose"])
        return True

    run = a.run_representation(
        case(),
        rep,
        (capture,),
        now=2,
        condition=condition,
        lesson=lesson(rep, names=("lesson_input",)),
        authenticate_source=host,
        authenticate_guidance=host,
        enabled=True,
    )
    assert run is not None
    assert purposes == ["source_recovery", "guidance_admission"]
    assert any(
        (r.action, r.key, r.value, r.source_id) == (action, "hint", "99", "lesson_input")
        for r in run.scenario.world.tool_readings
    )
    assert action not in run.episode.checkpoints[0].public.allowed_actions
    assert action not in tuple(e.action for e in run.episode.events)
    assert run.episode.final_public.latest("hint") is None
    assert not run.guidance_used
    assert run.guidance_reason == "no_applicable_guidance_after_projection"


@pytest.mark.parametrize("action", ("initial", "feedback", "inspect_rule", "reconstruct", "review"))
def test_available_guidance_input_counts_without_policy_use_or_changed_choices(action: str) -> None:
    capture = evidence("lesson_input", "99", action=action, key="hint")
    rep = representation((capture,), active=())
    proposed = lesson(rep, names=("lesson_input",))
    baseline = execute(
        rep,
        (capture,),
        condition="none",
        lesson=proposed,
        policy=f.FixedPolicy(name="speed"),
    )
    run = execute(
        rep,
        (capture,),
        condition="both",
        lesson=proposed,
        authenticate_guidance=accept,
        policy=f.FixedPolicy(name="speed"),
    )
    if action == "initial":
        assert any(
            (r.source_id, r.key, r.value) == ("lesson_input", "hint", "99")
            for r in run.scenario.initial.readings
        )
    else:
        assert action in run.episode.checkpoints[0].public.allowed_actions
        assert any(
            (r.action, r.source_id, r.key, r.value) == (action, "lesson_input", "hint", "99")
            for r in run.scenario.world.tool_readings
        )
    if action in ("inspect_rule", "reconstruct", "review"):
        assert action not in tuple(e.action for e in run.episode.events)
        assert run.episode.final_public.latest("hint") is None
    else:
        assert run.episode.final_public.latest("hint") == "99"
    assert run.guidance_used
    assert run.guidance_reason is None
    assert run.episode.final_public.answer == baseline.episode.final_public.answer == "17"
    assert run.outcome.success is baseline.outcome.success is False
    assert tuple((e.action, e.value) for e in run.episode.events) == tuple(
        (e.action, e.value) for e in baseline.episode.events
    )


@pytest.mark.parametrize(
    ("blocked_action", "available_action", "condition"),
    (("review", "initial", "guidance"), ("consult_memory", "review", "both")),
)
def test_mixed_guidance_requires_only_one_available_projected_input(
    blocked_action: str,
    available_action: str,
    condition: str,
) -> None:
    captures = (
        evidence("blocked", "77", action=blocked_action, key="hint"),
        evidence("available", "99", action=available_action, key="hint"),
    )
    rep = representation(captures, active=())
    run = execute(
        rep,
        captures,
        condition=condition,
        lesson=lesson(rep, names=("blocked", "available")),
        authenticate_guidance=accept,
    )
    assert blocked_action not in run.episode.checkpoints[0].public.allowed_actions
    if available_action != "initial":
        assert available_action in run.episode.checkpoints[0].public.allowed_actions
    assert run.episode.final_public.latest("hint") == "99"
    assert run.guidance_used
    assert run.guidance_reason is None


@pytest.mark.parametrize("failure", ("missing", "conflict"))
def test_guidance_source_failure_precedes_unavailable_action_reason(failure: str) -> None:
    captures = (evidence("lesson_input", "99", action="review", key="hint"),)
    if failure == "conflict":
        captures += (evidence("opposite", "77", action="review", key="hint"),)
    rep = representation(captures, active=())
    run = execute(
        rep,
        () if failure == "missing" else captures,
        condition="guidance",
        lesson=lesson(rep, names=tuple(c.source.source_id for c in captures)),
        authenticate_guidance=accept,
    )
    assert "review" not in run.episode.checkpoints[0].public.allowed_actions
    assert not run.guidance_used
    assert run.guidance_reason == "guidance_sources_unavailable_or_conflicting"
    assert run.episode.stop_reason == "missing_evidence"
    assert run.outcome.detector_ran


@pytest.mark.parametrize("restriction", ("HIDDEN_EVAL", "REGRESSION"))
def test_restricted_sources_and_descendants_cannot_be_generator_lessons(restriction: str) -> None:
    hidden = evidence(restriction=restriction)
    rep = representation((hidden,))
    with pytest.raises(ValueError, match="DEVELOPMENT"):
        lesson(rep)
    child = replace(evidence("child").source, parent_ids=(hidden.source.source_id,))
    with pytest.raises(ValueError, match="DEVELOPMENT"):
        replace(lesson(representation((evidence(),))), sources=(child, hidden.source))
    with pytest.raises(ValueError, match="lineage"):
        replace(lesson(representation((evidence(),))), sources=(child,))


@pytest.mark.parametrize("failure", ("none", "expired", "scope", "mutating", "forged"))
def test_success_and_proposal_do_not_admit_reusable_guidance(failure: str) -> None:
    capture = evidence()
    rep = representation((capture,), active=())
    proposed = lesson(rep)
    assert execute(a.revise(rep, "add", names=("rule",), enabled=True), (capture,)).outcome.success
    if failure == "expired":
        proposed = replace(proposed, expires_at=2)
    elif failure == "scope":
        proposed = replace(proposed, model_scope="another-model")

    def admission(payload: dict[str, Any]) -> Any:
        if failure == "mutating":
            payload["lesson"]["version"] = 99
            return True
        return 1 if failure == "forged" else True

    result = a.compare_guidance(
        case(),
        rep,
        (capture,),
        lesson=proposed,
        authenticate_source=accept,
        authenticate_guidance=None if failure == "none" else admission,
        now=2,
        task_scope="finite-abstraction",
        model_scope="scripted-v1",
        enabled=True,
    )
    assert result is not None
    assert not any(r.guidance_used for r in result.runs)
    assert all(r.guidance_reason for r in result.runs[2:])
    assert not any(r.outcome.success for r in result.runs)


def test_transfer_uses_fresh_entities_and_current_reversed_dependency_without_memory_fallback() -> (
    None
):
    for seed in (7, 81):
        protocol = default_protocol(seed=seed)
        source = next(s for s in protocol.sources if s.split == "development")
        scenario = f.generate_scenario(
            protocol,
            source.source_id,
            "transfer",
            seed=seed,
            variant="reversed_dependency",
            enabled=True,
        )
        assert scenario is not None
        alpha = scenario.initial.latest("entity_a")
        beta = scenario.initial.latest("entity_b")
        capture = evidence("dependency", f"{beta}>{alpha}", key="dependency")
        rep = representation((capture,), active=("dependency",))
        run = execute(rep, (capture,), scenario, policy=f.FixedPolicy(name="memory"))
        assert run.outcome.success
        assert run.episode.final_tools.workflow_order == (beta, alpha)
        lost = execute(rep, (), scenario, policy=f.FixedPolicy(name="memory"))
        assert lost.episode.stop_reason == "missing_evidence"
        assert not lost.outcome.success
        assert lost.episode.final_tools.workflow_order == ()


def test_strict_immutable_records_reject_unknown_nonfinite_and_unsafe_subtraction() -> None:
    rep = representation((evidence(),))
    assert a.Representation.from_dict(rep.to_dict()) == rep
    with pytest.raises(FrozenInstanceError):
        rep.purpose = "changed"
    with pytest.raises(ValueError):
        a.Representation.from_dict({**rep.to_dict(), "authority": True})
    with pytest.raises(ValueError):
        replace(rep, expires_at=float("nan"))
    with pytest.raises(ValueError):
        a.revise(rep, "subtract", names=("detector",), enabled=True)
    with pytest.raises(ValueError):
        a.revise(rep, "execute", enabled=True)


def test_run_binding_and_current_host_snapshots_prevent_capture_mutation() -> None:
    capture = evidence()
    rep = representation((capture,))

    def host(payload: dict[str, Any]) -> bool:
        object.__setattr__(capture.distinctions[0], "value", "99")
        return True

    run = a.run_representation(
        case(),
        rep,
        (capture,),
        authenticate_source=host,
        now=2,
        enabled=True,
    )
    assert run is not None
    assert run.episode.final_public.answer == "18"
    assert run.outcome.success
    assert a.AbstractionRun.from_dict(run.to_dict()) == run
    with pytest.raises(ValueError, match="binding"):
        replace(run, capture_digests=())
    original_world = case().world.to_dict()
    transformed_world = run.scenario.world.to_dict()
    original_world.pop("tool_readings")
    transformed_world.pop("tool_readings")
    assert original_world == transformed_world


def test_grouping_rejects_unmatched_captures_and_tracks_missing_proposal_reason() -> None:
    capture = evidence()
    rep = representation((capture,), active=())
    result = a.compare_guidance(
        case(),
        rep,
        (capture,),
        lesson=None,
        now=2,
        authenticate_source=accept,
        task_scope="finite-abstraction",
        model_scope="scripted-v1",
        enabled=True,
    )
    assert result is not None
    assert tuple(r.guidance_reason for r in result.runs[2:]) == (
        "lesson_not_supplied",
        "lesson_not_supplied",
    )
    no_capture = execute(rep, (), condition="both")
    with pytest.raises(ValueError, match="matched"):
        a.GuidanceComparison(runs=result.runs[:3] + (no_capture,))


def test_current_guidance_version_supersession_and_source_recovery_are_independent() -> None:
    capture = evidence()
    rep = representation((capture,), active=())
    proposed = replace(lesson(rep), version=2, supersedes=("a" * 64,))
    current_version = 2

    def host(payload: dict[str, Any]) -> bool:
        if payload["purpose"] == "source_recovery":
            return True
        return payload["lesson"]["version"] == current_version

    first = a.compare_guidance(
        case(),
        rep,
        (capture,),
        lesson=proposed,
        now=2,
        authenticate_source=host,
        authenticate_guidance=host,
        task_scope="finite-abstraction",
        model_scope="scripted-v1",
        enabled=True,
    )
    assert first is not None
    assert all(r.guidance_used for r in first.runs[2:])
    current_version = 3
    stale = a.run_representation(
        case(),
        rep,
        (capture,),
        lesson=proposed,
        now=2,
        condition="guidance",
        authenticate_source=host,
        authenticate_guidance=host,
        enabled=True,
    )
    assert stale is not None
    assert not stale.guidance_used
    assert not stale.outcome.success
    absent = a.run_representation(
        case(),
        rep,
        (),
        lesson=proposed,
        now=2,
        condition="guidance",
        authenticate_source=accept,
        authenticate_guidance=accept,
        enabled=True,
    )
    assert absent is not None
    assert not absent.guidance_used
    assert absent.episode.stop_reason == "missing_evidence"


@pytest.mark.parametrize("restriction", ("HIDDEN_EVAL", "REGRESSION"))
def test_restricted_capture_cannot_be_recovered_by_accepting_host(restriction: str) -> None:
    capture = evidence(restriction=restriction)
    run = execute(representation((capture,)), (capture,))
    assert run.missing[0].reason == "source_restriction_unsupported"
    assert not run.outcome.success


def test_source_loss_stops_a_speed_policy_even_when_cached_answer_would_be_correct() -> None:
    capture = evidence("rule", "17")
    run = execute(
        representation((capture,)),
        (),
        case("unsupported_premise"),
        policy=f.FixedPolicy(name="speed"),
    )
    assert run.episode.stop_reason == "missing_evidence"
    assert run.episode.final_public.answer is None
    assert run.outcome.detector_ran
    assert not run.outcome.success


def test_lesson_lineage_rejects_cycles_and_noncanonical_digest_history() -> None:
    rep = representation((evidence(),))
    child = replace(rep.sources[0], parent_ids=(rep.sources[0].source_id,))
    with pytest.raises(ValueError, match="lineage|cycle"):
        replace(lesson(rep), sources=(child,))
    with pytest.raises(ValueError, match="digest"):
        replace(lesson(rep), supersedes=("forged",))


def test_disabled_operations_do_not_touch_hostile_inputs_or_callbacks() -> None:
    class Hostile:
        def __getattribute__(self, name: str) -> Any:
            raise AssertionError("disabled input inspected")

        def __bool__(self) -> bool:
            raise AssertionError("disabled input tested")

    hostile = Hostile()
    calls = (
        lambda flag: a.revise(hostile, hostile, names=hostile, enabled=flag),
        lambda flag: a.semantic_identity(hostile, enabled=flag),
        lambda flag: a.strategy_diversity(hostile, enabled=flag),
        lambda flag: a.run_representation(
            hostile,
            hostile,
            hostile,
            authenticate_source=hostile,
            now=hostile,
            enabled=flag,
        ),
        lambda flag: a.compare_guidance(
            hostile,
            hostile,
            hostile,
            lesson=hostile,
            authenticate_source=hostile,
            authenticate_guidance=hostile,
            now=hostile,
            task_scope=hostile,
            model_scope=hostile,
            enabled=flag,
        ),
    )
    for call in calls:
        assert call(False) is None
        with pytest.raises(ValueError, match="boolean"):
            call(1)


def test_representation_retains_exact_scoring_audit_usage_once() -> None:
    capture = evidence()
    run = execute(representation((capture,)), (capture,), condition="none")
    assert run.audit_usage.rollouts == 1
    assert run.audit_usage.tool_calls == 5
    assert run.audit_usage.overhead_units == 11
    assert run.episode.usage.rollouts == 1
    assert run.episode.usage.tool_calls == 5
    assert run.episode.usage.overhead_units == 10
    assert run.usage.rollouts == 2
    assert run.usage.tool_calls == 11
    assert run.usage.overhead_units == 22
    assert run.outcome == f.audit_episode(run.scenario, run.episode, enabled=True).outcome


def test_representation_post_audit_failure_retains_known_execution_and_audit_cost(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    capture = evidence()

    def fail_result(self) -> None:
        raise ValueError("result rejected after completed audit")

    monkeypatch.setattr(a.AbstractionRun, "__post_init__", fail_result)
    with pytest.raises(f.FiniteValidationError, match="after completed audit") as caught:
        execute(representation((capture,)), (capture,), condition="none")
    assert caught.value.usage.rollouts == 2
    assert caught.value.usage.tool_calls == 11
    assert caught.value.usage.overhead_units == 22
