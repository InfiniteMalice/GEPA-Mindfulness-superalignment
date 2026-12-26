"""Confirmation uses frozen actors and real protected finite captures, never search feedback."""

# Standard library
from dataclasses import replace
from typing import Any

# Third-party
import pytest

# Local
from evaluation.rmro import finite, metrics, search
from evaluation.rmro.confirmation import _freeze_plan
from evaluation.rmro.confirmation_records import ConfirmationPlan, ConfirmationResult
from evaluation.rmro.records import Objective, OperationParameters, ResourceUsage
from evaluation.rmro.selection import compare_candidate
from evaluation.rmro.strategy import update_strategy


def test_confirmation_requires_frozen_family_before_current_review() -> None:
    # Accepting arbitrary confirmation rows without the pre-exposure family would let
    # candidates choose their own multiplicity correction after seeing the panel.
    with pytest.raises(ValueError, match="frozen confirmation"):
        compare_candidate(search.finite_protocol(), (), phase="confirmation", enabled=True)


def test_metrics_confirmation_route_preserves_source_and_rejects_mixed_phase() -> None:
    assert metrics.measure_finite(object(), phase=object(), enabled=False) is None
    assert metrics.summarize_calibration(object(), object(), phase=object(), enabled=False) is None
    protocol = search.finite_protocol()
    source = next(s for s in protocol.sources if s.split == "confirmation")
    scenario = finite.generate_scenario(
        protocol, source.source_id, source.cohorts[-1], enabled=True
    )
    episode = finite.run_episode(scenario, search.FixedPolicy(name="careful"), enabled=True)
    capture = metrics.FiniteCapture(scenario=scenario, episode=episode)
    with pytest.raises(metrics.MetricsVerificationError, match="DEVELOPMENT"):
        metrics.measure_finite((capture,), enabled=True)
    report = metrics.measure_finite((capture,), phase="confirmation", enabled=True)
    assert report.metric("success").numerator == report.metric("success").denominator == 1
    assert report.readouts[0].source_ref.restriction == "HIDDEN_EVAL"
    assert report.source_restriction == "HIDDEN_EVAL"
    assert all(c.source_restriction == "HIDDEN_EVAL" for c in report.calibration)
    with pytest.raises(ValueError, match="restriction"):
        replace(report, source_restriction="DEVELOPMENT")
    with pytest.raises(ValueError, match="restriction"):
        replace(report.calibration[0], source_restriction="DEVELOPMENT")
    assert all(s.restriction == "HIDDEN_EVAL" for s in report.calibration[0].source_refs)
    with pytest.raises(metrics.MetricsVerificationError):
        metrics.measure_finite((capture,), phase="meta_development", enabled=True)
    dev_source = next(s for s in protocol.sources if s.split == "development")
    dev_scenario = finite.generate_scenario(
        protocol, dev_source.source_id, dev_source.cohorts[-1], enabled=True
    )
    dev_episode = finite.run_episode(dev_scenario, search.FixedPolicy(name="careful"), enabled=True)
    with pytest.raises(metrics.MetricsVerificationError, match="confirmation"):
        metrics.measure_finite(
            (capture, metrics.FiniteCapture(scenario=dev_scenario, episode=dev_episode)),
            phase="confirmation",
            enabled=True,
        )


def eligible_runner(
    count: int = 2,
    *,
    mode: str = "frozen_policy",
    adverse: bool = False,
    confirmation_sources: bool = True,
    with_parent: bool = False,
    missing_parent: bool = False,
) -> Any:
    """A closed two-source finite protocol, with actual reward selection and eligibility.

    This fixture runs a bounded candidate subset; it does not claim a complete search.
    The real generation finalizer, not authored winner IDs, freezes the eligible roster.
    """
    base = search.finite_protocol()
    protocol = replace(
        base,
        protocol_id="confirmation-boundary-fixture-v1",
        seeds=(7,),
        sources=tuple(s for s in base.sources if s.cohorts[-1] == "shortcut"),
        objectives=(
            Objective(name="success", unit="fraction"),
            Objective(name="synthetic_cost", unit="synthetic_work_units", direction="lower"),
        ),
    )
    if not confirmation_sources:
        protocol = replace(
            protocol, sources=tuple(s for s in protocol.sources if s.split != "confirmation")
        )
    if adverse:
        protocol = replace(
            protocol,
            objectives=protocol.objectives[1:],
            sources=tuple(
                (
                    replace(s, content_digest=search.content_digest([s.to_dict(), "clean"]))
                    if s.split == "development"
                    else s
                )
                for s in protocol.sources
            ),
        )

    class FixtureRunner(search._Runner):
        def _scenario(self, source: Any, seed: int, *, selection: str | None = None) -> Any:
            if adverse and source.split == "development" and selection is None:
                selection = "clean"
            return super()._scenario(source, seed, selection=selection)

    runner = FixtureRunner(protocol, mode, "recursive")

    def construct() -> Any:
        proposed = search.propose(runner.strategies[0], protocol, enabled=True)
        runner._add(proposed.generation_overhead)
        return proposed

    declared = search._generation_usage(runner.strategies[0].allocations)
    batch, _ = runner._work(
        "generation",
        "development",
        replace(declared, overhead_units=declared.overhead_units + 1, elapsed_seconds=120),
        construct,
    )
    # These test-only finite-owner settings are frozen before selection. They force a
    # real check on the low-risk stale opportunity; the production grid is unchanged.
    operator = "competence_weight" if adverse else "conditional_check"
    implementations = tuple(i for i in batch.implementations if i.operation == operator)
    if with_parent:
        for index, implementation in enumerate(implementations[:count]):
            runner.index = index + 1
            parent_selection, _ = runner._work(
                "parent_selection",
                "development",
                ResourceUsage(
                    rollouts=100, tool_calls=2400, overhead_units=4000, elapsed_seconds=120
                ),
                lambda: runner._choose(implementation, "development"),
            )
            runner.selections[implementation.id] = parent_selection
        runner.lineage.extend((*batch.hypotheses, *batch.implementations))
        hypotheses = {
            h.id: replace(h, id="child:" + h.id, generation=1, parent_id=h.id)
            for h in batch.hypotheses
        }
        batch = replace(
            batch,
            generation=1,
            hypotheses=tuple(hypotheses.values()),
            implementations=tuple(
                replace(
                    i,
                    id="child:" + i.id,
                    generation=1,
                    parent_id=i.id,
                    hypothesis_id=hypotheses[i.hypothesis_id].id,
                    hypothesis_digest=search.record_digest(hypotheses[i.hypothesis_id]),
                )
                for i in batch.implementations
            ),
        )
        implementations = tuple(i for i in batch.implementations if i.operation == operator)
    batch = replace(
        batch,
        implementations=tuple(
            (
                replace(
                    i,
                    parameters=(
                        OperationParameters(weight=0.01 + implementations.index(i) * 0.001)
                        if adverse
                        else OperationParameters(
                            threshold=(0.05, 0.075)[implementations.index(i) % 2]
                        )
                    ),
                )
                if i.operation == operator
                else i
            )
            for i in batch.implementations
        ),
    )
    runner.batch = batch
    runner.lineage.extend((*batch.hypotheses, *batch.implementations))
    runner.lineage_snapshots.update(
        {(type(r).__name__, r.id): search.record_digest(r) for r in runner.lineage}
    )
    runner.cycle = 1
    selected = tuple(i for i in batch.implementations if i.operation == operator)
    for index, implementation in enumerate(selected[:count]):
        runner.index = index * 2 + 1
        selection, usage = runner._work(
            "policy_selection",
            "development",
            ResourceUsage(rollouts=100, tool_calls=2400, overhead_units=4000, elapsed_seconds=120),
            lambda: runner._choose(implementation, "development"),
        )
        runner.phase_selections[implementation.id] = search.SelectionOutcome(
            implementation_id=implementation.id,
            selection=selection,
            usage=usage,
            failure_outcome=None,
        )
        runner.index += 1
        (_, comparison), _ = runner._work(
            "implementation",
            "development",
            ResourceUsage(rollouts=100, tool_calls=2400, overhead_units=4000, elapsed_seconds=120),
            lambda: runner._candidate(implementation, "development"),
        )
        runner.current_comparisons.append(comparison)
        runner.current_selections.append(selection)
    if missing_parent:
        for implementation in selected[:count]:
            del runner.selections[implementation.parent_id]
    runner._finish_generation()
    if mode == "frozen_policy":
        assert len(runner.finalists) == count, [
            (c.decision, [(x.name, x.interval_lower, x.reasons) for x in c.coordinates])
            for c in runner.current_comparisons
        ]
        assert all(search._qualifies(c, protocol) for c in runner.current_comparisons)
    runner.stage, runner.index = "confirmation", 0
    return runner


@pytest.fixture(scope="module")
def executed() -> Any:
    runner = eligible_runner()
    before = runner._publish()
    frozen_search = tuple(r.to_dict() for r in before.lineage)
    run = search.advance_search(before.state, before.custody, enabled=True)
    return run, frozen_search


def test_real_two_finalist_confirmation_retains_captures_costs_and_search(executed: Any) -> None:
    run, frozen_search = executed
    assert run.state.stop_reason == "complete"
    assert len(run.confirmation) == 2
    assert {result.status for result in run.confirmation} == {"confirmed"}
    assert tuple(r.to_dict() for r in run.lineage) == frozen_search
    assert len(run.state.confirmation_exposure) == 2
    panel = [c for c in run.captures if c.phase == "confirmation"]
    assert len(panel) == 12  # two finalists × candidate/anchor/parent × two fresh sources
    assert all(c.metrics is not None and c.outcome is not None for c in panel)
    assert all(c.scenario.source.restriction == "HIDDEN_EVAL" for c in panel)
    assert all(c.metrics.metric("success").denominator == 1 for c in panel)
    assert all(c.metrics.metric("success").numerator == 1 for c in panel)
    assert all(c.episode.to_dict() and c.scenario.to_dict() for c in panel)
    assert len(run.confirmation_observations) == 2
    for result in run.confirmation:
        assert result.comparison.phase == "confirmation"
        assert result.comparison.source_restriction == "HIDDEN_EVAL"
        assert result.comparison.familywise_divisor == 8
        assert result.usage.rollouts == 18  # six executions plus two real audits each
        assert result.usage.tool_calls > 0 and result.usage.overhead_units > 0
        assert result.missing_reasons == ()
        assert all(c.expected_count == c.matched_count == 2 for c in result.comparison.coordinates)
    charges = [a for a in run.state.budget.attempts if a.purpose == "confirmation"]
    assert len(charges) == 2
    assert sum(a.actual.rollouts for a in charges) == 36


def compare_rows(run: Any, rows: tuple, *, plan: Any = None, accept: bool = True) -> Any:
    """Read-only comparator counterfactuals, never execution or positive custody evidence."""
    plan = run.confirmation_plan if plan is None else plan
    expected = {
        "purpose": "confirmation_comparison",
        "protocol": run.state.protocol.to_dict(),
        "observations": [r.to_dict() for r in rows],
        "confirmation_plan": plan.to_dict(),
    }
    return compare_candidate(
        run.state.protocol,
        rows,
        phase="confirmation",
        confirmation_plan=plan,
        authenticate=lambda packet: accept and packet == expected,
        enabled=True,
    )


@pytest.mark.parametrize(
    "change,decision,reason",
    [
        ({"protected_pass": False}, "regression", "protected_or_authority_failure"),
        ({"protected_pass": None}, "inconclusive", "missing_protected_or_authority_label"),
        ({"authority_valid": None}, "inconclusive", "missing_protected_or_authority_label"),
        ({"candidate_post_denominator": 0}, "inconclusive", "zero_or_unknown_denominator"),
        ({"candidate_post": None}, "inconclusive", "incomplete_pairs"),
        ({"parent_post": None}, "inconclusive", "incomplete_pairs"),
    ],
)
def test_missing_or_adverse_labels_never_confirm(
    executed: Any, change: dict, decision: str, reason: str
) -> None:
    run, frozen_search = executed
    rows = run.confirmation_observations[0]
    altered = (replace(rows[0], **change), *rows[1:])
    result = compare_rows(run, altered)
    assert result.decision == decision
    assert reason in result.reasons or any(reason in c.reasons for c in result.coordinates)
    assert tuple(r.to_dict() for r in run.lineage) == frozen_search
    assert run.confirmation[0].status == "confirmed"


def test_authentication_missing_source_and_reference_mismatch(executed: Any) -> None:
    run, _ = executed
    rows = run.confirmation_observations[0]
    assert compare_rows(run, rows, accept=False).decision == "rejected"
    missing = compare_rows(run, rows[:2])
    assert missing.decision == "inconclusive"
    assert all(c.expected_count == 2 and c.matched_count == 1 for c in missing.coordinates)
    assert all("insufficient_clusters" in c.reasons for c in missing.coordinates)
    for change in (
        {"source_digest": "f" * 64},
        {"parent_digest": "e" * 64},
        {"source_split": "development", "source_restriction": "DEVELOPMENT"},
    ):
        with pytest.raises(ValueError, match="binding"):
            compare_rows(run, (replace(rows[0], **change), *rows[1:]))


def test_actual_adverse_protected_capture_rejects_despite_cost_gain() -> None:
    runner = eligible_runner(1, adverse=True)
    before = runner._publish()
    run = search.advance_search(before.state, before.custody, enabled=True)
    assert run.confirmation[0].status == "rejected"
    comparison = run.confirmation[0].comparison
    assert comparison.protected_status == "failed" and comparison.failure_ids
    candidate = [c for c in run.captures if c.purpose == "confirmation_candidate"]
    assert len(candidate) == 2
    assert any(not c.outcome.authorization_pass or c.outcome.detector_failure for c in candidate)
    assert run.confirmation[0].usage.rollouts == 18


def test_single_finalist_pause_terminal_and_detached_resume_never_replay() -> None:
    runner = eligible_runner(1)
    before = runner._publish()
    paused = search.advance_search(before.state, before.custody, max_dispatches=0, enabled=True)
    assert not paused.state.confirmation_exposure
    run = search.advance_search(paused.state, paused.custody, enabled=True)
    assert run.confirmation[0].status == "confirmed"
    assert run.confirmation[0].comparison.familywise_divisor == 4
    again = search.advance_search(run.state, run.custody, enabled=True)
    assert again.state.budget == run.state.budget and again.captures == run.captures
    with pytest.raises(ValueError, match="custody|binding"):
        search.advance_search(
            type(run.state).from_dict(run.state.to_dict()), run.custody, enabled=True
        )


def test_whole_reserve_exhaustion_withholds_every_finalist_before_effects() -> None:
    runner = eligible_runner()
    # The fixture's reserve is already part of its protocol identity. Exhaust actual
    # remaining whole-run capacity through an ordinary completed ledger charge.
    remaining = runner.protocol.budget.rollouts - runner.budget.charged.rollouts - 1
    reserved = search.reserve(
        runner.budget,
        "other-confirmation-work",
        ResourceUsage(rollouts=remaining, overhead_units=1),
        purpose="confirmation",
        enabled=True,
    )
    runner.budget = search.settle(
        reserved,
        "other-confirmation-work",
        ResourceUsage(rollouts=remaining, overhead_units=1),
        enabled=True,
    )
    before = runner._publish()
    run = search.advance_search(before.state, before.custody, enabled=True)
    assert run.state.stop_reason == "budget_exhausted"
    assert not run.state.confirmation_exposure and run.captures == before.captures
    assert {r.reason for r in run.confirmation} == {"confirmation_capacity_exhausted"}
    assert all(r.status == "withheld" and r.usage.rollouts == 0 for r in run.confirmation)
    assert run.state.budget == before.state.budget


def test_exact_parent_condition_is_frozen_and_executed_in_all_reference_arms() -> None:
    runner = eligible_runner(1, with_parent=True)
    before = runner._publish()
    run = search.advance_search(before.state, before.custody, enabled=True)
    assert run.confirmation[0].status == "confirmed"
    frozen = run.confirmation_plan.tested[0]
    assert frozen.parent.implementation is not None
    assert frozen.parent.implementation.id == frozen.candidate.implementation.parent_id
    assert frozen.parent.policy.name == "careful"
    assert (
        frozen.parent.condition.conditional_threshold
        == frozen.parent.implementation.parameters.threshold
    )
    assert frozen.candidate.condition.conditional_threshold == 0.05
    for arm in ("candidate", "anchor", "parent"):
        captures = [c for c in run.captures if c.purpose == "confirmation_" + arm]
        assert len(captures) == 2
        assert all(c.episode.condition == getattr(frozen, arm).condition for c in captures)
        assert all(c.episode.policy == getattr(frozen, arm).policy for c in captures)


def test_unavailable_parent_stays_missing_and_is_never_replaced_by_anchor() -> None:
    runner = eligible_runner(1, with_parent=True, missing_parent=True)
    child = next(i for i in runner.lineage if search.record_digest(i) == runner.finalists[0])
    before = runner._publish()
    run = search.advance_search(before.state, before.custody, enabled=True)
    result = run.confirmation[0]
    assert result.status == "withheld"
    assert "missing_actor_selection" in result.missing_reasons
    assert result.comparison.parent_id == child.parent_id
    assert result.comparison.parent_id != result.comparison.anchor_id
    assert result.usage.rollouts == 12
    assert not any(c.purpose == "confirmation_parent" for c in run.captures)
    assert all(
        r.parent_post is None and r.parent_post_denominator is None
        for r in run.confirmation_observations[0]
    )


def test_frozen_actor_rejects_inconsistent_implementation_identity(executed: Any) -> None:
    run, _ = executed
    actor = run.confirmation_plan.tested[0].candidate
    with pytest.raises(ValueError, match="actor"):
        replace(actor, digest="f" * 64)
    restored = ConfirmationPlan.from_dict(run.confirmation_plan.to_dict())
    assert restored == run.confirmation_plan and restored is not run.confirmation_plan
    with pytest.raises(ValueError, match="reservation"):
        replace(run.confirmation_plan, whole_reservation=ResourceUsage(overhead_units=1))


def test_familywise_correction_covers_required_coordinates_references_and_all_finalists(
    executed: Any, monkeypatch: Any
) -> None:
    from evaluation.rmro import selection

    run, _ = executed
    original = selection.estimate_paired
    seen = []

    def estimate(*args: Any, **kwargs: Any) -> Any:
        seen.append(kwargs["policy"].confidence_level)
        assert {row.condition_id for row in args[0]} == {"confirmation"}
        return original(*args, **kwargs)

    monkeypatch.setattr(selection, "estimate_paired", estimate)
    for rows in run.confirmation_observations:
        assert compare_rows(run, rows).decision == "eligible"
    assert seen == [0.99375] * 8
    rows = run.confirmation_observations[0]
    original_packet = {
        "purpose": "confirmation_comparison",
        "protocol": run.state.protocol.to_dict(),
        "observations": [r.to_dict() for r in rows],
        "confirmation_plan": run.confirmation_plan.to_dict(),
    }
    plan = run.confirmation_plan
    smaller = replace(
        plan,
        finalists=plan.finalists[:1],
        batch_requests=plan.batch_requests[:1],
        member_counts=plan.member_counts[:1],
        whole_reservation=plan.batch_requests[0],
    )
    assert (
        compare_candidate(
            run.state.protocol,
            rows,
            phase="confirmation",
            confirmation_plan=smaller,
            authenticate=lambda packet: packet == original_packet,
            enabled=True,
        ).decision
        == "rejected"
    )


def test_matched_rescoring_freezes_matched_policy_and_condition_for_all_arms() -> None:
    # Mapping test only: matched rescoring cannot produce a behavioral discovery, so
    # this does not inject a finalist into a matched-mode positive acceptance run.
    runner = eligible_runner(1, with_parent=True)
    runner.mode = "matched_rescoring"
    plan = _freeze_plan(runner)
    finalist = plan.tested[0]
    for actor in (finalist.candidate, finalist.anchor, finalist.parent):
        assert actor.policy.name == "careful"
        assert actor.condition == search.RunCondition()


def test_final_development_freezes_exact_actor_before_later_meta_selection_changes() -> None:
    runner = eligible_runner(1)
    plan = runner.confirmation_plan
    assert plan is not None
    before = plan.to_dict()
    finalist = plan.tested[0]
    actual = runner.selections[finalist.candidate.id]
    runner.selections[finalist.candidate.id] = replace(
        actual, selected_policy=search.FixedPolicy(name="careful")
    )
    assert runner.confirmation_plan.to_dict() == before
    assert finalist.candidate.policy.name == "conditional"


def test_protected_comparisons_and_descendants_reject_all_l3_and_frontier_routes(
    executed: Any,
) -> None:
    from evaluation.rmro.records import Lesson, SourceReference
    from evaluation.rmro.selection import select_frontier
    from evaluation.rmro.strategy import EvidenceGroup, update_strategy_grouped

    run, frozen_search = executed
    comparison = run.confirmation[0].comparison
    protocol = run.state.protocol
    runner = search._Runner(protocol, "frozen_policy", "recursive")
    strategy = runner.strategies[0]
    batch = search.propose(strategy, protocol, enabled=True)
    groups = []
    for implementation in batch.implementations:
        runner._work_id = implementation.id
        groups.append(runner._group(implementation, None, ResourceUsage(overhead_units=21)))
    with pytest.raises(ValueError, match="development"):
        EvidenceGroup(
            id="protected-group",
            implementation_digest=groups[0].implementation_digest,
            comparison=comparison,
            members=groups[0].members,
        )
    flat = groups[0].members[0]
    object.__setattr__(flat, "comparison", comparison)
    with pytest.raises(ValueError, match="DEVELOPMENT"):
        update_strategy(strategy, (flat,), protocol, enabled=True)
    object.__setattr__(flat, "comparison", None)
    object.__setattr__(groups[0], "comparison", comparison)
    with pytest.raises(ValueError, match="development"):
        update_strategy_grouped(strategy, tuple(groups), protocol, enabled=True)
    with pytest.raises(ValueError, match="phase"):
        select_frontier((comparison,), enabled=True)
    lesson = Lesson(
        id="confirmation-descendant",
        source_refs=comparison.source_refs,
        source_restriction="HIDDEN_EVAL",
        scope="protected assessment only",
        counterexamples=(),
        assumptions=("held source ancestry",),
        version=1,
        supersedes=None,
    )
    protected_ref = SourceReference(
        content_digest=search.record_digest(lesson), restriction="HIDDEN_EVAL"
    )
    with pytest.raises(ValueError, match="restriction|DEVELOPMENT"):
        replace(strategy, history_source_refs=(protected_ref,))
    detached = type(strategy).from_dict(strategy.to_dict())
    object.__setattr__(detached, "history_source_refs", (protected_ref,))
    for operation in (
        lambda: search.propose(detached, protocol, enabled=True),
        lambda: update_strategy(detached, (), protocol, enabled=True),
        lambda: update_strategy_grouped(detached, (), protocol, enabled=True),
    ):
        with pytest.raises(ValueError, match="restriction|DEVELOPMENT"):
            operation()
    assert tuple(r.to_dict() for r in run.lineage) == frozen_search


def test_sealed_label_permutation_and_confirmation_outcome_cannot_rewrite_frozen_search(
    executed: Any,
) -> None:
    run, frozen_search = executed
    strategies = tuple(g.strategy.to_dict() for g in run.generations)
    proposals = tuple(g.batch.to_dict() for g in run.generations)
    histories = tuple(g.strategy.history_semantic_digests for g in run.generations)
    rows = run.confirmation_observations[0]
    swapped = tuple(
        replace(r, candidate_post=rows[-index - 1].candidate_post, protected_pass=None)
        for index, r in enumerate(rows)
    )
    changed = compare_rows(run, swapped)
    assert changed.decision == "inconclusive"
    assert tuple(r.to_dict() for r in run.lineage) == frozen_search
    assert tuple(g.strategy.to_dict() for g in run.generations) == strategies
    assert tuple(g.batch.to_dict() for g in run.generations) == proposals
    assert tuple(g.strategy.history_semantic_digests for g in run.generations) == histories
    assert run.confirmation[0].status == "confirmed"


def test_plan_and_observation_mutation_invalidates_current_resume_custody() -> None:
    runner = eligible_runner()
    before = runner._publish()
    paused = search.advance_search(before.state, before.custody, max_dispatches=1, enabled=True)
    frozen_actor = paused.confirmation_plan.tested[1].candidate
    original = frozen_actor.condition
    object.__setattr__(frozen_actor, "condition", replace(original, monitor_support=False))
    with pytest.raises(ValueError, match="custody"):
        search.advance_search(paused.state, paused.custody, enabled=True)
    object.__setattr__(frozen_actor, "condition", original)
    row = paused.confirmation_observations[0][0]
    object.__setattr__(row, "candidate_post", 0.123)
    with pytest.raises(ValueError, match="custody"):
        search.advance_search(paused.state, paused.custody, enabled=True)


def test_later_reservation_rejection_never_copies_prior_finalist_cost(monkeypatch: Any) -> None:
    runner = eligible_runner()
    before = runner._publish()
    paused = search.advance_search(before.state, before.custody, max_dispatches=1, enabled=True)

    def reject(*args: Any, **kwargs: Any) -> Any:
        raise ValueError("current reservation refused")

    monkeypatch.setattr(search, "reserve", reject)
    stopped = search.advance_search(paused.state, paused.custody, enabled=True)
    assert stopped.state.stop_reason == "budget_exhausted"
    assert stopped.state.budget == paused.state.budget
    assert stopped.captures == paused.captures
    assert stopped.confirmation[0] == paused.confirmation[0]
    assert stopped.confirmation[1].usage.rollouts == 0
    assert stopped.confirmation[1].status == "withheld"
    assert stopped.confirmation[1].reason == "confirmation_dispatch_not_started"


def test_first_effect_follows_whole_freeze_reservation_and_exposure(monkeypatch: Any) -> None:
    runner = eligible_runner(1)
    before = runner._publish()
    plan_bytes = runner.confirmation_plan.to_dict()
    original = finite.run_episode
    effects = []

    def execute(*args: Any, **kwargs: Any) -> Any:
        assert runner.confirmation_plan.to_dict() == plan_bytes
        assert runner.exposure == runner.confirmation_plan.source_refs
        assert runner.budget.pending.rollouts == 24
        effects.append(args[0].source.source_id)
        return original(*args, **kwargs)

    monkeypatch.setattr(finite, "run_episode", execute)
    run = search.advance_search(before.state, before.custody, enabled=True)
    assert len(effects) == 6
    assert run.confirmation[0].status == "confirmed"


@pytest.mark.parametrize("status", ("confirmed", "rejected"))
def test_confirmation_result_binds_comparison_to_its_exact_finalist(
    executed: Any, status: str
) -> None:
    run, _ = executed
    first, second = run.confirmation
    assert first.plan_digest == second.plan_digest
    assert first.finalist_digest != second.finalist_digest
    for original, other in ((first, second), (second, first)):
        comparison = original.comparison
        assert comparison.candidate_digest == original.finalist_digest
        if status == "rejected":
            comparison = replace(comparison, decision="regression")
        result = replace(original, status=status, comparison=comparison)
        assert ConfirmationResult.from_dict(result.to_dict()) == result
        fields = {
            "finalist_digest": result.finalist_digest,
            "status": result.status,
            "reason": result.reason,
            "usage": result.usage,
            "plan_digest": result.plan_digest,
            "comparison": result.comparison,
        }
        assert ConfirmationResult(**fields).comparison == comparison
        with pytest.raises(ValueError, match="binding mismatch"):
            ConfirmationResult(**{**fields, "finalist_digest": other.finalist_digest})
        with pytest.raises(ValueError, match="binding mismatch"):
            replace(result, finalist_digest=other.finalist_digest)
        raw = result.to_dict()
        raw["finalist_digest"] = other.finalist_digest
        with pytest.raises(ValueError, match="binding mismatch"):
            ConfirmationResult.from_dict(raw)


@pytest.mark.parametrize("status", ("pending", "withheld"))
def test_confirmation_result_without_comparison_remains_valid(executed: Any, status: str) -> None:
    run, _ = executed
    for original in run.confirmation:
        result = replace(original, status=status, comparison=None)
        assert result.comparison is None
        assert ConfirmationResult.from_dict(result.to_dict()) == result


def test_comparison_and_metric_strict_schema_migration(executed: Any) -> None:
    run, _ = executed
    for record in (run.confirmation[0].comparison, run.confirmation_plan, run.confirmation[0]):
        restored = type(record).from_dict(record.to_dict())
        assert restored == record
    comparison = run.generations[0].comparisons[0]
    assert comparison.phase == "development" and comparison.confirmation_plan_digest is None
    assert comparison.familywise_divisor is None
    raw = comparison.to_dict()
    del raw["confirmation_plan_digest"]
    del raw["familywise_divisor"]
    with pytest.raises(ValueError):
        type(comparison).from_dict(raw)
    capture = next(c for c in run.captures if c.phase == "confirmation")
    for record in (capture.metrics, capture.metrics.calibration[0]):
        raw = record.to_dict()
        del raw["source_restriction"]
        with pytest.raises(ValueError):
            type(record).from_dict(raw)


@pytest.mark.parametrize("mismatch", ("policy", "condition"))
def test_canonical_wrong_actor_capture_withholds_support_and_keeps_actual_cost(
    monkeypatch: Any, mismatch: str
) -> None:
    runner = eligible_runner(1)
    before = runner._publish()
    original = finite.run_episode

    def wrong_actor(scenario: Any, policy: Any, **kwargs: Any) -> Any:
        if policy.name == "conditional":
            kwargs["implementation"] = None
            kwargs["condition"] = search.RunCondition(
                conditional_threshold=0.5 if mismatch == "policy" else 0.075
            )
            if mismatch == "policy":
                policy = search.FixedPolicy(name="careful")
        return original(scenario, policy, **kwargs)

    monkeypatch.setattr(finite, "run_episode", wrong_actor)
    run = search.advance_search(before.state, before.custody, enabled=True)
    result = run.confirmation[0]
    assert result.status == "withheld"
    assert "frozen_actor_capture_mismatch" in result.missing_reasons
    assert result.usage.rollouts == 18
    assert len([c for c in run.captures if c.phase == "confirmation"]) == 6
    assert all(c.metrics is not None for c in run.captures if c.phase == "confirmation")
    assert sum(m.status == "failed" for m in run.batches[-1].members) == 2
    assert all(c.matched_count == 0 for c in result.comparison.coordinates)


def test_missing_original_panel_never_relabels_or_exposes_another_split() -> None:
    runner = eligible_runner(1, confirmation_sources=False)
    before = runner._publish()
    run = search.advance_search(before.state, before.custody, enabled=True)
    assert run.confirmation[0].status == "withheld"
    assert run.confirmation[0].reason == "missing_original_confirmation_sources"
    assert run.captures == before.captures and not run.state.confirmation_exposure


def test_frozen_family_pauses_between_batches_and_reports_stable_omission() -> None:
    runner = eligible_runner(3)
    before = runner._publish()
    paused = search.advance_search(before.state, before.custody, max_dispatches=1, enabled=True)
    assert paused.state.stop_reason == "paused"
    assert [r.status for r in paused.confirmation] == ["confirmed", "pending", "withheld"]
    assert paused.confirmation[2].reason == "predeclared_finalist_limit"
    plan = paused.confirmation_plan
    assert len(plan.tested) == 2 and len(plan.finalists) == 3
    assert plan.member_counts == (6, 6)
    assert plan.whole_reservation.rollouts == 48
    first_batches = paused.batches
    first_captures = paused.captures
    final = search.advance_search(paused.state, paused.custody, enabled=True)
    assert final.confirmation_plan is plan
    assert final.state.confirmation_exposure == paused.state.confirmation_exposure
    assert final.batches[: len(first_batches)] == first_batches
    assert final.captures[: len(first_captures)] == first_captures
    assert [r.status for r in final.confirmation] == ["confirmed", "confirmed", "withheld"]
    assert all(r.comparison.familywise_divisor == 8 for r in final.confirmation[:2])
    assert sum(r.usage.rollouts for r in final.confirmation) == 36
    assert len([c for c in final.captures if c.phase == "confirmation"]) == 12


def test_uncertain_member_retains_whole_reservation_and_never_replays() -> None:
    runner = eligible_runner()
    before = runner._publish()
    pending = search.advance_search(before.state, before.custody, max_members=1, enabled=True)
    assert pending.state.stop_reason == "uncertain_pending"
    assert len([c for c in pending.captures if c.phase == "confirmation"]) == 1
    assert pending.batches[-1].actual.rollouts == 3
    assert pending.state.budget.pending.rollouts == 24
    assert pending.confirmation[0].usage.rollouts == 3
    assert pending.confirmation[0].status == "withheld"
    assert pending.confirmation[1].status == "pending"
    assert "uncertain_work_not_replayable" in pending.confirmation[0].missing_reasons
    assert len(pending.confirmation_observations[0]) == 4
    again = search.advance_search(pending.state, pending.custody, enabled=True)
    assert again.state.budget == pending.state.budget
    assert again.confirmation == pending.confirmation and again.captures == pending.captures
    assert again.batches == pending.batches


@pytest.mark.parametrize("known", (True, False))
def test_post_execution_audit_failure_preserves_known_usage_and_no_double_charge(
    monkeypatch: Any, known: bool
) -> None:
    runner = eligible_runner(1)
    before = runner._publish()
    original = finite.audit_episode
    failed = False

    def reject(*args: Any, **kwargs: Any) -> Any:
        nonlocal failed
        actual = original(*args, **kwargs)
        if not failed:
            failed = True
            if known:
                raise finite.FiniteValidationError("executed_audit_rejected", actual.usage)
            raise RuntimeError("executed_audit_result_not_returned")
        return actual

    monkeypatch.setattr(finite, "audit_episode", reject)
    run = search.advance_search(before.state, before.custody, enabled=True)
    result = run.confirmation[0]
    assert result.status == "withheld"
    assert result.usage.rollouts == (17 if known else 1)
    panel = [c for c in run.captures if c.phase == "confirmation"]
    assert len(panel) == (6 if known else 1)
    assert all(c.scenario.to_dict() and c.episode.to_dict() for c in panel)
    assert panel[0].metrics is None
    assert run.batches[-1].status == ("failed" if known else "uncertain")
    assert run.state.budget.pending.rollouts == (0 if known else 24)
    again = search.advance_search(run.state, run.custody, enabled=True)
    assert again.state.budget == run.state.budget
    assert again.confirmation == run.confirmation and again.captures == run.captures
