"""Inert preflight declarations establish no eligibility or execution authority."""

# Standard library
from dataclasses import replace
from typing import Any

# Third-party
import pytest

# Local
from evaluation.rmro import confirmation, finite, search, selection
from evaluation.rmro.budget import reserve, settle
from evaluation.rmro.finite_records import FixedPolicy, PolicySelection
from evaluation.rmro.records import (
    Objective,
    ResourceUsage,
    default_protocol,
    record_digest,
)

EXTREME_CONFIDENCE = 1 - 2**-48
INVALID_POLICY = "confirmation_resampling_policy_invalid"


@pytest.fixture(autouse=True)
def no_execution(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    calls: list[str] = []

    def reject(*args: Any, **kwargs: Any) -> Any:
        calls.append("execution")
        raise AssertionError("inert preflight must not dispatch or execute")

    for owner, name in (
        (finite, "generate_scenario"),
        (finite, "run_episode"),
        (finite, "audit_episode"),
        (search._Runner, "_scenario"),
        (search._Runner, "_execute"),
        (confirmation, "_dispatch_next"),
    ):
        monkeypatch.setattr(owner, name, reject)
    return calls


def declared_runner(
    *, confidence: float = EXTREME_CONFIDENCE, finalists: int = 2, required: int = 31
) -> Any:
    """Use the freeze owner on declarations, without fabricating selection approvals."""
    base = default_protocol()
    caps = replace(
        base.budget,
        rollouts=10_000,
        tool_calls=10_000,
        overhead_units=10_000,
        elapsed_seconds=1000.0,
        confirmation_reserve=ResourceUsage(
            rollouts=100, tool_calls=5000, overhead_units=5000, elapsed_seconds=300.0
        ),
    )
    protocol = replace(
        base,
        protocol_id="inert-confirmation-policy-preflight-v1",
        budget=caps,
        objectives=tuple(Objective(name=f"metric-{n}", unit="test") for n in range(required))
        + (Objective(name="optional", unit="test", required=False),),
        resampling_policy=replace(
            base.resampling_policy, confidence_level=confidence, resamples=1, minimum_clusters=3
        ),
    )
    runner = search._Runner(protocol, "frozen_policy", "recursive")
    batch = search.propose(runner.strategies[0], protocol, enabled=True)
    assert batch is not None
    runner.lineage.extend((*batch.hypotheses, *batch.implementations))
    declared = batch.implementations[:finalists]
    assert len(declared) == finalists
    # These are constructor inputs to the preflight, not measured eligibility or custody.
    runner.finalists = tuple(record_digest(i) for i in declared)
    for implementation in declared:
        runner.selections[implementation.id] = PolicySelection(
            selected_policy=FixedPolicy(),
            values=(),
            source_refs=(),
            protocol_digest=runner.pd,
            implementation_digest=record_digest(implementation),
            usage=ResourceUsage(),
        )
    runner.confirmation_plan = confirmation._freeze_plan(runner)
    # Retain settled and pending accounting declarations; no work is performed here.
    requested = ResourceUsage(rollouts=2, overhead_units=2, elapsed_seconds=1.0)
    for name, status in (("prior-completed", "completed"), ("prior-failed", "failed")):
        reserved = reserve(runner.budget, name, requested, enabled=True)
        assert reserved is not None
        settled = settle(
            reserved,
            name,
            ResourceUsage(rollouts=1, overhead_units=1, elapsed_seconds=0.5),
            status=status,
            enabled=True,
        )
        assert settled is not None
        runner.budget = settled
    pending = reserve(runner.budget, "prior-pending", requested, enabled=True)
    assert pending is not None
    runner.budget = pending
    runner.stage = "confirmation"
    return runner


@pytest.mark.parametrize("advance", (False, True))
def test_invalid_adjusted_policy_withholds_before_reservation_or_dispatch(
    monkeypatch: pytest.MonkeyPatch, no_execution: list[str], advance: bool
) -> None:
    runner = declared_runner(finalists=3)
    plan = runner.confirmation_plan
    plan_digest = record_digest(plan)
    before = runner._state()
    accounting = runner.budget

    def no_reservation(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("invalid adjusted policy must precede reservation")

    if not advance:
        monkeypatch.setattr(confirmation, "reserve", no_reservation)
        confirmation._initialize(runner)
    else:
        runner.advance(max_dispatches=1, max_members=None)
    assert [r.status for r in runner.confirmation] == ["withheld"] * 3
    assert [r.reason for r in runner.confirmation] == [
        INVALID_POLICY,
        INVALID_POLICY,
        "predeclared_finalist_limit",
    ]
    assert all(r.missing_reasons == (r.reason,) for r in runner.confirmation)
    assert all(r.usage == ResourceUsage() and r.comparison is None for r in runner.confirmation)
    assert runner.confirmation_plan is plan and record_digest(plan) == plan_digest
    assert runner.budget is accounting and runner._state().budget == before.budget
    assert runner.exposure == before.confirmation_exposure == ()
    assert runner.captures == runner.batches == []
    assert runner.confirmation_observations == [(), ()]
    assert runner.finalists == before.finalists and runner.index == before.next_index
    assert no_execution == []
    if advance:
        assert (runner.stage, runner.stop_reason) == ("done", "complete")
    else:
        assert runner._state() == before


@pytest.mark.parametrize(
    ("confidence", "finalists"), ((0.95, 1), (0.95, 2), (0.95, 3), (EXTREME_CONFIDENCE, 1))
)
def test_valid_confidence_preflight_remains_pending_without_charges(
    monkeypatch: pytest.MonkeyPatch, no_execution: list[str], confidence: float, finalists: int
) -> None:
    runner = declared_runner(confidence=confidence, finalists=finalists)
    before = runner._state()
    seen = []
    original = confirmation._familywise_policy

    def policy(protocol: Any, count: int) -> Any:
        seen.append(count)
        return original(protocol, count)

    monkeypatch.setattr(confirmation, "_familywise_policy", policy)
    confirmation._initialize(runner)
    count = min(finalists, 2)
    assert seen == [count]
    assert [r.status for r in runner.confirmation[:count]] == ["pending"] * count
    if finalists == 3:
        assert runner.confirmation[2].reason == "predeclared_finalist_limit"
    assert runner._state() == before and runner.exposure == ()
    assert runner.captures == runner.batches == no_execution == []


def test_empty_family_does_not_construct_an_adjusted_policy(
    monkeypatch: pytest.MonkeyPatch, no_execution: list[str]
) -> None:
    runner = declared_runner(finalists=0)
    before = runner._state()

    def no_reservation(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("empty family must not reserve")

    monkeypatch.setattr(confirmation, "reserve", no_reservation)
    confirmation._initialize(runner)
    assert runner.confirmation == runner.confirmation_observations == []
    assert runner._state() == before and no_execution == []


@pytest.mark.parametrize("reason", ("sources", "actor", "work"))
def test_existing_preflight_reason_precedence_is_preserved(
    monkeypatch: pytest.MonkeyPatch, reason: str
) -> None:
    runner = declared_runner()
    plan = runner.confirmation_plan
    if reason == "sources":
        runner.confirmation_plan = replace(plan, source_ids=(), source_refs=())
        expected = "missing_original_confirmation_sources"
    elif reason == "actor":
        runner.confirmation_plan = replace(
            plan,
            finalists=tuple(
                replace(
                    f,
                    candidate=replace(
                        f.candidate, policy=None, missing_reason="missing_actor_selection"
                    ),
                )
                for f in plan.finalists
            ),
        )
        expected = "missing_finalist_implementation"
    else:
        # Existing row bounds take precedence over adjusted-policy validity.
        monkeypatch.setattr(confirmation, "MAX_ROWS", 0)
        expected = "confirmation_work_bound"
    confirmation._initialize(runner)
    assert {r.reason for r in runner.confirmation} == {expected}


@pytest.mark.parametrize(
    ("confidence", "finalists", "divisor"),
    ((0.95, 2, 124), (0.95, 1, 62), (EXTREME_CONFIDENCE, 1, 62)),
)
def test_shared_policy_preserves_divisor_and_original_policy(
    confidence: float, finalists: int, divisor: int
) -> None:
    runner = declared_runner(confidence=confidence, finalists=finalists)
    original = runner.protocol.resampling_policy
    actual, adjusted = selection._familywise_policy(runner.protocol, finalists)
    assert actual == divisor
    assert adjusted == replace(original, confidence_level=1 - (1 - confidence) / divisor)
    assert adjusted.minimum_clusters == original.minimum_clusters == 3
    assert runner.protocol.resampling_policy is original


def test_two_finalist_rounding_boundary_uses_existing_policy_validity_contract() -> None:
    runner = declared_runner()
    original = runner.protocol.resampling_policy
    assert 0 < original.confidence_level < 1
    assert 1 - (1 - original.confidence_level) / 124 == 1.0
    with pytest.raises(ValueError, match="invalid resampling policy"):
        selection._familywise_policy(runner.protocol, len(runner.confirmation_plan.tested))


def test_comparison_preserves_objective_minimum_cluster_floor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base = default_protocol()
    protocol = replace(
        base,
        objectives=(replace(base.objectives[0], minimum_clusters=5),),
        resampling_policy=replace(base.resampling_policy, minimum_clusters=3, resamples=1),
    )
    source = next(s for s in protocol.sources if s.split == "development")
    row = selection.MatchedOutcome(
        id="inert-policy-floor",
        source_id=source.source_id,
        source_digest=source.content_digest,
        family_id=source.family_id,
        protocol_digest=record_digest(protocol),
        checkpoint_digest=protocol.checkpoint_digest,
        evaluator=protocol.evaluator,
        model_id=protocol.model_id,
        harness_id=protocol.harness_id,
        seed=protocol.seeds[0],
        objective_name=protocol.objectives[0].name,
        cohort="all",
        candidate_id="inert-child",
        candidate_digest="a" * 64,
        anchor_id=protocol.frozen_anchor_id,
        anchor_digest="b" * 64,
        parent_id="inert-parent",
        parent_digest="c" * 64,
        candidate_post=1.0,
        anchor_post=1.0,
        parent_post=1.0,
        candidate_post_denominator=1,
        anchor_post_denominator=1,
        parent_post_denominator=1,
        protected_pass=None,
        authority_valid=None,
        status="observed",
    )
    seen = []
    original = selection.estimate_paired

    def estimate(*args: Any, **kwargs: Any) -> Any:
        seen.append(kwargs["policy"])
        return original(*args, **kwargs)

    monkeypatch.setattr(selection, "estimate_paired", estimate)
    comparison = selection.compare_candidate(protocol, (row,), enabled=True)
    assert comparison is not None
    assert comparison.decision == "rejected"  # No authentication or authority is supplied.
    expected = replace(protocol.resampling_policy, confidence_level=0.975, minimum_clusters=5)
    assert seen == [expected, expected]
