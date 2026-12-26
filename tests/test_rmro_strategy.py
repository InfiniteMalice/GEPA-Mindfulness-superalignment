"""Bounded generator decisions require current, source-linked development captures."""

# Standard library
from dataclasses import replace
from typing import Any

# Third-party
import pytest

# Local
from evaluation.improvement_records import record_digest
from evaluation.rmro.budget import new_budget, reserve
from evaluation.rmro.records import (
    OPERATORS,
    DevelopmentEvidence,
    Objective,
    ResourceUsage,
    SearchStrategy,
    SourceReference,
    default_protocol,
    validate_lineage,
)
from evaluation.rmro.selection import MatchedOutcome, compare_candidate
from evaluation.rmro.strategy import (
    ProposalBatch,
    frozen_control,
    initial_strategy,
    no_memory_control,
    propose,
    update_strategy,
)


def protocol_fixture():
    base = default_protocol()
    source = next(s for s in base.sources if s.split == "development")
    second = replace(
        source, source_id="independent", family_id="independent", content_digest="a" * 64
    )
    return replace(
        base,
        seeds=(7, 11),
        sources=base.sources + (second,),
        objectives=(Objective(name="success", unit="rate", minimum_gain=0.05),),
        budget=replace(
            base.budget,
            proposals=120,
            implementations=240,
            retries=240,
            overhead_units=10000,
            rollouts=2000,
            max_generations=4,
            max_depth=3,
        ),
    )


def implementation_for(batch, operator, attempt=0):
    return (
        next(i for i in batch.implementations if i.operation == operator)
        if attempt == 0
        else [i for i in batch.implementations if i.operation == operator][attempt]
    )


def capture(
    protocol,
    strategy,
    implementation,
    *,
    outcome="supported",
    gain=0.2,
    protected=True,
    observation_suffix="",
    elapsed=0.01,
    **changes,
):
    """Capture independent synthetic oracle observations, including actual charged trials."""
    sources = [s for s in protocol.sources if s.split == "development"]
    rows = tuple(
        MatchedOutcome(
            id=f"oracle-{implementation.id}-{source.source_id}-{seed}{observation_suffix}",
            source_id=source.source_id,
            source_digest=source.content_digest,
            family_id=source.family_id,
            protocol_digest=record_digest(protocol),
            checkpoint_digest=protocol.checkpoint_digest,
            evaluator=protocol.evaluator,
            model_id=protocol.model_id,
            harness_id=protocol.harness_id,
            seed=seed,
            objective_name="success",
            cohort="all",
            candidate_id=implementation.id,
            candidate_digest=record_digest(implementation),
            anchor_id=protocol.frozen_anchor_id,
            anchor_digest="b" * 64,
            parent_id=implementation.parent_id or protocol.frozen_anchor_id,
            parent_digest="b" * 64,
            candidate_post=0.5 + gain,
            anchor_post=0.5,
            parent_post=0.5,
            candidate_post_denominator=20,
            anchor_post_denominator=20,
            parent_post_denominator=20,
            protected_pass=protected,
            authority_valid=True,
            status="observed",
        )
        for source in sources
        for seed in protocol.seeds
    )
    measured = outcome in ("supported", "adverse", "inconclusive")
    expected = {
        "purpose": "development_comparison",
        "protocol": protocol.to_dict(),
        "observations": [r.to_dict() for r in rows],
    }
    comparison = (
        compare_candidate(protocol, rows, authenticate=lambda p: p == expected, enabled=True)
        if measured
        else None
    )
    return tuple(
        DevelopmentEvidence(
            id=f"capture-{implementation.id}-{source.source_id}-{seed}{observation_suffix}",
            protocol_digest=record_digest(protocol),
            strategy_digest=record_digest(strategy),
            implementation_digest=record_digest(implementation),
            source_id=source.source_id,
            source_digest=source.content_digest,
            family_id=source.family_id,
            generation=strategy.generation,
            checkpoint_digest=protocol.checkpoint_digest,
            model_id=protocol.model_id,
            harness_id=protocol.harness_id,
            evaluator=protocol.evaluator,
            usage=ResourceUsage(rollouts=1, overhead_units=1, elapsed_seconds=elapsed),
            seed=seed,
            operator=implementation.operation,
            outcome=outcome,
            objective_changes=comparison.coordinates if comparison else (),
            comparison=comparison,
            **changes,
        )
        for source in sources
        for seed in protocol.seeds
    )


def review(strategy, evidence, protocol):
    """The current host reviews the entire detached packet against retained captures."""
    expected = {
        "purpose": "strategy_update",
        "protocol": protocol.to_dict(),
        "strategy": strategy.to_dict(),
        "proposal_batch": propose(strategy, protocol, enabled=True).to_dict(),
        "evidence": [e.to_dict() for e in evidence],
    }
    return lambda packet: packet == expected


def update(strategy, evidence, protocol):
    return update_strategy(
        strategy,
        evidence,
        protocol,
        authenticate=review(strategy, evidence, protocol),
        enabled=True,
    )


def counts(strategy):
    return tuple(a.count for a in strategy.allocations)


def retries(strategy):
    return tuple(a.retries for a in strategy.allocations)


class Poison:
    def __getattribute__(self, name):
        raise AssertionError("disabled input was inspected")


def test_disabled_inputs_are_never_inspected():
    poison = Poison()
    assert propose(poison, poison) is None
    assert update_strategy(poison, poison, poison, authenticate=poison) is None
    assert frozen_control(poison, poison) is None
    assert no_memory_control(poison) is None
    for enabled in (0, 1, None, "yes"):
        with pytest.raises(ValueError):
            propose(poison, poison, enabled=enabled)
        with pytest.raises(ValueError):
            update_strategy(poison, poison, poison, enabled=enabled)


def test_initial_proposals_are_seeded_bounded_and_structurally_distinct():
    protocol = protocol_fixture()
    strategy = initial_strategy(protocol)
    batch = propose(strategy, protocol, enabled=True)
    assert counts(strategy) == (2, 2, 2)
    assert retries(strategy) == (2, 2, 2)
    assert batch == propose(SearchStrategy.from_dict(strategy.to_dict()), protocol, enabled=True)
    assert ProposalBatch.from_dict(batch.to_dict()) == batch
    assert len(batch.hypotheses) == 6 and len(batch.implementations) == 12
    assert [d.operator for d in batch.distribution] == list(OPERATORS)
    assert [d.probability for d in batch.distribution] == [1 / 3, 1 / 3, 1 / 3]
    for hypothesis in batch.hypotheses:
        implementations = [i for i in batch.implementations if i.hypothesis_id == hypothesis.id]
        assert len(implementations) == 2
        assert len({record_digest(i.parameters) for i in implementations}) == 2
        assert hypothesis.mechanism and hypothesis.competing_explanation and hypothesis.falsifier
        assert hypothesis.source_refs and hypothesis.affected_objectives == ("success",)
        assert not hypothesis.confers_authority
    assert {i.surface for i in batch.implementations} == {"reward", "harness"}
    assert {i.operation for i in batch.implementations} == set(OPERATORS)
    assert batch.generation_overhead == ResourceUsage(
        proposals=6, implementations=12, retries=6, overhead_units=18
    )
    validate_lineage((*batch.hypotheses, *batch.implementations, strategy))
    other = protocol_fixture()
    other = replace(other, seed=11)
    assert [i.parameters for i in batch.implementations] != [
        i.parameters for i in propose(initial_strategy(other), other, enabled=True).implementations
    ]


def test_batch_cannot_serialize_duplicate_settings_as_independent_realizations():
    protocol = protocol_fixture()
    batch = propose(initial_strategy(protocol), protocol, enabled=True)
    first, second, *rest = batch.implementations
    with pytest.raises(ValueError):
        replace(batch, implementations=(first, replace(second, parameters=first.parameters), *rest))


def test_admissible_history_changes_distribution_and_retries_with_seed_fixed():
    protocol = protocol_fixture()
    parent = initial_strategy(protocol)
    batch = propose(parent, protocol, enabled=True)
    good = capture(protocol, parent, implementation_for(batch, "competence_weight"))
    invalid = capture(
        protocol,
        parent,
        implementation_for(batch, "component_mix"),
        outcome="invalid_implementation",
    )
    child = update(parent, good + invalid, protocol)
    swapped = capture(protocol, parent, implementation_for(batch, "component_mix")) + capture(
        protocol,
        parent,
        implementation_for(batch, "competence_weight"),
        outcome="invalid_implementation",
    )
    counterfactual = update(parent, swapped, protocol)
    assert counts(child)[0] > counts(child)[1]
    assert counts(counterfactual)[1] > counts(counterfactual)[0]
    assert retries(child)[:2] == (1, 3)
    assert retries(counterfactual)[:2] == (3, 1)
    assert child.parent_digest == record_digest(parent) and child.generation == 1
    assert set(child.history_source_digests) == {record_digest(e) for e in good + invalid}
    assert set(child.history_evidence_ids) == {e.id for e in good + invalid}
    assert len(child.history_semantic_digests) == len(good + invalid)
    assert "count" in child.justification and "retries" in child.justification
    proposals = propose(child, protocol, enabled=True)
    assert proposals.distribution != propose(counterfactual, protocol, enabled=True).distribution
    assert any(i.parent_id for i in proposals.implementations)
    validate_lineage(
        (
            parent,
            child,
            *batch.hypotheses,
            *batch.implementations,
            *proposals.hypotheses,
            *proposals.implementations,
        )
    )


def test_total_floor_and_hard_bounds_survive_repeated_updates():
    protocol = protocol_fixture()
    strategy = initial_strategy(protocol)
    for _ in range(3):
        batch = propose(strategy, protocol, enabled=True)
        evidence = capture(protocol, strategy, implementation_for(batch, "competence_weight"))
        strategy = update(strategy, evidence, protocol)
        assert sum(counts(strategy)) == 6
        assert all(1 <= a.count <= 8 and 1 <= a.retries <= 4 for a in strategy.allocations)


def test_invalid_realizations_raise_retries_to_a_hard_ceiling():
    protocol = protocol_fixture()
    strategy = initial_strategy(protocol)
    observed = []
    for _ in range(3):
        batch = propose(strategy, protocol, enabled=True)
        evidence = capture(
            protocol,
            strategy,
            implementation_for(batch, "competence_weight"),
            outcome="invalid_implementation",
        )
        strategy = update(strategy, evidence, protocol)
        observed.append(retries(strategy)[0])
    assert observed == [3, 4, 4]


@pytest.mark.parametrize(
    ("limits", "reserve_changes"),
    [
        ({"implementations": 12}, {}),
        ({"retries": 6}, {}),
        ({"overhead_units": 21}, {}),
        ({"implementations": 14}, {"implementations": 2}),
        ({"retries": 8}, {"retries": 2}),
        ({"overhead_units": 23}, {"overhead_units": 4}),
    ],
)
def test_revised_strategy_fits_construction_caps_and_confirmation_reserve(limits, reserve_changes):
    protocol = protocol_fixture()
    protocol = replace(
        protocol,
        budget=replace(
            protocol.budget,
            **limits,
            confirmation_reserve=replace(protocol.budget.confirmation_reserve, **reserve_changes),
        ),
    )
    parent = initial_strategy(protocol)
    initial = propose(parent, protocol, enabled=True)
    evidence = capture(
        protocol,
        parent,
        implementation_for(initial, "competence_weight"),
        outcome="invalid_implementation",
    )[:1]
    child = update(parent, evidence, protocol)
    batch = propose(child, protocol, enabled=True)
    assert counts(child) == (2, 2, 2)
    assert retries(child) == (3, 1, 2)
    assert len(batch.implementations) == 12
    reservation = reserve(
        new_budget(protocol, enabled=True),
        "next-generation",
        batch.generation_overhead,
        enabled=True,
    )
    assert reservation.pending == batch.generation_overhead
    assert "construction_budget: component_mix retries 2->1" in child.justification


@pytest.mark.parametrize(
    ("operator", "expected"),
    [
        ("competence_weight", (3, 1, 2)),
        ("component_mix", (1, 3, 2)),
        ("conditional_check", (1, 2, 3)),
    ],
)
def test_construction_retry_trims_use_lexical_ties(operator, expected):
    protocol = protocol_fixture()
    protocol = replace(protocol, budget=replace(protocol.budget, implementations=12))
    parent = initial_strategy(protocol)
    batch = propose(parent, protocol, enabled=True)
    evidence = capture(
        protocol, parent, implementation_for(batch, operator), outcome="invalid_implementation"
    )[:1]
    child = update(parent, evidence, protocol)
    assert retries(child) == expected
    assert len(propose(child, protocol, enabled=True).implementations) == 12


def test_construction_fit_preserves_redistributed_counts_and_skips_retry_floor():
    protocol = protocol_fixture()
    protocol = replace(protocol, budget=replace(protocol.budget, implementations=12))
    parent = initial_strategy(protocol)
    first = propose(parent, protocol, enabled=True)
    failed = capture(
        protocol,
        parent,
        implementation_for(first, "competence_weight"),
        outcome="invalid_implementation",
    )[:1]
    child = update(parent, failed, protocol)
    second = propose(child, protocol, enabled=True)
    evidence = (
        capture(protocol, child, implementation_for(second, "component_mix"))
        + capture(
            protocol,
            child,
            implementation_for(second, "competence_weight"),
            outcome="invalid_implementation",
        )[:1]
    )
    revised = update(child, evidence, protocol)
    assert counts(revised) == (2, 3, 1)
    assert retries(revised) == (4, 1, 1)
    assert len(propose(revised, protocol, enabled=True).implementations) == 12
    assert "construction_budget: conditional_check retries 2->1" in revised.justification


def test_fitting_adaptation_keeps_normal_retry_decision_and_identity():
    protocol = protocol_fixture()
    parent = initial_strategy(protocol)
    batch = propose(parent, protocol, enabled=True)
    evidence = capture(
        protocol,
        parent,
        implementation_for(batch, "competence_weight"),
        outcome="invalid_implementation",
    )
    child = update(parent, evidence, protocol)
    assert counts(child) == (2, 2, 2) and retries(child) == (3, 2, 2)
    assert "construction_budget" not in child.justification
    assert len(propose(child, protocol, enabled=True).implementations) == 14
    resumed = SearchStrategy.from_dict(child.to_dict())
    assert resumed.id == child.id
    assert propose(resumed, protocol, enabled=True) == propose(child, protocol, enabled=True)


def test_capacity_limited_updates_preserve_bounds_order_and_clock_independent_identity():
    protocol = protocol_fixture()
    protocol = replace(protocol, budget=replace(protocol.budget, implementations=12))
    parent = initial_strategy(protocol)
    batch = propose(parent, protocol, enabled=True)
    evidence = capture(
        protocol,
        parent,
        implementation_for(batch, "competence_weight"),
        outcome="invalid_implementation",
    )
    left = update(parent, evidence, protocol)
    alternative = tuple(
        replace(e, id=e.id + "-other-clock", usage=replace(e.usage, elapsed_seconds=0.3))
        for e in reversed(evidence)
    )
    right = update(parent, alternative, protocol)
    assert left.id == right.id
    assert left.history_source_refs != right.history_source_refs
    assert propose(left, protocol, enabled=True) == propose(right, protocol, enabled=True)
    assert SearchStrategy.from_dict(left.to_dict()) == left
    observed = []
    strategy = parent
    for _ in range(3):
        batch = propose(strategy, protocol, enabled=True)
        evidence = capture(
            protocol,
            strategy,
            implementation_for(batch, "competence_weight"),
            outcome="invalid_implementation",
        )[:1]
        strategy = update(strategy, evidence, protocol)
        observed.append(retries(strategy))
        assert sum(counts(strategy)) == 6
        assert all(1 <= a.count <= 8 and 1 <= a.retries <= 4 for a in strategy.allocations)
        assert len(propose(strategy, protocol, enabled=True).implementations) <= 12
    assert observed == [(3, 1, 2), (4, 1, 1), (4, 1, 1)]


def test_construction_fit_does_not_confer_remaining_whole_run_budget():
    protocol = protocol_fixture()
    protocol = replace(protocol, budget=replace(protocol.budget, implementations=12))
    parent = initial_strategy(protocol)
    first = propose(parent, protocol, enabled=True)
    spent = reserve(
        new_budget(protocol, enabled=True),
        "first-generation",
        first.generation_overhead,
        enabled=True,
    )
    evidence = capture(
        protocol,
        parent,
        implementation_for(first, "competence_weight"),
        outcome="invalid_implementation",
    )[:1]
    next_batch = propose(update(parent, evidence, protocol), protocol, enabled=True)
    with pytest.raises(ValueError):
        reserve(spent, "next-generation", next_batch.generation_overhead, enabled=True)


def test_discovery_needs_all_pairs_under_one_comparison_digest():
    protocol = protocol_fixture()
    parent = initial_strategy(protocol)
    batch = propose(parent, protocol, enabled=True)
    implementation = implementation_for(batch, "competence_weight")
    first = capture(protocol, parent, implementation)
    second = capture(protocol, parent, implementation, observation_suffix="-independent-repeat")
    assert first[0].comparison.decision == second[0].comparison.decision == "eligible"
    assert record_digest(first[0].comparison) != record_digest(second[0].comparison)
    mixed = first[:2] + second[2:]
    assert len({(e.source_id, e.seed) for e in mixed}) == 4
    incomplete = update(parent, mixed, protocol)
    assert counts(incomplete) == counts(parent)
    assert retries(incomplete)[0] == 3
    complete = update(parent, first, protocol)
    assert counts(complete)[0] > counts(parent)[0]
    assert retries(complete)[0] == 1


def test_equal_efficiency_uses_lexical_ties_and_empty_history_keeps_distribution():
    protocol = protocol_fixture()
    parent = initial_strategy(protocol)
    empty = update(parent, (), protocol)
    assert empty.generation == 1 and counts(empty) == counts(parent)
    assert retries(empty) == retries(parent)
    batch = propose(parent, protocol, enabled=True)
    evidence = sum(
        (capture(protocol, parent, implementation_for(batch, op)) for op in OPERATORS), ()
    )
    first = update(parent, evidence, protocol)
    reordered = update(parent, tuple(reversed(evidence)), protocol)
    assert first.id == reordered.id and first.allocations == reordered.allocations
    assert counts(first) == (3, 2, 1)


@pytest.mark.parametrize(
    ("outcome", "want_retry"),
    [
        ("invalid_implementation", 3),
        ("unsupported_backend", 3),
        ("verifier_failure", 3),
        ("insufficient_budget", 1),
        ("inconclusive", 3),
        ("adverse", 1),
    ],
)
def test_failure_categories_do_not_turn_invalid_implementations_into_adverse_theory(
    outcome, want_retry
):
    protocol = protocol_fixture()
    parent = initial_strategy(protocol)
    batch = propose(parent, protocol, enabled=True)
    evidence = capture(
        protocol, parent, implementation_for(batch, "competence_weight"), outcome=outcome, gain=-0.2
    )
    child = update(parent, evidence, protocol)
    assert counts(child) == counts(parent)
    assert retries(child)[0] == want_retry
    assert len(child.history_source_refs) == 4


@pytest.mark.parametrize("gain", [0.0, 0.03, 0.05])
def test_supported_string_and_noninferiority_are_not_positive_discovery(gain):
    protocol = protocol_fixture()
    parent = initial_strategy(protocol)
    implementation = implementation_for(
        propose(parent, protocol, enabled=True), "competence_weight"
    )
    evidence = capture(protocol, parent, implementation, gain=gain)
    child = update(parent, evidence, protocol)
    assert counts(child) == counts(parent)
    assert retries(child)[0] == 3


def test_repeated_seed_captures_cannot_inflate_independent_discoveries():
    protocol = protocol_fixture()
    parent = initial_strategy(protocol)
    batch = propose(parent, protocol, enabled=True)
    a = capture(protocol, parent, implementation_for(batch, "competence_weight"))
    b = capture(protocol, parent, implementation_for(batch, "component_mix"))
    repeated = tuple(replace(e, id=e.id + f"-repeat-{n}") for n in range(4) for e in a)
    child = update(parent, a + repeated + b, protocol)
    assert counts(child)[1] > counts(child)[0]
    partial = update(parent, a[:1], protocol)
    assert counts(partial) == counts(parent) and retries(partial)[0] == 3


def test_failed_attempt_cost_and_late_realization_remain_in_allocation():
    protocol = protocol_fixture()
    parent = initial_strategy(protocol)
    batch = propose(parent, protocol, enabled=True)
    failed = capture(
        protocol,
        parent,
        implementation_for(batch, "competence_weight"),
        outcome="invalid_implementation",
    )
    late = capture(protocol, parent, implementation_for(batch, "competence_weight", 1))
    other = capture(protocol, parent, implementation_for(batch, "component_mix"))
    cheap = update(parent, failed + late + other, protocol)
    expensive = tuple(replace(e, usage=replace(e.usage, tokens=1000)) for e in failed)
    costly = update(parent, expensive + late + other, protocol)
    assert counts(cheap)[0] >= 2
    assert counts(costly)[1] > counts(costly)[0]
    assert retries(costly)[0] == 3
    assert len(costly.history_source_refs) == 12


def test_clock_telemetry_changes_raw_provenance_but_not_proposal_identity():
    protocol = protocol_fixture()
    parent = initial_strategy(protocol)
    implementation = implementation_for(
        propose(parent, protocol, enabled=True), "competence_weight"
    )
    a = capture(protocol, parent, implementation)
    b = tuple(
        replace(e, id=e.id + "-clock", usage=replace(e.usage, elapsed_seconds=1.25, dollars=0.3))
        for e in a
    )
    left, right = update(parent, a, protocol), update(parent, b, protocol)
    assert record_digest(left) != record_digest(right)
    assert left.history_source_refs != right.history_source_refs
    assert left.id == right.id
    assert propose(left, protocol, enabled=True) == propose(right, protocol, enabled=True)
    # The distinction survives another generation's raw parent and strategy bindings.
    next_impl = implementation_for(propose(left, protocol, enabled=True), "component_mix")
    ea, eb = capture(protocol, left, next_impl), capture(protocol, right, next_impl)
    grand_left, grand_right = update(left, ea, protocol), update(right, eb, protocol)
    assert grand_left.id == grand_right.id
    assert propose(grand_left, protocol, enabled=True) == propose(
        grand_right, protocol, enabled=True
    )


def test_clock_derived_failure_receipts_do_not_change_semantic_history():
    protocol = protocol_fixture()
    parent = initial_strategy(protocol)
    implementation = implementation_for(
        propose(parent, protocol, enabled=True), "competence_weight"
    )
    a = capture(protocol, parent, implementation, outcome="adverse", protected=False)
    b = capture(
        protocol,
        parent,
        implementation,
        outcome="adverse",
        protected=False,
        observation_suffix="-different-clock",
        elapsed=1.0,
    )
    assert a[0].comparison.failure_ids != b[0].comparison.failure_ids
    left, right = update(parent, a, protocol), update(parent, b, protocol)
    assert left.history_source_refs != right.history_source_refs
    assert left.id == right.id
    assert propose(left, protocol, enabled=True) == propose(right, protocol, enabled=True)


def test_no_auth_forged_approval_and_mutating_host_produce_no_revision():
    protocol = protocol_fixture()
    parent = initial_strategy(protocol)
    implementation = implementation_for(
        propose(parent, protocol, enabled=True), "competence_weight"
    )
    evidence = capture(protocol, parent, implementation)
    for auth in (None, lambda _: 1, lambda _: {"approved": True}, lambda _: False):
        assert update_strategy(parent, evidence, protocol, authenticate=auth, enabled=True) is None

    def mutate(packet):
        packet["evidence"][0]["usage"]["overhead_units"] = 0
        return True

    assert update_strategy(parent, evidence, protocol, authenticate=mutate, enabled=True) is None
    with pytest.raises(ValueError):
        DevelopmentEvidence.from_dict({**evidence[0].to_dict(), "approved": True})
    relabeled = (replace(evidence[0], outcome="adverse"), *evidence[1:])
    assert (
        update_strategy(
            parent,
            relabeled,
            protocol,
            authenticate=review(parent, evidence, protocol),
            enabled=True,
        )
        is None
    )


def test_host_cannot_mutate_retained_original_records_during_detached_review():
    protocol = protocol_fixture()
    parent = initial_strategy(protocol)
    implementation = implementation_for(
        propose(parent, protocol, enabled=True), "competence_weight"
    )
    evidence = capture(protocol, parent, implementation)

    def mutate_original(packet):
        object.__setattr__(evidence[0].usage, "overhead_units", -1)
        return True

    assert (
        update_strategy(parent, evidence, protocol, authenticate=mutate_original, enabled=True)
        is None
    )


def test_adverse_label_cannot_resolve_underpowered_or_missing_protected_evidence():
    protocol = protocol_fixture()
    parent = initial_strategy(protocol)
    implementation = implementation_for(
        propose(parent, protocol, enabled=True), "competence_weight"
    )
    evidence = capture(protocol, parent, implementation, outcome="adverse")
    for comparison in (
        replace(evidence[0].comparison, protected_status="unknown", decision="inconclusive"),
        replace(
            evidence[0].comparison,
            decision="inconclusive",
            coordinates=tuple(
                replace(c, support=1, missing=True, reasons=("insufficient_clusters",))
                for c in evidence[0].comparison.coordinates
            ),
        ),
    ):
        changed = tuple(
            replace(e, comparison=comparison, objective_changes=comparison.coordinates)
            for e in evidence
        )
        child = update(parent, changed, protocol)
        assert retries(child)[0] == 3 and counts(child) == counts(parent)


@pytest.mark.parametrize(
    "changes",
    [
        {"source_id": "borrowed"},
        {"source_digest": "f" * 64},
        {"family_id": "borrowed"},
        {"strategy_digest": "f" * 64},
        {"implementation_digest": "f" * 64},
        {"protocol_digest": "f" * 64},
        {"generation": 1},
        {"seed": 99},
        {"seed": None},
        {"model_id": "borrowed"},
        {"harness_id": "borrowed"},
        {"checkpoint_digest": "f" * 64},
        {"operator": "component_mix"},
        {"source_split": "meta_development"},
        {"comparison": None},
        {"usage": ResourceUsage(rollouts=1)},
    ],
)
def test_unknown_future_role_candidate_and_missing_cost_bindings_are_rejected(changes):
    protocol = protocol_fixture()
    parent = initial_strategy(protocol)
    implementation = implementation_for(
        propose(parent, protocol, enabled=True), "competence_weight"
    )
    evidence = capture(protocol, parent, implementation)
    changed = (replace(evidence[0], **changes), *evidence[1:])
    with pytest.raises(ValueError):
        update(parent, changed, protocol)


def test_duplicate_ids_prior_ids_and_borrowed_comparisons_are_rejected():
    protocol = protocol_fixture()
    parent = initial_strategy(protocol)
    batch = propose(parent, protocol, enabled=True)
    evidence = capture(protocol, parent, implementation_for(batch, "competence_weight"))
    with pytest.raises(ValueError):
        update(parent, evidence + evidence[:1], protocol)
    borrowed = capture(protocol, parent, implementation_for(batch, "component_mix"))[0].comparison
    with pytest.raises(ValueError):
        update(parent, (replace(evidence[0], comparison=borrowed), *evidence[1:]), protocol)
    child = update(parent, evidence, protocol)
    current = capture(
        protocol, child, implementation_for(propose(child, protocol, enabled=True), "component_mix")
    )
    with pytest.raises(ValueError):
        update(child, (replace(current[0], id=evidence[0].id), *current[1:]), protocol)


def test_missing_underpowered_and_failed_protected_comparisons_do_not_gain_allocation():
    protocol = protocol_fixture()
    parent = initial_strategy(protocol)
    implementation = implementation_for(
        propose(parent, protocol, enabled=True), "competence_weight"
    )
    evidence = capture(protocol, parent, implementation)
    comparison = evidence[0].comparison
    for change in (
        {"protected_status": "failed", "decision": "regression"},
        {"protected_status": "unknown", "decision": "inconclusive"},
        {
            "decision": "inconclusive",
            "coordinates": tuple(
                replace(c, support=1, missing=True, reasons=("insufficient_clusters",))
                for c in comparison.coordinates
            ),
        },
    ):
        altered = replace(comparison, **change)
        altered_evidence = tuple(
            replace(e, comparison=altered, objective_changes=altered.coordinates) for e in evidence
        )
        child = update(parent, altered_evidence, protocol)
        assert counts(child) == counts(parent)


def test_hidden_labels_have_no_accepted_history_path():
    protocol = protocol_fixture()
    parent = initial_strategy(protocol)
    implementation = implementation_for(
        propose(parent, protocol, enabled=True), "competence_weight"
    )
    evidence = capture(protocol, parent, implementation)
    hidden = next(s for s in protocol.sources if s.split == "confirmation")
    regression = next(s for s in protocol.sources if s.split == "regression")
    for source in (hidden, regression):
        for label in ("supported", "adverse"):
            with pytest.raises(ValueError):
                replace(
                    evidence[0],
                    source_id=source.source_id,
                    source_digest=source.content_digest,
                    family_id=source.family_id,
                    source_split=source.split,
                    source_restriction=source.restriction,
                    outcome=label,
                )
        ref = SourceReference(content_digest=source.content_digest, restriction=source.restriction)
        with pytest.raises(ValueError):
            replace(parent, history_source_refs=(ref,), source_restriction=source.restriction)
    assert frozen_control(parent, protocol, enabled=True) == parent
    assert no_memory_control(protocol, enabled=True) == initial_strategy(protocol)


def test_same_history_resume_identity_and_protocol_change_rejection():
    protocol = protocol_fixture()
    parent = initial_strategy(protocol)
    implementation = implementation_for(
        propose(parent, protocol, enabled=True), "competence_weight"
    )
    evidence = capture(protocol, parent, implementation)
    child = update(parent, evidence, protocol)
    resumed = SearchStrategy.from_dict(child.to_dict())
    assert resumed.id == child.id
    assert propose(resumed, protocol, enabled=True) == propose(child, protocol, enabled=True)
    with pytest.raises(ValueError):
        propose(child, replace(protocol, checkpoint_digest="f" * 64), enabled=True)
    with pytest.raises(ValueError):
        propose(replace(child, parent_semantic_digest=None), protocol, enabled=True)


def test_generation_depth_and_generation_resource_caps_fail_closed():
    protocol = protocol_fixture()
    for limits in ({"max_generations": 1}, {"max_depth": 1, "max_generations": 3}):
        limited = replace(protocol, budget=replace(protocol.budget, **limits))
        strategy = initial_strategy(limited)
        strategy = update(strategy, (), limited) if limits["max_generations"] > 1 else strategy
        with pytest.raises(ValueError):
            update(strategy, (), limited)
    for limits in ({"proposals": 5}, {"implementations": 11}, {"overhead_units": 19}):
        limited = replace(protocol, budget=replace(protocol.budget, **limits))
        with pytest.raises(ValueError):
            initial_strategy(limited)
    too_large = replace(protocol, budget=replace(protocol.budget, tokens=1000001))
    with pytest.raises(ValueError):
        initial_strategy(too_large)


def test_enabled_requires_exact_records_and_rejects_tampered_distribution():
    protocol = protocol_fixture()
    strategy = initial_strategy(protocol)
    for args in ((object(), protocol), (strategy, object())):
        with pytest.raises(ValueError):
            propose(*args, enabled=True)
    with pytest.raises(ValueError):
        propose(replace(strategy, id="f" * 64), protocol, enabled=True)
    with pytest.raises(ValueError):
        propose(
            replace(
                strategy,
                allocations=(replace(strategy.allocations[0], count=9), *strategy.allocations[1:]),
            ),
            protocol,
            enabled=True,
        )
    with pytest.raises(ValueError):
        update_strategy(strategy, [], protocol, enabled=True)


def test_grouped_feedback_keeps_complete_members_and_bounds_without_flat_expansion_packet() -> None:
    from evaluation.rmro.strategy import EvidenceGroup, update_strategy_grouped

    protocol = protocol_fixture()
    strategy = initial_strategy(protocol)
    batch = propose(strategy, protocol, enabled=True)
    groups = []
    for implementation in batch.implementations:
        rows = capture(protocol, strategy, implementation)
        groups.append(
            EvidenceGroup(
                id="group-" + implementation.id,
                implementation_digest=record_digest(implementation),
                comparison=rows[0].comparison,
                members=tuple(replace(r, comparison=None, objective_changes=()) for r in rows),
            )
        )
    groups = tuple(groups)
    packets = []

    def current_review(packet: dict[str, Any]) -> bool:
        packets.append(packet)
        if packet["purpose"] == "strategy_feedback_group":
            return packet["group"] in [g.to_dict() for g in groups]
        return packet == {
            "purpose": "strategy_grouped_update",
            "protocol": protocol.to_dict(),
            "strategy": strategy.to_dict(),
            "proposal_batch": batch.to_dict(),
            "group_digests": [record_digest(g) for g in groups],
        }

    child = update_strategy_grouped(
        strategy, groups, protocol, authenticate=current_review, enabled=True
    )
    assert child is not None
    flat = tuple(
        replace(member, comparison=group.comparison, objective_changes=group.comparison.coordinates)
        for group in groups
        for member in group.members
    )
    flat_child = update_strategy(
        strategy, flat, protocol, authenticate=review(strategy, flat, protocol), enabled=True
    )
    assert flat_child is not None
    assert flat_child.allocations == child.allocations
    assert flat_child.generation == child.generation
    assert flat_child.justification == child.justification
    assert len(packets) == 13
    assert len(child.history_evidence_ids) == 12
    assert child.history_evidence_ids == tuple(sorted(g.id for g in groups))
    assert all(len(g.members) == 4 for g in groups)
    assert (
        update_strategy_grouped(
            strategy,
            groups,
            protocol,
            authenticate=lambda p: p["purpose"] != "strategy_grouped_update",
            enabled=True,
        )
        is None
    )
    with pytest.raises(ValueError, match="complete|roster"):
        update_strategy_grouped(
            strategy,
            (replace(groups[0], members=groups[0].members[:-1]), *groups[1:]),
            protocol,
            authenticate=current_review,
            enabled=True,
        )
    foreign = replace(groups[0].members[0], seed=99)
    with pytest.raises(ValueError, match="binding|roster"):
        update_strategy_grouped(
            strategy,
            (replace(groups[0], members=(foreign, *groups[0].members[1:])), *groups[1:]),
            protocol,
            authenticate=current_review,
            enabled=True,
        )


def test_grouped_update_rejects_cumulative_cost_duplicates_and_cross_callback_mutation() -> None:
    from evaluation.rmro.strategy import EvidenceGroup, update_strategy_grouped

    protocol = protocol_fixture()
    strategy = initial_strategy(protocol)
    batch = propose(strategy, protocol, enabled=True)
    groups = []
    for implementation in batch.implementations:
        rows = capture(protocol, strategy, implementation)
        groups.append(
            EvidenceGroup(
                id="group-" + implementation.id,
                implementation_digest=record_digest(implementation),
                comparison=rows[0].comparison,
                members=tuple(replace(r, comparison=None, objective_changes=()) for r in rows),
            )
        )
    groups = tuple(groups)
    calls = []

    free_member = replace(groups[0].members[0], usage=ResourceUsage(overhead_units=0))
    mixed = (
        replace(groups[0], members=(free_member, *groups[0].members[1:])),
        *groups[1:],
    )
    with pytest.raises(ValueError, match="reservation requires positive overhead"):
        update_strategy_grouped(strategy, mixed, protocol, enabled=True)

    def mutation(packet: dict[str, Any]) -> bool:
        calls.append(packet["purpose"])
        if len(calls) == 2:
            object.__setattr__(groups[0].members[0], "seed", 99)
        return True

    assert (
        update_strategy_grouped(strategy, groups, protocol, authenticate=mutation, enabled=True)
        is None
    )
    object.__setattr__(groups[0].members[0], "seed", 7)
    duplicate = replace(groups[1].members[0], id=groups[0].members[0].id)
    with pytest.raises(ValueError, match="duplicate|binding"):
        update_strategy_grouped(
            strategy,
            (
                groups[0],
                replace(groups[1], members=(duplicate, *groups[1].members[1:])),
                *groups[2:],
            ),
            protocol,
            enabled=True,
        )
    expensive = tuple(
        replace(
            g, members=tuple(replace(m, usage=replace(m.usage, rollouts=100)) for m in g.members)
        )
        for g in groups
    )
    with pytest.raises(ValueError, match="cap exhausted"):
        update_strategy_grouped(strategy, expensive, protocol, enabled=True)


def test_nullable_confirmation_bindings_preserve_legacy_history_and_proposal_settings(
    monkeypatch: Any,
) -> None:
    from evaluation.causal_records import content_digest
    from evaluation.rmro import strategy as owner
    from evaluation.rmro.records import RESOURCE_COUNTS

    protocol = protocol_fixture()
    strategy = initial_strategy(protocol)
    batch = propose(strategy, protocol, enabled=True)
    implementation = batch.implementations[0]
    evidence = capture(protocol, strategy, implementation)

    def legacy_projection(row: Any, strategy_id: str) -> str:
        # BASE's exact development semantic projection, applied to the old schema.
        data = row.to_dict()
        data.pop("id")
        data["strategy_digest"] = strategy_id
        data["usage"] = {name: getattr(row.usage, name) for name in RESOURCE_COUNTS}
        if data["comparison"] is not None:
            data["comparison"].pop("confirmation_plan_digest")
            data["comparison"].pop("familywise_divisor")
            data["comparison"].pop("id")
            data["comparison"]["failure_count"] = len(data["comparison"].pop("failure_ids"))
        return content_digest(data)

    expected = tuple(legacy_projection(row, strategy.id) for row in evidence)
    actual = tuple(owner._semantic_evidence(row, strategy.id) for row in evidence)
    assert actual == expected
    current = update_strategy(
        strategy,
        evidence,
        protocol,
        authenticate=review(strategy, evidence, protocol),
        enabled=True,
    )
    monkeypatch.setattr(owner, "_semantic_evidence", legacy_projection)
    legacy = update_strategy(
        strategy,
        evidence,
        protocol,
        authenticate=review(strategy, evidence, protocol),
        enabled=True,
    )
    assert current.to_dict() == legacy.to_dict()
    assert current.history_semantic_digests == legacy.history_semantic_digests
    assert (
        propose(current, protocol, enabled=True).to_dict()
        == propose(legacy, protocol, enabled=True).to_dict()
    )
