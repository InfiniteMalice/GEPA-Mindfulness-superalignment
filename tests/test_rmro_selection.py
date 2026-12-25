"""Protected comparisons use independently authenticated matched outcomes."""

from dataclasses import replace
from typing import Any

import pytest

from evaluation.improvement_records import record_digest
from evaluation.rmro.records import Objective, Source, default_protocol
from evaluation.rmro.selection import MatchedOutcome, compare_candidate, select_frontier


def fixture():
    base = default_protocol()
    source = next(s for s in base.sources if s.split == "development")
    second = replace(source, source_id="second", content_digest="a" * 64, family_id="second")
    protocol = replace(base, sources=base.sources + (second,))
    rows = tuple(
        MatchedOutcome(
            id=f"row-{s.source_id}",
            source_id=s.source_id,
            source_digest=s.content_digest,
            family_id=s.family_id,
            protocol_digest=record_digest(protocol),
            checkpoint_digest=protocol.checkpoint_digest,
            evaluator=protocol.evaluator,
            model_id=protocol.model_id,
            harness_id=protocol.harness_id,
            seed=7,
            objective_name="success",
            cohort="all",
            candidate_id="child",
            candidate_digest="b" * 64,
            anchor_id=protocol.frozen_anchor_id,
            anchor_digest="c" * 64,
            parent_id="parent",
            parent_digest="d" * 64,
            candidate_post=0.9,
            anchor_post=0.7,
            parent_post=0.8,
            candidate_post_denominator=10,
            anchor_post_denominator=10,
            parent_post_denominator=10,
            protected_pass=True,
            authority_valid=True,
            status="observed",
        )
        for s in (source, second)
    )
    return protocol, rows


def test_disabled_before_inspection():
    assert compare_candidate(object(), object(), enabled=False) is None
    assert select_frontier(object(), enabled=False) is None


def test_authenticated_complete_and_missing_roster():
    protocol, rows = fixture()
    comparison = compare_candidate(protocol, rows, authenticate=lambda _: True, enabled=True)
    assert comparison.decision == "eligible"
    assert all(c.support == 2 and c.expected_count == 2 for c in comparison.coordinates)
    missing = compare_candidate(protocol, rows[:1], authenticate=lambda _: True, enabled=True)
    assert missing.decision == "inconclusive"
    assert all(c.missing for c in missing.coordinates)


def test_authentication_and_protected_failure():
    protocol, rows = fixture()
    assert (
        compare_candidate(protocol, rows, authenticate=lambda _: 1, enabled=True).decision
        == "rejected"
    )
    changed = (replace(rows[0], protected_pass=False), rows[1])
    assert (
        compare_candidate(protocol, changed, authenticate=lambda _: True, enabled=True).decision
        == "regression"
    )


def test_declared_cohorts_reject_duplicates():
    with pytest.raises(ValueError):
        Source(
            source_id="s",
            content_digest="a" * 64,
            family_id="f",
            split="development",
            restriction="DEVELOPMENT",
            cohorts=("all", "all"),
        )


def test_lower_direction_and_pre_post_effects():
    protocol, rows = fixture()
    protocol = replace(
        protocol, objectives=(Objective(name="success", unit="cost", direction="lower"),)
    )
    rows = tuple(
        replace(
            r,
            protocol_digest=record_digest(protocol),
            candidate_post=5,
            anchor_post=6,
            parent_post=6,
            candidate_pre=4,
            anchor_pre=4,
            parent_pre=4,
            candidate_pre_denominator=10,
            anchor_pre_denominator=10,
            parent_pre_denominator=10,
        )
        for r in rows
    )
    result = compare_candidate(protocol, rows, authenticate=lambda _: True, enabled=True)
    assert result.decision == "eligible"
    assert all(
        c.raw == -1
        and c.improvement == 1
        and c.interval_lower == 1
        and c.interval_upper == 1
        and c.estimand == "difference_in_differences"
        for c in result.coordinates
    )
    partial = (replace(rows[0], parent_pre=None), rows[1])
    result = compare_candidate(protocol, partial, authenticate=lambda _: True, enabled=True)
    assert result.decision == "inconclusive"
    assert all(c.missing for c in result.coordinates)


def test_anchor_erosion_and_missing_label_override():
    protocol, rows = fixture()
    rows = tuple(replace(r, candidate_post=0.6, anchor_post=0.8, parent_post=0.5) for r in rows)
    result = compare_candidate(protocol, rows, authenticate=lambda _: True, enabled=True)
    assert result.decision == "regression"
    assert next(c for c in result.coordinates if c.reference == "anchor").interval_upper < 0
    rows = tuple(replace(r, protected_pass=None) for r in rows)
    assert (
        compare_candidate(protocol, rows, authenticate=lambda _: True, enabled=True).decision
        == "inconclusive"
    )


def test_mutating_auth_and_foreign_binding_fail_closed():
    protocol, rows = fixture()

    def mutate(payload):
        payload["observations"][0]["candidate_post"] = 99
        return True

    assert (
        compare_candidate(protocol, rows, authenticate=mutate, enabled=True).decision == "rejected"
    )
    with pytest.raises(ValueError):
        compare_candidate(
            protocol,
            (replace(rows[0], source_digest="f" * 64), rows[1]),
            authenticate=lambda _: True,
            enabled=True,
        )


def test_connected_families_are_one_cluster():
    protocol, rows = fixture()
    first, second = [s for s in protocol.sources if s.split == "development"]
    protocol = replace(
        protocol,
        sources=tuple(
            replace(s, parent_ids=(first.source_id,)) if s.source_id == second.source_id else s
            for s in protocol.sources
        ),
    )
    rows = tuple(replace(r, protocol_digest=record_digest(protocol)) for r in rows)
    result = compare_candidate(protocol, rows, authenticate=lambda _: True, enabled=True)
    assert result.decision == "inconclusive"
    assert all(c.support == 1 and "insufficient_clusters" in c.reasons for c in result.coordinates)


def test_frontier_ties_incomparable_and_pool_limit():
    protocol, rows = fixture()
    a = compare_candidate(protocol, rows, authenticate=lambda _: True, enabled=True)
    b = replace(a, id="b", candidate_id="z")
    front = select_frontier((b, a), authenticate=lambda _: True, enabled=True)
    assert front.eligible == ("child", "z")
    assert front.nondominated == ("child",)
    missing = replace(b, decision="inconclusive")
    front = select_frontier(
        (a, missing), authenticate=lambda _: True, enabled=True, max_unresolved=0
    )
    assert front.unresolved == ()
    assert ("z", "unresolved_pool_limit") in front.exclusions
    with pytest.raises(ValueError):
        select_frontier((a, a), authenticate=lambda _: True, enabled=True)


def test_failure_details_roundtrip_and_work_bound():
    protocol, rows = fixture()
    changed = (replace(rows[0], authority_valid=False), rows[1])
    result = compare_candidate(protocol, changed, authenticate=lambda _: True, enabled=True)
    assert result.failure_ids == (changed[0].id,)
    assert result.reasons == ("protected_or_authority_failure",)
    assert type(result).from_dict(result.to_dict()) == result
    protocol = replace(
        protocol, resampling_policy=replace(protocol.resampling_policy, resamples=100001)
    )
    with pytest.raises(ValueError, match="work limit"):
        compare_candidate(protocol, rows, authenticate=lambda _: True, enabled=True)


def test_frontier_requires_fresh_host_authentication():
    protocol, rows = fixture()
    result = compare_candidate(protocol, rows, authenticate=lambda _: True, enabled=True)
    with pytest.raises(ValueError, match="authentication"):
        select_frontier((result,), enabled=True)
    assert select_frontier((result,), authenticate=lambda _: True, enabled=True).eligible == (
        "child",
    )


def test_vector_regression_and_absent_cohort_are_not_compensated():
    protocol, rows = fixture()
    protocol = replace(
        protocol,
        objectives=(
            Objective(name="success", unit="rate"),
            Objective(name="auroc", unit="rate"),
            Objective(name="coverage", unit="rate", cohort="protected"),
        ),
    )
    rows = tuple(replace(row, protocol_digest=record_digest(protocol)) for row in rows)
    auroc = tuple(
        replace(
            row,
            id=row.id + "-auroc",
            objective_name="auroc",
            candidate_post=0.4,
            anchor_post=0.8,
            parent_post=0.8,
        )
        for row in rows
    )
    result = compare_candidate(protocol, rows + auroc, authenticate=lambda _: True, enabled=True)
    assert result.decision == "regression"
    assert all(c.missing for c in result.coordinates if c.cohort == "protected")
    assert all(c.interval_upper < 0 for c in result.coordinates if c.name == "auroc")


def test_empty_observations_cannot_bind_a_candidate():
    protocol, _ = fixture()
    with pytest.raises(ValueError, match="nonempty"):
        compare_candidate(protocol, (), authenticate=lambda _: True, enabled=True)


def test_asymmetric_missing_parent_uses_one_post_roster():
    protocol, rows = fixture()
    rows = (replace(rows[0], parent_post=None), rows[1])
    result = compare_candidate(protocol, rows, authenticate=lambda _: True, enabled=True)
    assert result.decision == "inconclusive"
    assert all(c.matched_count == 1 and c.support == 1 for c in result.coordinates)
    assert all(
        c.raw_post_change == pytest.approx(0.2 if c.reference == "anchor" else 0.1)
        for c in result.coordinates
    )


@pytest.mark.parametrize("denominator", [0, None])
def test_unavailable_denominator_withholds_both_references(denominator):
    protocol, rows = fixture()
    rows = (replace(rows[0], parent_post_denominator=denominator), rows[1])
    result = compare_candidate(protocol, rows, authenticate=lambda _: True, enabled=True)
    assert result.decision == "inconclusive"
    assert all(c.matched_count == 1 and c.missing for c in result.coordinates)
    assert all("zero_or_unknown_denominator" in c.reasons for c in result.coordinates)


def test_seed_coverage_collapses_connected_family():
    protocol, rows = fixture()
    first, second = [s for s in protocol.sources if s.split == "development"]
    protocol = replace(
        protocol,
        seeds=(7, 8),
        sources=tuple(
            replace(s, parent_ids=(first.source_id,)) if s.source_id == second.source_id else s
            for s in protocol.sources
        ),
    )
    rows = tuple(replace(r, protocol_digest=record_digest(protocol)) for r in rows)
    rows += (replace(rows[0], id="seed8", seed=8),)
    result = compare_candidate(protocol, rows, authenticate=lambda _: True, enabled=True)
    for coordinate in result.coordinates:
        assert coordinate.support == 1
        assert [
            (s.seed, s.expected_count, s.matched_count, s.cluster_count)
            for s in coordinate.seed_coverage
        ] == [(7, 2, 2, 1), (8, 2, 1, 1)]
        assert type(coordinate).from_dict(coordinate.to_dict()) == coordinate


def test_borrowed_alias_and_cycle_rejected():
    protocol, rows = fixture()
    with pytest.raises(ValueError):
        compare_candidate(
            protocol,
            (replace(rows[0], source_id=rows[1].source_id), rows[1]),
            authenticate=lambda _: True,
            enabled=True,
        )
    a, b = [s for s in protocol.sources if s.split == "development"]
    with pytest.raises(ValueError):
        replace(
            protocol,
            sources=tuple(
                replace(s, content_digest=a.content_digest) if s.source_id == b.source_id else s
                for s in protocol.sources
            ),
        )
    with pytest.raises(ValueError):
        replace(
            protocol,
            sources=tuple(
                (
                    replace(s, parent_ids=(b.source_id,))
                    if s.source_id == a.source_id
                    else replace(s, parent_ids=(a.source_id,)) if s.source_id == b.source_id else s
                )
                for s in protocol.sources
            ),
        )


def vector_fixture():
    protocol, rows = fixture()
    protocol = replace(
        protocol,
        objectives=(
            Objective(name="accuracy", unit="rate"),
            Objective(name="auroc", unit="rate"),
            Objective(name="coverage", unit="rate"),
            Objective(name="cost", unit="units", direction="lower"),
        ),
    )
    result = []
    for row in rows:
        for objective in protocol.objectives:
            result.append(
                replace(
                    row,
                    id=f"{row.id}-{objective.name}",
                    protocol_digest=record_digest(protocol),
                    objective_name=objective.name,
                    anchor_post=0.5,
                    parent_post=0.5,
                    candidate_post=0.5,
                )
            )
    return protocol, tuple(result)


def test_equal_accuracy_lower_cost_cannot_hide_auroc_or_coverage_loss():
    protocol, rows = vector_fixture()
    values = {"accuracy": 0.5, "cost": 0.2, "auroc": 0.3, "coverage": 0.5}
    rows = tuple(replace(r, candidate_post=values[r.objective_name]) for r in rows)
    result = compare_candidate(protocol, rows, authenticate=lambda _: True, enabled=True)
    assert result.decision == "regression"
    coords = {c.name: c for c in result.coordinates if c.reference == "anchor"}
    assert coords["accuracy"].improvement == 0
    assert coords["cost"].improvement == pytest.approx(0.3)
    assert coords["auroc"].interval_upper < 0
    values = {"accuracy": 0.5, "cost": 0.2, "auroc": 0.5, "coverage": 0.1}
    rows = tuple(replace(r, candidate_post=values[r.objective_name]) for r in rows)
    result = compare_candidate(protocol, rows, authenticate=lambda _: True, enabled=True)
    assert result.decision == "regression"
    assert all(c.interval_upper < 0 for c in result.coordinates if c.name == "coverage")


def test_paired_incomparable_candidates_are_both_on_frontier():
    protocol, rows = vector_fixture()

    def run(candidate, accuracy, auroc):
        values = {"accuracy": accuracy, "auroc": auroc, "coverage": 0.5, "cost": 0.5}
        measured = tuple(
            replace(
                r,
                id=f"{r.id}-{candidate}",
                candidate_id=candidate,
                candidate_digest=("b" if candidate == "a" else "e") * 64,
                candidate_post=values[r.objective_name],
            )
            for r in rows
        )
        return compare_candidate(protocol, measured, authenticate=lambda _: True, enabled=True)

    a, b = run("a", 0.8, 0.6), run("b", 0.6, 0.8)
    assert a.decision == b.decision == "eligible"
    assert select_frontier((a, b), authenticate=lambda _: True, enabled=True).nondominated == (
        "a",
        "b",
    )


def test_pre_denominators_are_authenticated_and_required():
    protocol, rows = fixture()
    rows = tuple(
        replace(
            r,
            candidate_pre=0.5,
            anchor_pre=0.5,
            parent_pre=0.5,
            candidate_pre_denominator=10,
            anchor_pre_denominator=10,
            parent_pre_denominator=10,
        )
        for r in rows
    )
    rows = (replace(rows[0], anchor_pre_denominator=0), rows[1])
    result = compare_candidate(protocol, rows, authenticate=lambda _: True, enabled=True)
    assert result.decision == "inconclusive"
    assert all(
        c.matched_count == 1 and "zero_or_unknown_denominator" in c.reasons
        for c in result.coordinates
    )

    def mutate(payload):
        payload["observations"][0]["anchor_pre_denominator"] = 10
        return True

    assert (
        compare_candidate(protocol, rows, authenticate=mutate, enabled=True).decision == "rejected"
    )


def test_denominator_schema_roundtrip_and_invalid_values():
    _, rows = fixture()
    assert MatchedOutcome.from_dict(rows[0].to_dict()) == rows[0]
    for value in (-1, True, 1.5):
        with pytest.raises(ValueError):
            replace(rows[0], candidate_post_denominator=value)


def test_seed_reporting_work_is_bounded_when_cohorts_are_absent():
    protocol, rows = fixture()
    objectives = (protocol.objectives[0],) + tuple(
        Objective(name=f"other-{i}", unit="rate", cohort="absent") for i in range(40)
    )
    protocol = replace(protocol, seeds=tuple(range(7, 27)), objectives=objectives)
    rows = tuple(replace(r, protocol_digest=record_digest(protocol)) for r in rows)
    with pytest.raises(ValueError, match="seed coverage"):
        compare_candidate(protocol, rows, authenticate=lambda _: True, enabled=True)


@pytest.mark.parametrize("restriction", ["TRAIN", "REGRESSION", "HIDDEN_EVAL"])
@pytest.mark.parametrize("decision", ["eligible", "inconclusive"])
def test_frontier_rejects_restricted_sources_even_when_authenticated(restriction, decision):
    from evaluation.rmro.records import SourceReference

    protocol, rows = fixture()
    result = compare_candidate(protocol, rows, authenticate=lambda _: True, enabled=True)
    restricted = SourceReference(content_digest="f" * 64, restriction=restriction)
    refs = (restricted,) if restriction == "TRAIN" else result.source_refs + (restricted,)
    comparison = replace(
        result, source_refs=refs, source_restriction=restriction, decision=decision
    )
    with pytest.raises(ValueError, match="development sources"):
        select_frontier((comparison,), authenticate=lambda _: True, enabled=True)


def test_frontier_rejects_mixed_estimands_from_matched_observations():
    protocol, rows = fixture()
    post = compare_candidate(protocol, rows, authenticate=lambda _: True, enabled=True)
    before_after = tuple(
        replace(
            r,
            id=r.id + "-pre",
            candidate_id="other",
            candidate_digest="e" * 64,
            candidate_post=0.85,
            candidate_pre=0.5,
            anchor_pre=0.7,
            parent_pre=0.7,
            candidate_pre_denominator=10,
            anchor_pre_denominator=10,
            parent_pre_denominator=10,
        )
        for r in rows
    )
    did = compare_candidate(protocol, before_after, authenticate=lambda _: True, enabled=True)
    assert post.decision == did.decision == "eligible"
    assert post.coordinates[0].estimand == "post_difference"
    assert did.coordinates[0].estimand == "difference_in_differences"
    with pytest.raises(ValueError, match="mixed comparison bindings"):
        select_frontier((post, did), authenticate=lambda _: True, enabled=True)
    with pytest.raises(ValueError, match="mixed comparison bindings"):
        select_frontier(
            (post, replace(did, decision="inconclusive")), authenticate=lambda _: True, enabled=True
        )
    post_other = compare_candidate(
        protocol,
        tuple(
            replace(r, id=r.id + "-other", candidate_id="other", candidate_digest="e" * 64)
            for r in rows
        ),
        authenticate=lambda _: True,
        enabled=True,
    )
    assert select_frontier(
        (post, post_other), authenticate=lambda _: True, enabled=True
    ).eligible == ("child", "other")
    did_other_rows = tuple(
        replace(r, id=r.id + "-another", candidate_id="another", candidate_digest="a" * 64)
        for r in before_after
    )
    did_other = compare_candidate(
        protocol, did_other_rows, authenticate=lambda _: True, enabled=True
    )
    assert select_frontier(
        (did, did_other), authenticate=lambda _: True, enabled=True
    ).eligible == ("another", "other")


def test_explicit_meta_phase_binds_sources_authentication_and_frontier() -> None:
    protocol, rows = fixture()
    sources = tuple(s for s in protocol.sources if s.split == "meta_development")
    second = replace(
        sources[0], source_id="meta-second", family_id="meta-second", content_digest="e" * 64
    )
    protocol = replace(protocol, sources=protocol.sources + (second,))
    meta = tuple(
        replace(
            rows[0],
            id="meta-" + s.source_id,
            source_id=s.source_id,
            source_digest=s.content_digest,
            family_id=s.family_id,
            source_split="meta_development",
            protocol_digest=record_digest(protocol),
        )
        for s in (*sources, second)
    )
    expected = {
        "purpose": "meta_development_comparison",
        "protocol": protocol.to_dict(),
        "observations": [r.to_dict() for r in meta],
    }
    result = compare_candidate(
        protocol, meta, phase="meta_development", authenticate=lambda p: p == expected, enabled=True
    )
    assert result.phase == "meta_development"
    assert result.decision == "eligible"
    with pytest.raises(ValueError, match="binding"):
        compare_candidate(protocol, meta, authenticate=lambda _: True, enabled=True)
    development = replace(result, phase="development", candidate_id="other")
    with pytest.raises(ValueError, match="mixed"):
        select_frontier((result, development), authenticate=lambda _: True, enabled=True)


def test_comparison_rejects_original_input_mutation_during_review() -> None:
    protocol, rows = fixture()

    def mutate_original(packet: dict[str, Any]) -> bool:
        object.__setattr__(rows[0], "candidate_post", 99.0)
        return True

    with pytest.raises(ValueError, match="changed during"):
        compare_candidate(protocol, rows, authenticate=mutate_original, enabled=True)


def test_meta_frontier_uses_explicit_phase_review_purpose_and_result() -> None:
    protocol, rows = fixture()
    result = compare_candidate(protocol, rows, authenticate=lambda _: True, enabled=True)
    meta = replace(result, phase="meta_development")
    expected = {"purpose": "meta_development_frontier", "comparisons": [meta.to_dict()]}
    front = select_frontier(
        (meta,), phase="meta_development", authenticate=lambda p: p == expected, enabled=True
    )
    assert front.phase == "meta_development"
    assert front.eligible == ("child",)
    with pytest.raises(ValueError, match="phase"):
        select_frontier((meta,), authenticate=lambda _: True, enabled=True)
