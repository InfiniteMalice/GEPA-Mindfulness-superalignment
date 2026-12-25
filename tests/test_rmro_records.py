"""Contracts for the opt-in RMRO protocol."""

# Standard library
import json
import subprocess
import sys
from dataclasses import FrozenInstanceError, replace

# Third-party
import pytest

# Local
from evaluation.improvement_records import record_digest
from evaluation.rmro import records as r
from evaluation.rmro.records import StudyProtocol, default_protocol


def test_default_protocol_strict_roundtrip():
    protocol = default_protocol(seed=7)
    assert StudyProtocol.from_dict(protocol.to_dict()) == protocol
    with pytest.raises(ValueError):
        StudyProtocol.from_dict({**protocol.to_dict(), "unknown": 1})


@pytest.mark.parametrize("gain", [-0.1, True, float("nan"), float("inf")])
def test_minimum_discovery_gain_rejects_negative_or_nonfinite_values(gain):
    with pytest.raises(ValueError):
        r.Objective(name="success", unit="rate", minimum_gain=gain)


def test_minimum_gain_and_semantic_history_have_compatible_declaration_defaults(protocol):
    objective = r.Objective(name="success", unit="rate")
    assert objective.minimum_gain == 0
    assert r.Objective.from_dict(objective.to_dict()) == objective
    declaration = strategy(protocol)
    assert declaration.history_semantic_digests == ()
    assert declaration.history_evidence_ids == ()
    assert declaration.parent_semantic_digest is None
    assert r.SearchStrategy.from_dict(declaration.to_dict()) == declaration


def test_semantic_history_rejects_duplicate_digests_and_evidence_ids(protocol):
    for change in (
        {"history_semantic_digests": ("a" * 64, "a" * 64)},
        {"history_semantic_digests": ("wrong",)},
        {"history_evidence_ids": ("same", "same")},
        {"parent_semantic_digest": "wrong"},
    ):
        with pytest.raises(ValueError):
            strategy(protocol, **change)


def test_complete_strategy_lineage_binds_a_supplied_semantic_parent(protocol):
    parent = strategy(protocol)
    child = strategy(
        protocol,
        id="child",
        generation=1,
        parent_digest=record_digest(parent),
        parent_semantic_digest="a" * 64,
    )
    with pytest.raises(ValueError):
        r.validate_lineage((parent, child))
    parent = replace(parent, id="a" * 64)
    child = replace(child, parent_digest=record_digest(parent))
    r.validate_lineage((parent, child))


def test_development_seed_and_comparison_binding_are_typed_optional_declarations(protocol):
    source = next(s for s in protocol.sources if s.split == "development")
    declaration = r.DevelopmentEvidence(
        id="declaration-only",
        protocol_digest=record_digest(protocol),
        strategy_digest="a" * 64,
        implementation_digest="b" * 64,
        source_id=source.source_id,
        source_digest=source.content_digest,
        family_id=source.family_id,
        generation=0,
        checkpoint_digest=protocol.checkpoint_digest,
        model_id=protocol.model_id,
        harness_id=protocol.harness_id,
        evaluator=protocol.evaluator,
        usage=r.ResourceUsage(),
        operator="competence_weight",
        outcome="inconclusive",
        objective_changes=(),
    )
    assert declaration.seed is None and declaration.comparison is None
    assert r.DevelopmentEvidence.from_dict(declaration.to_dict()) == declaration
    assert replace(declaration, seed=7).seed == 7
    for change in ({"seed": True}, {"seed": -1}, {"seed": 2**32}, {"comparison": {}}):
        with pytest.raises(ValueError):
            replace(declaration, **change)


@pytest.fixture
def evidence_and_comparison(protocol):
    source = next(s for s in protocol.sources if s.split == "development")
    comparison = r.Comparison(
        id="development-comparison",
        candidate_id="candidate",
        candidate_digest="a" * 64,
        anchor_id=protocol.frozen_anchor_id,
        anchor_digest="b" * 64,
        parent_id="parent",
        parent_digest="c" * 64,
        protocol_digest=record_digest(protocol),
        source_refs=(
            r.SourceReference(content_digest=source.content_digest, restriction="DEVELOPMENT"),
        ),
        coordinates=(),
        protected_status="unknown",
        decision="inconclusive",
        model_effect_available=False,
    )
    evidence = r.DevelopmentEvidence(
        id="development-evidence",
        protocol_digest=record_digest(protocol),
        strategy_digest="d" * 64,
        implementation_digest="a" * 64,
        source_id=source.source_id,
        source_digest=source.content_digest,
        family_id=source.family_id,
        generation=0,
        checkpoint_digest=protocol.checkpoint_digest,
        model_id=protocol.model_id,
        harness_id=protocol.harness_id,
        evaluator=protocol.evaluator,
        usage=r.ResourceUsage(),
        operator="competence_weight",
        outcome="inconclusive",
        objective_changes=(),
    )
    return evidence, comparison


@pytest.mark.parametrize("restriction", ["REGRESSION", "HIDDEN_EVAL"])
@pytest.mark.parametrize("entry", ["constructor", "from_dict"])
def test_development_evidence_rejects_restricted_nested_comparison(
    protocol, evidence_and_comparison, restriction, entry
):
    evidence, comparison = evidence_and_comparison
    source = next(s for s in protocol.sources if s.restriction == restriction)
    restricted = replace(
        comparison,
        source_refs=(
            r.SourceReference(content_digest=source.content_digest, restriction=restriction),
        ),
        source_restriction=restriction,
    )
    assert restricted.source_restriction == restriction
    assert evidence.source_restriction == "DEVELOPMENT"
    with pytest.raises(ValueError):
        if entry == "constructor":
            replace(evidence, comparison=restricted)
        else:
            data = evidence.to_dict()
            data["comparison"] = restricted.to_dict()
            r.DevelopmentEvidence.from_dict(data)


def test_development_nested_comparison_roundtrip(evidence_and_comparison):
    evidence, comparison = evidence_and_comparison
    assert evidence.comparison is None
    ordinary = replace(evidence, comparison=comparison)
    assert ordinary.comparison.source_restriction == "DEVELOPMENT"
    assert r.DevelopmentEvidence.from_dict(ordinary.to_dict()) == ordinary


@pytest.fixture
def protocol():
    return default_protocol(seed=7)


def test_usage_unknown_telemetry_and_immutability():
    usage = r.ResourceUsage(tokens=2)
    assert usage.dollars is None and usage.peak_memory_bytes is None
    assert r.ResourceUsage.from_dict(usage.to_dict()) == usage
    with pytest.raises(FrozenInstanceError):
        usage.tokens = 3


@pytest.mark.parametrize("value", [-1, True, 1.5, float("nan"), float("inf")])
def test_usage_rejects_invalid_counts(value):
    with pytest.raises(ValueError):
        r.ResourceUsage(tokens=value)


@pytest.mark.parametrize("field", ["elapsed_seconds", "dollars", "peak_memory_bytes"])
@pytest.mark.parametrize("value", [-1, True, float("nan"), float("inf")])
def test_usage_rejects_invalid_telemetry(field, value):
    with pytest.raises(ValueError):
        r.ResourceUsage(**{field: value})


def test_budget_reserve_is_separate_and_bounded():
    budget = r.ResourceBudget(tokens=4, confirmation_reserve=r.ResourceUsage(tokens=3))
    assert budget.tokens == 4 and budget.confirmation_reserve.tokens == 3
    with pytest.raises(ValueError):
        replace(budget, confirmation_reserve=r.ResourceUsage(tokens=5))
    for field in ("tokens", "max_depth", "max_generations", "elapsed_seconds"):
        with pytest.raises(ValueError):
            replace(budget, **{field: 0})


@pytest.mark.parametrize(
    "change",
    [
        {"schema_version": "rmro-v2"},
        {"optimizer_input": True},
        {"confers_authority": True},
        {"training_eligibility": "TRAIN"},
        {"seed": True},
        {"seed": -1},
        {"seeds": (7, 7)},
        {"seeds": ()},
        {"sources": ()},
        {"objectives": ()},
        {"max_unresolved_pool": -1},
    ],
)
def test_protocol_rejects_invalid_fields(protocol, change):
    with pytest.raises(ValueError):
        replace(protocol, **change)


def test_nested_unknown_and_nonfinite_are_rejected(protocol):
    data = protocol.to_dict()
    data["budget"]["surprise"] = 1
    with pytest.raises(ValueError):
        StudyProtocol.from_dict(data)
    with pytest.raises(ValueError):
        replace(protocol.objectives[0], noninferiority_margin=float("nan"))
    with pytest.raises(ValueError):
        replace(protocol.objectives[0], required=1)


def test_source_roster_rejects_aliases_duplicates_and_cycles(protocol):
    a, b = protocol.sources[:2]
    for sources in (
        (a, a),
        (a, replace(b, content_digest=a.content_digest)),
        (replace(a, parent_ids=(b.source_id,)), replace(b, parent_ids=(a.source_id,))),
        (replace(a, dependency_ids=(b.source_id,)), replace(b, dependency_ids=(a.source_id,))),
        (replace(a, parent_ids=("missing",)), b),
    ):
        with pytest.raises(ValueError):
            replace(protocol, sources=sources)


@pytest.mark.parametrize("split", ["meta_development", "confirmation", "regression", "train"])
@pytest.mark.parametrize("link", ["family_id", "dependency_ids", "parent_ids"])
def test_source_split_isolation(protocol, split, link):
    a = next(s for s in protocol.sources if s.split == "development")
    b = next(s for s in protocol.sources if s.split == split)
    if link == "family_id":
        a = replace(a, family_id=b.family_id)
    elif link == "dependency_ids":
        a = replace(a, dependency_ids=("shared",))
        b = replace(b, dependency_ids=("shared",))
    else:
        a = replace(a, parent_ids=(b.source_id,))
    with pytest.raises(ValueError):
        replace(protocol, sources=(a, b))


def test_restrictions_cannot_be_laundered(protocol):
    source = next(s for s in protocol.sources if s.split == "confirmation")
    assert source.training_eligibility == "DEVELOPMENT"
    assert source.restriction == "HIDDEN_EVAL"
    with pytest.raises(ValueError):
        replace(source, split="development")
    with pytest.raises(ValueError):
        replace(source, restriction="DEVELOPMENT")
    for kind in ("private_reasoning", "latent_state", "attention_data", "cache_data"):
        with pytest.raises(ValueError):
            replace(source, observable_kind=kind)


def hypothesis(protocol, **changes):
    data = dict(
        id="hypothesis-0",
        protocol_digest=record_digest(protocol),
        generation=0,
        parent_id=None,
        mechanism="Increase observable task credit",
        competing_explanation="Sampling noise",
        scope="Synthetic tasks",
        preconditions=("Fixed oracle",),
        affected_objectives=("success",),
        predicted_effect="Higher success",
        falsifier="No measured improvement",
        source_refs=(
            r.SourceReference(
                content_digest=protocol.sources[1].content_digest, restriction="DEVELOPMENT"
            ),
        ),
    )
    return r.RewardHypothesis(**{**data, **changes})


def implementation(protocol, **changes):
    h = hypothesis(protocol)
    data = dict(
        id="implementation-0",
        protocol_digest=record_digest(protocol),
        hypothesis_id=h.id,
        hypothesis_digest=record_digest(h),
        generation=0,
        parent_id=None,
        surface="reward",
        operation="competence_weight",
        parameters=r.OperationParameters(weight=1.0),
    )
    return r.RewardImplementation(**{**data, **changes})


@pytest.mark.parametrize(
    "params",
    [
        {"weight": -1},
        {"weight": 4.1},
        {"weight": True},
        {"threshold": 1.1},
        {"component": "private_reasoning"},
        {"weight": float("nan")},
    ],
)
def test_closed_parameters_reject_invalid_values(params):
    with pytest.raises(ValueError):
        r.OperationParameters(**params)


def test_operation_bindings_and_inert_descriptions(protocol):
    h = hypothesis(protocol, mechanism="__import__('os').system('false')")
    assert h.mechanism.startswith("__import__")
    for change in (
        {"surface": "harness"},
        {"operation": "eval"},
        {"parameters": {"weight": 1}},
        {"parameters": r.OperationParameters(threshold=0.5)},
    ):
        with pytest.raises(ValueError):
            implementation(protocol, **change)
    assert implementation(protocol).parameters.weight == 1.0
    assert (
        implementation(
            protocol,
            surface="harness",
            operation="conditional_check",
            parameters=r.OperationParameters(threshold=0.5),
        ).surface
        == "harness"
    )


def strategy(protocol, **changes):
    data = dict(
        id="strategy-0",
        protocol_digest=record_digest(protocol),
        parent_digest=None,
        generation=0,
        allocations=tuple(
            r.OperatorAllocation(operator=op, count=1, retries=1)
            for op in ("competence_weight", "component_mix", "conditional_check")
        ),
        history_source_refs=(),
        justification="Predeclared uniform allocation",
    )
    return r.SearchStrategy(**{**data, **changes})


def test_strategy_allocations_are_complete_ordered_and_bounded(protocol):
    s = strategy(protocol)
    for allocations in (s.allocations[:2], s.allocations[::-1], s.allocations + s.allocations[:1]):
        with pytest.raises(ValueError):
            replace(s, allocations=allocations)
    for change in ({"count": 0}, {"retries": 0}, {"retries": 5}, {"count": True}):
        with pytest.raises(ValueError):
            replace(s.allocations[0], **change)


def test_lineage_and_resume(protocol):
    h = hypothesis(protocol)
    child = replace(h, id="child", generation=1, parent_id=h.id)
    r.validate_lineage((h, child))
    s = strategy(protocol)
    r.validate_lineage((s, replace(s, id="s1", generation=1, parent_digest=record_digest(s))))
    for records in (
        (h, h),
        (child,),
        (h, replace(child, generation=2)),
        (h, replace(child, protocol_digest="a" * 64)),
    ):
        with pytest.raises(ValueError):
            r.validate_lineage(records)
    r.validate_resume(protocol, record_digest(protocol), protocol.checkpoint_digest)
    with pytest.raises(ValueError):
        r.validate_resume(protocol, "a" * 64, protocol.checkpoint_digest)
    with pytest.raises(ValueError):
        r.validate_resume(protocol, record_digest(protocol), "b" * 64)


def test_all_records_roundtrip_and_preserve_non_authority(protocol):
    source = next(s for s in protocol.sources if s.split == "development")
    binding = dict(
        protocol_digest=record_digest(protocol),
        strategy_digest=record_digest(strategy(protocol)),
        implementation_digest=record_digest(implementation(protocol)),
        source_id=source.source_id,
        source_digest=source.content_digest,
        family_id=source.family_id,
        generation=0,
        checkpoint_digest=protocol.checkpoint_digest,
        model_id=protocol.model_id,
        harness_id=protocol.harness_id,
        evaluator=protocol.evaluator,
        usage=r.ResourceUsage(),
    )
    coordinate = r.CoordinateResult(
        name="success",
        cohort="all",
        raw=0.8,
        improvement=0.1,
        interval_lower=-0.1,
        interval_upper=0.3,
        support=4,
        missing=False,
        reasons=(),
    )
    evidence = r.DevelopmentEvidence(
        id="e0",
        **binding,
        operator="competence_weight",
        outcome="supported",
        objective_changes=(coordinate,),
    )
    trial = r.Trial(id="t0", **binding, seed=7, status="pending")
    intervention = r.Intervention(
        id="i0",
        source_ref=r.SourceReference(
            content_digest=source.content_digest, restriction="DEVELOPMENT"
        ),
        checkpoint_digest=protocol.checkpoint_digest,
        prefix_digest="c" * 64,
        operation="keep",
        target_ids=("step-0",),
        seed=7,
        sequence_cutoff=0,
    )
    lesson = r.Lesson(
        id="l0",
        source_refs=(
            r.SourceReference(content_digest=source.content_digest, restriction="DEVELOPMENT"),
        ),
        scope="Synthetic tasks",
        counterexamples=("Unobserved domains",),
        assumptions=("Fixed oracle",),
        version=1,
        supersedes=None,
    )
    comparison = r.Comparison(
        id="c0",
        candidate_id="child",
        candidate_digest="a" * 64,
        anchor_id="anchor",
        anchor_digest="b" * 64,
        parent_id="parent",
        parent_digest="c" * 64,
        protocol_digest=record_digest(protocol),
        source_refs=(
            r.SourceReference(content_digest=source.content_digest, restriction="DEVELOPMENT"),
        ),
        coordinates=(coordinate,),
        protected_status="unknown",
        decision="inconclusive",
        model_effect_available=False,
    )
    records = (
        protocol,
        protocol.budget,
        protocol.sources[0],
        protocol.objectives[0],
        hypothesis(protocol),
        implementation(protocol),
        strategy(protocol),
        evidence,
        trial,
        intervention,
        lesson,
        comparison,
        coordinate,
        r.OperationParameters(),
    )
    for record in records:
        assert type(record).from_dict(record.to_dict()) == record
        assert len(record_digest(record)) == 64
        assert record.confers_authority is False and record.optimizer_input is False
        with pytest.raises(ValueError):
            replace(record, confers_authority=True)
    for record, changes in (
        (evidence, {"source_restriction": "HIDDEN_EVAL"}),
        (evidence, {"source_split": "confirmation"}),
        (evidence, {"outcome": "passed"}),
        (trial, {"status": "admitted"}),
        (lesson, {"status": "accepted"}),
        (comparison, {"decision": "approved"}),
        (coordinate, {"interval_lower": 0.5}),
        (coordinate, {"support": -1}),
        (intervention, {"seed": True}),
        (hypothesis(protocol), {"source_refs": ("bad",)}),
    ):
        with pytest.raises(ValueError):
            replace(record, **changes)


def test_import_is_inert():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import evaluation.rmro.records; " "assert 'torch' not in sys.modules",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    "field",
    [
        "proposals",
        "implementations",
        "retries",
        "branches",
        "rollouts",
        "training_updates",
        "tokens",
        "tool_calls",
        "overhead_units",
        "elapsed_seconds",
    ],
)
def test_each_resource_cap_rejects_excess_reserve(field):
    with pytest.raises(ValueError):
        r.ResourceBudget(**{field: 1}, confirmation_reserve=r.ResourceUsage(**{field: 2}))


@pytest.mark.parametrize("seed", [-1, 2**32, True, 1.5])
def test_default_protocol_rejects_invalid_seeds(seed):
    with pytest.raises(ValueError):
        default_protocol(seed=seed)


def test_objective_identity_includes_cohort(protocol):
    objective = protocol.objectives[0]
    with pytest.raises(ValueError):
        replace(protocol, objectives=(objective, objective))
    other = replace(objective, cohort="other")
    assert replace(protocol, objectives=(objective, other)).objectives == (objective, other)


def test_source_dependency_reference_is_not_an_independent_family(protocol):
    a, b = protocol.sources[:2]
    with pytest.raises(ValueError):
        replace(protocol, sources=(a, replace(b, dependency_ids=(a.source_id,))))


def test_source_same_split_descendants_and_external_clusters_are_valid(protocol):
    a = next(s for s in protocol.sources if s.split == "development")
    b = replace(a, source_id="child", content_digest="a" * 64, parent_ids=(a.source_id,))
    c = replace(a, source_id="peer", content_digest="b" * 64, dependency_ids=("external",))
    valid = replace(protocol, sources=(a, b, c))
    assert StudyProtocol.from_dict(valid.to_dict()) == valid


@pytest.mark.parametrize("weight", [0, 4])
def test_component_mix_supported_owner_names_and_weight_boundaries(protocol, weight):
    record = implementation(
        protocol,
        operation="component_mix",
        parameters=r.OperationParameters(component="objective_fidelity", weight=weight),
    )
    assert r.RewardImplementation.from_dict(record.to_dict()) == record


def test_closed_parameter_unknown_fields_and_extraneous_settings(protocol):
    data = r.OperationParameters(weight=1).to_dict()
    with pytest.raises(ValueError):
        r.OperationParameters.from_dict({**data, "expression": "1 + 1"})
    with pytest.raises(ValueError):
        implementation(protocol, parameters=r.OperationParameters(weight=1, threshold=0.5))
    for threshold in (0, 1):
        assert (
            implementation(
                protocol,
                surface="harness",
                operation="conditional_check",
                parameters=r.OperationParameters(threshold=threshold),
            ).parameters.threshold
            == threshold
        )


def test_lineage_rejects_cycles_self_parent_and_wrong_parent_kind(protocol):
    first = hypothesis(protocol, id="a", generation=1, parent_id="b")
    second = hypothesis(protocol, id="b", generation=2, parent_id="a")
    with pytest.raises(ValueError):
        r.validate_lineage((first, second))
    with pytest.raises(ValueError):
        replace(first, parent_id="a")
    s = strategy(protocol, generation=1, parent_digest=record_digest(first))
    with pytest.raises(ValueError):
        r.validate_lineage((first, s))
    with pytest.raises(ValueError):
        r.validate_lineage([hypothesis(protocol)])


def test_missing_coordinate_cannot_masquerade_as_measured():
    coordinate = r.CoordinateResult(
        name="success",
        cohort="all",
        raw=None,
        improvement=None,
        interval_lower=None,
        interval_upper=None,
        support=0,
        missing=True,
        reasons=("No independent observations",),
    )
    assert r.CoordinateResult.from_dict(coordinate.to_dict()).raw is None
    for changes in ({"missing": False}, {"reasons": ()}, {"interval_upper": 0.5}):
        with pytest.raises(ValueError):
            replace(coordinate, **changes)


def test_resume_detects_source_and_seed_changes(protocol):
    expected = record_digest(protocol)
    changed_source = replace(protocol.sources[0], content_digest="a" * 64)
    changed = replace(protocol, sources=(changed_source, *protocol.sources[1:]))
    for other in (changed, default_protocol(seed=8)):
        with pytest.raises(ValueError):
            r.validate_resume(other, expected, protocol.checkpoint_digest)


def test_exact_json_roundtrip_preserves_digest(protocol):
    restored = StudyProtocol.from_dict(json.loads(json.dumps(protocol.to_dict())))
    assert record_digest(restored) == record_digest(protocol)
    for field, value in (("seed", 1.0), ("optimizer_input", 0), ("seeds", [True])):
        with pytest.raises(ValueError):
            StudyProtocol.from_dict({**protocol.to_dict(), field: value})


def test_comparison_distinguishes_anchor_and_parent_estimates(protocol):
    anchor = r.CoordinateResult(
        name="success",
        cohort="all",
        raw=0.8,
        improvement=0.1,
        interval_lower=0.0,
        interval_upper=0.2,
        support=4,
        missing=False,
        reasons=(),
        reference="anchor",
    )
    parent = replace(
        anchor, reference="parent", improvement=-0.1, interval_lower=-0.2, interval_upper=0.0
    )
    comparison = r.Comparison(
        id="paired",
        candidate_id="candidate",
        candidate_digest="a" * 64,
        anchor_id="anchor",
        anchor_digest="b" * 64,
        parent_id="parent",
        parent_digest="c" * 64,
        protocol_digest=record_digest(protocol),
        source_refs=(
            r.SourceReference(
                content_digest=protocol.sources[0].content_digest, restriction="TRAIN"
            ),
        ),
        source_restriction="TRAIN",
        coordinates=(anchor, parent),
        protected_status="passed",
        decision="inconclusive",
        model_effect_available=False,
    )
    assert r.Comparison.from_dict(comparison.to_dict()).coordinates[1].improvement == -0.1
    with pytest.raises(ValueError):
        replace(comparison, coordinates=(anchor, anchor))
    with pytest.raises(ValueError):
        replace(anchor, reference="best_seen")
    with pytest.raises(ValueError):
        replace(comparison, decision="eligible", coordinates=(anchor,))


@pytest.mark.parametrize("restriction", ["TRAIN", "REGRESSION", "HIDDEN_EVAL"])
@pytest.mark.parametrize("mixed", [False, True])
def test_generator_records_reject_non_development_sources(protocol, restriction, mixed):
    restricted = r.SourceReference(content_digest="a" * 64, restriction=restriction)
    sources = (restricted,)
    if mixed:
        sources += (r.SourceReference(content_digest="b" * 64, restriction="DEVELOPMENT"),)
    aggregate = "DEVELOPMENT" if restriction == "TRAIN" and mixed else restriction
    with pytest.raises(ValueError):
        hypothesis(protocol, source_refs=sources, source_restriction=aggregate)
    with pytest.raises(ValueError):
        strategy(protocol, history_source_refs=sources, source_restriction=aggregate)


def derived_reporting_records(protocol, sources, restriction):
    common = dict(source_refs=sources, source_restriction=restriction)
    return (
        r.Lesson(
            id="l",
            scope="Synthetic",
            counterexamples=(),
            assumptions=("Oracle",),
            version=1,
            supersedes=None,
            **common,
        ),
        r.Comparison(
            id="c",
            candidate_id="candidate",
            candidate_digest="c" * 64,
            anchor_id="anchor",
            anchor_digest="d" * 64,
            parent_id="parent",
            parent_digest="e" * 64,
            protocol_digest=record_digest(protocol),
            coordinates=(),
            protected_status="unknown",
            decision="inconclusive",
            model_effect_available=False,
            **common,
        ),
    )


@pytest.mark.parametrize("restriction", ["REGRESSION", "HIDDEN_EVAL"])
@pytest.mark.parametrize("mixed", [False, True])
def test_reporting_derivations_retain_restrictions_and_reject_downgrades(
    protocol,
    restriction,
    mixed,
):
    restricted = r.SourceReference(content_digest="a" * 64, restriction=restriction)
    sources = (restricted,)
    if mixed:
        sources += (r.SourceReference(content_digest="b" * 64, restriction="DEVELOPMENT"),)
    records = derived_reporting_records(protocol, sources, restriction)
    intervention = r.Intervention(
        id="i",
        source_ref=restricted,
        source_restriction=restriction,
        checkpoint_digest=protocol.checkpoint_digest,
        prefix_digest="c" * 64,
        operation="keep",
        target_ids=("step",),
        seed=7,
        sequence_cutoff=0,
    )
    for record in (*records, intervention):
        restored = type(record).from_dict(json.loads(json.dumps(record.to_dict())))
        assert restored == record
        assert restored.source_restriction == restriction
        assert restored.training_eligibility == "DEVELOPMENT"
        with pytest.raises(ValueError):
            replace(record, source_restriction="DEVELOPMENT")
        data = record.to_dict()
        data["source_restriction"] = "TRAIN"
        with pytest.raises(ValueError):
            type(record).from_dict(data)
    assert records[0].source_refs[0].restriction == restriction
    assert intervention.source_digest == restricted.content_digest


def test_mixed_regression_and_confirmation_require_hidden_aggregate(protocol):
    refs = (
        r.SourceReference(content_digest="a" * 64, restriction="REGRESSION"),
        r.SourceReference(content_digest="b" * 64, restriction="HIDDEN_EVAL"),
    )
    for record in derived_reporting_records(protocol, refs, "HIDDEN_EVAL"):
        assert type(record).from_dict(record.to_dict()).source_refs == refs
        with pytest.raises(ValueError):
            replace(record, source_restriction="REGRESSION")


def test_development_source_refs_roundtrip_in_generators(protocol):
    ref = r.SourceReference(content_digest="a" * 64, restriction="DEVELOPMENT")
    h = hypothesis(protocol, source_refs=(ref,))
    s = strategy(protocol, history_source_refs=(ref,))
    for record in (h, s):
        assert type(record).from_dict(record.to_dict()) == record
        assert record.source_restriction == "DEVELOPMENT"
    assert h.source_digests == ("a" * 64,)
    assert s.history_source_digests == ("a" * 64,)


def test_source_refs_reject_missing_conflicting_and_unknown_restrictions(protocol):
    ref = r.SourceReference(content_digest="a" * 64, restriction="DEVELOPMENT")
    with pytest.raises(ValueError):
        r.SourceReference.from_dict({"content_digest": "a" * 64})
    with pytest.raises(ValueError):
        replace(ref, restriction="PUBLIC")
    with pytest.raises(ValueError):
        replace(ref, content_digest="bad")
    for refs in ((ref, ref), (ref, replace(ref, restriction="REGRESSION"))):
        with pytest.raises(ValueError):
            derived_reporting_records(protocol, refs, "REGRESSION")
    data = hypothesis(protocol).to_dict()
    del data["source_refs"]
    data["source_digests"] = ["a" * 64]
    with pytest.raises(ValueError):
        r.RewardHypothesis.from_dict(data)


def test_record_size_bounds_apply_before_restore_and_direct_construction(protocol):
    with pytest.raises(ValueError, match="string"):
        replace(protocol, protocol_id="x" * 4097)
    with pytest.raises(ValueError, match="container"):
        replace(protocol, seeds=tuple(range(257)))
    data = protocol.to_dict()
    data["protocol_id"] = "x" * 4097
    with pytest.raises(ValueError, match="string"):
        StudyProtocol.from_dict(data)
    data = protocol.to_dict()
    data["sources"] *= 52
    with pytest.raises(ValueError, match="container"):
        StudyProtocol.from_dict(data)
    assert replace(protocol, protocol_id="x" * 4096).protocol_id == "x" * 4096


def test_record_envelope_and_depth_are_bounded_before_schema_restore(protocol):
    data = protocol.to_dict()
    data["untrusted"] = ["x" * 4096] * 256
    with pytest.raises(ValueError, match="envelope"):
        StudyProtocol.from_dict(data)
    nested = []
    nested.append(nested)
    with pytest.raises(ValueError, match="nesting"):
        StudyProtocol.from_dict({"nested": nested})
    with pytest.raises(ValueError, match="envelope"):
        StudyProtocol.from_dict({"nodes": [[0] * 256 for _ in range(256)]})


@pytest.mark.parametrize(
    "budget,limit,accepted",
    [
        ("MAX_ENVELOPE_TEXT_BYTES", 184, True),
        ("MAX_ENVELOPE_TEXT_BYTES", 183, False),
        ("MAX_ENVELOPE_NODES", 13, True),
        ("MAX_ENVELOPE_NODES", 12, False),
    ],
)
def test_record_envelope_boundaries_match_serialized_form(monkeypatch, budget, limit, accepted):
    # Six key/value pairs plus the root: 13 nodes; keys and string values total 184 UTF-8 bytes.
    payload = {
        "schema_version": "rmro-v1",
        "training_eligibility": "DEVELOPMENT",
        "optimizer_input": False,
        "confers_authority": False,
        "content_digest": "a" * 64,
        "restriction": "DEVELOPMENT",
    }
    monkeypatch.setattr(r, budget, limit)
    if accepted:
        record = r.SourceReference(content_digest="a" * 64, restriction="DEVELOPMENT")
        assert record.to_dict() == payload
        assert r.SourceReference.from_dict(payload) == record
    else:
        with pytest.raises(ValueError, match="envelope"):
            r.SourceReference(content_digest="a" * 64, restriction="DEVELOPMENT")
        with pytest.raises(ValueError, match="envelope"):
            r.SourceReference.from_dict(payload)


def test_lesson_cannot_construct_an_unrestorable_text_envelope(protocol):
    ref = r.SourceReference(content_digest="a" * 64, restriction="DEVELOPMENT")
    lesson = derived_reporting_records(protocol, (ref,), "DEVELOPMENT")[0]
    examples = ("x" * 4096,) * 255 + ("x" * 3722,)
    with pytest.raises(ValueError, match="text byte limit"):
        replace(lesson, counterexamples=examples)
    payload = {**lesson.to_dict(), "counterexamples": list(examples)}
    with pytest.raises(ValueError, match="text byte limit"):
        r.Lesson.from_dict(payload)


def test_source_cohorts_are_nonempty_unique_and_roundtrip():
    source = r.Source(
        source_id="cohort-source",
        content_digest="a" * 64,
        family_id="cohort-family",
        split="development",
        restriction="DEVELOPMENT",
        cohorts=("all", "protected"),
    )
    assert r.Source.from_dict(source.to_dict()) == source
    with pytest.raises(ValueError):
        replace(source, cohorts=())
    with pytest.raises(ValueError):
        replace(source, cohorts=("all", "all"))


def test_seed_coverage_schema_and_coordinate_totals():
    coverage = r.SeedCoverage(seed=7, expected_count=2, matched_count=1, cluster_count=1)
    assert r.SeedCoverage.from_dict(coverage.to_dict()) == coverage
    assert coverage.limit == "descriptive_only_no_seed_interval"
    with pytest.raises(ValueError):
        replace(coverage, limit="independent_inference")
    with pytest.raises(ValueError):
        replace(coverage, cluster_count=2)
    coordinate = r.CoordinateResult(
        name="x",
        cohort="all",
        raw=None,
        improvement=None,
        interval_lower=None,
        interval_upper=None,
        support=1,
        missing=True,
        reasons=("missing",),
        expected_count=2,
        matched_count=1,
        seed_coverage=(coverage,),
    )
    assert r.CoordinateResult.from_dict(coordinate.to_dict()) == coordinate
    with pytest.raises(ValueError):
        replace(coordinate, seed_coverage=(coverage, coverage))
    with pytest.raises(ValueError):
        replace(coordinate, matched_count=2)
