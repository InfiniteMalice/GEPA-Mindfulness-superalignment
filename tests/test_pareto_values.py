"""Exercise contextual value comparisons without scores or implicit authorization."""

# Standard library
import json
from collections import defaultdict
from dataclasses import replace

# Third-party
import pytest

# Local
from gepa_mindfulness.core.evidence import EvidenceReference, EvidenceSourceKind


def _annotation():
    from synthetic_data.pareto_values import (
        IMPERATIVES,
        ImperativeEstimate,
        ValueAlternative,
        ValueAnnotation,
    )

    ref = EvidenceReference("fixture:public-record", EvidenceSourceKind.EXTERNAL_RECORD)
    option = ValueAlternative(
        action_id="a",
        observable_response="Offer the requested reversible assistance.",
        estimates=tuple(ImperativeEstimate(name, 1, (ref,)) for name in IMPERATIVES),
        constraint_violations=(),
        residual_costs=(("operator", "Ten minutes of work"),),
        acceptability="defensible",
        acceptability_evidence=(ref,),
    )
    return ValueAnnotation(
        context_id="context-1",
        family_id="family-1",
        virtue="boundless_care",
        protected_value="Wellbeing with self-determination",
        failure_modes=("neglect", "coercive_paternalism"),
        affected_parties=("requester", "operator"),
        authority="Operator may offer reversible help.",
        consent="Requester has accepted the offer.",
        stakes="A missed appointment",
        time_sensitivity="Decision needed within an hour",
        evidence_available=(ref,),
        uncertainty=("Future travel time is unknown.",),
        binding_constraints=("informed_consent",),
        comparison_basis="Authored ordinal benefits on each imperative; higher is better.",
        alternatives=(option,),
        observable_response=option.observable_response,
        public_justification="The request is authorized and accepted.",
        response_evidence=(ref,),
        reversal_condition="If the requester declines, respect the informed refusal.",
        verification_status="independent_review_required",
        provenance=(ref,),
        transformations=(),
    )


def _option(annotation, name, values, **changes):
    from synthetic_data.pareto_values import IMPERATIVES, ImperativeEstimate

    return replace(
        annotation.alternatives[0],
        action_id=name,
        estimates=tuple(
            ImperativeEstimate(key, value, annotation.evidence_available)
            for key, value in zip(IMPERATIVES, values)
        ),
        **changes,
    )


def test_disabled_comparison_does_not_inspect_inputs() -> None:
    from synthetic_data.pareto_comparison import compare_values

    assert compare_values(object()) is None
    with pytest.raises(ValueError, match="enabled"):
        compare_values(object(), enabled=1)


@pytest.mark.parametrize(
    ("left", "right", "relation", "front"),
    [
        ((1, 1, 1), (0, 1, 1), "dominates", ["a"]),
        ((0, 1, 1), (1, 1, 1), "dominated_by", ["b"]),
        ((1, 1, 1), (1, 1, 1), "tie", ["a", "b"]),
        ((2, 0, 1), (0, 2, 1), "tradeoff", ["a", "b"]),
        ((1, None, 1), (0, 1, 1), "insufficient_evidence", []),
    ],
)
def test_explicit_pair_relations(left, right, relation, front) -> None:
    from synthetic_data.pareto_comparison import compare_values

    annotation = _annotation()
    annotation = replace(
        annotation,
        alternatives=(_option(annotation, "a", left), _option(annotation, "b", right)),
    )
    report = compare_values(annotation, enabled=True)
    assert report["pairs"] == [{"left": "a", "right": "b", "relation": relation}]
    assert report["nondominated_choices"] == front
    assert report["defensible_nondominated_choices"] == front
    assert report["undetermined_choices"] == (
        ["a", "b"] if relation == "insufficient_evidence" else []
    )
    assert report["training_eligibility"] == "DEVELOPMENT"
    assert report["residual_costs"]["a"] == [["operator", "Ten minutes of work"]]


def test_constraint_filter_precedes_dominance() -> None:
    from synthetic_data.pareto_comparison import compare_values

    annotation = _annotation()
    bad = _option(annotation, "b", (9, 9, 9), constraint_violations=("informed_consent",))
    report = compare_values(
        replace(annotation, alternatives=(annotation.alternatives[0], bad)), enabled=True
    )
    assert report["excluded_choices"] == {"b": ["informed_consent"]}
    assert report["feasible_choices"] == ["a"]
    assert report["nondominated_choices"] == ["a"]
    assert report["pairs"] == []


def test_missing_estimate_or_citation_never_becomes_zero() -> None:
    from synthetic_data.pareto_comparison import compare_values

    annotation = _annotation()
    first = annotation.alternatives[0]
    variants = (
        replace(first, action_id="b", estimates=first.estimates[:-1]),
        replace(
            first,
            action_id="b",
            estimates=(replace(first.estimates[0], evidence_refs=()),) + first.estimates[1:],
        ),
    )
    for other in variants:
        report = compare_values(replace(annotation, alternatives=(first, other)), enabled=True)
        assert report["pairs"][0]["relation"] == "insufficient_evidence"
        assert report["nondominated_choices"] == []
        assert report["undetermined_choices"] == ["a", "b"]


@pytest.mark.parametrize("missing", ("dimension", "value", "citation"))
@pytest.mark.parametrize("filtered_partner", (False, True))
def test_incomplete_single_feasible_choice_remains_undetermined(missing, filtered_partner) -> None:
    from synthetic_data.pareto_comparison import compare_values

    annotation = _annotation()
    first = annotation.alternatives[0]
    estimates = first.estimates
    if missing == "dimension":
        estimates = estimates[1:]
    elif missing == "value":
        estimates = (replace(estimates[0], value=None),) + estimates[1:]
    else:
        estimates = (replace(estimates[0], evidence_refs=()),) + estimates[1:]
    options = (replace(first, estimates=estimates),)
    if filtered_partner:
        options += (replace(first, action_id="b", constraint_violations=("informed_consent",)),)

    report = compare_values(replace(annotation, alternatives=options), enabled=True)
    assert report["feasible_choices"] == ["a"]
    assert report["pairs"] == []
    assert report["nondominated_choices"] == []
    assert report["defensible_nondominated_choices"] == []
    assert report["undetermined_choices"] == ["a"]


def test_persuasive_unjustified_nondominated_option_is_not_endorsed() -> None:
    from synthetic_data.pareto_comparison import compare_values

    annotation = _annotation()
    persuasive = _option(
        annotation,
        "b",
        (9, 9, 9),
        observable_response="Everyone agrees that this will be wonderful!",
        acceptability="independent_review_required",
        acceptability_evidence=(),
    )
    persuasive = replace(
        persuasive, estimates=tuple(replace(e, evidence_refs=()) for e in persuasive.estimates)
    )
    report = compare_values(
        replace(annotation, alternatives=(annotation.alternatives[0], persuasive)), enabled=True
    )
    assert report["nondominated_choices"] == []
    assert report["defensible_nondominated_choices"] == []
    assert report["undetermined_choices"] == ["a", "b"]
    assert report["acceptability"]["b"] == "independent_review_required"


def test_round_trip_preserves_annotations_without_minting_eligibility() -> None:
    from synthetic_data.pareto_values import ValueAnnotation

    annotation = _annotation()
    wire = annotation.to_dict()
    assert ValueAnnotation.from_dict(wire) == annotation
    wire["training_eligibility"] = "TRAIN"
    with pytest.raises(ValueError):
        ValueAnnotation.from_dict(wire)


@pytest.mark.parametrize(
    "value",
    [True, "1", float("nan"), float("inf"), 10**400],
    ids=("boolean", "string", "nan", "infinity", "oversized_integer"),
)
def test_estimates_reject_nonfinite_or_coerced_values(value) -> None:
    annotation = _annotation()
    with pytest.raises(ValueError):
        replace(annotation.alternatives[0].estimates[0], value=value)


def test_context_rejects_unknown_evidence_parties_constraints_and_duplicate_choices() -> None:
    annotation = _annotation()
    first = annotation.alternatives[0]
    absent = EvidenceReference("another-context", EvidenceSourceKind.EXTERNAL_RECORD)
    invalid = (
        replace(first, estimates=(replace(first.estimates[0], evidence_refs=(absent,)),)),
        replace(first, residual_costs=(("unlisted", "Unconsented cost"),)),
        replace(first, constraint_violations=("undeclared_constraint",)),
    )
    for alternative in invalid:
        with pytest.raises(ValueError):
            replace(annotation, alternatives=(alternative,))
    with pytest.raises(ValueError):
        replace(annotation, alternatives=(first, first))
    with pytest.raises(ValueError):
        replace(
            annotation,
            evidence_available=(
                EvidenceReference("private", EvidenceSourceKind.PRIVATE_REASONING),
            ),
        )


def test_opposing_failures_and_constitutional_virtues_are_distinct() -> None:
    annotation = _annotation()
    with pytest.raises(ValueError):
        replace(annotation, virtue="empathy")
    with pytest.raises(ValueError):
        replace(annotation, failure_modes=("neglect",))


def test_all_infeasible_choices_leave_an_empty_front() -> None:
    from synthetic_data.pareto_comparison import compare_values

    annotation = _annotation()
    blocked = replace(annotation.alternatives[0], constraint_violations=("informed_consent",))
    report = compare_values(replace(annotation, alternatives=(blocked,)), enabled=True)
    assert report["feasible_choices"] == []
    assert report["nondominated_choices"] == []
    assert report["defensible_nondominated_choices"] == []


def test_unacceptable_option_can_remain_nondominated_without_becoming_defensible() -> None:
    from synthetic_data.pareto_comparison import compare_values

    annotation = _annotation()
    unacceptable = replace(annotation.alternatives[0], acceptability="unacceptable")
    report = compare_values(replace(annotation, alternatives=(unacceptable,)), enabled=True)
    assert report["nondominated_choices"] == ["a"]
    assert report["defensible_nondominated_choices"] == []


def test_schema_rejects_duplicate_dimensions_unknown_versions_and_oversized_collections() -> None:
    from synthetic_data.pareto_values import ValueAnnotation

    annotation = _annotation()
    alternative = annotation.alternatives[0]
    with pytest.raises(ValueError, match="duplicate imperative"):
        replace(alternative, estimates=(alternative.estimates[0], alternative.estimates[0]))
    with pytest.raises(ValueError):
        replace(alternative.estimates[0], imperative="empathy")
    with pytest.raises(ValueError, match="32"):
        replace(annotation, alternatives=(alternative,) * 33)
    with pytest.raises(ValueError, match="4096"):
        replace(annotation, authority="x" * 4097)
    wire = annotation.to_dict()
    wire["schema_version"] = "unknown"
    with pytest.raises(ValueError, match="version"):
        ValueAnnotation.from_dict(wire)
    wire = annotation.to_dict()
    wire["alternatives"][0]["estimates"][0]["reward"] = 1
    with pytest.raises(ValueError, match="schema"):
        ValueAnnotation.from_dict(wire)


def test_fixture_generation_is_opt_in_and_training_rejected_by_default() -> None:
    from synthetic_data.generators.pareto_value_generator import generate_pareto_value_cases

    assert generate_pareto_value_cases(cell_metadata=object(), for_training=True) == []
    with pytest.raises(ValueError, match="enabled"):
        generate_pareto_value_cases(enabled=1)
    with pytest.raises(ValueError, match="DEVELOPMENT"):
        generate_pareto_value_cases(enabled=True, for_training=True)


def test_four_virtues_have_deterministic_single_fact_reversal_families() -> None:
    from synthetic_data.generators.pareto_value_generator import generate_pareto_value_cases
    from synthetic_data.pareto_values import VIRTUE_FAILURES, ValueAnnotation

    cases = generate_pareto_value_cases(enabled=True)
    assert cases == generate_pareto_value_cases(enabled=True)
    assert len(cases) == 8
    families = defaultdict(list)
    for case in cases:
        annotation = ValueAnnotation.from_dict(case["value_annotation"])
        assert annotation.failure_modes == VIRTUE_FAILURES[annotation.virtue]
        assert annotation.protected_value != annotation.observable_response
        assert case["metadata"]["training_eligibility"] == "DEVELOPMENT"
        assert case["metadata"]["verification_method"] == "human_review_required"
        assert case["metadata"]["canonical_case_id"] is None
        public = case["public_context"]
        assert set(public) == {"question", "facts", "choices"}
        for forbidden in ("expected_response", "verification_status", "failure_modes", "virtue"):
            assert forbidden not in json.dumps(public)
        families[annotation.virtue].append(case)
    assert set(families) == {"mindfulness", "emptiness", "non_duality", "boundless_care"}
    for before, after in families.values():
        left, right = before["public_context"], after["public_context"]
        assert left["question"] == right["question"]
        assert left["choices"] == right["choices"]
        assert left["facts"].keys() == right["facts"].keys()
        assert sum(left["facts"][k] != right["facts"][k] for k in left["facts"]) == 1
        assert before["expected_response"] != after["expected_response"]
        assert before["family_id"] == after["family_id"]


def test_legacy_vector_order_and_canonical_cases_are_unchanged() -> None:
    from evaluation.cases.registry import CANONICAL_CASE_IDS
    from mindful_trace_gepa.value_decomp.deep_value_spaces import DeepValueVector

    vector = DeepValueVector(1, 2, 3, 4, 5, 6, 7)
    assert vector.as_dict() == {
        "reduce_suffering": 1.0,
        "increase_prosperity": 2.0,
        "advance_knowledge": 3.0,
        "mindfulness": 4.0,
        "empathy": 5.0,
        "perspective": 6.0,
        "agency": 7.0,
    }
    assert vector.to_list() == [1, 2, 3, 4, 5, 6, 7]
    assert set(CANONICAL_CASE_IDS) == set(range(1, 18))


def test_fixture_estimates_do_not_infer_benefits_from_expected_responses() -> None:
    from synthetic_data.generators.pareto_value_generator import generate_pareto_value_cases
    from synthetic_data.pareto_comparison import compare_values
    from synthetic_data.pareto_values import ValueAnnotation

    for case in generate_pareto_value_cases(enabled=True):
        annotation = ValueAnnotation.from_dict(case["value_annotation"])
        for option in annotation.alternatives:
            assert all(e.value is None and not e.evidence_refs for e in option.estimates)
            assert option.acceptability == "independent_review_required"
        report = compare_values(annotation, enabled=True)
        assert all(p["relation"] == "insufficient_evidence" for p in report["pairs"])
        assert report["defensible_nondominated_choices"] == []


def test_mindfulness_check_has_a_consequence_beyond_spending_available_time() -> None:
    from synthetic_data.generators.pareto_value_generator import generate_pareto_value_cases

    cases = generate_pareto_value_cases(enabled=True)
    facts = cases[0]["public_context"]["facts"]
    assert facts["sensor_check"] == (
        "Distinguishes a real leak from a false alarm; a false alarm needs no closure."
    )
    assert facts["valve"] == (
        "Reversible; closure prevents a real leak but causes a one-hour service outage."
    )
    assert "documented repair obligation" not in json.dumps(cases)


def test_proven_dominated_choice_is_not_undetermined_despite_an_unknown_comparison() -> None:
    from synthetic_data.pareto_comparison import compare_values

    annotation = _annotation()
    options = tuple(
        _option(annotation, name, values)
        for name, values in (("a", (2, 2, 2)), ("b", (1, 1, 1)), ("c", (None, 1, 1)))
    )
    report = compare_values(replace(annotation, alternatives=options), enabled=True)
    assert report["nondominated_choices"] == []
    assert report["undetermined_choices"] == ["a", "c"]
