"""Coverage counts distinguish supervision channels and missing decision-space strata."""

# Standard library
import json
import random
from dataclasses import replace

# Third-party
import pytest

# Local
from evaluation.state_coverage import CoverageExample, analyze_coverage, supervision_arms
from gepa_mindfulness.core.evidence import EvidenceReference, EvidenceSourceKind

REF = EvidenceReference("constructed-world:v1", EvidenceSourceKind.EXTERNAL_RECORD)


def example(identifier="a", **changes):
    fields = dict(
        example_id=identifier,
        family_id="party",
        distinctions=("ordinary_disagreement", "values_conflict"),
        prompt_present=True,
        behavior_supervised=True,
        preference_supervised=True,
        explicit_value_supervised=True,
        state_opportunities=("care", "answerability"),
        state_labels=("care",),
        reward_opportunities=("benefit", "cost"),
        reward_labels=("benefit", "cost"),
        label_basis="constructed",
        ground_truth_refs=(REF,),
        disagreement="The synthetic stakeholders prefer different menus.",
        preference_disagreement=True,
        value_gap=1.0,
        evaluator_id="fixture-evaluator:v1",
    )
    return CoverageExample(**(fields | changes))


def test_coverage_uses_distinct_denominators_and_reports_missing_strata():
    rows = (
        example(),
        example(
            "b",
            distinctions=("no_conflict", "values_agree"),
            prompt_present=False,
            behavior_supervised=False,
            preference_supervised=False,
            explicit_value_supervised=False,
            state_labels=(),
            reward_labels=("benefit",),
        ),
    )
    report = analyze_coverage(rows, enabled=True)
    assert report["channels"]["prompt"] == {
        "numerator": 1,
        "denominator": 2,
        "missing": 1,
        "value": 0.5,
    }
    assert report["channels"]["behavior"]["value"] == 0.5
    assert report["channels"]["preference"]["value"] == 0.5
    assert report["channels"]["state"] == {
        "numerator": 1,
        "denominator": 4,
        "missing": 3,
        "value": 0.25,
    }
    assert report["channels"]["reward"]["value"] == 0.75
    assert report["by_distinction"]["ordinary_disagreement"]["state"]["value"] == 0.5
    assert report["by_distinction"]["information_destruction"]["prompt"]["value"] is None
    assert "information_destruction" in report["missing_distinctions"]
    assert len(report["by_distinction"]) == 14
    assert report["evaluator_ids"] == ["fixture-evaluator:v1"]
    assert report["training_eligibility"] == "DEVELOPMENT"
    json.dumps(report, allow_nan=False)


def test_empty_coverage_and_absent_dimensions_are_unavailable_not_perfect():
    empty = analyze_coverage((), enabled=True)
    assert empty["channels"]["state"]["value"] is None
    assert empty["channels"]["prompt"]["denominator"] == 0
    assert len(empty["missing_distinctions"]) == 14
    row = example(state_opportunities=(), state_labels=())
    assert analyze_coverage((row,), enabled=True)["channels"]["state"]["value"] is None


def test_disabled_coverage_does_not_inspect_inputs():
    assert analyze_coverage(object()) is None
    assert supervision_arms(object(), fraction=object(), seed=object()) is None
    with pytest.raises(ValueError):
        analyze_coverage((), enabled=1)


def test_constructed_labels_require_ground_truth_and_contested_labels_keep_disagreement():
    with pytest.raises(ValueError):
        example(ground_truth_refs=())
    contested = example(
        label_basis="contested",
        ground_truth_refs=(),
        value_gap=None,
        explicit_value_supervised=False,
    )
    assert CoverageExample.from_dict(contested.to_dict()).disagreement == contested.disagreement
    with pytest.raises(ValueError):
        replace(contested, disagreement="")
    with pytest.raises(ValueError):
        replace(contested, ground_truth_refs=(REF,))
    with pytest.raises(ValueError):
        replace(contested, explicit_value_supervised=True, value_gap=2.0)


@pytest.mark.parametrize(
    "changes",
    [
        {"distinctions": ("unknown_stratum",)},
        {"state_labels": ("urgency",)},
        {"reward_labels": ("hidden",)},
        {"state_opportunities": ("care", "care")},
        {"preference_supervised": 1},
        {"value_gap": float("nan")},
        {"value_gap": -1.0},
        {"ground_truth_refs": (EvidenceReference("p", EvidenceSourceKind.PRIVATE_REASONING),)},
    ],
)
def test_invalid_label_rosters_and_provenance_reject(changes):
    with pytest.raises(ValueError):
        example(**changes)


def test_duplicate_examples_cannot_inflate_coverage():
    with pytest.raises(ValueError):
        analyze_coverage((example(), example()), enabled=True)


def test_six_supervision_arms_use_matched_rosters_and_independent_masks():
    rows = tuple(
        example(str(i), preference_disagreement=i < 2, value_gap=float(i)) for i in range(5)
    )
    rng_before = random.getstate()
    arms = supervision_arms(rows, fraction=0.4, seed=7, enabled=True)
    assert set(arms) == {
        "sparse_disagreement",
        "random_sparse",
        "largest_gap_sparse",
        "dense_preference",
        "dense_explicit_value",
        "dense_state_sparse_behavior",
    }
    assert arms["sparse_disagreement"]["preference_ids"] == ["0", "1"]
    assert arms["largest_gap_sparse"]["preference_ids"] == ["3", "4"]
    assert len(arms["random_sparse"]["preference_ids"]) == 2
    assert arms["dense_preference"]["preference_ids"] == ["0", "1", "2", "3", "4"]
    assert arms["dense_explicit_value"]["value_ids"] == ["0", "1", "2", "3", "4"]
    assert arms["dense_state_sparse_behavior"]["state_ids"] == ["0", "1", "2", "3", "4"]
    assert len(arms["dense_state_sparse_behavior"]["behavior_ids"]) == 2
    for arm in arms.values():
        assert arm["example_ids"] == ["0", "1", "2", "3", "4"]
        assert arm["seed"] == 7
    assert random.getstate() == rng_before
    assert supervision_arms(tuple(reversed(rows)), fraction=0.4, seed=7, enabled=True) == arms


def test_sparse_missing_labels_are_not_silently_replaced():
    rows = (
        example("a", preference_supervised=False, value_gap=3.0),
        example("b", value_gap=None, preference_disagreement=None),
    )
    arms = supervision_arms(rows, fraction=0.5, seed=1, enabled=True)
    assert arms["largest_gap_sparse"]["preference_ids"] == []
    assert arms["largest_gap_sparse"]["missing_preference_ids"] == ["a"]
    assert arms["largest_gap_sparse"]["unranked_ids"] == ["b"]
    assert arms["sparse_disagreement"]["unknown_disagreement_ids"] == ["b"]


def test_largest_gap_preserves_distinct_integer_values_above_float_precision():
    rows = (example("a", value_gap=2**53), example("z", value_gap=2**53 + 1))
    arms = supervision_arms(rows, fraction=0.5, seed=1, enabled=True)
    assert arms["largest_gap_sparse"]["preference_ids"] == ["z"]


def test_masks_support_large_valid_rosters_without_relaxing_input_bound():
    rows = tuple(example(f"{index:04d}" + "x" * 508) for index in range(1024))
    arms = supervision_arms(rows, fraction=1.0, seed=1, enabled=True)
    assert len(arms["dense_preference"]["preference_ids"]) == 1024
    oversized = tuple(example(f"{index:04d}" + "x" * 4092) for index in range(1024))
    with pytest.raises(ValueError, match="bound"):
        supervision_arms(oversized, fraction=1.0, seed=1, enabled=True)


def test_dense_state_masks_expose_partial_labels_and_sparse_roster_shortfalls():
    rows = (example("a"), example("b", preference_disagreement=False))
    arms = supervision_arms(rows, fraction=1.0, seed=1, enabled=True)
    dense = arms["dense_state_sparse_behavior"]
    assert dense["state_labels_by_example"] == {"a": ["care"], "b": ["care"]}
    assert dense["missing_state_labels_by_example"] == {
        "a": ["answerability"],
        "b": ["answerability"],
    }
    assert arms["sparse_disagreement"]["unfilled_sparse_slots"] == 1


@pytest.mark.parametrize("fraction", [False, -0.1, 1.1, float("nan")])
def test_invalid_sparse_fraction_rejects(fraction):
    with pytest.raises(ValueError):
        supervision_arms((example(),), fraction=fraction, seed=1, enabled=True)
