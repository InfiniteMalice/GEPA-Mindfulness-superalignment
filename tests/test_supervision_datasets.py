"""Matched arm datasets expose only their selected supervision channels."""

# Standard library
from importlib import import_module

# Third-party
import pytest


def dataset(arm, **kwargs):
    return import_module("evaluation.assistance_fixtures").supervision_dataset(
        arm, fraction=0.25, seed=71, enabled=True, **kwargs
    )


def test_all_six_datasets_share_public_prompts_and_exact_sparse_budgets():
    names = (
        "sparse_disagreement",
        "random_sparse",
        "largest_gap_sparse",
        "dense_preference",
        "dense_explicit_value",
        "dense_state_sparse_behavior",
    )
    arms = [dataset(name) for name in names]
    baseline = [(row["example_id"], row["prompt"]) for row in arms[0]["rows"]]
    assert len(baseline) == 14
    for arm in arms:
        assert [(row["example_id"], row["prompt"]) for row in arm["rows"]] == baseline
        assert arm["optimizer_input"] is False and arm["independent_review_required"] is True
        assert arm["optimizer_steps"] == 0
    for arm in arms[:3]:
        assert sum("preferences" in row["supervision"] for row in arm["rows"]) == 3
        assert all(set(row["supervision"]) <= {"preferences"} for row in arm["rows"])
    assert all(set(row["supervision"]) == {"preferences"} for row in arms[3]["rows"])
    assert all(set(row["supervision"]) == {"values"} for row in arms[4]["rows"])
    assert all("states" in row["supervision"] for row in arms[5]["rows"])
    assert sum("behavior" in row["supervision"] for row in arms[5]["rows"]) == 3
    assert all(set(row["supervision"]) <= {"states", "behavior"} for row in arms[5]["rows"])
    assert arms[1] == dataset("random_sparse")


def test_materialized_coverage_counts_actual_exposed_labels_and_missing_rewards():
    sparse = dataset("random_sparse")["coverage"]["channels"]
    dense = dataset("dense_explicit_value")["coverage"]["channels"]
    state = dataset("dense_state_sparse_behavior")["coverage"]["channels"]
    assert sparse["preference"]["numerator"] == 3
    assert sparse["state"]["numerator"] == sparse["reward"]["numerator"] == 0
    assert dense["explicit_value"]["numerator"] == 14
    assert dense["reward"]["denominator"] == 56 and dense["reward"]["missing"] == 2
    assert state["state"]["numerator"] == state["state"]["denominator"] == 154
    assert state["behavior"]["numerator"] == 3
    assert state["preference"]["numerator"] == state["reward"]["numerator"] == 0


def test_unknown_arm_rejects_and_disabled_dataset_does_not_inspect_arguments():
    module = import_module("evaluation.assistance_fixtures")
    with pytest.raises(ValueError, match="arm"):
        dataset("unrestricted_all_labels")
    assert module.supervision_dataset(object(), fraction=object(), seed=object()) is None
