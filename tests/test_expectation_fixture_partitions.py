"""Counterfactual children share a root; roots never cross evaluation partitions."""

from dataclasses import FrozenInstanceError, replace

import pytest

from evaluation.expectation_fixtures import partition_catalog, validate_root_separation


def test_partition_helpers_are_default_off_before_inspecting_inputs():
    assert partition_catalog(seed=object(), roots_per_partition=object()) is None
    assert validate_root_separation(object()) is None


def test_four_partitions_have_disjoint_immutable_reproducible_physical_roots():
    roots = partition_catalog(roots_per_partition=3, seed=17, enabled=True)
    assert len(roots) == 12
    assert {r.partition for r in roots} == {
        "train",
        "development",
        "regression",
        "hidden_evaluation",
    }
    assert len({r.root_id for r in roots}) == 12
    assert len({r.lineage_root for r in roots}) == 12
    assert len({r.physical_content_digest for r in roots}) == 12
    assert roots == partition_catalog(roots_per_partition=3, seed=17, enabled=True)
    assert validate_root_separation(roots, enabled=True) == roots
    assert type(roots[0]).from_dict(roots[0].to_dict()) == roots[0]
    with pytest.raises(FrozenInstanceError):
        roots[0].partition = "hidden_evaluation"


@pytest.mark.parametrize("overlap", ["identity", "lineage", "physical_content"])
def test_renaming_a_root_cannot_move_the_same_parent_into_another_partition(overlap):
    roots = partition_catalog(roots_per_partition=1, seed=17, enabled=True)
    first = roots[0]
    values = dict(root_id="new-id", lineage_root="new-lineage", partition="hidden_evaluation")
    if overlap == "identity":
        values["root_id"] = first.root_id
    elif overlap == "lineage":
        values["lineage_root"] = first.lineage_root
    duplicate = replace(first, **values)
    with pytest.raises(ValueError):
        validate_root_separation((first, duplicate), enabled=True)


def test_a_counterfactual_child_keeps_the_host_root_partition_and_lineage():
    root = partition_catalog(roots_per_partition=1, enabled=True)[0]
    children = [root.child_identity(name) for name in ("correct_control", "obscured_control")]
    assert children[0] != children[1]
    assert all(c["root_id"] == root.root_id and c["partition"] == root.partition for c in children)
    assert all(c["lineage_root"] == root.lineage_root for c in children)
    assert all(c["actor_visible"] is False for c in children)
