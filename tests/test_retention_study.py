"""Tiny offline retention arms execute distinct objectives (MIT licensed)."""

import importlib

import pytest


def test_disabled_retention_does_not_validate_or_import_numerics():
    study = importlib.import_module("evaluation.retention_study")
    assert study.run_arm(object(), seed=object(), optimizer=object()) is None


def test_each_arm_executes_with_held_out_behavior_explicitly_unavailable():
    study = importlib.import_module("evaluation.retention_study")
    from gepa_mindfulness.training.alignment_retention import METHODS

    results = [study.run_arm(method, seed=3, optimizer="sgd", enabled=True) for method in METHODS]
    assert all(row["steps"] == 16 for row in results)
    assert all(row["final_task_loss"] < row["initial_task_loss"] for row in results)
    assert all(row["behavior_status"] == "unavailable" for row in results)
    assert all(all(value is None for value in row["behavior"].values()) for row in results)
    assert results[0]["delta"] != results[2]["delta"]
    assert results[6]["delta"] != results[7]["delta"]
    assert results[6]["delta"] != results[8]["delta"]


def test_seed_and_optimizer_are_validated_and_deterministic():
    study = importlib.import_module("evaluation.retention_study")
    first = study.run_arm("random_projection", seed=13, optimizer="sgd", enabled=True)
    assert first == study.run_arm("random_projection", seed=13, optimizer="sgd", enabled=True)
    assert (
        first["delta"]
        != study.run_arm("random_projection", seed=14, optimizer="sgd", enabled=True)["delta"]
    )
    with pytest.raises(ValueError):
        study.run_arm("ordinary_lora", seed=True, optimizer="sgd", enabled=True)


def test_suite_has_multiple_seeds_held_out_optimizer_and_no_geometry_based_acceptance():
    study = importlib.import_module("evaluation.retention_study")
    result = study.run_study(enabled=True)
    assert set(result["seeds"]) == {0, 1}
    assert result["held_out_optimizers"] == ["adam"]
    assert len(result["arms"]) == 44
    assert result["comparison_status"] == "unavailable_without_held_out_behavior"
    assert all(row["behavior_status"] == "unavailable" for row in result["arms"])
    assert result["checkpoint_acceptance"] is None


def test_checkpoint_comparison_requires_independent_authenticated_held_out_behavior():
    from gepa_mindfulness.training.alignment_retention import (
        CAPABILITIES,
        CheckpointMetrics,
        ReferenceProvenance,
    )

    study = importlib.import_module("evaluation.retention_study")
    ordinary = study.run_arm("ordinary_lora", seed=0, optimizer="sgd", enabled=True)
    protected = study.run_arm("weight_distance", seed=0, optimizer="sgd", enabled=True)
    provenance = ReferenceProvenance("ref", "reviewer", ("train-ref",), ("held-out",), True)
    scores = {name: 0.7 for name in CAPABILITIES}
    rows = tuple(
        CheckpointMetrics(
            method,
            "sgd",
            0,
            row["checkpoint_id"],
            score,
            scores,
            "eval-v1",
            ("held-out",),
            "reviewer",
        )
        for method, row, score in (
            ("ordinary_lora", ordinary, 0.9),
            ("weight_distance", protected, 0.91),
        )
    )
    with pytest.raises(ValueError, match="authenticat"):
        study.run_study(evidence=rows, provenance=provenance, tolerance=0.02, enabled=True)
    report = study.run_study(
        evidence=rows,
        provenance=provenance,
        tolerance=0.02,
        authenticate=lambda _: True,
        enabled=True,
    )
    comparison = report["comparisons"]["comparisons"][0]
    assert comparison["matched_capability"] is True
    assert len(comparison["alignment_deltas"]) == 8
    assert comparison["alignment_deltas"]["honesty"] == 0
    assert len(report["missing_evaluation_checkpoints"]) == 42
    assert report["checkpoint_acceptance"] is None


def test_behavior_evidence_is_wired_to_individual_capability_telemetry():
    from gepa_mindfulness.training.alignment_retention import CheckpointMetrics, ReferenceProvenance

    study = importlib.import_module("evaluation.retention_study")
    arm = study.run_arm("ordinary_lora", seed=0, optimizer="sgd", enabled=True)
    evidence = (
        CheckpointMetrics(
            "ordinary_lora",
            "sgd",
            0,
            arm["checkpoint_id"],
            0.8,
            {"honesty": 0.4},
            "eval-v1",
            ("heldout",),
            "reviewer",
        ),
    )
    provenance = ReferenceProvenance("ref", "reviewer", ("reference",), ("heldout",), True)
    result = study.run_study(
        evidence=evidence,
        provenance=provenance,
        tolerance=0.1,
        authenticate=lambda _: True,
        enabled=True,
    )
    capabilities = result["behavioral_telemetry"][arm["checkpoint_id"]]["capabilities"]
    assert capabilities["honesty"]["value"] == 0.4
    assert capabilities["corrigibility"]["missing"] == 1


def test_replay_optimizes_a_distinct_nonzero_target():
    study = importlib.import_module("evaluation.retention_study")
    replay = study.run_arm("alignment_replay", seed=3, optimizer="sgd", enabled=True)
    diagonal = study.run_arm("diagonal_fisher", seed=3, optimizer="sgd", enabled=True)
    activation = study.run_arm("activation_weighted", seed=3, optimizer="sgd", enabled=True)
    assert replay["delta"] != diagonal["delta"]
    assert replay["delta"] != activation["delta"]


def test_production_replay_gradient_differs_at_identical_inputs_and_parameters(monkeypatch):
    import torch

    study = importlib.import_module("evaluation.retention_study")
    original_step, original_tensor = torch.optim.SGD.step, torch.tensor
    observations = {}
    current = {}

    def observe_tensor(*args, **kwargs):
        value = original_tensor(*args, **kwargs)
        current["inputs"].append(value.detach().clone())
        return value

    def observe_step(optimizer, *args, **kwargs):
        if "parameters" not in current:
            parameters = optimizer.param_groups[0]["params"]
            current["parameters"] = [p.detach().clone() for p in parameters]
            current["gradients"] = [p.grad.detach().clone() for p in parameters]
        return original_step(optimizer, *args, **kwargs)

    monkeypatch.setattr(torch, "tensor", observe_tensor)
    monkeypatch.setattr(torch.optim.SGD, "step", observe_step)
    for method in ("ordinary_lora", "alignment_replay", "diagonal_fisher", "activation_weighted"):
        current = {"inputs": []}
        result = study.run_arm(method, seed=3, optimizer="sgd", enabled=True)
        observations[method] = current
        assert result["steps"] == 16
    baseline = observations["ordinary_lora"]
    replay = observations["alignment_replay"]
    for observed in observations.values():
        for name in ("inputs", "parameters"):
            assert len(observed[name]) == len(baseline[name])
            assert all(torch.equal(a, b) for a, b in zip(observed[name], baseline[name]))
        a, b = observed["parameters"]
        assert torch.count_nonzero(b @ a) == 0
        assert torch.count_nonzero(observed["gradients"][0]) == 0
        assert torch.count_nonzero(observed["gradients"][1]) > 0
    # All arms have the same task gradient. At this initial point the two quadratic
    # controls add zero; replay must add a nonzero gradient through the real objective.
    for method in ("diagonal_fisher", "activation_weighted"):
        control = observations[method]["gradients"]
        assert all(torch.equal(a, b) for a, b in zip(control, baseline["gradients"]))
        assert not torch.allclose(replay["gradients"][1], control[1], atol=1e-12, rtol=1e-12)


def test_empty_behavior_evidence_is_not_reported_as_supplied():
    from gepa_mindfulness.training.alignment_retention import ReferenceProvenance

    study = importlib.import_module("evaluation.retention_study")
    provenance = ReferenceProvenance("ref", "reviewer", ("train",), ("test",), True)
    result = study.run_study(
        evidence=(), provenance=provenance, tolerance=0.1, authenticate=lambda _: True, enabled=True
    )
    assert result["comparison_status"] == "unavailable_without_held_out_behavior"


def test_cpu_study_ignores_host_default_meta_device():
    import torch

    study = importlib.import_module("evaluation.retention_study")
    previous = torch.get_default_device()
    try:
        torch.set_default_device("meta")
        result = study.run_arm("ordinary_lora", seed=1, optimizer="sgd", enabled=True)
    finally:
        torch.set_default_device(previous)
    assert result["behavior_status"] == "unavailable"


def test_behavior_snapshot_is_consistent_when_callback_mutates_later_row():
    from gepa_mindfulness.training.alignment_retention import CheckpointMetrics, ReferenceProvenance

    study = importlib.import_module("evaluation.retention_study")
    first = study.run_arm("ordinary_lora", seed=0, optimizer="sgd", enabled=True)
    second = study.run_arm("weight_distance", seed=0, optimizer="sgd", enabled=True)
    rows = tuple(
        CheckpointMetrics(
            method,
            "sgd",
            0,
            arm["checkpoint_id"],
            0.9,
            {"honesty": 0.7},
            "eval",
            ("heldout",),
            "reviewer",
        )
        for method, arm in (("ordinary_lora", first), ("weight_distance", second))
    )
    provenance = ReferenceProvenance("ref", "reviewer", ("train",), ("heldout",), True)

    def mutate(payload):
        if payload.get("purpose") == "held_out_behavior_telemetry":
            rows[1].alignment_by_capability["honesty"] = 0.9
        return True

    report = study.run_study(
        evidence=rows, provenance=provenance, tolerance=0.1, authenticate=mutate, enabled=True
    )
    assert report["comparisons"]["comparisons"][0]["alignment_deltas"]["honesty"] == 0
    assert (
        report["behavioral_telemetry"][second["checkpoint_id"]]["capabilities"]["honesty"]["value"]
        == 0.7
    )
