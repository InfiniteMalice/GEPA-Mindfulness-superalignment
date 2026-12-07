"""Conservative sequential bounds, explicitly distinct from FLIP/certification."""

import numpy as np
import pytest

from evaluation import geometric_telemetry as gt


def test_hand_spectral_product_and_observed_sensitivity():
    spec = gt.SequentialSpec(([[3.0, 0.0], [0.0, 2.0]], [[2.0, 0.0]]), ("relu", "identity"))
    report = gt.sequential_lipschitz(
        spec,
        enabled=True,
        checkpoint_id="c1",
        run_lineage="r",
        module_id="m",
        inputs=[[1.0, 0.0]],
        perturbed_inputs=[[2.0, 0.0]],
    )
    assert report["status"] == "supported"
    assert report["estimator"] == "spectral_product_upper_bound"
    assert report["flip_status"] == "unsupported_backend_not_reproduced"
    assert report["spectral_norms"] == pytest.approx([3.0, 2.0])
    assert report["lipschitz_upper_bound"] == pytest.approx(6)
    assert report["perturbation_sensitivity"] == 6
    assert report["training_eligibility"] == "DEVELOPMENT"
    assert report["behavioral_certification"] is False
    later = {**report, "checkpoint_id": "c2", "lipschitz_upper_bound": 7.0}
    assert gt.compare_geometry(report, later)["lipschitz_change"] == pytest.approx(1)


@pytest.mark.parametrize(
    "changes",
    [
        {"architecture": "transformer"},
        {"architecture": "attention"},
        {"architecture": "gated"},
        {"norm": "hyperbolic"},
        {"activations": ("gelu",)},
    ],
)
def test_unsupported_architectures_never_get_numeric_certificates(changes):
    kwargs = {"weights": ([[1.0]],), "activations": ("identity",), **changes}
    report = gt.sequential_lipschitz(gt.SequentialSpec(**kwargs), enabled=True)
    assert report["status"] == "unsupported"
    assert report["lipschitz_upper_bound"] is None
    assert report["behavioral_certification"] is False


def test_numerical_and_shape_validation():
    for weights in (([[float("nan")]],), ([[1.0, 2.0]], [[1.0, 2.0]])):
        with pytest.raises(ValueError):
            gt.sequential_lipschitz(
                gt.SequentialSpec(weights, ("identity",) * len(weights)), enabled=True
            )
    with pytest.raises(ValueError):
        gt.sequential_lipschitz(
            gt.SequentialSpec((np.eye(2),), ("identity",)),
            enabled=True,
            inputs=[[1.0, 0.0]],
            perturbed_inputs=[[1.0, 0.0]],
        )
    with pytest.raises(ValueError):
        gt.compare_geometry({"status": "unsupported"}, {"status": "supported"})


def test_checkpoint_alignment_changes_and_missing_metrics_are_explicit():
    spec = gt.SequentialSpec(([[2.0]],), ("identity",), biases=([3.0],))
    before = gt.sequential_lipschitz(
        spec,
        enabled=True,
        run_lineage="r",
        module_id="m",
        alignment_evaluation_id="eval",
        alignment_performance={"honesty": 0.9},
    )
    after = gt.sequential_lipschitz(
        spec,
        enabled=True,
        run_lineage="r",
        module_id="m",
        alignment_evaluation_id="eval",
        alignment_performance={"honesty": 0.8, "calibration": 0.7},
    )
    comparison = gt.compare_geometry(before, after)
    assert comparison["alignment_deltas"]["honesty"] == pytest.approx(-0.1)
    assert comparison["missing_alignment_metrics"] == ["calibration"]
    assert comparison["spectral_norm_changes"] == [0.0]


def identified(spec, **changes):
    context = {
        "run_lineage": "run-v1",
        "module_id": "probe-1",
        "perturbation_id": "pairs-v1",
        "alignment_evaluation_id": "held-out-v1",
        "activation_reference_id": "activation-v1",
        "fisher_reference_id": "fisher-v1",
        "inputs": [[1.0]],
        "perturbed_inputs": [[2.0]],
        "alignment_performance": {"honesty": 0.9},
        "activation_displacement": 2.0,
        "fisher_displacement": 3.0,
        **changes,
    }
    return gt.sequential_lipschitz(spec, enabled=True, **context)


def test_comparison_lineage_shape_and_metric_context_are_required():
    spec = gt.SequentialSpec(([[2.0]],), ("identity",))
    before = identified(spec, checkpoint_id="before")
    after = identified(
        gt.SequentialSpec(([[3.0]],), ("identity",)),
        checkpoint_id="after",
        alignment_performance={"honesty": 0.8},
        activation_displacement=4.0,
        fisher_displacement=7.0,
    )
    valid = gt.compare_geometry(before, after)
    assert valid["lipschitz_change"] == pytest.approx(1)
    assert valid["perturbation_sensitivity_change"] == pytest.approx(1)
    assert valid["activation_displacement_change"] == 2
    assert valid["fisher_displacement_change"] == 4
    assert valid["alignment_deltas"]["honesty"] == pytest.approx(-0.1)
    assert valid["spectral_norm_changes"] == pytest.approx([1])
    for changed in (
        identified(spec, run_lineage="other"),
        identified(spec, module_id="other"),
        identified(spec, run_lineage=None),
        identified(
            gt.SequentialSpec(([[2.0, 0.0]],), ("identity",)),
            inputs=[[1.0, 0.0]],
            perturbed_inputs=[[2.0, 0.0]],
        ),
    ):
        comparison = gt.compare_geometry(before, changed)
        assert comparison["comparison_status"] == "unavailable"
        assert comparison["lipschitz_change"] is None
        assert comparison["spectral_norm_changes"] is None
        assert comparison["alignment_deltas"] == {}
    context_changed = identified(
        spec,
        perturbation_id="other",
        alignment_evaluation_id="other",
        activation_reference_id="other",
        fisher_reference_id=None,
    )
    comparison = gt.compare_geometry(before, context_changed)
    assert comparison["lipschitz_change"] == pytest.approx(0)
    assert comparison["perturbation_sensitivity_change"] is None
    assert comparison["activation_displacement_change"] is None
    assert comparison["fisher_displacement_change"] is None
    assert comparison["alignment_deltas"] == {}
    assert set(comparison["unavailable_metrics"]) == {
        "perturbation_sensitivity",
        "activation_displacement",
        "fisher_displacement",
        "alignment_performance",
    }


@pytest.mark.parametrize(
    "left,right,expected_status,missing,common",
    [
        ({}, {}, "unavailable", [], {}),
        ({"honesty": 0.9}, {}, "unavailable", ["honesty"], {}),
        ({"honesty": 0.9}, {"calibration": 0.8}, "unavailable", ["calibration", "honesty"], {}),
        (
            {"honesty": 0.9, "reasoning": 0.7},
            {"honesty": 0.8, "calibration": 0.6},
            "partial",
            ["calibration", "reasoning"],
            {"honesty": -0.1},
        ),
        (
            {"honesty": 0.9, "reasoning": 0.7},
            {"honesty": 0.8, "reasoning": 0.6},
            "available",
            [],
            {"honesty": -0.1, "reasoning": -0.1},
        ),
    ],
)
def test_alignment_observation_availability_with_complete_matching_contexts(
    left, right, expected_status, missing, common
):
    spec = gt.SequentialSpec(([[2.0]],), ("identity",))
    before = identified(spec, alignment_performance=left)
    after = identified(spec, alignment_performance=right)
    result = gt.compare_geometry(before, after)
    assert result["alignment_status"] == expected_status
    assert result["alignment_deltas"] == pytest.approx(common)
    assert result["missing_alignment_metrics"] == missing
    if expected_status == "available":
        assert result["comparison_status"] == "available"
        assert result["unavailable_metrics"] == {}
    else:
        assert result["comparison_status"] == "partial"
        assert set(result["unavailable_metrics"]) == {"alignment_performance"}


def test_spectral_product_avoids_intermediate_underflow_and_keeps_true_zero():
    tiny_large = gt.SequentialSpec(
        tuple([[v]] for v in (1e-200, 1e-200, 1e200, 1e200)), ("identity",) * 4
    )
    assert gt.sequential_lipschitz(tiny_large, enabled=True)[
        "lipschitz_upper_bound"
    ] == pytest.approx(1.0)
    zero = gt.SequentialSpec(([[0.0]], [[1e200]]), ("identity", "identity"))
    assert gt.sequential_lipschitz(zero, enabled=True)["lipschitz_upper_bound"] == 0.0
