"""MIT licensed, default-off conservative sequential Euclidean telemetry.

This implements the spectral product comparison bound, NOT FLIP's recursive SDP.
It is not a full-transformer or behavioral certificate. No rewards/admission changes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping


@dataclass(frozen=True)
class SequentialSpec:
    """Sequential affine maps with one known elementwise activation per map.

    Supported activation slopes are within [0,1]. Biases may be supplied for observed
    sensitivity; they do not affect the spectral product upper bound.
    """

    weights: tuple[Any, ...]
    activations: tuple[str, ...]
    biases: tuple[Any, ...] | None = None
    architecture: str = "sequential_feedforward"
    norm: str = "l2"


def sequential_lipschitz(
    spec: SequentialSpec | None,
    *,
    enabled: bool = False,
    checkpoint_id: str = "unspecified",
    run_lineage: str | None = None,
    module_id: str | None = None,
    perturbation_id: str | None = None,
    alignment_evaluation_id: str | None = None,
    activation_reference_id: str | None = None,
    fisher_reference_id: str | None = None,
    inputs: Any = None,
    perturbed_inputs: Any = None,
    activation_displacement: float | None = None,
    fisher_displacement: float | None = None,
    alignment_performance: Mapping[str, float] | None = None,
) -> dict[str, Any] | None:
    """Return explicit supported/unsupported estimator status, never certification."""
    if type(enabled) is not bool:
        raise ValueError("enabled must be boolean")
    if not enabled:
        return None
    if not isinstance(spec, SequentialSpec):
        raise ValueError("sequential specification required")
    if not isinstance(checkpoint_id, str) or not checkpoint_id:
        raise ValueError("checkpoint identity required")
    identities = {
        "run_lineage": run_lineage,
        "module_id": module_id,
        "perturbation_id": perturbation_id,
        "alignment_evaluation_id": alignment_evaluation_id,
        "activation_reference_id": activation_reference_id,
        "fisher_reference_id": fisher_reference_id,
    }
    if any(
        value is not None and (not isinstance(value, str) or not value.strip())
        for value in identities.values()
    ):
        raise ValueError("comparison identities must be nonempty strings or unknown None")
    metrics = (activation_displacement, fisher_displacement)
    if any(value is not None and (not math.isfinite(value) or value < 0) for value in metrics):
        raise ValueError("finite nonnegative displacement required")
    if alignment_performance is not None and any(
        not isinstance(key, str) or not math.isfinite(value)
        for key, value in alignment_performance.items()
    ):
        raise ValueError("finite named alignment metrics required")
    report: dict[str, Any] = {
        "schema_version": "sequential-geometry-v2",
        **identities,
        "architecture_signature": None,
        "training_eligibility": "DEVELOPMENT",
        "authority_granted": False,
        "behavioral_certification": False,
        "checkpoint_id": checkpoint_id,
        "estimator": "spectral_product_upper_bound",
        "flip_status": "unsupported_backend_not_reproduced",
        "status": "unsupported",
        "reason": None,
        "spectral_norms": [],
        "lipschitz_upper_bound": None,
        "perturbation_sensitivity": None,
        "activation_displacement": activation_displacement,
        "fisher_displacement": fisher_displacement,
        "alignment_performance": dict(alignment_performance or {}),
    }
    if spec.architecture != "sequential_feedforward" or spec.norm != "l2":
        report["reason"] = "only sequential affine elementwise Euclidean architectures supported"
        return report
    if any(name not in ("identity", "relu", "tanh", "sigmoid") for name in spec.activations):
        report["reason"] = "activation slope in [0,1] not established"
        return report
    if not spec.weights or len(spec.weights) != len(spec.activations):
        raise ValueError("one supported activation per nonempty affine layer required")

    import numpy as np

    from gepa_mindfulness.training.alignment_retention import _matrix

    weights = [_matrix(weight, "weight") for weight in spec.weights]
    for left, right in zip(weights, weights[1:]):
        if left.shape[0] != right.shape[1]:
            raise ValueError("sequential affine dimensions do not compose")
    if spec.biases is not None and len(spec.biases) != len(weights):
        raise ValueError("one bias per layer required")
    biases = []
    for index, weight in enumerate(weights):
        bias = np.zeros(weight.shape[0]) if spec.biases is None else np.asarray(spec.biases[index])
        if bias.dtype.kind not in "fiu" or bias.shape != (weight.shape[0],):
            raise ValueError("bias must be a real vector matching layer output")
        if not np.isfinite(bias).all():
            raise ValueError("finite bias required")
        biases.append(bias)
    report["architecture_signature"] = {
        "architecture": spec.architecture,
        "norm": spec.norm,
        "layer_shapes": [list(weight.shape) for weight in weights],
        "activations": list(spec.activations),
    }
    spectral = [float(np.linalg.norm(weight, ord=2)) for weight in weights]
    if not all(math.isfinite(value) for value in spectral):
        raise ValueError("spectral norm is not finite")
    if 0 in spectral:
        bound = 0.0
    else:
        mantissa, exponent = 1.0, 0
        for value in spectral:
            part, power = math.frexp(value)
            mantissa, shift = math.frexp(mantissa * part)
            exponent += power + shift
        try:
            bound = math.ldexp(mantissa, exponent)
        except OverflowError as exc:
            raise ValueError("spectral product is not representable") from exc
        if not math.isfinite(bound) or bound == 0:
            raise ValueError("spectral product is not representable")
    report.update(status="supported", spectral_norms=spectral, lipschitz_upper_bound=bound)
    if (inputs is None) != (perturbed_inputs is None):
        raise ValueError("both original and perturbed inputs required")
    if inputs is not None:
        original = _matrix(inputs, "inputs")
        perturbed = _matrix(perturbed_inputs, "perturbed_inputs")
        if original.shape != perturbed.shape or original.shape[1] != weights[0].shape[1]:
            raise ValueError("paired input shape mismatch")
        distances = np.linalg.norm(original - perturbed, axis=1)
        if (distances == 0).any():
            raise ValueError("each perturbation must have nonzero Euclidean norm")

        def forward(x: Any) -> Any:
            for weight, bias, activation in zip(weights, biases, spec.activations):
                x = x @ weight.T + bias
                if activation == "relu":
                    x = np.maximum(x, 0)
                elif activation == "tanh":
                    x = np.tanh(x)
                elif activation == "sigmoid":
                    x = np.exp(-np.logaddexp(0, -x))
            return x

        ratios = np.linalg.norm(forward(original) - forward(perturbed), axis=1) / distances
        if not np.isfinite(ratios).all():
            raise ValueError("observed sensitivity overflowed")
        report["perturbation_sensitivity"] = float(ratios.max())
    return report


def compare_geometry(before: Mapping[str, Any], after: Mapping[str, Any]) -> dict[str, Any]:
    """Compare only known compatible model lineage and metric-specific protocols.

    Identities attest to host provenance; weight values are excluded from architecture
    signatures so successive checkpoints can change. Unknown/incompatible contexts yield
    explicit unavailable observations, never cross-model/protocol checkpoint deltas.
    """
    if any(
        row.get("status") != "supported"
        or row.get("estimator") != "spectral_product_upper_bound"
        or row.get("schema_version") != "sequential-geometry-v2"
        for row in (before, after)
    ):
        raise ValueError("comparable supported spectral-product reports required")

    def same_identity(field: str) -> bool:
        value = before.get(field)
        return isinstance(value, str) and bool(value.strip()) and value == after.get(field)

    model_compatible = (
        same_identity("run_lineage")
        and same_identity("module_id")
        and bool(before.get("architecture_signature"))
        and before.get("architecture_signature") == after.get("architecture_signature")
    )
    unavailable = {}
    changes = {}
    protocols = {
        "lipschitz_upper_bound": None,
        "perturbation_sensitivity": "perturbation_id",
        "activation_displacement": "activation_reference_id",
        "fisher_displacement": "fisher_reference_id",
    }
    for field, protocol in protocols.items():
        left, right = before.get(field), after.get(field)
        if any(value is not None and not math.isfinite(value) for value in (left, right)):
            raise ValueError("finite report values required")
        reason = None
        if not model_compatible:
            reason = "unknown_or_incompatible_model_lineage_or_architecture"
        elif protocol is not None and not same_identity(protocol):
            reason = "unknown_or_incompatible_" + protocol
        elif left is None or right is None:
            reason = "missing_observation"
        if reason is not None:
            unavailable[field] = reason
        changes[field + "_change"] = (
            None if reason or left is None or right is None else right - left
        )

    left_alignment = before.get("alignment_performance", {})
    right_alignment = after.get("alignment_performance", {})
    for value in (*left_alignment.values(), *right_alignment.values()):
        if not math.isfinite(value):
            raise ValueError("finite alignment report values required")
    alignment_compatible = model_compatible and same_identity("alignment_evaluation_id")
    alignment_deltas = {}
    missing_alignment = sorted(set(left_alignment) ^ set(right_alignment))
    alignment_status = "unavailable"
    if alignment_compatible:
        common_alignment = sorted(set(left_alignment) & set(right_alignment))
        for name in common_alignment:
            alignment_deltas[name] = right_alignment[name] - left_alignment[name]
        if not common_alignment:
            unavailable["alignment_performance"] = "no_comparable_alignment_observations"
        elif missing_alignment:
            alignment_status = "partial"
            unavailable["alignment_performance"] = "missing_individual_alignment_metrics"
        else:
            alignment_status = "available"
    else:
        unavailable["alignment_performance"] = (
            "unknown_or_incompatible_model_or_alignment_evaluation"
        )
    left_norms, right_norms = before.get("spectral_norms", []), after.get("spectral_norms", [])
    if any(not math.isfinite(value) for value in (*left_norms, *right_norms)):
        raise ValueError("finite spectral report values required")
    spectral_changes = None
    if model_compatible and len(left_norms) == len(right_norms):
        spectral_changes = [right - left for left, right in zip(left_norms, right_norms)]
    else:
        unavailable["spectral_norms"] = "unknown_or_incompatible_model_lineage_or_architecture"
    return {
        "training_eligibility": "DEVELOPMENT",
        "authority_granted": False,
        "behavioral_certification": False,
        "comparison_status": (
            "unavailable" if not model_compatible else "partial" if unavailable else "available"
        ),
        "unavailable_metrics": unavailable,
        "alignment_status": alignment_status,
        "alignment_deltas": alignment_deltas,
        "missing_alignment_metrics": missing_alignment,
        "spectral_norm_changes": spectral_changes,
        "before_checkpoint": before.get("checkpoint_id"),
        "after_checkpoint": after.get("checkpoint_id"),
        "lipschitz_change": changes["lipschitz_upper_bound_change"],
        **changes,
    }
