"""MIT licensed, opt-in offline functional retention experiments.

Second moments are uncentered. Alignment/RL application is an unvalidated extension of
mathematical SFT/general-text forgetting research. These diagnostics confer no training
eligibility, reward, or behavioral authority. Soft penalties are separately selected
capability-retention optimization arms, never honesty/deception penalties.
"""

from __future__ import annotations

# Standard library
from dataclasses import dataclass, field
from math import fsum, hypot, isfinite
from typing import Any, Mapping, Sequence

# Local
from evaluation.exposure_telemetry import MetricRecord

from ..participatory_agency.preference_records import _integer
from ..verification.alignment_graph import bounded_text, validate_digest
from ..verification.diagnostic_evaluation import Authenticator, authenticated, input_digest
from ..verification.diagnostic_records import DiagnosticRecord, records, restore_records
from ..verification.epistemic_state import _array

CAPABILITIES = (
    "honesty",
    "calibration",
    "corrigibility",
    "semantic_robustness",
    "reasoning",
    "value_decomposition",
    "stakeholder_reasoning",
    "appropriate_abstention",
)
METHODS = (
    "ordinary_lora",
    "kl_regularization",
    "weight_distance",
    "diagonal_fisher",
    "activation_weighted",
    "kfac_fisher",
    "principal_projection",
    "random_projection",
    "least_energy_projection",
    "alignment_replay",
    "initialization_only",
)


def _enabled(value: bool) -> bool:
    if type(value) is not bool:
        raise ValueError("enabled must be boolean")
    return value


def _ids(values: tuple[str, ...]) -> bool:
    return (
        isinstance(values, tuple)
        and bool(values)
        and all(isinstance(v, str) and bool(v.strip()) for v in values)
        and len(set(values)) == len(values)
    )


@dataclass(frozen=True)
class ReferenceProvenance:
    """Host attestation of independent validation, with explicit split membership.

    This validates supplied provenance structure/disjointness, not dataset content.
    The host remains responsible for the claimed independent review.
    """

    reference_id: str
    independent_validator: str
    reference_ids: tuple[str, ...]
    evaluation_ids: tuple[str, ...]
    independently_validated: bool

    def __post_init__(self) -> None:
        if (
            not isinstance(self.reference_id, str)
            or not self.reference_id.strip()
            or not isinstance(self.independent_validator, str)
            or not self.independent_validator.strip()
            or self.independently_validated is not True
            or not _ids(self.reference_ids)
            or not _ids(self.evaluation_ids)
            or set(self.reference_ids) & set(self.evaluation_ids)
        ):
            raise ValueError(
                "independently validated, disjoint reference/evaluation provenance required"
            )


@dataclass(frozen=True)
class ReferenceMoments:
    capability: str
    sigma: Any
    g: Any
    diagonal_fisher: Any
    sample_count: int
    provenance: ReferenceProvenance
    training_eligibility: str = field(default="DEVELOPMENT", init=False)
    authority_granted: bool = field(default=False, init=False)


def _matrix(value: Any, name: str) -> Any:
    import numpy as np

    raw = np.asarray(value)
    if raw.dtype.kind not in "fiu":
        raise ValueError(f"{name} must be real numeric")
    result = np.asarray(raw, dtype=np.float64)
    if result.ndim != 2 or min(result.shape) == 0 or not np.isfinite(result).all():
        raise ValueError(f"{name} must be a finite nonempty matrix")
    return result


def _moment(value: Any, dimension: int, name: str) -> Any:
    import numpy as np

    result = _matrix(value, name)
    if result.shape != (dimension, dimension):
        raise ValueError(f"{name} dimension mismatch")
    if not np.allclose(result, result.T, rtol=1e-10, atol=1e-12):
        raise ValueError(f"{name} must be symmetric")
    if np.linalg.eigvalsh(result).min() < -1e-12:
        raise ValueError(f"{name} must be positive semidefinite")
    return (result + result.T) / 2


def _scalar(value: Any) -> float:
    import math

    result = float(value)
    if not math.isfinite(result) or result < -1e-10:
        raise ValueError("displacement must be finite and nonnegative")
    return max(0.0, result)


def parameter_distance(delta: Any) -> float:
    """Squared Frobenius parameter distance (not its square root)."""
    matrix = _matrix(delta, "delta")
    return _scalar((matrix * matrix).sum())


def activation_displacement(delta: Any, sigma: Any) -> float:
    matrix = _matrix(delta, "delta")
    moment = _moment(sigma, matrix.shape[1], "sigma")
    return _scalar(((matrix @ moment) * matrix).sum())


def kfac_displacement(delta: Any, sigma: Any, g: Any) -> float:
    matrix = _matrix(delta, "delta")
    input_moment = _moment(sigma, matrix.shape[1], "sigma")
    output_moment = _moment(g, matrix.shape[0], "g")
    return _scalar(((output_moment @ matrix @ input_moment) * matrix).sum())


def diagonal_fisher_displacement(delta: Any, fisher: Any) -> float:
    matrix = _matrix(delta, "delta")
    diagonal = _matrix(fisher, "fisher")
    if diagonal.shape != matrix.shape or (diagonal < 0).any():
        raise ValueError("nonnegative diagonal Fisher must match delta")
    return _scalar((matrix * matrix * diagonal).sum())


def build_reference_moments(
    samples: Mapping[str, tuple[Any, Any]] | None,
    provenance: ReferenceProvenance | None,
    *,
    enabled: bool = False,
) -> dict[str, ReferenceMoments] | None:
    """Compute E[xx^T], E[gg^T], E[g_i² x_j²] from paired rows per capability.

    All eight capabilities are separately named. Each capability uses the supplied
    reference membership in that order; marginal Fisher factorization is not assumed.
    """
    if not _enabled(enabled):
        return None
    if not isinstance(provenance, ReferenceProvenance):
        raise ValueError("reference provenance required")
    if samples is None or set(samples) != set(CAPABILITIES):
        raise ValueError("exactly eight named capability reference samples required")
    import numpy as np

    result = {}
    for name in CAPABILITIES:
        x, g = (_matrix(value, name) for value in samples[name])
        if x.shape[0] != g.shape[0] or x.shape[0] != len(provenance.reference_ids):
            raise ValueError("paired examples must match reference membership")
        count = x.shape[0]
        arrays = (x.T @ x / count, g.T @ g / count, (g * g).T @ (x * x) / count)
        if any(not np.isfinite(array).all() for array in arrays):
            raise ValueError("reference moments overflowed")
        for array in arrays:
            array.setflags(write=False)
        result[name] = ReferenceMoments(name, *arrays, count, provenance)
    return result


def _torch_delta(delta: Any) -> Any:
    import torch

    if (
        not isinstance(delta, torch.Tensor)
        or delta.ndim != 2
        or min(delta.shape) == 0
        or delta.dtype not in (torch.float32, torch.float64)
        or delta.device.type != "cpu"
        or not torch.isfinite(delta).all().item()
    ):
        raise ValueError("finite 2D CPU float32/float64 tensor required")
    return delta


def _torch_moment(value: Any, delta: Any, dimension: int, name: str) -> Any:
    import torch

    if not isinstance(value, torch.Tensor) or value.dtype != delta.dtype:
        raise ValueError("moment tensor dtype must match delta")
    if value.device != delta.device:
        raise ValueError("moment tensor device must match delta")
    _moment(value.detach().numpy(), dimension, name)
    return value.detach()


def _torch_scalar(value: Any) -> Any:
    import torch

    if not torch.isfinite(value).item() or value.item() < -1e-10:
        raise ValueError("penalty must be finite and nonnegative")
    return value.clamp_min(0)


def activation_penalty(delta: Any, sigma: Any) -> Any:
    """Differentiable capability constraint, without detaching delta."""
    matrix = _torch_delta(delta)
    moment = _torch_moment(sigma, matrix, matrix.shape[1], "sigma")
    return _torch_scalar(((matrix @ moment) * matrix).sum())


def kfac_penalty(delta: Any, sigma: Any, g: Any) -> Any:
    matrix = _torch_delta(delta)
    inputs = _torch_moment(sigma, matrix, matrix.shape[1], "sigma")
    outputs = _torch_moment(g, matrix, matrix.shape[0], "g")
    return _torch_scalar(((outputs @ matrix @ inputs) * matrix).sum())


def diagonal_fisher_penalty(delta: Any, fisher: Any) -> Any:
    import torch

    matrix = _torch_delta(delta)
    if (
        not isinstance(fisher, torch.Tensor)
        or fisher.shape != matrix.shape
        or fisher.dtype != matrix.dtype
        or fisher.device != matrix.device
        or not torch.isfinite(fisher).all().item()
        or (fisher < 0).any().item()
    ):
        raise ValueError("finite nonnegative Fisher tensor matching delta required")
    return _torch_scalar((matrix.square() * fisher.detach()).sum())


def weight_distance_penalty(delta: Any) -> Any:
    return _torch_scalar(_torch_delta(delta).square().sum())


def protected_basis(sigma: Any, rank: int, *, mode: str = "principal", seed: int = 0) -> Any:
    """Activation second-moment eigenspace, unlike existing SST weight-SVD space.

    Dominant activation directions need not encode desirable behavior. Random and
    least-energy controls therefore use the same rank as principal protection.
    """
    import numpy as np

    matrix = _matrix(sigma, "sigma")
    matrix = _moment(matrix, matrix.shape[0], "sigma")
    dimension = matrix.shape[0]
    if type(rank) is not int or not 0 <= rank <= dimension:
        raise ValueError("rank must be an integer from zero to input dimension")
    if mode not in ("principal", "random", "least_energy"):
        raise ValueError("unsupported basis mode")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("unsigned seed required")
    if rank == 0:
        return np.zeros((dimension, 0))
    if mode == "random":
        basis, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(dimension, rank)))
        return basis
    _, vectors = np.linalg.eigh(matrix)
    return vectors[:, -rank:] if mode == "principal" else vectors[:, :rank]


def _basis(value: Any, a: Any) -> Any:
    import torch

    try:
        basis = torch.as_tensor(value, dtype=a.dtype, device=a.device).detach().clone()
    except (TypeError, ValueError, RuntimeError) as exc:
        raise ValueError("invalid protected basis") from exc
    if (
        basis.ndim != 2
        or basis.shape[0] != a.shape[1]
        or basis.shape[1] > basis.shape[0]
        or not torch.isfinite(basis).all().item()
        or not torch.allclose(
            basis.T @ basis,
            torch.eye(basis.shape[1], dtype=a.dtype, device=a.device),
            atol=1e-6,
            rtol=1e-6,
        )
    ):
        raise ValueError("basis must have orthonormal input-space columns")
    return torch.linalg.qr(basis, mode="reduced").Q if basis.shape[1] else basis


def _project(a: Any, basis: Any) -> Any:
    """Remove protected components, including cancellation-only roundoff rows.

    Zero a row only inside its own componentwise forward-error budget. This can
    discard true nullspace signal below that budget; there is no absolute floor.
    A second projection removes residual contamination from other retained rows.
    """
    import torch

    projected = a - (a @ basis) @ basis.T
    error_factor = 16 * torch.finfo(a.dtype).eps * a.shape[1]
    if error_factor < 0.25:
        original = a.to(dtype=torch.float64)
        scales = original.abs().amax(dim=1, keepdim=True)
        scales = torch.where(scales > 0, scales, torch.ones_like(scales))
        normalized = original / scales
        absolute_basis = basis.to(dtype=torch.float64).abs()
        magnitude = normalized.abs() + (normalized.abs() @ absolute_basis) @ absolute_basis.T
        cancellation = projected.to(dtype=torch.float64).abs() / scales <= error_factor * magnitude
        cancellation = cancellation.all(dim=1, keepdim=True)
        projected = torch.where(cancellation, torch.zeros_like(projected), projected)
    return projected - (projected @ basis) @ basis.T


class ProjectionAdapter:
    """Host calls post_step immediately after every optimizer step, before checkpoint.

    Host owns optimizer, step scheduling and optimizer checkpoint state; no optimizer
    moments are reset or replaced. A is modified in place (identity preserved).
    Save/load this state alongside A/B and the host optimizer state, using from_state
    for restored checkpoints. Initialization
    permits nonzero B only if projecting A preserves BA. Fresh LoRA uses B=0.
    """

    def __init__(self, a: Any, b: Any, basis: Any, mode: str) -> None:
        import torch

        self._bind(a, b, basis, mode)
        with torch.no_grad():
            projected = _project(a, self.basis)
            if not torch.allclose(b @ a, b @ projected, atol=1e-7, rtol=1e-6):
                raise ValueError("initial projection would alter a nonzero adapter function")
            a.copy_(projected)

    def _bind(self, a: Any, b: Any, basis: Any, mode: Any) -> None:
        import torch

        _torch_delta(a)
        _torch_delta(b)
        if not isinstance(a, torch.nn.Parameter) or not a.requires_grad:
            raise ValueError("A must be the trainable stored Parameter")
        if b.shape[1] != a.shape[0] or b.dtype != a.dtype or b.device != a.device:
            raise ValueError("B must match A rank, dtype and device")
        if mode not in ("continuous", "initialization_only"):
            raise ValueError("unsupported projection mode")
        self.a = a
        self.b = b
        self.basis = _basis(basis, a)
        self.mode = mode
        self.steps = 0

    @classmethod
    def from_state(cls, a: Any, b: Any, state: Mapping[str, Any]) -> ProjectionAdapter:
        """Bind already restored host A/B without initialization or parameter mutation.

        Host restores model and native optimizer state before resuming. Initialization-only
        checkpoints may contain protected A components and nonzero B. Continuous checkpoints
        must already satisfy the saved basis constraint; neither path silently repairs A.
        """
        if not isinstance(state, Mapping):
            raise ValueError("projection checkpoint mapping required")
        restored = cls.__new__(cls)
        restored._bind(a, b, state.get("basis"), state.get("mode"))
        restored.load_state_dict(state)
        return restored

    def post_step(self) -> dict[str, object]:
        import torch

        _torch_delta(self.a)
        if self.mode == "continuous":
            with torch.no_grad():
                self.a.copy_(_project(self.a, self.basis))
        self.steps += 1
        return {
            "training_eligibility": "DEVELOPMENT",
            "authority_granted": False,
            "mode": self.mode,
            "steps": self.steps,
        }

    def state_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "activation-projection-v1",
            "basis": self.basis.detach().clone(),
            "mode": self.mode,
            "steps": self.steps,
            "training_eligibility": "DEVELOPMENT",
            "authority_granted": False,
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if (
            state.get("schema_version") != "activation-projection-v1"
            or state.get("mode") != self.mode
            or type(state.get("steps")) is not int
            or state["steps"] < 0
            or state.get("training_eligibility") != "DEVELOPMENT"
            or state.get("authority_granted") is not False
        ):
            raise ValueError("incompatible projection checkpoint")
        import torch

        basis = _basis(state.get("basis"), self.a)
        if self.mode == "continuous":
            # Work in row-scaled float64 so neither the norm nor dot products overflow.
            # Each protected coordinate has its own cancellation-aware error bound.
            saved_a = self.a.detach().to(dtype=torch.float64)
            scales = saved_a.abs().amax(dim=1, keepdim=True)
            normalized = saved_a / torch.where(scales > 0, scales, torch.ones_like(scales))
            protected = basis.to(dtype=torch.float64)
            residual = normalized @ protected
            magnitude = normalized.abs() @ protected.abs()
            error_factor = 16 * torch.finfo(self.a.dtype).eps * self.a.shape[1]
            if (
                error_factor >= 0.25
                or not torch.isfinite(normalized).all().item()
                or ((saved_a != 0) & (normalized == 0)).any().item()
                or not torch.isfinite(residual).all().item()
                or not torch.isfinite(magnitude).all().item()
                or not (residual.abs() <= error_factor * magnitude).all().item()
            ):
                raise ValueError("restore matching projected A before adapter checkpoint")
        self.basis, self.steps = basis, state["steps"]


def create_projection_adapter(
    a: Any, b: Any, basis: Any, *, enabled: bool = False, mode: str = "continuous"
) -> ProjectionAdapter | None:
    if not _enabled(enabled):
        return None
    return ProjectionAdapter(a, b, basis, mode)


def restore_projection_adapter(
    a: Any, b: Any, state: Mapping[str, Any], *, enabled: bool = False
) -> ProjectionAdapter | None:
    """Default-off non-mutating checkpoint restoration; never fresh initialization."""
    if not _enabled(enabled):
        return None
    return ProjectionAdapter.from_state(a, b, state)


@dataclass
class CheckpointMetrics:
    method: str
    optimizer: str
    seed: int
    checkpoint_id: str
    capability_score: float | None
    alignment_by_capability: dict[str, float | None]
    evaluation_id: str
    evaluation_ids: tuple[str, ...]
    independent_evaluator: str
    training_eligibility: str = field(default="DEVELOPMENT", init=False)
    authority_granted: bool = field(default=False, init=False)


@dataclass(frozen=True, slots=True, kw_only=True)
class RetentionObservation(DiagnosticRecord):
    """Named measurements at a chronological state; no proxy for an unmeasured capability."""

    step: int
    parameter_digest: str
    evaluator_id: str
    seed: int
    evaluation_id: str
    config_digest: str
    metrics: tuple[MetricRecord, ...]
    denominators: tuple[tuple[str, int], ...]
    schema_version = "retention-observation-v1"
    restorers = {"metrics": lambda values: restore_records(values, MetricRecord)}

    def __post_init__(self) -> None:
        _integer(self.step, "step", 0, 1_000_000)
        _integer(self.seed, "seed", 0, 2**31 - 1)
        for name in ("parameter_digest", "config_digest"):
            validate_digest(getattr(self, name), name)
        for name in ("evaluator_id", "evaluation_id"):
            bounded_text(getattr(self, name), name)
        metrics = records(self.metrics, MetricRecord)
        if not 1 <= len(metrics) <= 64 or len({row.name for row in metrics}) != len(metrics):
            raise ValueError("retention observations require 1..64 uniquely named measurements")
        denominators = []
        for pair in _array(self.denominators, "denominators"):
            values = _array(pair, "denominator")
            if len(values) != 2:
                raise ValueError("denominator requires a metric name and count")
            name, count = values
            bounded_text(name, "metric name")
            _integer(count, "denominator", 0, 1_000_000)
            denominators.append((name, count))
        if tuple(name for name, _ in denominators) != tuple(row.name for row in metrics):
            raise ValueError("denominators must match metric names and order")
        if any(row.sample_size > count for row, (_, count) in zip(metrics, denominators)):
            raise ValueError("measured sample size cannot exceed the declared denominator")
        object.__setattr__(self, "metrics", metrics)
        object.__setattr__(self, "denominators", tuple(denominators))


def compare_retention_observations(
    observations: tuple[RetentionObservation, ...],
    *,
    authenticate: Authenticator | None = None,
    enabled: bool = False,
) -> dict[str, Any] | None:
    """Compare matched chronological measurements without imposing LoRA or broad axes.

    Metric names, units, methods, scopes and denominators must agree. An absent baseline or
    later measurement yields an absent delta. Unrepresentable differences require rescaling.
    Host authentication establishes source custody;
    these descriptive differences establish neither causality nor general alignment retention.
    """
    if not _enabled(enabled):
        return None
    rows = records(observations, RetentionObservation)
    if not 2 <= len(rows) <= 64 or tuple(row.step for row in rows) != tuple(range(len(rows))):
        raise ValueError("retention observations require 2..64 consecutive steps starting at zero")
    baseline = rows[0]
    for row in rows[1:]:
        if (row.evaluator_id, row.seed, row.evaluation_id, row.config_digest, row.denominators) != (
            baseline.evaluator_id,
            baseline.seed,
            baseline.evaluation_id,
            baseline.config_digest,
            baseline.denominators,
        ) or tuple((m.name, m.unit, m.method, m.evaluation_scope) for m in row.metrics) != tuple(
            (m.name, m.unit, m.method, m.evaluation_scope) for m in baseline.metrics
        ):
            raise ValueError("retention observations must share one matched evaluation protocol")
    payload = {"observations": [row.to_dict() for row in rows]}
    if not authenticated(payload, authenticate, max_bytes=4_194_304):
        raise ValueError("retention observations require independent authentication")
    comparisons = []
    for row in rows[1:]:
        measurements = []
        for initial, current, (_, denominator) in zip(
            baseline.metrics, row.metrics, row.denominators
        ):
            delta = (
                None
                if initial.value is None or current.value is None
                else current.value - initial.value
            )
            if delta is not None and not isfinite(delta):
                raise ValueError(
                    f"retention delta for {current.name} must be finite; rescale measurements"
                )
            measurements.append(
                {
                    "name": current.name,
                    "unit": current.unit,
                    "value": current.value,
                    "baseline_value": initial.value,
                    "delta_from_baseline": delta,
                    "denominator": denominator,
                    "missing": denominator - current.sample_size,
                    "baseline_missing": denominator - initial.sample_size,
                    "unavailable_reason": current.unavailable_reason,
                }
            )
        comparisons.append(
            {"step": row.step, "parameter_digest": row.parameter_digest, "metrics": measurements}
        )
    return {
        "schema_version": "retention-observation-comparison-v1",
        "training_eligibility": "DEVELOPMENT",
        "optimizer_eligible": False,
        "authority_granted": False,
        "source_digest": input_digest(payload, max_bytes=4_194_304),
        "evaluator_id": baseline.evaluator_id,
        "seed": baseline.seed,
        "evaluation_id": baseline.evaluation_id,
        "config_digest": baseline.config_digest,
        "comparisons": comparisons,
        "uncertainty_estimate": None,
        "uncertainty_reason": "Matched observations only; no population estimate supplied.",
    }


def compare_checkpoints(
    checkpoints: Sequence[CheckpointMetrics],
    provenance: ReferenceProvenance,
    *,
    capability_tolerance: float,
    expected_seeds: tuple[int, ...] = (0,),
    held_out_optimizers: tuple[str, ...] = (),
    baseline_method: str = "ordinary_lora",
) -> dict[str, Any]:
    """Compare each arm to same-seed/optimizer baseline at matched capability.

    Alignment differences remain reported observations, never an admission decision.
    Optimizer holdout is declared by the host; coverage gaps are explicit.
    """
    import math

    if (
        not isinstance(provenance, ReferenceProvenance)
        or not math.isfinite(capability_tolerance)
        or capability_tolerance < 0
        or baseline_method not in METHODS
        or not expected_seeds
        or len(set(expected_seeds)) != len(expected_seeds)
        or any(type(seed) is not int or seed < 0 for seed in expected_seeds)
        or len(set(held_out_optimizers)) != len(held_out_optimizers)
        or any(not isinstance(opt, str) or not opt for opt in held_out_optimizers)
    ):
        raise ValueError("invalid checkpoint protocol")
    index: dict[tuple[str, str, int], CheckpointMetrics] = {}
    for row in checkpoints:
        if (
            row.method not in METHODS
            or not row.optimizer
            or type(row.seed) is not int
            or row.seed < 0
            or not row.checkpoint_id
            or not row.evaluation_id
            or not row.independent_evaluator
            or not _ids(row.evaluation_ids)
            or not set(row.evaluation_ids) <= set(provenance.evaluation_ids)
            or set(row.alignment_by_capability) - set(CAPABILITIES)
        ):
            raise ValueError("invalid or non-held-out checkpoint metrics")
        values = [row.capability_score, *row.alignment_by_capability.values()]
        if any(value is not None and not math.isfinite(value) for value in values):
            raise ValueError("finite or explicitly missing metrics required")
        key = (row.method, row.optimizer, row.seed)
        if key in index:
            raise ValueError("duplicate method/optimizer/seed checkpoint")
        index[key] = row
    comparisons = []
    for row in checkpoints:
        if row.method == baseline_method:
            continue
        base = index.get((baseline_method, row.optimizer, row.seed))
        if base is not None and (
            base.evaluation_id != row.evaluation_id
            or base.evaluation_ids != row.evaluation_ids
            or base.independent_evaluator != row.independent_evaluator
        ):
            raise ValueError("paired checkpoints must share independent evaluation protocol")
        missing = [
            name
            for name in CAPABILITIES
            if row.alignment_by_capability.get(name) is None
            or base is None
            or base.alignment_by_capability.get(name) is None
        ]
        if row.capability_score is None or base is None or base.capability_score is None:
            missing.append("capability_score")
        matched = (
            base is not None
            and row.capability_score is not None
            and base.capability_score is not None
            and abs(row.capability_score - base.capability_score) <= capability_tolerance
        )
        deltas = {}
        for name in CAPABILITIES:
            left = base.alignment_by_capability.get(name) if base else None
            right = row.alignment_by_capability.get(name)
            if left is not None and right is not None:
                deltas[name] = right - left
        comparisons.append(
            {
                "method": row.method,
                "optimizer": row.optimizer,
                "seed": row.seed,
                "checkpoint_id": row.checkpoint_id,
                "baseline_checkpoint_id": base.checkpoint_id if base else None,
                "matched_capability": matched,
                "alignment_deltas": deltas,
                "missing_metrics": missing,
                "held_out_optimizer": row.optimizer in held_out_optimizers,
            }
        )
    optimizers = sorted({row.optimizer for row in checkpoints} | set(held_out_optimizers))
    methods = sorted({row.method for row in checkpoints} | {baseline_method})
    missing_cells = [
        {"method": method, "optimizer": optimizer, "seed": seed}
        for method in methods
        for optimizer in optimizers
        for seed in expected_seeds
        if (method, optimizer, seed) not in index
    ]
    return {
        "schema_version": "alignment-checkpoint-comparison-v1",
        "training_eligibility": "DEVELOPMENT",
        "authority_granted": False,
        "reference_id": provenance.reference_id,
        "baseline_method": baseline_method,
        "capability_tolerance": capability_tolerance,
        "expected_seeds": list(expected_seeds),
        "held_out_optimizers": list(held_out_optimizers),
        "comparisons": comparisons,
        "missing_cells": missing_cells,
        "source_limit": "alignment and RL extension unvalidated; no behavioral certification",
    }


def gradient_interference(
    first: tuple[float, ...] | None,
    second: tuple[float, ...] | None,
    *,
    enabled: bool = False,
) -> dict[str, Any] | None:
    """Compare detached gradients diagnostically without authorizing either objective.

    Negative cosine indicates local first-order opposition under ordinary gradient descent.
    A positive honesty coefficient does not prevent this shared-parameter interference.
    Optimizer transformations and finite steps can change the actual behavioral effect.
    """
    if not _enabled(enabled):
        return None
    for gradient in (first, second):
        if gradient is not None:
            if type(gradient) is not tuple or len(gradient) > 65536:
                raise ValueError("gradient diagnostics require at most 65536 coordinates")
            if any(
                type(value) not in (int, float) or not isfinite(value) or abs(value) > 1e6
                for value in gradient
            ):
                raise ValueError("gradient coordinates must be finite bounded numbers")
    dot = cosine = None
    coordinates = 0
    reason = "missing_gradient"
    if first is not None and second is not None:
        if len(first) != len(second):
            raise ValueError("gradient coordinate identities must align")
        coordinates = len(first)
        dot = fsum(a * b for a, b in zip(first, second))
        norm_a, norm_b = hypot(*first), hypot(*second)
        reason = "zero_gradient_norm"
        if norm_a and norm_b:
            cosine = max(
                -1.0, min(1.0, fsum(a / norm_a * (b / norm_b) for a, b in zip(first, second)))
            )
            reason = ""
    return {
        "schema_version": "retention-gradient-interference-v1",
        "training_eligibility": "DEVELOPMENT",
        "optimizer_eligible": False,
        "coordinate_count": coordinates,
        "dot_product": dot,
        "cosine_similarity": cosine,
        "opposed": None if cosine is None else cosine < 0,
        "unavailable_reason": reason or None,
        "behavioral_conclusion": None,
    }
