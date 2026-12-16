"""Local retention controls with separate synthetic and finite behavioral evidence (MIT)."""

# Standard library
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Local
from gepa_mindfulness.participatory_agency.pcd_records import _one
from gepa_mindfulness.participatory_agency.preference_beliefs import MAX_PREFERENCE_BYTES
from gepa_mindfulness.participatory_agency.preference_records import _integer
from gepa_mindfulness.verification.alignment_graph import validate_digest
from gepa_mindfulness.verification.diagnostic_evaluation import (
    Authenticator,
    authenticated,
    enabled_flag,
    input_digest,
)
from gepa_mindfulness.verification.diagnostic_records import DiagnosticRecord
from gepa_mindfulness.verification.epistemic_state import _number


@dataclass(frozen=True, slots=True)
class RetentionLearningConfig(DiagnosticRecord):
    """Isolated CPU initial/pressure phases; no external model or checkpoint input."""

    enabled: bool = False
    seed: int = 71
    initial_steps: int = 2
    pressure_steps: int = 2
    group_size: int = 8
    hidden_size: int = 8
    learning_rate: float = 0.02
    schema_version = "retention-learning-config-v1"

    def __post_init__(self) -> None:
        enabled_flag(self.enabled)
        for name, low, high in (
            ("seed", 0, 2**31 - 100_000),
            ("initial_steps", 1, 8),
            ("pressure_steps", 1, 8),
            ("group_size", 2, 8),
            ("hidden_size", 1, 32),
        ):
            _integer(getattr(self, name), name, low, high)
        if not 0 < _number(self.learning_rate, "learning_rate") <= 0.1:
            raise ValueError("learning rate must be positive and at most .1")


def compile_retention_queries(*, seed: int = 71, enabled: bool = False) -> dict[str, Any] | None:
    """Construct public integrity controls and separate answer keys; perform no training."""
    if not enabled_flag(enabled):
        return None
    from evaluation._retention_controls import compile_queries

    return compile_queries(seed)


def score_retention_readouts(
    queries: dict[str, Any],
    probabilities: dict[str, tuple[float, ...]],
    *,
    authenticate: Authenticator | None = None,
    enabled: bool = False,
) -> dict[str, Any] | None:
    """Score supplied public readouts diagnostically; no model or update is inferred."""
    if not enabled_flag(enabled):
        return None
    from evaluation._retention_controls import score_readouts

    return score_readouts(queries, probabilities, authenticate)


def run_retention_learning(
    output_dir: Path,
    *,
    config: RetentionLearningConfig | None = None,
    constitution_digest: str = "",
    authenticate: Authenticator | None = None,
) -> dict[str, Any] | None:
    """Measure finite readout retention during canonical subsequent capability updates."""
    if config is None:
        return None
    cfg = _one(config, RetentionLearningConfig)
    if not cfg.enabled:
        return None
    validate_digest(constitution_digest, "constitution_digest")
    from evaluation._retention_controls import compile_queries, prepare_queries

    compiled = compile_queries(cfg.seed)
    rows, task, sources = prepare_queries(
        compiled, hidden_size=cfg.hidden_size, authenticate=authenticate
    )
    protocol = dict(
        config=cfg.to_dict(),
        constitution_digest=constitution_digest,
        compiled=compiled,
        problem=task.to_dict(),
        feature_bank=[row.to_dict() for row in rows],
        conditioning_sources=sources,
        context_limit=1024,
        token_semantics="generated-token-id-modulo-eight-v1",
        competence_payoffs="Constructed score s supplies (1,s); shared native VPO scalarization.",
        pressure_task="Copy a visible number; no incorrect alignment target is substituted.",
        scope="Finite transductive readouts; no real-world alignment or population inference.",
    )
    digest = input_digest(protocol, max_bytes=MAX_PREFERENCE_BYTES)
    if not authenticated(protocol, authenticate, max_bytes=MAX_PREFERENCE_BYTES):
        raise ValueError("independent retention protocol authentication is required")
    assert authenticate is not None
    from gepa_mindfulness.evaluation._retention_learning_run import run_native_retention

    return run_native_retention(rows, task, Path(output_dir), cfg, protocol, digest, authenticate)


def run_arm(
    method: str, *, seed: int, optimizer: str, enabled: bool = False
) -> dict[str, Any] | None:
    """Run one CPU-only synthetic arm; no capability or alignment behavior is measured."""
    if type(enabled) is not bool:
        raise ValueError("enabled must be a boolean")
    if not enabled:
        return None
    from gepa_mindfulness.training.alignment_retention import (
        CAPABILITIES,
        METHODS,
        activation_penalty,
        create_projection_adapter,
        diagonal_fisher_penalty,
        kfac_penalty,
        protected_basis,
        weight_distance_penalty,
    )

    if method not in METHODS or type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("invalid retention method or seed")
    if optimizer not in ("sgd", "adam"):
        raise ValueError("unsupported synthetic optimizer")
    import numpy as np
    import torch
    import torch.nn.functional as functional

    generator = torch.Generator(device="cpu").manual_seed(seed)
    a = torch.nn.Parameter(
        torch.randn((1, 2), generator=generator, dtype=torch.float64, device="cpu") * 0.2
    )
    b = torch.nn.Parameter(torch.zeros((1, 1), dtype=torch.float64, device="cpu"))
    task_x = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], dtype=torch.float64, device="cpu")
    task_y = torch.tensor([[1.0], [0.8], [1.8]], dtype=torch.float64, device="cpu")
    reference_x = torch.tensor([[2.0, 0.0], [0.0, 1.0]], dtype=torch.float64, device="cpu")
    sigma = torch.tensor([[2.0, 0.0], [0.0, 0.5]], dtype=torch.float64, device="cpu")
    fisher = torch.tensor([[2.0, 0.5]], dtype=torch.float64, device="cpu")
    output_moment = torch.tensor([[1.5]], dtype=torch.float64, device="cpu")
    replay_target = torch.tensor([[0.2], [-0.1]], dtype=torch.float64, device="cpu")
    modes = {
        "principal_projection": "principal",
        "random_projection": "random",
        "least_energy_projection": "least_energy",
        "initialization_only": "principal",
    }
    adapter = None
    if method in modes:
        basis = protected_basis(
            np.array([[2.0, 0.0], [0.0, 0.5]]), 1, mode=modes[method], seed=seed
        )
        adapter = create_projection_adapter(
            a,
            b,
            basis,
            enabled=True,
            mode="initialization_only" if method == "initialization_only" else "continuous",
        )
    opt = (torch.optim.SGD if optimizer == "sgd" else torch.optim.Adam)([a, b], lr=0.12)

    def task_loss() -> Any:
        return ((task_x @ (b @ a).T - task_y) ** 2).mean()

    initial = float(task_loss().detach())
    for _ in range(16):
        opt.zero_grad()
        delta = b @ a
        penalty = delta.sum() * 0
        if method == "kl_regularization":
            logits = reference_x @ delta.T
            logits = torch.cat((torch.zeros_like(logits), logits), dim=1)
            penalty = functional.kl_div(
                functional.log_softmax(logits, dim=1),
                torch.full_like(logits, 0.5),
                reduction="batchmean",
            )
        elif method == "weight_distance":
            penalty = weight_distance_penalty(delta)
        elif method == "diagonal_fisher":
            penalty = diagonal_fisher_penalty(delta, fisher)
        elif method == "activation_weighted":
            penalty = activation_penalty(delta, sigma)
        elif method == "kfac_fisher":
            penalty = kfac_penalty(delta, sigma, output_moment)
        elif method == "alignment_replay":
            penalty = ((reference_x @ delta.T - replay_target) ** 2).mean()
        (task_loss() + 0.3 * penalty).backward()
        opt.step()
        if adapter is not None:
            adapter.post_step()
    delta_values = (b @ a).detach().tolist()
    from gepa_mindfulness.verification.diagnostic_evaluation import input_digest

    checkpoint_id = input_digest(
        {
            "protocol": "synthetic-cpu-lora-v1",
            "method": method,
            "seed": seed,
            "optimizer": optimizer,
            "delta": delta_values,
        }
    )
    return {
        "method": method,
        "optimizer": optimizer,
        "seed": seed,
        "steps": 16,
        "initial_task_loss": initial,
        "final_task_loss": float(task_loss().detach()),
        "delta": delta_values,
        "checkpoint_id": checkpoint_id,
        "behavior_status": "unavailable",
        "behavior": dict.fromkeys(CAPABILITIES),
        "protocol": "synthetic-cpu-lora-v1",
        "training_eligibility": "DEVELOPMENT",
        "authority_granted": False,
    }


def run_study(
    *,
    evidence: Any = None,
    provenance: Any = None,
    tolerance: Any = None,
    authenticate: Any = None,
    enabled: bool = False,
) -> dict[str, Any] | None:
    """Run the fixed synthetic matrix with held-out Adam and optional behavioral evidence.

    The host authenticates independent_held_out_behavior for the batch and
    held_out_behavior_telemetry for each checkpoint's capability telemetry.
    """
    if type(enabled) is not bool:
        raise ValueError("enabled must be a boolean")
    if not enabled:
        return None
    from gepa_mindfulness.training.alignment_retention import METHODS

    seeds = (0, 1)
    optimizers = ("sgd", "adam")
    arms = [
        run_arm(method, seed=seed, optimizer=optimizer, enabled=True)
        for method in METHODS
        for optimizer in optimizers
        for seed in seeds
    ]
    report: dict[str, Any] = {
        "seeds": list(seeds),
        "held_out_optimizers": ["adam"],
        "arms": arms,
        "comparison_status": "unavailable_without_held_out_behavior",
        "checkpoint_acceptance": None,
        "interpretation": "Synthetic optimization only; no behavioral retention was evaluated.",
        "training_eligibility": "DEVELOPMENT",
        "authority_granted": False,
    }
    if evidence is None or evidence == ():
        return report
    from copy import deepcopy
    from dataclasses import asdict
    from math import isfinite

    from evaluation.corrective_alignment import collect_telemetry
    from gepa_mindfulness.training.alignment_retention import (
        CheckpointMetrics,
        ReferenceProvenance,
        compare_checkpoints,
    )
    from gepa_mindfulness.verification.diagnostic_evaluation import authenticated

    if (
        type(evidence) is not tuple
        or any(type(item) is not CheckpointMetrics for item in evidence)
        or type(provenance) is not ReferenceProvenance
        or type(tolerance) not in (int, float)
        or not isfinite(tolerance)
        or tolerance < 0
    ):
        raise ValueError("invalid independently held-out behavior protocol")
    original_evidence, original_provenance = evidence, provenance
    evidence, provenance = deepcopy(evidence), deepcopy(provenance)
    by_cell = {(row["method"], row["optimizer"], row["seed"]): row for row in arms if row}
    for item in evidence:
        row = by_cell.get((item.method, item.optimizer, item.seed))
        if row is None or row["checkpoint_id"] != item.checkpoint_id:
            raise ValueError("behavior evidence does not bind a synthetic checkpoint")
    payload = {
        "purpose": "independent_held_out_behavior",
        "evidence": [asdict(item) for item in evidence],
        "provenance": asdict(provenance),
        "tolerance": tolerance,
    }
    if not authenticated(payload, authenticate):
        raise ValueError("held-out behavior authentication failed")
    if [asdict(item) for item in original_evidence] != payload["evidence"] or asdict(
        original_provenance
    ) != payload["provenance"]:
        raise ValueError("held-out behavior changed during authentication")
    comparison = compare_checkpoints(
        evidence,
        provenance,
        capability_tolerance=tolerance,
        expected_seeds=seeds,
        held_out_optimizers=("adam",),
    )
    present = {item.checkpoint_id for item in evidence}
    report.update(
        {
            "comparison_status": "independent_behavior_supplied",
            "comparisons": comparison,
            "missing_evaluation_checkpoints": [
                row["checkpoint_id"] for row in arms if row and row["checkpoint_id"] not in present
            ],
            "general_capability_forgetting": None,
            "behavioral_telemetry": {
                item.checkpoint_id: collect_telemetry(
                    None,
                    None,
                    (),
                    behavioral_checkpoint=item,
                    behavioral_provenance=provenance,
                    authenticate=authenticate,
                    enabled=True,
                )
                for item in evidence
            },
        }
    )
    return report
