"""Small synthetic LoRA optimization controls, not behavioral alignment evidence (MIT)."""

from __future__ import annotations

from typing import Any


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
