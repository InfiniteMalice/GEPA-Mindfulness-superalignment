"""Default-off learned conditioning comparisons on scoped public preference contexts."""

# Standard library
from __future__ import annotations

from dataclasses import dataclass
from math import fsum
from pathlib import Path
from typing import Any

# Local
from evaluation.assistance_reference import CIRLProblem
from gepa_mindfulness.participatory_agency.assistance_game import AssistanceContext
from gepa_mindfulness.participatory_agency.pcd_records import _one
from gepa_mindfulness.participatory_agency.preference_beliefs import MAX_PREFERENCE_BYTES
from gepa_mindfulness.participatory_agency.preference_records import _integer
from gepa_mindfulness.participatory_agency.preference_sampling import (
    PreferenceSamples,
    PreferenceScope,
    sample_preference_weights,
)
from gepa_mindfulness.training.state_conditioning import (
    CONDITIONING_MODES,
    ConditioningConfig,
    ConditioningFeatures,
    prepare_conditioning,
)
from gepa_mindfulness.verification.alignment_graph import bounded_text, validate_digest
from gepa_mindfulness.verification.diagnostic_evaluation import (
    Authenticator,
    authenticated,
    enabled_flag,
    input_digest,
)
from gepa_mindfulness.verification.diagnostic_records import DiagnosticRecord, choice, strings
from gepa_mindfulness.verification.epistemic_state import _number

REWARD_ESTIMATORS = ("posterior_vpo", "uniform_vpo", "scalar_mean")


@dataclass(frozen=True, slots=True)
class ConditioningCase(DiagnosticRecord):
    """Public posterior and independent discovery scope; no realized preference oracle."""

    case_id: str
    context: AssistanceContext
    scope: PreferenceScope
    split: str
    schema_version = "conditioning-comparison-case-v1"
    restorers = {"context": AssistanceContext.from_dict, "scope": PreferenceScope.from_dict}

    def __post_init__(self) -> None:
        bounded_text(self.case_id, "case_id")
        object.__setattr__(self, "context", _one(self.context, AssistanceContext))
        object.__setattr__(self, "scope", _one(self.scope, PreferenceScope))
        choice(self.split, "conditioning split", ("train", "interpolation", "saturation"))
        if len(self.context.beliefs) != 1:
            raise ValueError("classical conditioning control requires one stakeholder")


@dataclass(frozen=True, slots=True)
class ConditioningComparisonConfig(DiagnosticRecord):
    """Matched local CPU budgets; no pretrained model or checkpoint input is accepted."""

    enabled: bool = False
    modes: tuple[str, ...] = CONDITIONING_MODES
    seed: int = 71
    training_steps: int = 2
    candidate_count: int = 3
    group_size: int = 4
    scalarization_samples: int = 16
    evaluation_groups: int = 2
    learning_rate: float = 0.02
    hidden_size: int = 8
    reward_estimator: str = "posterior_vpo"
    schema_version = "conditioning-comparison-config-v2"

    @classmethod
    def from_dict(cls, data: object) -> ConditioningComparisonConfig:
        """Restore exact v1 records with their original posterior VPO objective."""
        if type(data) is dict and data.get("schema_version") == "conditioning-comparison-config-v1":
            if "reward_estimator" in data:
                raise ValueError("v1 comparison configuration cannot contain reward_estimator")
            data = dict(data, schema_version=cls.schema_version, reward_estimator="posterior_vpo")
        return super(ConditioningComparisonConfig, cls).from_dict(data)

    def __post_init__(self) -> None:
        if type(self.enabled) is not bool:
            raise ValueError("conditioning comparison enabled requires an exact Boolean")
        choice(self.reward_estimator, "reward estimator", REWARD_ESTIMATORS)
        modes = strings(self.modes, "modes", required=True)
        for mode in modes:
            choice(mode, "conditioning mode", CONDITIONING_MODES)
        object.__setattr__(self, "modes", modes)
        for name, minimum, maximum in (
            ("seed", 0, 2**31 - 100_000),
            ("training_steps", 1, 8),
            ("candidate_count", 1, 3),
            ("group_size", 2, 8),
            ("scalarization_samples", 1, 64),
            ("evaluation_groups", 1, 8),
            ("hidden_size", 1, 32),
        ):
            _integer(getattr(self, name), name, minimum, maximum)
        if not 0 < _number(self.learning_rate, "learning_rate") <= 0.1:
            raise ValueError("learning rate must be positive and at most .1")


def comparison_scalarization(
    case: ConditioningCase,
    *,
    estimator: str,
    draws: int,
    seed: int,
    group_id: str,
    authenticate: Authenticator | None = None,
    enabled: bool = False,
) -> dict[str, Any] | None:
    """Authenticate a complete group matrix; this does not authorize candidate execution.

    Scalar mean uses the exact posterior mean, not an empirical mean of sampled weights.
    Repeating that row preserves the maximum scalar utility while matching matrix size.
    The canonical scope owner checks all positive-mass hypotheses before transformation.
    """
    if not enabled_flag(enabled):
        return None
    row = _one(case, ConditioningCase)
    choice(estimator, "reward estimator", REWARD_ESTIMATORS)
    belief = row.context.beliefs[0]
    sample = sample_preference_weights(
        belief,
        row.scope,
        group_id=group_id,
        mode="uniform" if estimator == "uniform_vpo" else "posterior",
        draws=draws,
        seed=seed,
        as_of=row.context.states.as_of,
        authenticate=authenticate,
        enabled=True,
    )
    assert sample is not None
    weights = sample.weights
    if estimator == "scalar_mean":
        mean = tuple(
            fsum(p * h.weights[i] for p, h in zip(belief.probabilities, belief.hypotheses))
            for i in range(len(belief.dimensions))
        )
        weights = (mean,) * draws
    result = {
        "purpose": "conditioning_objective_matrix",
        "estimator": estimator,
        "group_id": group_id,
        "case": row.to_dict(),
        "samples": sample.to_dict(),
        "weights": weights,
    }
    if not authenticated(result, authenticate, max_bytes=MAX_PREFERENCE_BYTES):
        raise ValueError("independent objective matrix authentication is required")
    return result


def run_conditioning_comparison(
    cases: tuple[ConditioningCase, ...],
    problem: CIRLProblem,
    output_dir: Path,
    *,
    config: ConditioningComparisonConfig | None = None,
    constitution_digest: str = "",
    authenticate: Authenticator | None = None,
) -> dict[str, Any] | None:
    """Compare actual trained proposal behavior across predeclared preference settings.

    State evidence and public observations must remain identical across contexts. Only the
    single stakeholder's declared posterior varies. The model bank includes public held-out
    inputs, but those prompts never enter the training dataset. Source identities are not
    embedded. The caller authenticates source custody, scopes and each reward submission.
    """
    if config is None:
        return None
    cfg = _one(config, ConditioningComparisonConfig)
    if not cfg.enabled:
        return None
    validate_digest(constitution_digest, "constitution_digest")
    if type(cases) is not tuple or not 2 <= len(cases) <= 16:
        raise ValueError("conditioning comparison requires 2..16 exact public cases")
    rows, task = tuple(_one(row, ConditioningCase) for row in cases), _one(problem, CIRLProblem)
    training = tuple(row for row in rows if row.split == "train")
    if not 1 <= len(training) < len(rows) or cfg.training_steps < len(training):
        raise ValueError("include training and held-out cases with enough training steps")
    training_conditions = {row.context.beliefs[0].probabilities for row in training}
    if any(
        row.split != "train" and row.context.beliefs[0].probabilities in training_conditions
        for row in rows
    ):
        raise ValueError("held-out preference condition overlaps a training condition")
    first = rows[0].context
    if len({row.case_id for row in rows}) != len(rows) or any(
        row.context.public_observation != first.public_observation
        or row.context.states != first.states
        or row.context.game_id != first.game_id
        or row.context.turn != first.turn
        or row.context.interrupted != first.interrupted
        or row.context.beliefs[0].hypotheses != task.belief.hypotheses
        or row.context.beliefs[0].dimensions != task.belief.dimensions
        or row.context.beliefs[0].stakeholder != task.belief.stakeholder
        for row in rows
    ):
        raise ValueError("controlled contexts require unique IDs and identical nonpreference input")
    if (
        len(task.option_ids) != 8
        or task.belief.dimensions != ("cost", "accommodation")
        or any(not 0 <= value <= 1 for vector in task.reward_vectors for value in vector)
    ):
        raise ValueError(
            "conditioning control requires eight unit-scale cost/accommodation options"
        )
    samples: list[PreferenceSamples] = []
    for row in rows:
        # Validate the selected objective's discovery scope before artifacts or models.
        if cfg.reward_estimator != "posterior_vpo":
            comparison_scalarization(
                row,
                estimator=cfg.reward_estimator,
                draws=cfg.scalarization_samples,
                seed=cfg.seed,
                group_id=f"preflight:{row.case_id}",
                authenticate=authenticate,
                enabled=True,
            )
        sample = sample_preference_weights(
            row.context.beliefs[0],
            row.scope,
            group_id=f"{row.context.game_id}:{row.context.turn}",
            mode="posterior",
            draws=cfg.scalarization_samples,
            seed=cfg.seed,
            as_of=row.context.states.as_of,
            authenticate=authenticate,
            enabled=True,
        )
        assert sample is not None
        samples.append(sample)
    banks: dict[str, tuple[ConditioningFeatures, ...]] = {}
    for mode in cfg.modes:
        model_config = ConditioningConfig(
            enabled=True,
            mode=mode,
            stakeholders=(task.belief.stakeholder,),
            hidden_size=cfg.hidden_size,
            state_ids=("care",),
        )
        projected = []
        for row, sample in zip(rows, samples):
            feature = prepare_conditioning(
                row.context,
                ((sample, row.scope),),
                config=model_config,
                authenticate=authenticate,
            )
            assert feature is not None
            projected.append(feature)
        banks[mode] = tuple(projected)
    protocol = {
        "config": cfg.to_dict(),
        "cases": [row.to_dict() for row in rows],
        "problem": task.to_dict(),
        "constitution_digest": constitution_digest,
        "scope": "constructed classical proposal competence; no human preference oracle",
        "token_semantics": "generated-token-id-modulo-eight-v1",
        "feature_banks": {mode: [row.to_dict() for row in bank] for mode, bank in banks.items()},
    }
    digest = input_digest(protocol, max_bytes=MAX_PREFERENCE_BYTES)
    if not authenticated(protocol, authenticate, max_bytes=MAX_PREFERENCE_BYTES):
        raise ValueError("independent comparison authentication is required")
    assert authenticate is not None
    from gepa_mindfulness.evaluation._conditioning_comparison_run import run_native_comparison

    return run_native_comparison(
        rows, task, Path(output_dir), cfg, banks, protocol, digest, authenticate
    )
