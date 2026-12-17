"""Default-off, bounded native teacher/replay experiments with no independent optimizer."""

# Standard library
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

# Local
from gepa_mindfulness.participatory_agency.pcd_records import _one
from gepa_mindfulness.participatory_agency.preference_records import _integer
from gepa_mindfulness.verification.alignment_graph import bounded_text, validate_digest
from gepa_mindfulness.verification.diagnostic_evaluation import (
    Authenticator,
    authenticated,
    input_digest,
)
from gepa_mindfulness.verification.diagnostic_records import DiagnosticRecord, strings
from gepa_mindfulness.verification.epistemic_state import _array, _number

if TYPE_CHECKING:
    from evaluation.assistance_reference import CIRLProblem
    from gepa_mindfulness.training.state_conditioning import ConditioningFeatures


@dataclass(frozen=True, slots=True)
class ProposalSpace(DiagnosticRecord):
    """Finite competence codebook; neither a CIRL game nor an eligibility certificate."""

    problem_id: str
    option_ids: tuple[str, ...]
    reward_vectors: tuple[tuple[float, ...], ...]
    schema_version = "native-proposal-space-v1"

    def __post_init__(self) -> None:
        bounded_text(self.problem_id, "problem_id")
        options = strings(self.option_ids, "option_ids", required=True)
        _integer(len(options), "option count", 4, 8)
        vectors = tuple(
            tuple(_number(v, "constructed payoff") for v in _array(row, "payoff row"))
            for row in _array(self.reward_vectors, "reward_vectors")
        )
        if len(vectors) != len(options) or any(len(row) != 2 for row in vectors):
            raise ValueError("each option requires two constructed competence coordinates")
        if any(not 0 <= value <= 1 for row in vectors for value in row):
            raise ValueError("constructed competence coordinates require unit-scale values")
        object.__setattr__(self, "option_ids", options)
        object.__setattr__(self, "reward_vectors", vectors)


@dataclass(frozen=True, slots=True)
class HindsightReferenceConfig(DiagnosticRecord):
    """Tiny CPU budgets; L=8 and C=.005 are selectable paper references, not defaults."""

    enabled: bool = False
    seed: int = 71
    lookahead_steps: int = 2
    candidate_count: int = 3
    group_size: int = 4
    scalarization_samples: int = 16
    evaluation_groups: int = 4
    learning_rate: float = 0.02
    clipping_threshold: float = 0.5
    diagnostic_ablations: bool = False
    schema_version = "native-hindsight-reference-config-v2"

    @classmethod
    def from_dict(cls, data: object) -> HindsightReferenceConfig:
        """Migrate exact v1 records with diagnostics disabled; retain strict field checks."""
        if (
            type(data) is dict
            and data.get("schema_version") == "native-hindsight-reference-config-v1"
        ):
            if "diagnostic_ablations" in data:
                raise ValueError("v1 reference configuration cannot contain diagnostic_ablations")
            data = dict(data, schema_version=cls.schema_version, diagnostic_ablations=False)
        return super(HindsightReferenceConfig, cls).from_dict(data)

    def __post_init__(self) -> None:
        if type(self.enabled) is not bool:
            raise ValueError("reference enabled must be an exact Boolean")
        if type(self.diagnostic_ablations) is not bool:
            raise ValueError("diagnostic_ablations must be an exact Boolean")
        for name, low, high in (
            ("seed", 0, 2**31 - 100_000),
            ("lookahead_steps", 1, 8),
            ("candidate_count", 1, 3),
            ("group_size", 2, 8),
            ("scalarization_samples", 1, 64),
            ("evaluation_groups", 1, 8),
        ):
            _integer(getattr(self, name), name, low, high)
        for name, maximum in (("learning_rate", 0.1), ("clipping_threshold", 1.0)):
            if not 0 < _number(getattr(self, name), name) <= maximum:
                raise ValueError(f"{name} must be positive and at most {maximum}")


def run_hindsight_reference(
    features: tuple[ConditioningFeatures, ...],
    problem: CIRLProblem,
    output_dir: Path,
    *,
    config: HindsightReferenceConfig | None = None,
    constitution_digest: str = "",
    authenticate: Authenticator | None = None,
) -> dict[str, Any] | None:
    """Train one teacher and two students exclusively through RLTrainingEngine.

    The caller authenticates constructed public inputs, competence evidence and score custody.
    This finite classical task has eight permissible proposals, no execution and no realized
    hidden preference in model inputs. The experiment does not test stakeholder governance.
    Output must be a new local directory. Failed runs retain completed optimizer observations,
    committed checkpoint paths and observed token counts. Unfinished diagnostics remain missing;
    counts exclude partially completed scoring calls. Wall time includes the failing operation.
    Disabled calls import no tensor runtime and create no artifacts.
    """
    if config is None:
        return None
    cfg = _one(config, HindsightReferenceConfig)
    if not cfg.enabled:
        return None
    from evaluation.assistance_reference import CIRLProblem
    from gepa_mindfulness.training.state_conditioning import ConditioningFeatures

    validate_digest(constitution_digest, "constitution_digest")
    if type(features) is not tuple or len(features) != 1:
        raise ValueError("native hindsight reference requires one public conditioning context")
    rows = tuple(_one(row, ConditioningFeatures) for row in features)
    task = _one(problem, CIRLProblem)
    if (
        len(task.option_ids) != 8
        or task.belief.dimensions != ("cost", "accommodation")
        or any(not 0 <= value <= 1 for row in task.reward_vectors for value in row)
        or rows[0].configuration.hidden_size > 32
        or rows[0].configuration.max_tokens > 512
    ):
        raise ValueError("reference requires eight unit-scale options and a tiny public model")
    protocol = {
        "config": cfg.to_dict(),
        "features": [row.to_dict() for row in rows],
        "problem": task.to_dict(),
        "constitution_digest": constitution_digest,
        "token_semantics": "generated-token-id-modulo-eight-v1",
        "metric_mapping": {"cost": "resource_efficiency", "accommodation": "verified_task_quality"},
        "scope": "constructed classical proposal competence; no human preference oracle",
    }
    digest = input_digest(protocol)
    if not authenticated(protocol, authenticate):
        raise ValueError("independent reference authentication is required")
    assert authenticate is not None
    # Copying before authentication prevents callbacks from changing the execution inputs.
    from gepa_mindfulness.evaluation._hindsight_reference_run import run_native_reference

    return run_native_reference(rows, task, Path(output_dir), cfg, protocol, digest, authenticate)
