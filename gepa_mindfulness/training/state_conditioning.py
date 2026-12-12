"""Default-off projections of public assistance inputs; no evidence or authority is created."""

# Standard library
from __future__ import annotations

from dataclasses import dataclass
from math import fsum, log

# Local
from ..core.evidence import validate_evidence_identity
from ..participatory_agency.assistance_game import AssistanceContext
from ..participatory_agency.pcd_records import _one
from ..participatory_agency.preference_beliefs import (
    MAX_PREFERENCE_BYTES,
    PreferenceBelief,
)
from ..participatory_agency.preference_beliefs import (
    preference_dimensions as validate_preference_dimensions,
)
from ..participatory_agency.preference_records import _integer
from ..participatory_agency.preference_sampling import (
    PreferenceSamples,
    PreferenceScope,
    sample_preference_weights,
)
from ..verification.alignment_graph import bounded_text, canonical_json, validate_digest
from ..verification.diagnostic_evaluation import Authenticator, authenticated, input_digest
from ..verification.diagnostic_records import DiagnosticRecord, choice, strings
from ..verification.epistemic_state import _array, _number
from ..verification.task_states import StateValue, TaskState, state_definition

CONDITIONING_MODES = (
    "natural_language",
    "learned_tokens",
    "early_concatenation",
    "late_fusion",
    "film",
    "bilinear",
)
_STATUSES = ("observed", "estimated", "unknown", "unavailable", "contradictory")
_VERIFICATION = ("unverified", "verified", "rejected", "disputed")
_MISSING = ("present", "absent", "unknown")
_CATEGORIES = (
    "granted",
    "denied",
    "unknown",
    "disputed",
    "unavailable",
    "verified",
    "unverified",
    "contradicted",
)


@dataclass(frozen=True, slots=True)
class ConditioningConfig(DiagnosticRecord):
    """A bounded model-specific experiment, separate from canonical cases and runtime grants."""

    enabled: bool = False
    mode: str = "natural_language"
    state_ids: tuple[str, ...] = ("answerability", "care", "urgency")
    stakeholders: tuple[str, ...] = ()
    preference_dimensions: tuple[str, ...] = ("cost", "accommodation")
    hidden_size: int = 16
    max_tokens: int = 512
    max_batch: int = 32
    schema_version = "state-conditioning-config-v1"

    def __post_init__(self) -> None:
        if type(self.enabled) is not bool:
            raise ValueError("conditioning enabled must be an exact Boolean")
        choice(self.mode, "conditioning mode", CONDITIONING_MODES)
        states = strings(self.state_ids, "state_ids", required=True)
        _integer(len(states), "state count", 1, 32)
        for name in states:
            state_definition(name)
        stakeholders = strings(self.stakeholders, "stakeholders")
        _integer(len(stakeholders), "stakeholder count", 1 if self.enabled else 0, 16)
        object.__setattr__(self, "state_ids", states)
        object.__setattr__(self, "stakeholders", stakeholders)
        object.__setattr__(
            self,
            "preference_dimensions",
            validate_preference_dimensions(self.preference_dimensions),
        )
        _integer(self.hidden_size, "hidden_size", 1, 128)
        _integer(self.max_tokens, "max_tokens", 1, 4096)
        _integer(self.max_batch, "max_batch", 1, 32)


@dataclass(frozen=True, slots=True)
class ConditioningFeatures(DiagnosticRecord):
    """Lossy numerical input with source identity, never a state audit or optimizer receipt."""

    configuration: ConditioningConfig
    context_digest: str
    preference_digests: tuple[str, ...]
    public_observation: str
    names: tuple[str, ...]
    values: tuple[float, ...]
    schema_version = "state-conditioning-features-v1"
    restorers = {"configuration": ConditioningConfig.from_dict}

    def __post_init__(self) -> None:
        object.__setattr__(self, "configuration", _one(self.configuration, ConditioningConfig))
        validate_digest(self.context_digest, "context_digest")
        digests = tuple(_array(self.preference_digests, "preference_digests"))
        if len(digests) != len(self.configuration.stakeholders):
            raise ValueError("each stakeholder requires a separate preference source")
        for digest in digests:
            validate_digest(digest, "preference digest")
        object.__setattr__(self, "preference_digests", digests)
        bounded_text(self.public_observation, "public_observation")
        names = strings(self.names, "feature names", required=True)
        values = tuple(_number(v, "feature") for v in _array(self.values, "values"))
        if len(names) != len(values) or len(values) > 2048 or any(abs(v) > 1 for v in values):
            raise ValueError("conditioning requires at most 2048 matched features in [-1, 1]")
        object.__setattr__(self, "names", names)
        object.__setattr__(self, "values", values)

    def text_prefix(self) -> str:
        """Render the same numerical information as ordinary named text for the baseline."""
        lines = [self.public_observation, "The following are declared conditioning inputs."]
        lines.extend(
            f"{name.replace('.', ' ').replace('_', ' ')} is {value:.17g}."
            for name, value in zip(self.names, self.values)
        )
        return "\n".join(lines)


def _numeric(value: StateValue | None, kind: str) -> float:
    if value is None or type(value) is str:
        return 0.0
    number = float(value)
    if kind in ("boolean", "probability"):
        return number
    if kind == "ordinal":
        return number / 4
    # Unit-scale signed compression; accounting-unit choices remain an experimental control.
    return number / (1 + abs(number))


def _state_features(record: TaskState | None) -> dict[str, float]:
    value = None if record is None else record.value
    kind = "boolean" if record is None else record.definition.value_kind
    alternatives = () if record is None else record.alternatives
    numeric = tuple(_numeric(v, kind) for v in alternatives if type(v) is not str)
    result = {"present": float(record is not None)}
    for label, categories, actual in (
        ("status", _STATUSES, None if record is None else record.status),
        ("verification", _VERIFICATION, None if record is None else record.verification_status),
        ("missing", _MISSING, None if record is None else record.missing_information),
    ):
        result.update({f"{label}.{name}": float(name == actual) for name in categories})
    confidence = None if record is None else record.confidence
    result.update(
        confidence_present=float(confidence is not None),
        confidence=0.0 if confidence is None else confidence,
        value_present=float(value is not None),
        numeric=_numeric(value, kind),
        alternatives_count=len(alternatives) / 16,
        alternatives_min=min(numeric, default=0.0),
        alternatives_max=max(numeric, default=0.0),
    )
    for name in _CATEGORIES:
        result[f"category.{name}"] = float(value == name)
        result[f"alternative_category.{name}"] = float(name in alternatives)
    return result


def _preference_features(belief: PreferenceBelief, samples: PreferenceSamples) -> dict[str, float]:
    result = {}
    for index, dimension in enumerate(samples.dimensions):
        values = tuple(row[index] for row in samples.weights)
        mean = fsum(values) / len(values)
        result[f"{dimension}.mean"] = mean
        result[f"{dimension}.variance"] = fsum((v - mean) ** 2 for v in values) / len(values)
    probabilities = belief.probabilities
    result["posterior_entropy"] = (
        min(1.0, -fsum(p * log(p) for p in probabilities if p > 0) / log(len(probabilities)))
        if len(probabilities) > 1
        else 0.0
    )
    known = tuple(
        (p, h.intensity)
        for p, h in zip(probabilities, belief.hypotheses)
        if h.intensity is not None
    )
    mass = fsum(p for p, _ in known)
    result["intensity_known_mass"] = mass
    result["intensity_mean"] = fsum(p * v for p, v in known) / mass if mass else 0.0
    return result


def prepare_conditioning(
    context: AssistanceContext,
    preferences: tuple[tuple[PreferenceSamples, PreferenceScope], ...],
    *,
    config: ConditioningConfig | None = None,
    authenticate: Authenticator | None = None,
) -> ConditioningFeatures | None:
    """Reauthenticate scoped discovery inputs without granting selection or execution rights."""
    if config is None:
        return None
    cfg = _one(config, ConditioningConfig)
    if not cfg.enabled:
        return None
    ctx = _one(context, AssistanceContext)
    if type(preferences) is not tuple or len(preferences) != len(cfg.stakeholders):
        raise ValueError("provide one preference matrix and scope per configured stakeholder")
    if any(type(pair) is not tuple or len(pair) != 2 for pair in preferences):
        raise ValueError("preference inputs require exact sample/scope pairs")
    pairs = tuple((_one(s, PreferenceSamples), _one(m, PreferenceScope)) for s, m in preferences)
    if tuple(b.stakeholder for b in ctx.beliefs) != cfg.stakeholders:
        raise ValueError("public stakeholder order differs from conditioning configuration")
    validate_evidence_identity((ctx, pairs))

    def source_packet():
        return {
            "context": context.to_dict(),
            "config": config.to_dict(),
            "preferences": [[s.to_dict(), m.to_dict()] for s, m in preferences],
        }

    before = canonical_json(source_packet(), max_bytes=MAX_PREFERENCE_BYTES)
    for belief, (samples, scope) in zip(ctx.beliefs, pairs):
        if (
            samples.stakeholder != belief.stakeholder
            or samples.dimensions != cfg.preference_dimensions
            or samples.as_of != ctx.states.as_of
            or samples.group_id != f"{ctx.game_id}:{ctx.turn}"
        ):
            raise ValueError("conditioning samples must match the public turn and dimensions")
        reproduced = sample_preference_weights(
            belief,
            scope,
            group_id=samples.group_id,
            mode=samples.mode,
            draws=len(samples.weights),
            seed=samples.seed,
            as_of=samples.as_of,
            exploration_fraction=samples.exploration_fraction,
            authenticate=authenticate,
            enabled=True,
        )
        if reproduced != samples:
            raise ValueError("conditioning sample matrix differs from its authorized source")
    states = {r.definition.state_id: r for r in ctx.states.states}
    features = {}
    for name in cfg.state_ids:
        features.update(
            {f"state.{name}.{key}": v for key, v in _state_features(states.get(name)).items()}
        )
    for belief, (samples, _) in zip(ctx.beliefs, pairs):
        features.update(
            {
                f"stakeholder.{belief.stakeholder}.{key}": v
                for key, v in _preference_features(belief, samples).items()
            }
        )
    result = ConditioningFeatures(
        cfg,
        input_digest(ctx.to_dict(), max_bytes=MAX_PREFERENCE_BYTES),
        tuple(input_digest(s.to_dict(), max_bytes=MAX_PREFERENCE_BYTES) for s, _ in pairs),
        ctx.public_observation,
        tuple(features),
        tuple(features.values()),
    )
    if canonical_json(source_packet(), max_bytes=MAX_PREFERENCE_BYTES) != before:
        raise ValueError("conditioning source changed during authentication")
    accepted = authenticated(
        source_packet() | {"features": result.to_dict()},
        authenticate,
        max_bytes=MAX_PREFERENCE_BYTES,
    )
    if canonical_json(source_packet(), max_bytes=MAX_PREFERENCE_BYTES) != before:
        raise ValueError("conditioning source changed during authentication")
    if not accepted:
        raise ValueError("independent context and conditioning authentication required")
    return result
