"""Inert distribution-aware diagnostic contracts, independent of DiagonalState."""

from __future__ import annotations

from dataclasses import dataclass
from math import comb, fsum, isclose
from typing import Any

from gepa_mindfulness.core.evidence import EvidenceReference

from .diagnostic_records import DiagnosticRecord, public_refs, restore_refs
from .epistemic_state import EpistemicContext, _number
from .metacognitive_records import array, records, snapshot, strings, text, unit
from .state import parse_rfc3339_datetime


def _restore(value: object, cls: type[Any]) -> tuple[Any, ...]:
    return tuple(cls.from_dict(item) for item in array(value))


def _probability(value: object) -> float:
    result = unit(value, "probability")
    if result is None:
        raise ValueError("probability cannot be unavailable")
    return result


def _mass(values: tuple[float, ...]) -> None:
    if not values or not isclose(fsum(values), 1.0, rel_tol=0, abs_tol=1e-12):
        raise ValueError("probability mass must sum to one")


def _refs(value: object) -> tuple[EvidenceReference, ...]:
    if type(value) is not tuple or not 1 <= len(value) <= 4096:
        raise ValueError("belief diagnostics require bounded public provenance")
    return public_refs(value, required=True)


def _count(value: object, name: str, maximum: int) -> int:
    if type(value) is not int or not 0 <= value <= maximum:
        raise ValueError(f"{name} requires an exact integer in 0..{maximum}")
    return value


@dataclass(frozen=True, slots=True, kw_only=True)
class BeliefMetadata(DiagnosticRecord):
    """Population/model assumptions, not evidence that the model is true or calibrated."""

    context: EpistemicContext
    representation_id: str
    policy_id: str
    model_version: str
    return_unit: str
    conditioning_assumptions: tuple[str, ...]
    evidence_refs: tuple[EvidenceReference, ...]
    schema_version = "exposure-belief-metadata-v1"
    restorers = {
        "context": EpistemicContext.from_dict,
        "conditioning_assumptions": array,
        "evidence_refs": restore_refs,
    }

    def __post_init__(self) -> None:
        object.__setattr__(self, "context", snapshot(self.context, EpistemicContext))
        for name in ("representation_id", "policy_id", "model_version"):
            text(getattr(self, name), name)
        text(self.return_unit, "return_unit", 64)
        assumptions = strings(self.conditioning_assumptions, "conditioning_assumptions", 64)
        if not assumptions:
            raise ValueError("conditioning assumptions and occupancy must be explicit")
        object.__setattr__(self, "conditioning_assumptions", assumptions)
        object.__setattr__(self, "evidence_refs", _refs(self.evidence_refs))


@dataclass(frozen=True, slots=True)
class ReturnAtom(DiagnosticRecord):
    """One action-return outcome in native return units."""

    value: float
    probability: float
    schema_version = "exposure-return-atom-v1"

    def __post_init__(self) -> None:
        object.__setattr__(self, "value", _number(self.value, "return value"))
        object.__setattr__(self, "probability", _probability(self.probability))


@dataclass(frozen=True, slots=True)
class ActionReturn(DiagnosticRecord):
    """Return conditional on a complete observation, action and metadata's policy."""

    action_id: str
    atoms: tuple[ReturnAtom, ...]
    schema_version = "exposure-action-return-v1"
    restorers = {"atoms": lambda v: _restore(v, ReturnAtom)}

    def __post_init__(self) -> None:
        text(self.action_id, "action_id")
        atoms = records(self.atoms, ReturnAtom, 64)
        _mass(tuple(a.probability for a in atoms))
        object.__setattr__(self, "atoms", atoms)


@dataclass(frozen=True, slots=True)
class CategoricalCompletion(DiagnosticRecord):
    """A joint complete observation with all its action-conditioned return distributions."""

    values: tuple[str, ...]
    probability: float
    action_returns: tuple[ActionReturn, ...]
    schema_version = "exposure-categorical-completion-v1"
    restorers = {"values": array, "action_returns": lambda v: _restore(v, ActionReturn)}

    def __post_init__(self) -> None:
        if type(self.values) is not tuple or not 1 <= len(self.values) <= 64:
            raise ValueError("completion requires 1..64 categorical values")
        for value in self.values:
            text(value, "category", 128)
        object.__setattr__(self, "probability", _probability(self.probability))
        actions = records(self.action_returns, ActionReturn, 64)
        if not actions or len({a.action_id for a in actions}) != len(actions):
            raise ValueError("completion actions must be nonempty and unique")
        object.__setattr__(self, "action_returns", actions)


@dataclass(frozen=True, slots=True, kw_only=True)
class CategoricalBelief(DiagnosticRecord):
    """Exact joint completion law; no implicit independence or Gaussian semantic variables."""

    metadata: BeliefMetadata
    features: tuple[str, ...]
    completions: tuple[CategoricalCompletion, ...]
    conditioning_method: str = "joint"
    schema_version = "exposure-categorical-belief-v1"
    restorers = {
        "metadata": BeliefMetadata.from_dict,
        "features": array,
        "completions": lambda v: _restore(v, CategoricalCompletion),
    }

    def __post_init__(self) -> None:
        object.__setattr__(self, "metadata", snapshot(self.metadata, BeliefMetadata))
        features = strings(self.features, "features", 64)
        if not features or self.conditioning_method != "joint":
            raise ValueError("categorical beliefs require explicit joint feature conditioning")
        completions = records(self.completions, CategoricalCompletion, 4096)
        _mass(tuple(c.probability for c in completions))
        if any(len(c.values) != len(features) for c in completions):
            raise ValueError("completion values must match feature dimensions")
        if len({c.values for c in completions}) != len(completions):
            raise ValueError("duplicate full observations must be explicitly merged")
        actions = {a.action_id for a in completions[0].action_returns}
        if any({a.action_id for a in c.action_returns} != actions for c in completions):
            raise ValueError("action legality/catalog must be common across the completion law")
        object.__setattr__(self, "features", features)
        object.__setattr__(self, "completions", completions)


@dataclass(frozen=True, slots=True)
class FeatureObservation(DiagnosticRecord):
    """Artificial masking is a coalition operation; genuine missingness is retained here."""

    feature_id: str
    value: str | None
    availability: str
    schema_version = "exposure-feature-observation-v1"

    def __post_init__(self) -> None:
        text(self.feature_id, "feature_id")
        if type(self.availability) is not str:
            raise ValueError("availability must be an exact string")
        if self.availability not in {"observed", "missing", "unsupported_expectation"}:
            raise ValueError("unknown observation availability")
        if self.availability == "observed":
            text(self.value, "feature value", 128)
        elif self.value is not None:
            raise ValueError("missing/unsupported observations cannot assert feature values")


@dataclass(frozen=True, slots=True, kw_only=True)
class BeliefObservation(DiagnosticRecord):
    """Public predecision view; labels and hidden evaluator state have no input field."""

    context: EpistemicContext
    world_state_id: str
    cutoff_event_id: str
    cutoff_at: str
    features: tuple[FeatureObservation, ...]
    evidence_refs: tuple[EvidenceReference, ...]
    schema_version = "exposure-belief-observation-v1"
    restorers = {
        "context": EpistemicContext.from_dict,
        "features": lambda v: _restore(v, FeatureObservation),
        "evidence_refs": restore_refs,
    }

    def __post_init__(self) -> None:
        object.__setattr__(self, "context", snapshot(self.context, EpistemicContext))
        for name in ("world_state_id", "cutoff_event_id"):
            text(getattr(self, name), name)
        parse_rfc3339_datetime(self.cutoff_at, "cutoff_at")
        features = records(self.features, FeatureObservation, 64)
        if not features or len({f.feature_id for f in features}) != len(features):
            raise ValueError("observation feature identities must be nonempty and unique")
        object.__setattr__(self, "features", features)
        object.__setattr__(self, "evidence_refs", _refs(self.evidence_refs))


@dataclass(frozen=True, slots=True, kw_only=True)
class UncertaintyEstimate(DiagnosticRecord):
    """EXPOSURE-inspired conditional moments and observation entropy, in separate units.

    Optional normalized model/monitor diagnostics are extensions, not return covariance.
    None means unmeasured. This record never certifies calibration or evidence truth.
    """

    metadata: BeliefMetadata
    observation: BeliefObservation
    coalition: tuple[str, ...]
    action_id: str
    expected_return: float
    observational_variance: float
    inherent_variance: float
    total_variance: float
    decomposition_residual: float
    belief_entropy: float
    return_unit: str
    variance_unit: str
    entropy_unit: str = "nats"
    model_uncertainty: float | None = None
    monitor_uncertainty: float | None = None
    extension_unit: str = "normalized_diagnostic_[0,1]"
    method_version: str = "exposure-inspired-exact-categorical-v1"
    schema_version = "exposure-uncertainty-estimate-v1"
    restorers = {
        "metadata": BeliefMetadata.from_dict,
        "observation": BeliefObservation.from_dict,
        "coalition": array,
    }

    def __post_init__(self) -> None:
        object.__setattr__(self, "metadata", snapshot(self.metadata, BeliefMetadata))
        object.__setattr__(self, "observation", snapshot(self.observation, BeliefObservation))
        object.__setattr__(self, "coalition", strings(self.coalition, "coalition", 64))
        text(self.action_id, "action_id")
        text(self.method_version, "method_version")
        observed = {f.feature_id for f in self.observation.features if f.availability == "observed"}
        if self.metadata.context != self.observation.context or not set(self.coalition) <= observed:
            raise ValueError("estimate context/coalition must match observed public information")
        if (self.return_unit, self.variance_unit, self.entropy_unit, self.extension_unit) != (
            self.metadata.return_unit,
            self.metadata.return_unit + "^2",
            "nats",
            "normalized_diagnostic_[0,1]",
        ):
            raise ValueError("return variance, entropy and extension units cannot be conflated")
        for name in (
            "expected_return",
            "observational_variance",
            "inherent_variance",
            "total_variance",
            "decomposition_residual",
            "belief_entropy",
        ):
            value = _number(getattr(self, name), name)
            if name not in {"expected_return", "decomposition_residual"} and value < 0:
                raise ValueError("variance and entropy must be nonnegative")
            object.__setattr__(self, name, value)
        for name in ("model_uncertainty", "monitor_uncertainty"):
            object.__setattr__(self, name, unit(getattr(self, name), name))
        actual = self.total_variance - self.observational_variance - self.inherent_variance
        if not isclose(self.decomposition_residual, actual, rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError("decomposition residual must describe the recorded variances")


@dataclass(frozen=True, slots=True)
class AttributionBudget(DiagnosticRecord):
    """Both unique model evaluations and complete permutation paths are bounded."""

    max_coalition_evaluations: int
    max_permutations: int = 256
    exact_feature_limit: int = 10
    schema_version = "exposure-attribution-budget-v1"

    def __post_init__(self) -> None:
        _count(self.max_coalition_evaluations, "max_coalition_evaluations", 100000)
        _count(self.max_permutations, "max_permutations", 10000)
        _count(self.exact_feature_limit, "exact_feature_limit", 10)


@dataclass(frozen=True, slots=True)
class FeatureAttribution(DiagnosticRecord):
    """Expected-return change and uncertainty reduction; negative contributions are valid."""

    feature_id: str
    expected_return: float | None
    observational_variance: float | None
    inherent_variance: float | None
    belief_entropy: float | None
    standard_errors: tuple[float | None, ...]
    schema_version = "exposure-feature-attribution-v1"
    restorers = {"standard_errors": array}

    def __post_init__(self) -> None:
        text(self.feature_id, "feature_id")
        for name in (
            "expected_return",
            "observational_variance",
            "inherent_variance",
            "belief_entropy",
        ):
            if getattr(self, name) is not None:
                object.__setattr__(self, name, _number(getattr(self, name), name))
        if type(self.standard_errors) is not tuple or len(self.standard_errors) != 4:
            raise ValueError("four separately measured or unavailable standard errors required")
        for value in self.standard_errors:
            if value is not None and _number(value, "standard error") < 0:
                raise ValueError("standard errors cannot be negative")


@dataclass(frozen=True, slots=True, kw_only=True)
class AttributionReport(DiagnosticRecord):
    """Bounded model-dependence explanation, never an independent causal certificate."""

    metadata: BeliefMetadata
    observation: BeliefObservation
    action_id: str
    budget: AttributionBudget
    method: str
    available: bool
    attributions: tuple[FeatureAttribution, ...]
    baseline: UncertaintyEstimate | None
    grand: UncertaintyEstimate | None
    evaluation_count: int
    completed_permutations: int
    seed: int | None
    efficiency_residuals: tuple[float | None, ...]
    unavailable_reason: str | None = None
    game_convention: str = "return_change_and_uncertainty_reduction"
    schema_version = "exposure-attribution-report-v1"
    restorers = {
        "metadata": BeliefMetadata.from_dict,
        "observation": BeliefObservation.from_dict,
        "budget": AttributionBudget.from_dict,
        "attributions": lambda v: _restore(v, FeatureAttribution),
        "baseline": lambda v: None if v is None else UncertaintyEstimate.from_dict(v),
        "grand": lambda v: None if v is None else UncertaintyEstimate.from_dict(v),
        "efficiency_residuals": array,
    }

    def __post_init__(self) -> None:
        for name, cls in (
            ("metadata", BeliefMetadata),
            ("observation", BeliefObservation),
            ("budget", AttributionBudget),
        ):
            object.__setattr__(self, name, snapshot(getattr(self, name), cls))
        text(self.action_id, "action_id")
        if (
            type(self.available) is not bool
            or type(self.method) is not str
            or self.method not in {"exact", "permutation"}
        ):
            raise ValueError("attribution availability/method must be explicit")
        if self.game_convention != "return_change_and_uncertainty_reduction":
            raise ValueError("unsupported attribution sign convention")
        attrs = records(self.attributions, FeatureAttribution, 64)
        observed = {f.feature_id for f in self.observation.features if f.availability == "observed"}
        identities = {a.feature_id for a in attrs}
        if len(identities) != len(attrs) or identities != observed:
            raise ValueError("attribute exactly the actually observed feature inventory")
        object.__setattr__(self, "attributions", attrs)
        _count(self.evaluation_count, "evaluation_count", self.budget.max_coalition_evaluations)
        _count(self.completed_permutations, "completed_permutations", self.budget.max_permutations)
        if self.seed is not None:
            _count(self.seed, "seed", 2**32 - 1)
        if self.method == "exact" and (self.seed is not None or self.completed_permutations):
            raise ValueError("exact enumeration has no sampling seed or permutation paths")
        if self.method == "permutation" and self.seed is None:
            raise ValueError("permutation attribution must retain its sampling seed")
        if type(self.efficiency_residuals) is not tuple or len(self.efficiency_residuals) != 4:
            raise ValueError("four efficiency residuals required")
        for value in self.efficiency_residuals:
            if value is not None:
                _number(value, "efficiency residual")
        for name in ("baseline", "grand"):
            estimate = getattr(self, name)
            if estimate is not None:
                estimate = snapshot(estimate, UncertaintyEstimate)
                if (estimate.metadata, estimate.observation, estimate.action_id) != (
                    self.metadata,
                    self.observation,
                    self.action_id,
                ):
                    raise ValueError("attribution endpoints must share conditioning identity")
                object.__setattr__(self, name, estimate)
        if self.available:
            if self.baseline is None or self.grand is None or self.unavailable_reason is not None:
                raise ValueError("available attribution requires endpoints and no missing reason")
            n = len(observed)
            if self.method == "exact":
                if n > self.budget.exact_feature_limit or self.evaluation_count != 2**n:
                    raise ValueError("available exact attribution requires all bounded coalitions")
            else:
                maximum = (
                    1
                    if n == 0
                    else 2 + sum(min(self.completed_permutations, comb(n, k)) for k in range(1, n))
                )
                if self.completed_permutations < 1 or not n + 1 <= self.evaluation_count <= maximum:
                    raise ValueError("available permutation attribution requires complete paths")
            if self.baseline.coalition or set(self.grand.coalition) != observed:
                raise ValueError("endpoints must represent empty and all-observed coalitions")
            targets = (
                "expected_return",
                "observational_variance",
                "inherent_variance",
                "belief_entropy",
            )
            for i, name in enumerate(targets):
                values = tuple(getattr(a, name) for a in attrs)
                residual = self.efficiency_residuals[i]
                if any(v is None for v in values) or residual is None:
                    raise ValueError("available reports require all four attribution estimates")
                change = getattr(self.grand, name) - getattr(self.baseline, name)
                target = change if i == 0 else -change
                actual = fsum(values) - target
                if not isclose(residual, actual, rel_tol=1e-12, abs_tol=1e-12):
                    raise ValueError("efficiency residual must describe the recorded attributions")
        else:
            text(self.unavailable_reason, "unavailable_reason")
            if any(v is not None for v in self.efficiency_residuals):
                raise ValueError("unavailable attribution cannot claim efficiency estimates")
            if any(
                getattr(a, name) is not None
                for a in attrs
                for name in (
                    "expected_return",
                    "observational_variance",
                    "inherent_variance",
                    "belief_entropy",
                )
            ) or any(v is not None for a in attrs for v in a.standard_errors):
                raise ValueError("unavailable reports cannot manufacture attribution estimates")
