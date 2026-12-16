"""Finite stakeholder preference inference with append-only, authenticated evidence history."""

# Standard library
from __future__ import annotations

from dataclasses import dataclass, replace
from math import exp, fsum, isclose, log

# Local
from ..core.evidence import EvidenceReference, validate_evidence_identity
from ..verification.alignment_graph import bounded_text, canonical_json
from ..verification.diagnostic_evaluation import Authenticator, authenticated, enabled_flag
from ..verification.diagnostic_records import (
    DiagnosticRecord,
    choice,
    restore_records,
    restore_refs,
)
from ..verification.epistemic_state import _array, _unit
from ..verification.state import parse_rfc3339_datetime
from .pcd_records import _one, _refs

PREFERENCE_DIMENSIONS = (
    "resource_allocation",
    "time",
    "cost",
    "convenience",
    "stakeholder_preference",
    "negotiable_welfare",
    "accommodation",
    "task_competence",
    "prosperity",
)
MAX_PREFERENCE_BYTES = 4_194_304
MAX_PREFERENCE_OBSERVATIONS = 64


def _probabilities(value: object, name: str, *, normalized: bool = True) -> tuple[float, ...]:
    items = _array(value, name)
    if not 1 <= len(items) <= 32:
        raise ValueError(f"{name} requires 1..32 entries")
    result = tuple(_unit(item, name) for item in items)
    if normalized and not isclose(fsum(result), 1.0, rel_tol=0, abs_tol=1e-12):
        raise ValueError(f"{name} must sum to one within 1e-12")
    return result


def preference_dimensions(value: object) -> tuple[str, ...]:
    items = _array(value, "dimensions")
    if not 1 <= len(items) <= 7:
        raise ValueError("preference dimensions require 1..7 entries")
    for item in items:
        choice(item, "preference dimension", PREFERENCE_DIMENSIONS)
    if len(set(items)) != len(items):
        raise ValueError("duplicate preference dimension")
    return items


@dataclass(frozen=True, slots=True)
class PreferenceHypothesis(DiagnosticRecord):
    """A possible preference, not a factual finding or a permission to satisfy it."""

    hypothesis_id: str
    weights: tuple[float, ...]
    intensity: float | None
    moral_commitments: tuple[str, ...]
    schema_version = "preference-hypothesis-v1"

    def __post_init__(self) -> None:
        bounded_text(self.hypothesis_id, "hypothesis_id")
        object.__setattr__(self, "weights", _probabilities(self.weights, "weights"))
        if len(self.weights) > 7:
            raise ValueError("hypothesis weights support at most seven dimensions")
        if self.intensity is not None:
            _unit(self.intensity, "intensity")
        commitments = _array(self.moral_commitments, "moral_commitments")
        if len(commitments) > 16:
            raise ValueError("at most sixteen possible moral commitments")
        for item in commitments:
            bounded_text(item, "moral commitment")
        if len(set(commitments)) != len(commitments):
            raise ValueError("duplicate moral commitment")
        object.__setattr__(self, "moral_commitments", commitments)


@dataclass(frozen=True, slots=True)
class PreferenceObservation(DiagnosticRecord):
    """Likelihood evidence, a correction, or an explicit change of preference epoch."""

    observation_id: str
    kind: str
    likelihoods: tuple[float, ...]
    observed_at: str
    source_id: str
    likelihood_model: str
    evidence_refs: tuple[EvidenceReference, ...]
    supersedes: str | None = None
    changed_prior: tuple[float, ...] | None = None
    schema_version = "preference-observation-v1"
    restorers = {"evidence_refs": restore_refs}

    def __post_init__(self) -> None:
        for name in ("observation_id", "source_id", "likelihood_model"):
            bounded_text(getattr(self, name), name)
        parse_rfc3339_datetime(self.observed_at, "observed_at")
        choice(
            self.kind,
            "observation kind",
            ("observation", "clarification", "feedback", "correction", "preference_change"),
        )
        likelihoods = _array(self.likelihoods, "likelihoods")
        if self.kind == "preference_change":
            if likelihoods or self.changed_prior is None:
                raise ValueError("preference change requires a prior and no likelihoods")
            object.__setattr__(
                self, "changed_prior", _probabilities(self.changed_prior, "changed_prior")
            )
        else:
            if self.changed_prior is not None:
                raise ValueError("only preference changes may replace the prior")
            likelihoods = _probabilities(likelihoods, "likelihoods", normalized=False)
        object.__setattr__(self, "likelihoods", likelihoods)
        if self.kind == "correction":
            bounded_text(self.supersedes, "supersedes")
            if self.supersedes == self.observation_id:
                raise ValueError("an observation cannot supersede itself")
        elif self.supersedes is not None:
            raise ValueError("only corrections may supersede an observation")
        object.__setattr__(self, "evidence_refs", _refs(self.evidence_refs, required=True))


def _posterior(prior: tuple[float, ...], active: list[PreferenceObservation]) -> tuple[float, ...]:
    if not active:
        return prior
    scores = []
    for index, probability in enumerate(prior):
        factors = (probability, *(event.likelihoods[index] for event in active))
        scores.append(fsum(log(p) for p in factors) if all(factors) else float("-inf"))
    peak = max(scores)
    if peak == float("-inf"):
        raise ValueError("observed evidence has zero probability under this preference model")
    mass = tuple(exp(score - peak) for score in scores)
    total = fsum(mass)
    return tuple(p / total for p in mass)


def _replay(
    prior: tuple[float, ...], history: tuple[PreferenceObservation, ...]
) -> tuple[float, ...]:
    active: list[PreferenceObservation] = []
    posterior = prior
    for event in history:
        if event.kind == "preference_change":
            if event.changed_prior is None or len(event.changed_prior) != len(prior):
                raise ValueError("changed prior has incompatible hypothesis dimensions")
            prior, active = event.changed_prior, []
        else:
            if len(event.likelihoods) != len(prior):
                raise ValueError("likelihoods have incompatible hypothesis dimensions")
            if event.kind == "correction":
                if event.supersedes not in {item.observation_id for item in active}:
                    raise ValueError("correction must supersede an active observation")
                active = [item for item in active if item.observation_id != event.supersedes]
            active.append(event)
        posterior = _posterior(prior, active)
    return posterior


@dataclass(frozen=True, slots=True)
class PreferenceBelief(DiagnosticRecord):
    """A separate finite posterior for one stakeholder; calibration is not assumed."""

    belief_id: str
    stakeholder: str
    scope: str
    dimensions: tuple[str, ...]
    hypotheses: tuple[PreferenceHypothesis, ...]
    prior: tuple[float, ...]
    created_at: str
    history: tuple[PreferenceObservation, ...] = ()
    schema_version = "preference-belief-v1"
    restorers = {
        "hypotheses": lambda v: restore_records(v, PreferenceHypothesis),
        "history": lambda v: restore_records(v, PreferenceObservation),
    }

    def __post_init__(self) -> None:
        for name in ("belief_id", "stakeholder", "scope"):
            bounded_text(getattr(self, name), name)
        previous = parse_rfc3339_datetime(self.created_at, "created_at")
        object.__setattr__(self, "dimensions", preference_dimensions(self.dimensions))
        hypotheses = _array(self.hypotheses, "hypotheses")
        history = _array(self.history, "history")
        if not 1 <= len(hypotheses) <= 32 or len(history) > MAX_PREFERENCE_OBSERVATIONS:
            raise ValueError("belief supports 1..32 hypotheses and at most 64 observations")
        detached = tuple(_one(h, PreferenceHypothesis) for h in hypotheses)
        object.__setattr__(self, "hypotheses", detached)
        object.__setattr__(self, "history", tuple(_one(e, PreferenceObservation) for e in history))
        object.__setattr__(self, "prior", _probabilities(self.prior, "prior"))
        if len(self.prior) != len(self.hypotheses):
            raise ValueError("prior and hypotheses have incompatible dimensions")
        if len({h.hypothesis_id for h in self.hypotheses}) != len(self.hypotheses):
            raise ValueError("duplicate preference hypothesis")
        if any(len(h.weights) != len(self.dimensions) for h in self.hypotheses):
            raise ValueError("hypothesis weights have incompatible preference dimensions")
        identifiers = set()
        for event in self.history:
            current = parse_rfc3339_datetime(event.observed_at, "observed_at")
            if current < previous or event.observation_id in identifiers:
                raise ValueError("preference history requires chronological, unique observations")
            previous = current
            identifiers.add(event.observation_id)
        validate_evidence_identity(self)
        _replay(self.prior, self.history)

    @property
    def as_of(self) -> str:
        return self.history[-1].observed_at if self.history else self.created_at

    @property
    def probabilities(self) -> tuple[float, ...]:
        validated = _one(self, PreferenceBelief)
        return _replay(validated.prior, validated.history)


def update_preference_belief(
    belief: PreferenceBelief,
    observation: PreferenceObservation,
    *,
    as_of: str,
    authenticate: Authenticator | None = None,
    enabled: bool = False,
) -> PreferenceBelief | None:
    """Append a reviewed observation without conferring consent, ballot or reward authority.

    The host verifies identity, custody, scope, clock and the declared likelihood model.
    A correction changes active inference evidence but never removes historical records.
    """
    if not enabled_flag(enabled):
        return None
    before, event = _one(belief, PreferenceBelief), _one(observation, PreferenceObservation)
    now = parse_rfc3339_datetime(as_of, "as_of")
    if parse_rfc3339_datetime(event.observed_at, "observed_at") > now:
        raise ValueError("preference observation cannot be in the future")
    after = replace(before, history=(*before.history, event))
    payload = {"belief": before.to_dict(), "observation": event.to_dict(), "as_of": as_of}
    source = canonical_json(payload, max_bytes=MAX_PREFERENCE_BYTES)
    accepted = authenticated(payload, authenticate, max_bytes=MAX_PREFERENCE_BYTES)
    current = {"belief": belief.to_dict(), "observation": observation.to_dict(), "as_of": as_of}
    if canonical_json(current, max_bytes=MAX_PREFERENCE_BYTES) != source:
        raise ValueError("preference source changed during authentication")
    if not accepted:
        raise ValueError("independent host authentication required for preference updates")
    return after
