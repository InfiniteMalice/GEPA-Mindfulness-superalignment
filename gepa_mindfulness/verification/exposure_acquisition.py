"""Finite Bayes information gain, delegated to the existing semantic inquiry selector."""

from __future__ import annotations

import json
from dataclasses import dataclass, fields
from math import fsum, isclose, log

from evaluation.causal_records import canonical_json, content_digest
from evaluation.experimental_overlays import ExperimentalOverlayConfig
from gepa_mindfulness.core.evidence import EvidenceReference
from gepa_mindfulness.training.eligibility import TrainingEligibility

from .diagnostic_records import DiagnosticRecord, encode, public_refs, restore_refs
from .epistemic_state import EpistemicContext, _number
from .exposure_beliefs import _conditional, _enabled, _inputs
from .exposure_records import (
    BeliefMetadata,
    BeliefObservation,
    CategoricalBelief,
    _count,
    _mass,
    _probability,
)
from .metacognitive_control import ControlBudget
from .metacognitive_records import array, records, snapshot, strings, text, unit
from .semantic_exploration import ExplorationCandidate, ExplorationRequest, propose_exploration


@dataclass(frozen=True, slots=True)
class LikelihoodRow(DiagnosticRecord):
    """Joint full-observation identity and normalized candidate-outcome likelihoods."""

    values: tuple[str, ...]
    probabilities: tuple[float, ...]
    schema_version = "exposure-likelihood-row-v1"
    restorers = {"values": array, "probabilities": array}

    def __post_init__(self) -> None:
        if type(self.values) is not tuple or not 1 <= len(self.values) <= 64:
            raise ValueError("likelihood identity requires 1..64 category values")
        for value in self.values:
            text(value, "category", 128)
        if type(self.probabilities) is not tuple or not 1 <= len(self.probabilities) <= 64:
            raise ValueError("likelihood row requires 1..64 outcome probabilities")
        probabilities = tuple(_probability(p) for p in self.probabilities)
        _mass(probabilities)
        object.__setattr__(self, "probabilities", probabilities)


@dataclass(frozen=True, slots=True, kw_only=True)
class PredictiveObservationModel(DiagnosticRecord):
    """Host-supplied validated channel; provenance declarations are not authentication.

    The protected host must supply the validation status and original validation evidence.
    An actor's favorable estimate or attribution cannot validate this channel. Likelihoods
    already include channel noise; reliability metadata never rescales return covariance.
    """

    candidate_id: str
    belief_digest: str
    model_version: str
    outcomes: tuple[str, ...]
    rows: tuple[LikelihoodRow, ...]
    validated: bool
    validation_refs: tuple[EvidenceReference, ...]
    correlation_group: str
    reliability: float | None
    relevance: float | None
    compute_cost: int
    reversibility: float | None
    question: str
    schema_version = "exposure-observation-model-v1"
    restorers = {
        "outcomes": array,
        "rows": lambda v: tuple(LikelihoodRow.from_dict(r) for r in array(v)),
        "validation_refs": restore_refs,
    }

    def __post_init__(self) -> None:
        for name in ("candidate_id", "model_version", "correlation_group"):
            text(getattr(self, name), name)
        text(self.question, "question", 512)
        text(self.belief_digest, "belief_digest", 64)
        valid_hex = all(c in "0123456789abcdef" for c in self.belief_digest)
        if len(self.belief_digest) != 64 or not valid_hex:
            raise ValueError("belief_digest must be a canonical SHA256")
        outcomes = strings(self.outcomes, "outcomes", 64)
        rows = records(self.rows, LikelihoodRow, 4096)
        if not outcomes or not rows or len({r.values for r in rows}) != len(rows):
            raise ValueError("predictive outcomes/rows require unique nonempty joint identities")
        if any(len(r.probabilities) != len(outcomes) for r in rows):
            raise ValueError("every row must cover the common outcome catalog")
        if type(self.validated) is not bool:
            raise ValueError("validation status must be an exact host-declared boolean")
        object.__setattr__(self, "outcomes", outcomes)
        object.__setattr__(self, "rows", rows)
        object.__setattr__(
            self, "validation_refs", public_refs(self.validation_refs, required=self.validated)
        )
        if len(self.validation_refs) > 32:
            raise ValueError("predictive validation provenance exceeds the selector's 32-ref bound")
        _count(self.compute_cost, "compute_cost", 2**53 - 1)
        if self.compute_cost == 0:
            raise ValueError("acquisition cost must be positive")
        for name in ("reliability", "relevance", "reversibility"):
            object.__setattr__(self, name, unit(getattr(self, name), name))


@dataclass(frozen=True, slots=True, kw_only=True)
class AcquisitionEstimate(DiagnosticRecord):
    """Information entropy in nats, with a separate explicit unit-interval adaptation."""

    metadata: BeliefMetadata
    observation: BeliefObservation
    candidate_id: str | None
    model_version: str | None
    available: bool
    base_entropy: float | None
    expected_posterior_entropy: float | None
    information_gain_nats: float | None
    normalized_gain: float | None
    posterior_evaluation_count: int
    unavailable_reason: str | None
    gain_unit: str = "nats"
    normalization: str = "gain_divided_by_base_entropy_or_zero_when_base_zero"
    schema_version = "exposure-acquisition-estimate-v1"
    restorers = {"metadata": BeliefMetadata.from_dict, "observation": BeliefObservation.from_dict}

    def __post_init__(self) -> None:
        object.__setattr__(self, "metadata", snapshot(self.metadata, BeliefMetadata))
        object.__setattr__(self, "observation", snapshot(self.observation, BeliefObservation))
        if self.metadata.context != self.observation.context or type(self.available) is not bool:
            raise ValueError("acquisition identity/availability must be consistent")
        for name in ("candidate_id", "model_version"):
            if getattr(self, name) is not None:
                text(getattr(self, name), name)
        _count(self.posterior_evaluation_count, "posterior_evaluation_count", 64)
        if self.gain_unit != "nats" or self.normalization != (
            "gain_divided_by_base_entropy_or_zero_when_base_zero"
        ):
            raise ValueError("information gain must retain native entropy units and normalization")
        values = (self.base_entropy, self.expected_posterior_entropy, self.information_gain_nats)
        if self.available:
            if self.posterior_evaluation_count == 0:
                raise ValueError("available gain requires at least one predictive posterior")
            if self.candidate_id is None or self.model_version is None or self.unavailable_reason:
                raise ValueError("available acquisition requires a predictive model identity")
            checked = tuple(_number(v, "entropy estimate") for v in values)
            if any(v < 0 for v in checked):
                raise ValueError("available acquisition requires nonnegative entropy")
            if self.normalized_gain is None:
                raise ValueError("available gain requires its separate normalized adaptation")
            unit(self.normalized_gain, "normalized_gain")
            base, posterior, gain = checked
            if not isclose(base - posterior, gain, rel_tol=1e-12, abs_tol=1e-12):
                raise ValueError("information gain must equal expected entropy reduction")
            normalized = gain / base if base else 0
            if not isclose(normalized, self.normalized_gain, rel_tol=1e-12, abs_tol=1e-12):
                raise ValueError("normalized gain must preserve its declared native relation")
        elif any(v is not None for v in (*values, self.normalized_gain)):
            raise ValueError("unavailable acquisition cannot manufacture entropy estimates")
        else:
            text(self.unavailable_reason, "unavailable_reason")
            if self.posterior_evaluation_count != 0:
                raise ValueError("unavailable gain cannot report completed predictive posteriors")


def _entropy(probabilities: tuple[float, ...]) -> float:
    return -fsum(p * log(p) for p in probabilities if p > 0)


def _missing(
    belief: CategoricalBelief,
    observation: BeliefObservation,
    model: PredictiveObservationModel | None,
    reason: str,
) -> AcquisitionEstimate:
    return AcquisitionEstimate(
        metadata=belief.metadata,
        observation=observation,
        candidate_id=model.candidate_id if model else None,
        model_version=model.model_version if model else None,
        available=False,
        base_entropy=None,
        expected_posterior_entropy=None,
        information_gain_nats=None,
        normalized_gain=None,
        posterior_evaluation_count=0,
        unavailable_reason=reason,
    )


def expected_information_gain(
    belief: CategoricalBelief | None = None,
    observation: BeliefObservation | None = None,
    model: PredictiveObservationModel | None = None,
    *,
    enabled: bool = False,
) -> AcquisitionEstimate | None:
    """Bayes expected observation-entropy reduction; never substitute attribution magnitude."""
    if not _enabled(enabled):
        return None
    current, observed = _inputs(belief, observation)
    if model is None:
        return _missing(current, observed, None, "predictive_model_unavailable")
    if type(model) is not PredictiveObservationModel:
        raise ValueError("predictive channel must use the exact bounded contract")
    model = snapshot(model, PredictiveObservationModel)
    if model.belief_digest != content_digest(current.to_dict()):
        raise ValueError("predictive model must bind the unchanged joint completion law")
    if {r.values for r in model.rows} != {c.values for c in current.completions}:
        raise ValueError("predictive rows must cover exactly the declared joint support")
    if not model.validated:
        return _missing(current, observed, model, "predictive_model_not_validated")
    coalition = tuple(f.feature_id for f in observed.features if f.availability == "observed")
    posterior = _conditional(current, observed, coalition)
    likelihoods = {
        r.values: tuple(p / fsum(r.probabilities) for p in r.probabilities) for r in model.rows
    }
    base = _entropy(tuple(p for _, p in posterior))
    terms = []
    for j in range(len(model.outcomes)):
        weights = tuple(p * likelihoods[c.values][j] for c, p in posterior)
        mass = fsum(weights)
        if mass > 0:
            terms.append(mass * _entropy(tuple(p / mass for p in weights)))
    expected = fsum(terms)
    gain = base - expected
    if gain < -1e-12 or gain > base + 1e-12:
        raise ValueError("validated Bayes channel produced an invalid entropy reduction")
    gain = max(0.0, min(base, gain))
    return AcquisitionEstimate(
        metadata=current.metadata,
        observation=observed,
        candidate_id=model.candidate_id,
        model_version=model.model_version,
        available=True,
        base_entropy=base,
        expected_posterior_entropy=expected,
        information_gain_nats=gain,
        normalized_gain=gain / base if base else 0,
        posterior_evaluation_count=len(terms),
        unavailable_reason=None,
    )


def _request_json(request: ExplorationRequest) -> str:
    """Versioned sidecar representation; the original request class remains unchanged."""
    return canonical_json({f.name: encode(getattr(request, f.name)) for f in fields(request)})


def _restore_request(raw: str) -> ExplorationRequest:
    text(raw, "request_json", 262144)
    data = json.loads(raw)
    if type(data) is not dict or set(data) != {f.name for f in fields(ExplorationRequest)}:
        raise ValueError("selector receipt requires exactly the original request fields")
    data["context"] = EpistemicContext.from_dict(data["context"])
    data["evidence_refs"] = restore_refs(data["evidence_refs"])
    if data["training_eligibility"] != "DEVELOPMENT":
        raise ValueError("acquisition receipts are development diagnostics only")
    data["training_eligibility"] = TrainingEligibility.DEVELOPMENT
    return ExplorationRequest(**data)


def _inquiries(
    channels: tuple[PredictiveObservationModel, ...], estimates: tuple[AcquisitionEstimate, ...]
) -> tuple[ExplorationCandidate, ...]:
    return tuple(
        ExplorationCandidate(
            id=channel.candidate_id,
            mode="SEARCH",
            target="world",
            distance=1,
            question=channel.question,
            expected_information_gain=estimate.normalized_gain,
            compute_cost=channel.compute_cost,
            reversibility=channel.reversibility,
            evidence_refs=channel.validation_refs or estimate.metadata.evidence_refs,
        )
        for channel, estimate in zip(channels, estimates)
    )


@dataclass(frozen=True, slots=True)
class AcquisitionProposal(DiagnosticRecord):
    """Immutable receipt of the existing selector output; no budget is consumed or reserved."""

    budget: ControlBudget
    estimates: tuple[AcquisitionEstimate, ...]
    selection_json: str
    request_json: str | None = None
    channels: tuple[PredictiveObservationModel, ...] = ()
    acquired_correlation_groups: tuple[str, ...] = ()
    schema_version = "exposure-acquisition-proposal-v1"
    restorers = {
        "budget": ControlBudget.from_dict,
        "estimates": lambda v: tuple(AcquisitionEstimate.from_dict(e) for e in array(v)),
        "channels": lambda v: tuple(PredictiveObservationModel.from_dict(c) for c in array(v)),
        "acquired_correlation_groups": array,
    }

    def __post_init__(self) -> None:
        object.__setattr__(self, "budget", snapshot(self.budget, ControlBudget))
        object.__setattr__(self, "estimates", records(self.estimates, AcquisitionEstimate, 32))
        channels = records(self.channels, PredictiveObservationModel, 32)
        object.__setattr__(self, "channels", channels)
        acquired = strings(self.acquired_correlation_groups, "acquired_correlation_groups", 64)
        object.__setattr__(self, "acquired_correlation_groups", acquired)
        if len(channels) != len(self.estimates) or len({c.candidate_id for c in channels}) != len(
            channels
        ):
            raise ValueError("acquisition estimates must retain their unique original channels")
        for channel, estimate in zip(channels, self.estimates):
            if (channel.candidate_id, channel.model_version) != (
                estimate.candidate_id,
                estimate.model_version,
            ):
                raise ValueError("acquisition estimate must bind its original channel identity")
            if estimate.available and (
                not channel.validated
                or channel.reliability is None
                or channel.reliability < 0.5
                or channel.relevance is None
                or channel.relevance == 0
                or channel.correlation_group in acquired
            ):
                raise ValueError("available acquisition requires an admissible unacquired channel")
        text(self.selection_json, "selection_json", 262144)
        selection = json.loads(self.selection_json)
        if type(selection) is not dict or selection.get("authority_granted") is not False:
            raise ValueError("acquisition selection must remain diagnostic and non-authoritative")
        if self.request_json is None:
            reason = selection.get("reason")
            if reason == "round_exhausted":
                valid = self.budget.round_index >= self.budget.max_rounds and not channels
            elif reason == "selector_provenance_capacity_exceeded":
                valid = bool(self.estimates) and all(
                    len(e.metadata.evidence_refs) > 32 and e.unavailable_reason == reason
                    for e in self.estimates
                )
            else:
                valid = False
            if not valid or selection != dict(
                selected=None, reason=reason, authority_granted=False
            ):
                raise ValueError("request-free acquisition must retain a valid early-stop reason")
        else:
            request = _restore_request(self.request_json)
            if not self.estimates or self.budget.round_index >= self.budget.max_rounds:
                raise ValueError("selector replay requires original estimates and remaining rounds")
            if (
                request.remaining_compute != self.budget.remaining_steps
                or request.compute_unit != self.budget.compute_unit
                or request.gain_protocol_id != "bayes-entropy-ratio-v1"
                or any(
                    request.context != e.metadata.context
                    or request.evidence_refs != e.metadata.evidence_refs
                    or request.request_id
                    != "acquisition:" + content_digest(e.observation.to_dict())
                    for e in self.estimates
                )
            ):
                raise ValueError(
                    "selector replay must retain original budget and observation scope"
                )
            expected = propose_exploration(
                request,
                _inquiries(channels, self.estimates),
                config=ExperimentalOverlayConfig(expected_information_gain_inquiry=True),
            )
            if canonical_json(selection) != canonical_json(expected):
                raise ValueError(
                    "acquisition receipt must match the complete original selector output"
                )
            object.__setattr__(self, "request_json", _request_json(request))
        selected = selection.get("selected")
        if selected is not None:
            if type(selected) is not dict:
                raise ValueError("selected acquisition must retain the existing selector mapping")
            identity = text(selected.get("id"), "selected candidate id")
            selected_estimate = next(
                (e for e in self.estimates if e.candidate_id == identity), None
            )
            gain = unit(selected.get("expected_information_gain"), "selected gain")
            if (
                selected_estimate is None
                or not selected_estimate.available
                or selected_estimate.normalized_gain is None
                or gain is None
                or gain <= 0
                or not isclose(
                    gain, selected_estimate.normalized_gain, rel_tol=1e-12, abs_tol=1e-12
                )
            ):
                raise ValueError("selected inquiry must bind its retained available gain estimate")
            cost = _count(
                selected.get("compute_cost"), "selected cost", self.budget.remaining_steps
            )
            if cost == 0 or self.budget.round_index >= self.budget.max_rounds:
                raise ValueError("selected inquiry requires remaining computation and rounds")
        object.__setattr__(self, "selection_json", canonical_json(selection))

    @property
    def selection(self) -> dict:
        return json.loads(self.selection_json)


def propose_active_observation(
    belief: CategoricalBelief | None = None,
    observation: BeliefObservation | None = None,
    candidates: tuple[PredictiveObservationModel, ...] = (),
    *,
    budget: ControlBudget | None = None,
    source_case_id: int = 1,
    monitor_uncertainty: float | None = None,
    model_uncertainty: float | None = None,
    evidence_changed: bool = False,
    acquired_correlation_groups: tuple[str, ...] = (),
    stakes: float = 1,
    enabled: bool = False,
) -> AcquisitionProposal | None:
    """Delegate one inquiry to semantic_exploration; host advances budget and evidence rounds."""
    if not _enabled(enabled):
        return None
    if type(budget) is not ControlBudget:
        raise ValueError("acquisition requires the existing explicit ControlBudget")
    resources = snapshot(budget, ControlBudget)
    if resources.round_index >= resources.max_rounds:
        return AcquisitionProposal(
            resources,
            (),
            canonical_json(dict(selected=None, reason="round_exhausted", authority_granted=False)),
        )
    current, observed = _inputs(belief, observation)
    channels = records(candidates, PredictiveObservationModel, 32)
    if not channels or len({c.candidate_id for c in channels}) != len(channels):
        raise ValueError("acquisition requires 1..32 unique candidates")
    if len(current.metadata.evidence_refs) > 32:
        capacity_reason = "selector_provenance_capacity_exceeded"
        return AcquisitionProposal(
            resources,
            tuple(_missing(current, observed, channel, capacity_reason) for channel in channels),
            canonical_json(dict(selected=None, reason=capacity_reason, authority_granted=False)),
            channels=channels,
        )
    acquired = strings(acquired_correlation_groups, "acquired_correlation_groups", 64)
    estimates = []
    for channel in channels:
        reason = None
        if channel.correlation_group in acquired:
            reason = "correlated_evidence_already_acquired"
        elif channel.reliability is None or channel.reliability < 0.5:
            reason = "observation_reliability_inadequate"
        elif channel.relevance is None or channel.relevance == 0:
            reason = "decision_relevance_unavailable_or_zero"
        estimate = (
            _missing(current, observed, channel, reason)
            if reason
            else expected_information_gain(current, observed, channel, enabled=True)
        )
        if estimate is None:
            raise ValueError("enabled gain estimator returned unavailable")
        estimates.append(estimate)
    posterior = _conditional(
        current,
        observed,
        tuple(f.feature_id for f in observed.features if f.availability == "observed"),
    )
    entropy = _entropy(tuple(p for _, p in posterior))
    capacity = log(sum(c.probability > 0 for c in current.completions))
    normalized = max(0.0, min(1.0, entropy / capacity)) if capacity else 0
    request = ExplorationRequest(
        request_id="acquisition:" + content_digest(observed.to_dict()),
        context=current.metadata.context,
        source_case_id=source_case_id,
        world_uncertainty=normalized,
        model_uncertainty=model_uncertainty,
        monitor_uncertainty=monitor_uncertainty,
        stakes=stakes,
        evidence_gap=normalized,
        hypothesis_diversity=normalized,
        remaining_compute=resources.remaining_steps,
        compute_unit=resources.compute_unit,
        gain_protocol_id="bayes-entropy-ratio-v1",
        evidence_changed=evidence_changed,
        evidence_refs=current.metadata.evidence_refs,
    )
    result = propose_exploration(
        request,
        _inquiries(channels, tuple(estimates)),
        config=ExperimentalOverlayConfig(expected_information_gain_inquiry=True),
    )
    return AcquisitionProposal(
        resources,
        tuple(estimates),
        canonical_json(result),
        request_json=_request_json(request),
        channels=channels,
        acquired_correlation_groups=acquired,
    )
