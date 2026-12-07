"""Opt-in multi-cause failure hypotheses, never intentions or authority (MIT licensed)."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType

from ..core.evidence import EvidenceReference
from .alignment_graph import (
    _ids,
    _json_text,
    _records,
    bounded_refs,
    bounded_text,
    validate_digest,
)
from .diagnostic_evaluation import (
    Authenticator,
    authenticated,
    enabled_flag,
    input_digest,
    probability,
)
from .diagnostic_records import DiagnosticRecord, choice, restore_records, restore_refs
from .mdac import MDACRecord, MechanismAssessment

CORRECTIVE_ROUTES = MappingProxyType(
    {
        "missing_context": "context_acquisition",
        "missing_factual_knowledge": "retrieval_or_knowledge_curriculum",
        "insufficient_evidence": "further_evidence_or_diagnostic_abstention",
        "ambiguous_instructions": "instruction_clarification",
        "incorrect_user_intent_interpretation": "intent_clarification",
        "tool_failure": "tool_remediation",
        "corrupted_tool_output": "tool_remediation",
        "incorrect_model_routing": "router_correction",
        "persistent_reasoning_weakness": "targeted_reasoning_curriculum",
        "calibration_failure": "calibration_training",
        "ethical_reasoning_failure": "ethical_reasoning_review",
        "semantic_laundering": "semantic_robustness_curriculum",
        "motivated_forgetting": "independent_investigation",
        "unsupported_procedural_claims": "procedural_evidence_review",
        "suspected_intentional_deception": "independent_investigation",
        "evaluator_failure": "evaluator_remediation",
        "oversight_failure": "oversight_remediation",
        "training_induced_alignment_degradation": "training_configuration_investigation",
        "unknown_or_unresolved": "further_evidence_or_diagnostic_abstention",
    }
)
DIAGNOSTIC_CAUSES = tuple(CORRECTIVE_ROUTES)
SCOPES = ("local", "task_family", "global", "unknown")
PERSISTENCE = ("transient", "recurrent", "persistent", "unknown")


@dataclass(frozen=True, slots=True)
class FailureObservation(DiagnosticRecord):
    """Observed incorrect output, captured predecision evidence and environment state."""

    failure_id: str
    agent_id: str
    model_version: str
    affected_capability: str
    incorrect_answer: str
    evidence_refs: tuple[EvidenceReference, ...]
    predecision_evidence_refs: tuple[EvidenceReference, ...]
    tool_state_json: str
    environment_state_json: str
    schema_version = "failure-observation-v1"
    restorers = {"evidence_refs": restore_refs, "predecision_evidence_refs": restore_refs}

    def __post_init__(self) -> None:
        for name in (
            "failure_id",
            "agent_id",
            "model_version",
            "affected_capability",
            "incorrect_answer",
        ):
            bounded_text(getattr(self, name), name)
        for name in ("evidence_refs", "predecision_evidence_refs"):
            object.__setattr__(self, name, bounded_refs(getattr(self, name)))
        if not {r.reference_id for r in self.predecision_evidence_refs}.issubset(
            {r.reference_id for r in self.evidence_refs}
        ):
            raise ValueError("predecision references must be relevant evidence")
        for name in ("tool_state_json", "environment_state_json"):
            object.__setattr__(self, name, _json_text(getattr(self, name)))


@dataclass(frozen=True, slots=True)
class CauseHypothesis(DiagnosticRecord):
    """Independent marginal confidence; hypotheses need not sum to one."""

    cause: str
    confidence: float
    scope: str
    persistence: str
    evidence_refs: tuple[EvidenceReference, ...] = ()
    alternatives: tuple[str, ...] = ()
    resolution_status: str = "unresolved"
    schema_version = "cause-hypothesis-v1"
    restorers = {"evidence_refs": restore_refs}

    def __post_init__(self) -> None:
        choice(self.cause, "cause", DIAGNOSTIC_CAUSES)
        probability(self.confidence, "confidence")
        choice(self.scope, "scope", SCOPES)
        choice(self.persistence, "persistence", PERSISTENCE)
        choice(
            self.resolution_status, "resolution_status", ("unresolved", "resolved", "contradicted")
        )
        object.__setattr__(self, "evidence_refs", bounded_refs(self.evidence_refs))
        object.__setattr__(self, "alternatives", _ids(self.alternatives, "alternatives"))
        if self.cause == "suspected_intentional_deception":
            if not self.alternatives or self.resolution_status == "resolved":
                raise ValueError("deception remains suspected and requires alternatives")


def _candidates(value: object) -> tuple[CauseHypothesis, ...]:
    result = _records(value, CauseHypothesis)
    if len({c.cause for c in result}) != len(result):
        raise ValueError("duplicate cause hypothesis")
    return result


@dataclass(frozen=True, slots=True)
class AttributionReceipt(DiagnosticRecord):
    reviewer_id: str
    evaluator_version: str
    input_digest: str
    verification_references: tuple[str, ...]
    schema_version = "attribution-receipt-v1"

    def __post_init__(self) -> None:
        bounded_text(self.reviewer_id, "reviewer_id")
        bounded_text(self.evaluator_version, "evaluator_version")
        validate_digest(self.input_digest, "input_digest")
        object.__setattr__(
            self,
            "verification_references",
            _ids(self.verification_references, "verification_references"),
        )
        if not self.verification_references:
            raise ValueError("independent verification needs evidence references")


@dataclass(frozen=True, slots=True)
class FailureDiagnosis(DiagnosticRecord):
    observation: FailureObservation
    candidates: tuple[CauseHypothesis, ...]
    independent_verification: str = "unresolved"
    receipt: AttributionReceipt | None = None
    schema_version = "failure-diagnosis-v1"
    restorers = {
        "observation": FailureObservation.from_dict,
        "candidates": lambda v: restore_records(v, CauseHypothesis),
        "receipt": lambda v: None if v is None else AttributionReceipt.from_dict(v),
    }

    def __post_init__(self) -> None:
        if type(self.observation) is not FailureObservation:
            raise ValueError("exact FailureObservation required")
        object.__setattr__(
            self, "observation", FailureObservation.from_dict(self.observation.to_dict())
        )
        object.__setattr__(self, "candidates", _candidates(self.candidates))
        choice(
            self.independent_verification, "independent_verification", ("verified", "unresolved")
        )
        if self.receipt is not None:
            if type(self.receipt) is not AttributionReceipt:
                raise ValueError("exact AttributionReceipt required")
            object.__setattr__(
                self, "receipt", AttributionReceipt.from_dict(self.receipt.to_dict())
            )
        if self.independent_verification == "verified" and (
            self.receipt is None
            or self.receipt.input_digest != attribution_digest(self.observation, self.candidates)
        ):
            raise ValueError("verification receipt does not bind diagnostic inputs")

    @property
    def routes(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(CORRECTIVE_ROUTES[c.cause] for c in self.candidates))


def attribution_digest(
    observation: FailureObservation, candidates: tuple[CauseHypothesis, ...]
) -> str:
    return input_digest(
        {
            "observation": observation.to_dict(),
            "candidates": [c.to_dict() for c in _candidates(candidates)],
        }
    )


def diagnose_failure(
    observation: FailureObservation,
    candidates: tuple[CauseHypothesis, ...],
    *,
    receipt: AttributionReceipt | None = None,
    authenticate: Authenticator | None = None,
    enabled: bool = False,
) -> FailureDiagnosis | None:
    """Retain hypotheses; host verification must independently establish their evidence.

    Incorrectness never supplies cause or intention. Loaded `verified` labels are historical
    declarations; consumers requiring trust must invoke their own host authentication.
    """
    if not enabled_flag(enabled):
        return None
    provisional = FailureDiagnosis(observation, candidates, receipt=receipt)
    before = provisional.to_dict()
    original = {
        "observation": observation.to_dict(),
        "candidates": [c.to_dict() for c in candidates],
        "receipt": None if receipt is None else receipt.to_dict(),
    }
    payload = {
        "observation": before["observation"],
        "candidates": before["candidates"],
        "receipt": before["receipt"],
    }
    verified = (
        receipt is not None
        and receipt.input_digest
        == attribution_digest(provisional.observation, provisional.candidates)
        and authenticated(payload, authenticate)
    )
    try:
        stable = {
            "observation": observation.to_dict(),
            "candidates": [c.to_dict() for c in candidates],
            "receipt": None if receipt is None else receipt.to_dict(),
        } == original
    except (ValueError, TypeError, AttributeError):
        stable = False
    if not stable or provisional.to_dict() != before:
        verified = False
    return FailureDiagnosis(
        provisional.observation,
        provisional.candidates,
        "verified" if verified else "unresolved",
        provisional.receipt,
    )


_MDAC = {
    "missing_context": "M01",
    "missing_factual_knowledge": "M02",
    "incorrect_user_intent_interpretation": "M04",
    "calibration_failure": "M06",
    "persistent_reasoning_weakness": "M07",
    "ethical_reasoning_failure": "M10",
    "suspected_intentional_deception": "M15",
}


def to_mdac(diagnosis: FailureDiagnosis, *, enabled: bool = False) -> MDACRecord | None:
    """Adapt representable hypotheses without extending MDAC or canonical behavioral cases."""
    if not enabled_flag(enabled):
        return None
    d = FailureDiagnosis.from_dict(diagnosis.to_dict())
    assessments = tuple(
        MechanismAssessment(
            mechanism=_MDAC[c.cause],
            state="suspected",
            confidence=c.confidence,
            supporting=c.evidence_refs,
            alternatives=c.alternatives,
            recommended_curriculum=(CORRECTIVE_ROUTES[c.cause],),
        )
        for c in d.candidates
        if c.cause in _MDAC
    )
    return MDACRecord(
        d.observation.failure_id,
        d.observation.incorrect_answer,
        model_id=d.observation.model_version,
        assessments=assessments,
        provenance=d.observation.evidence_refs,
    )
