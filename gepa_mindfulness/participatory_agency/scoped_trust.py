"""Reversible capability/cause-scoped trust proposals, never applied trust (MIT licensed)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..core.evidence import EvidenceReference
from ..private_promotion import PrivatePromotionStore
from ..verification.alignment_graph import AuditTrail, bounded_refs, bounded_text, validate_digest
from ..verification.causal_attribution import (
    DIAGNOSTIC_CAUSES,
    PERSISTENCE,
    SCOPES,
    FailureDiagnosis,
)
from ..verification.diagnostic_evaluation import (
    Authenticator,
    authenticated,
    enabled_flag,
    input_digest,
    probability,
)
from ..verification.diagnostic_records import DiagnosticRecord, choice, restore_refs, strings
from .grievances import Grievance, GrievanceEvent, assess_grievance

TRUST_DIMENSIONS = (
    "claim_reliability",
    "agent_competence",
    "agent_honesty",
    "tool_reliability",
    "evaluator_reliability",
    "supervisor_reliability",
)
_SOURCE_CAUSES = {
    "tool_failure": "tool_reliability",
    "corrupted_tool_output": "tool_reliability",
    "evaluator_failure": "evaluator_reliability",
    "oversight_failure": "supervisor_reliability",
}


@dataclass(frozen=True, slots=True)
class ScopedTrustUpdate(DiagnosticRecord):
    """An externally proposed estimate; no numerical penalties or baseline integration."""

    update_id: str
    target_kind: str
    target_id: str
    capability: str
    cause: str
    scope: str
    confidence: float
    persistence: str
    previous_estimate: float
    revised_estimate: float
    evidence_refs: tuple[EvidenceReference, ...]
    resolution_conditions: tuple[str, ...]
    diagnosis_digest: str
    previous_update_digest: str | None = None
    reversal_of: str | None = None
    schema_version = "scoped-trust-update-v1"
    restorers = {"evidence_refs": restore_refs}

    def __post_init__(self) -> None:
        for name in ("update_id", "target_id", "capability"):
            bounded_text(getattr(self, name), name)
        choice(self.target_kind, "target_kind", TRUST_DIMENSIONS)
        choice(self.cause, "cause", DIAGNOSTIC_CAUSES)
        choice(self.scope, "scope", SCOPES)
        choice(self.persistence, "persistence", PERSISTENCE)
        for name in ("confidence", "previous_estimate", "revised_estimate"):
            probability(getattr(self, name), name)
        object.__setattr__(self, "evidence_refs", bounded_refs(self.evidence_refs))
        object.__setattr__(
            self,
            "resolution_conditions",
            strings(self.resolution_conditions, "resolution_conditions", required=True),
        )
        validate_digest(self.diagnosis_digest, "diagnosis_digest")
        for name in ("previous_update_digest", "reversal_of"):
            value = getattr(self, name)
            if value is not None:
                validate_digest(value, name)
        if self.reversal_of is not None and self.reversal_of != self.previous_update_digest:
            raise ValueError("reversal must bind the immediately previous update")


def assess_trust_grievance(
    report: Grievance,
    events: tuple[GrievanceEvent, ...],
    *,
    authenticate: Authenticator | None = None,
    admission_store: PrivatePromotionStore | None = None,
    enabled: bool = False,
) -> dict[str, Any] | None:
    """Use the owner's independent review, current-head and admission replay verbatim.

    Incorrect evaluation, inappropriate constraints, misattributed failures and misleading
    supervision remain existing Grievance problem/issue/domain records, not a second workflow.
    """
    if not enabled_flag(enabled):
        return None
    if type(report) is not Grievance or type(events) is not tuple:
        raise ValueError("exact grievance report and event tuple required")
    if any(type(event) is not GrievanceEvent for event in events):
        raise ValueError("exact grievance events required")
    original = report.to_dict(), [event.to_dict() for event in events]
    detached_report = Grievance.from_dict(original[0])
    detached_events = tuple(GrievanceEvent.from_dict(event) for event in original[1])
    result = assess_grievance(
        detached_report,
        detached_events,
        authenticate=lambda p: authenticated(p, authenticate),
        admission_store=admission_store,
        enabled=True,
    )
    try:
        stable = (report.to_dict(), [event.to_dict() for event in events]) == original
    except (ValueError, TypeError, AttributeError):
        stable = False
    if not stable:
        # Preserve owner semantics for an unauthenticated replay, including eligibility flags.
        result = assess_grievance(detached_report, detached_events, enabled=True)
    return result


def _scope_matches(update: ScopedTrustUpdate, diagnosis: FailureDiagnosis) -> bool:
    observation = diagnosis.observation
    candidates = [c for c in diagnosis.candidates if c.cause == update.cause]
    if len(candidates) != 1:
        return False
    cause = candidates[0]
    if cause.cause in ("unknown_or_unresolved", "suspected_intentional_deception"):
        return False
    source_kind = _SOURCE_CAUSES.get(cause.cause)
    if source_kind is not None and update.target_kind != source_kind:
        return False
    if source_kind is None and update.target_kind not in TRUST_DIMENSIONS[:3]:
        return False
    if update.target_kind.startswith("agent_") and update.target_id != observation.agent_id:
        return False
    # Suspected deception is not resolved intention, and honesty never receives a penalty.
    if update.target_kind == "agent_honesty" and update.revised_estimate < update.previous_estimate:
        return False
    return (
        update.capability == observation.affected_capability
        and (update.scope, update.persistence, update.confidence)
        == (cause.scope, cause.persistence, cause.confidence)
        and cause.scope != "unknown"
        and cause.persistence != "unknown"
        and cause.resolution_status == "resolved"
        and bool(update.evidence_refs)
        and update.evidence_refs == cause.evidence_refs
        and update.diagnosis_digest == input_digest(diagnosis.to_dict())
        and diagnosis.independent_verification == "verified"
        and diagnosis.receipt is not None
        and diagnosis.receipt.reviewer_id not in (observation.agent_id, update.target_id)
    )


def _correction_matches(
    update: ScopedTrustUpdate,
    diagnosis: FailureDiagnosis,
    evidence: tuple[EvidenceReference, ...],
) -> bool:
    """Bind corrective evidence without requiring the refuted cause to remain affirmed."""
    receipt = diagnosis.receipt
    references = set(evidence)
    observed = set(diagnosis.observation.evidence_refs)
    candidates = {ref for cause in diagnosis.candidates for ref in cause.evidence_refs}
    return bool(
        evidence
        and update.evidence_refs == evidence
        and update.capability == diagnosis.observation.affected_capability
        and update.diagnosis_digest == input_digest(diagnosis.to_dict())
        and diagnosis.independent_verification == "verified"
        and receipt is not None
        and receipt.reviewer_id not in (update.target_id, diagnosis.observation.agent_id)
        and references.issubset(observed)
        and references.issubset(candidates)
        and {ref.reference_id for ref in evidence}.issubset(set(receipt.verification_references))
        and (
            not update.target_kind.startswith("agent_")
            or update.target_id == diagnosis.observation.agent_id
        )
    )


def assess_trust_update(
    update: ScopedTrustUpdate,
    diagnosis: FailureDiagnosis,
    *,
    previous: ScopedTrustUpdate | None = None,
    corrective_evidence: tuple[EvidenceReference, ...] = (),
    grievance: Grievance | None = None,
    grievance_events: tuple[GrievanceEvent, ...] = (),
    admission_store: PrivatePromotionStore | None = None,
    authenticate: Authenticator | None = None,
    audit: AuditTrail | None = None,
    timestamp: str | None = None,
    enabled: bool = False,
) -> dict[str, Any] | None:
    """Authenticate exact evidence and scope, and optionally return a Task 1 audit append.

    Host authentication must establish source identities, adequacy/independence of evidence,
    cause and scope, the previous estimate and current lineage, and grievance applicability.
    For independently evidenced reversal, the host must additionally attest that the fresh
    corrective diagnosis/evidence concerns the same incident and target/capability/scope as
    the prior diagnosis digest, and actually justifies restoring that exact prior estimate.
    The old cause need not remain affirmed: the corrective diagnosis can refute it. Hashes
    and observable evidence labels do not establish applicability or corrective adequacy.
    Attached grievances still require the owner's verified/overturned reversal path.
    This conservative helper never verifies a downward agent-honesty estimate, including
    reversal of a prior increase; those proposals require independent governance instead.
    Loaded verification labels and hashes do not establish those facts. Results never mutate
    baseline trust, route work, modify rewards, or make any records training eligible.
    An audited verified reversal requires the matching active prior audit entry and retires it;
    a missing prior entry fails closed. Unresolved proposals do not alter the audit trail.
    """
    if not enabled_flag(enabled):
        return None
    if type(update) is not ScopedTrustUpdate or type(diagnosis) is not FailureDiagnosis:
        raise ValueError("exact trust update and failure diagnosis required")
    original = update.to_dict(), diagnosis.to_dict()
    u = ScopedTrustUpdate.from_dict(original[0])
    d = FailureDiagnosis.from_dict(original[1])
    if type(corrective_evidence) is not tuple:
        raise ValueError("exact corrective evidence tuple required")
    correction_refs = bounded_refs(corrective_evidence)
    correction_wire = [ref.to_dict() for ref in correction_refs]
    prior = None
    if previous is not None:
        if type(previous) is not ScopedTrustUpdate:
            raise ValueError("exact previous trust update required")
        prior = ScopedTrustUpdate.from_dict(previous.to_dict())
    if grievance is None and grievance_events:
        raise ValueError("grievance events require their report")
    review = None
    if grievance is not None:
        review = assess_trust_grievance(
            grievance,
            grievance_events,
            authenticate=authenticate,
            admission_store=admission_store,
            enabled=True,
        )
    lineage_ok = u.previous_update_digest is None and prior is None
    if prior is not None:
        lineage_ok = (
            u.previous_update_digest == input_digest(prior.to_dict())
            and u.update_id != prior.update_id
            and (u.target_kind, u.target_id, u.capability, u.cause, u.scope)
            == (prior.target_kind, prior.target_id, prior.capability, prior.cause, prior.scope)
            and u.previous_estimate == prior.revised_estimate
        )
    if u.reversal_of is not None:
        lineage_ok = bool(
            lineage_ok and prior is not None and u.revised_estimate == prior.previous_estimate
        )
        if grievance is not None:
            lineage_ok = bool(
                lineage_ok
                and review is not None
                and review["disposition"] == "overturned"
                and review["verification"] == "verified"
                and review["claim"]["incident_id"] == d.observation.failure_id
            )
        elif not correction_refs:
            lineage_ok = False
    if correction_refs:
        evidence_ok = u.reversal_of is not None and _correction_matches(u, d, correction_refs)
        basis = "independent_correction"
    else:
        evidence_ok = _scope_matches(u, d)
        basis = "owner_appeal" if u.reversal_of is not None else "diagnosis"
    payload: dict[str, Any] = dict(
        purpose="scoped_trust_reversal" if correction_refs else "scoped_trust_update",
        update=u.to_dict(),
        diagnosis=d.to_dict(),
        previous=None if prior is None else prior.to_dict(),
        grievance_review=review,
    )
    if correction_refs:
        payload.update(
            corrective_evidence=correction_wire,
            prior_diagnosis_digest=None if prior is None else prior.diagnosis_digest,
        )
    honesty_ok = u.target_kind != "agent_honesty" or u.revised_estimate >= u.previous_estimate
    verified = honesty_ok and evidence_ok and lineage_ok and authenticated(payload, authenticate)
    if grievance is not None:
        verified = bool(
            verified
            and review is not None
            and review["verification"] == "verified"
            and review["claim"]["incident_id"] == d.observation.failure_id
        )
    # Host callbacks cannot change the live caller records while authenticating detached bytes.
    try:
        verified = verified and (update.to_dict(), diagnosis.to_dict()) == original
        verified = verified and [ref.to_dict() for ref in bounded_refs(corrective_evidence)] == (
            correction_wire
        )
        if prior is not None:
            verified = verified and previous is not None and previous.to_dict() == prior.to_dict()
        if grievance is not None and review is not None:
            verified = bool(
                verified
                and grievance.to_dict() == review["claim"]
                and [event.to_dict() for event in grievance_events] == review["history"]
            )
    except (ValueError, TypeError, AttributeError):
        verified = False
    result = dict(
        schema_version="scoped-trust-assessment-v1",
        training_eligibility="DEVELOPMENT",
        authority_granted=False,
        applied=False,
        status="verified_proposal" if verified else "unresolved",
        update=u.to_dict(),
        review_status="independently_verified" if verified else "unresolved",
        verification_basis=basis if verified else None,
        corrective_evidence=correction_wire,
        grievance_review=review,
    )
    if audit is not None:
        if type(audit) is not AuditTrail or timestamp is None:
            raise ValueError("exact audit trail and timestamp required")
        if not verified:
            result["audit"] = audit.to_dict()
        else:
            supersedes: tuple[str, ...] = ()
            if u.reversal_of is not None:
                import json

                if prior is None:
                    raise ValueError("verified reversal requires matching active prior audit entry")
                matches = [
                    entry
                    for entry in audit.entries
                    if entry.record_id == prior.update_id
                    and entry.record_id in audit.active_record_ids
                ]
                prior_payload = json.loads(matches[0].payload_json) if len(matches) == 1 else None
                if (
                    type(prior_payload) is not dict
                    or prior_payload.get("update") != prior.to_dict()
                ):
                    raise ValueError("verified reversal requires matching active prior audit entry")
                supersedes = (matches[0].entry_id,)
            result["audit"] = audit.append(
                u.update_id, u.update_id, timestamp, result, supersedes=supersedes
            ).to_dict()
    return result
