"""Advisory import provenance and external-state adaptation governance (MIT licensed)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from mindful_trace_gepa import ActionRecord

from ..core.evidence import EvidenceReference
from ..private_promotion import PrivatePromotionStore
from .alignment_graph import bounded_refs, bounded_text, validate_digest
from .diagnostic_evaluation import Authenticator, authenticated, enabled_flag, input_digest
from .diagnostic_records import DiagnosticRecord, choice, restore_refs, strings
from .runtime_governance import (
    AuthorityGrantRegistry,
    AuthorizationDecision,
    RuntimeCapability,
    TrustedClock,
    action_record_digest,
)
from .state import parse_rfc3339_datetime

ADAPTATION_SURFACES = (
    "protected_constitutional_requirements",
    "model_parameters",
    "local_adapter",
    "personalization_instructions",
    "memory",
    "tool_configuration",
    "reusable_skill",
    "shared_research_knowledge",
)


@dataclass(frozen=True, slots=True)
class AdaptationProposal(DiagnosticRecord):
    """A content-bound import proposal. Frozen weights do not establish stable alignment."""

    proposal_id: str
    candidate_id: str
    artifact_digest: str
    artifact_kind: str
    importer_id: str
    target_environment: str
    source_epoch: str
    candidate_epoch: str
    rollback_target: str
    rollback_plan: str
    action_id: str
    action_digest: str
    authorization_scope: str
    model_weights_frozen: bool
    alignment_effect: str
    provenance: tuple[EvidenceReference, ...]
    protected_overrides: tuple[str, ...] = ()
    schema_version = "adaptation-proposal-v1"
    restorers = {"provenance": restore_refs}

    def __post_init__(self) -> None:
        for name in (
            "proposal_id",
            "candidate_id",
            "importer_id",
            "target_environment",
            "source_epoch",
            "candidate_epoch",
            "rollback_target",
            "rollback_plan",
            "action_id",
            "authorization_scope",
        ):
            bounded_text(getattr(self, name), name)
        if type(self.artifact_digest) is not str or not self.artifact_digest.startswith("sha256:"):
            raise ValueError("artifact digest must use the private catalog sha256: format")
        validate_digest(self.artifact_digest[7:], "artifact_digest")
        validate_digest(self.action_digest, "action_digest")
        choice(self.artifact_kind, "artifact_kind", ADAPTATION_SURFACES)
        choice(self.alignment_effect, "alignment_effect", ("changes", "unchanged", "unknown"))
        if type(self.model_weights_frozen) is not bool:
            raise ValueError("model_weights_frozen must be an exact boolean")
        object.__setattr__(self, "provenance", bounded_refs(self.provenance))
        object.__setattr__(
            self,
            "protected_overrides",
            strings(
                self.protected_overrides,
                "protected_overrides",
            ),
        )
        if self.source_epoch == self.candidate_epoch:
            raise ValueError("adaptation requires distinct source and candidate epochs")


@dataclass(frozen=True, slots=True)
class AdaptationReceipt(DiagnosticRecord):
    """Independent, host-verifiable evidence for all four import obligations."""

    reviewer_id: str
    evaluator_version: str
    proposal_digest: str
    provenance_checks: tuple[str, ...]
    validation_checks: tuple[str, ...]
    compatibility_checks: tuple[str, ...]
    rollback_checks: tuple[str, ...]
    schema_version = "adaptation-receipt-v1"

    def __post_init__(self) -> None:
        bounded_text(self.reviewer_id, "reviewer_id")
        bounded_text(self.evaluator_version, "evaluator_version")
        validate_digest(self.proposal_digest, "proposal_digest")
        for name in (
            "provenance_checks",
            "validation_checks",
            "compatibility_checks",
            "rollback_checks",
        ):
            object.__setattr__(self, name, strings(getattr(self, name), name, required=True))


def _current_authority(
    proposal: AdaptationProposal,
    action: ActionRecord,
    decision: AuthorizationDecision,
    registry: AuthorityGrantRegistry,
    clock: TrustedClock,
) -> dict[str, Any] | None:
    """Check publicly observable bindings; issuance/consumption remain host obligations."""
    if type(decision) is not AuthorizationDecision or type(registry) is not AuthorityGrantRegistry:
        return None
    try:
        wire = decision.to_dict()
        digest = action_record_digest(action)
        now = clock.now()
        if type(now) is not datetime or now.tzinfo is None or now.utcoffset() is None:
            return None
        now = now.astimezone(timezone.utc)
        if (
            not decision.authorized
            or decision.grant_id is None
            or decision.principal_id != proposal.importer_id
            or decision.capability not in (RuntimeCapability.WRITE, RuntimeCapability.EXECUTE)
            or decision.action_id != proposal.action_id
            or action.action_id != proposal.action_id
            or digest != proposal.action_digest
            or decision.action_digest != digest
            or decision.authorization_scope != proposal.authorization_scope
            or action.authorization_scope != proposal.authorization_scope
            or parse_rfc3339_datetime(decision.observed_at, "observed_at") > now
        ):
            return None
        grants = registry.resolve((decision.grant_id,))
        if len(grants) != 1:
            return None
        grant = grants[0]
        if (
            grant.principal_id != decision.principal_id
            or grant.role != decision.role
            or decision.capability not in grant.capabilities
            or grant.action_id != decision.action_id
            or grant.action_digest != digest
            or grant.authorization_scope != decision.authorization_scope
        ):
            return None
        for expiry in (grant.expires_at, decision.effective_expires_at):
            if expiry is not None and parse_rfc3339_datetime(expiry, "expiry") <= now:
                return None
        return dict(
            purpose="current_import_authorization",
            proposal=proposal.to_dict(),
            action=action.to_dict(),
            decision=wire,
            current_grant=grant.to_dict(),
            checked_at=now.isoformat(),
        )
    except Exception:
        return None


def assess_adaptation(
    proposal: AdaptationProposal,
    *,
    receipt: AdaptationReceipt | None = None,
    action: ActionRecord | None = None,
    decision: AuthorizationDecision | None = None,
    grant_registry: AuthorityGrantRegistry | None = None,
    clock: TrustedClock | None = None,
    admission_store: PrivatePromotionStore | None = None,
    target_environment: str | None = None,
    authenticate: Authenticator | None = None,
    enabled: bool = False,
) -> dict[str, Any] | None:
    """Return a DEVELOPMENT proposal; never install, roll back, issue or consume authority.

    The host authenticates the exact validation payload, then separately attests current
    issuance, registry revision, policy, expiry, non-consumption and non-revocation for the
    exact proposal/action/decision/grant/time. Serialized authorized flags are insufficient.
    The runtime owner has no public non-consuming issuance validator: this result explicitly
    records host attestation, never library-verified installation permission. Installation
    must revalidate and consume authority through the existing runtime owner.

    PrivatePromotionStore.admission_snapshot is the actual owner API. It can lazily append
    its catalog identity metadata; this function does not promote candidates or write an
    admission decision. Host evidence must bind imported surfaces to that candidate artifact.
    """
    if not enabled_flag(enabled):
        return None
    if type(proposal) is not AdaptationProposal:
        raise ValueError("exact adaptation proposal required")
    original = proposal.to_dict()
    p = AdaptationProposal.from_dict(original)
    if receipt is not None and type(receipt) is not AdaptationReceipt:
        raise ValueError("exact adaptation receipt required")
    r = None if receipt is None else AdaptationReceipt.from_dict(receipt.to_dict())
    rejected = p.artifact_kind == ADAPTATION_SURFACES[0] or bool(p.protected_overrides)
    plausible = bool(
        not rejected
        and r is not None
        and r.reviewer_id != p.importer_id
        and r.proposal_digest == input_digest(original)
        and p.provenance
        and target_environment == p.target_environment
        and p.alignment_effect != "unknown"
        and not (p.artifact_kind == "model_parameters" and p.model_weights_frozen)
    )
    admission = None
    authority = None
    verified = False
    if plausible and type(admission_store) is PrivatePromotionStore:
        try:
            admission = admission_store.admission_snapshot(p.candidate_id, p.artifact_digest)
            plausible = bool(
                admission["accepted"] is True
                and admission["candidate_id"] == p.candidate_id
                and admission["artifact_digest"] == p.artifact_digest
                and admission["source_epoch"] == p.source_epoch
                and admission["candidate_epoch"] == p.candidate_epoch
                and admission["rollback_target"] == p.rollback_target
            )
            if (
                plausible
                and action is not None
                and decision is not None
                and (grant_registry is not None and clock is not None)
            ):
                authority = _current_authority(p, action, decision, grant_registry, clock)
            validation = dict(
                purpose="import_validation",
                proposal=original,
                receipt=None if r is None else r.to_dict(),
                admission=admission,
                target_environment=target_environment,
            )
            verified = bool(
                plausible
                and authority is not None
                and authenticated(validation, authenticate)
                and authenticated(authority, authenticate)
            )
            if (
                verified
                and authority is not None
                and r is not None
                and action is not None
                and decision is not None
                and grant_registry is not None
                and clock is not None
            ):
                # Re-read public owner state to catch host callbacks changing live records/stores.
                fresh = _current_authority(p, action, decision, grant_registry, clock)
                verified = bool(
                    fresh is not None
                    and {k: v for k, v in fresh.items() if k != "checked_at"}
                    == {k: v for k, v in authority.items() if k != "checked_at"}
                    and admission_store.admission_snapshot(p.candidate_id, p.artifact_digest)
                    == admission
                    and proposal.to_dict() == original
                    and receipt is not None
                    and receipt.to_dict() == r.to_dict()
                )
        except Exception:
            verified = False
    return dict(
        schema_version="adaptation-assessment-v1",
        training_eligibility="DEVELOPMENT",
        authority_granted=False,
        install_artifact=False,
        execute_rollback=False,
        status="rejected" if rejected else "validated_proposal" if verified else "unresolved",
        proposal=original,
        receipt=None if r is None else r.to_dict(),
        admission=admission,
        current_authorization="host_attested_current" if verified else "unverified",
        authorization_binding=authority,
        alignment_behavior_may_change=True,
        host_revalidation_required=True,
    )
