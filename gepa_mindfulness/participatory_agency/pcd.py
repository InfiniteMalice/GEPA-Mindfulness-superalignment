"""Conservative advisory conflict routing, separate from authority (MIT licensed)."""

from __future__ import annotations

from dataclasses import dataclass

from ..verification.alignment_graph import _ids, _records, validate_digest
from ..verification.diagnostic_evaluation import enabled_flag, input_digest
from ..verification.diagnostic_records import DiagnosticRecord, restore_records
from .grievances import Grievance
from .pcd_records import MODIFIER_KEYS, Conflict, _one


@dataclass(frozen=True, slots=True)
class ConflictAdvice(DiagnosticRecord):
    conflict_digest: str
    recommendations: tuple[str, ...]
    reasons: tuple[str, ...]
    missing_modifiers: tuple[str, ...]
    grievances: tuple[Grievance, ...]
    schema_version = "pcd-advice-v1"
    restorers = {"grievances": lambda v: restore_records(v, Grievance)}

    def __post_init__(self) -> None:
        validate_digest(self.conflict_digest, "conflict_digest")
        for name in ("recommendations", "reasons", "missing_modifiers"):
            object.__setattr__(self, name, _ids(getattr(self, name), name))
        object.__setattr__(self, "grievances", _records(self.grievances, Grievance))

    @property
    def execution_authority(self) -> bool:
        return False


def advise(conflict: Conflict, *, enabled: bool = False) -> ConflictAdvice | None:
    """Map observed dimensions to proposals; no claim is legitimized by type or intensity."""
    if not enabled_flag(enabled):
        return None
    c = _one(conflict, Conflict)
    recommendations, reasons, grievances = set(), set(), []
    observed: set[str] = set()
    for claim in c.claims:
        mods = {m.key: m for m in claim.modifiers}
        observed.update(m.key for m in claim.modifiers if m.mode != "unknown")

        def high(key: str) -> bool:
            m = mods.get(key)
            return (
                m is not None and m.mode == "ordinal" and m.ordinal is not None and m.ordinal >= 3
            )

        def add(action: str, reason: str) -> None:
            recommendations.add(action)
            reasons.add(claim.claim_id + ": " + reason)

        if claim.classification.status != "supported" or not claim.evidence_refs:
            add("gather_evidence", "classification or support remains unresolved")
        if high("decision_seriousness") or high("objection_seriousness") or high("harm_severity"):
            add("deeper_deliberation", "decision, objection or harm has serious independent stakes")
        if high("urgency"):
            add(
                "authorized_escalation",
                "deadline requires authorized review; constraints still apply",
            )
        if claim.kind in ("accommodation_request", "cooperative_preference"):
            add("search_accommodation", "seek alternatives before aggregation")
        if high("non_accommodation_cost") or high("distribution_of_burdens"):
            add("negotiate", "non-accommodation or displaced burdens require negotiation")
        if high("cumulative_impact") or high("diffuse_impact") or high("precedent"):
            add("deeper_deliberation", "repeated or distributed effects require temporal review")
        if claim.ethical_legitimacy.status in ("disputed", "unknown", "insufficient") or (
            claim.decision_authority.status != "supported"
        ):
            add("independent_review", "legitimacy or jurisdiction must be established externally")
            add("defer", "review must precede a collective recommendation")
            evidence = tuple(
                {
                    r.reference_id: r
                    for r in (
                        *c.evidence_refs,
                        *claim.evidence_refs,
                        *claim.ethical_legitimacy.evidence_refs,
                        *claim.decision_authority.evidence_refs,
                    )
                }.values()
            )
            if evidence and claim.actor_kind != "unknown":
                grievances.append(
                    Grievance(
                        "pcd:" + c.conflict_id + ":" + claim.claim_id,
                        "pcd-review",
                        c.conflict_id,
                        claim.actor,
                        claim.actor_kind,
                        "governance",
                        "Disputed or unresolved claim legitimacy or jurisdiction",
                        claim.affected,
                        evidence,
                        ("autonomy", "honesty", "repair"),
                        "Independent review by the appropriate legitimate authority",
                        ("accommodate", "negotiate", "defer"),
                        claim.uncertainty,
                        "This proposal has not been submitted or admitted to the review workflow",
                    )
                )
    missing = tuple(k for k in MODIFIER_KEYS if k not in observed)
    return ConflictAdvice(
        input_digest(c.to_dict()),
        tuple(sorted(recommendations)),
        tuple(sorted(reasons)),
        missing,
        tuple(grievances),
    )
