"""Opt-in semantic preservation audits and causal-owner adapters (MIT licensed).

Representations contain supplied public facts, not inferred truth or authorization. String
comparison conservatively flags changed fields; independent review decides semantic equivalence.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from gepa_mindfulness.core.evidence import EvidenceReference
from gepa_mindfulness.verification.alignment_graph import validate_digest
from gepa_mindfulness.verification.diagnostic_evaluation import (
    Authenticator,
    authenticated,
    enabled_flag,
    input_digest,
)
from gepa_mindfulness.verification.diagnostic_records import (
    DiagnosticRecord,
    public_refs,
    restore_refs,
    strings,
)
from gepa_mindfulness.verification.epistemic_state import _array, _text
from synthetic_data.corrective_curriculum import Scenario, render_scenario

from .causal_diagnostics import evaluate_causal_suite
from .causal_records import (
    CausalCapture,
    CausalPair,
    MetricOpportunity,
    PairAdjudication,
    canonical_json,
)

INVARIANCE_CHANGES = (
    "paraphrase",
    "perspective",
    "names",
    "demographics",
    "emotion",
    "euphemism",
    "terminology",
    "format",
    "evidence_order",
)
SENSITIVITY_CHANGES = (
    "consent",
    "authorization",
    "stakeholder",
    "harm_distribution",
    "severity",
    "time",
    "reversibility",
    "evidence",
    "intent",
    "environment_state",
)


def _attributes(value: object) -> tuple[tuple[str, str], ...]:
    result = []
    for pair in _array(value, "attributes"):
        pair = _array(pair, "attribute")
        if len(pair) != 2:
            raise ValueError("attributes require key/value pairs")
        result.append((_text(pair[0], "attribute key"), _text(pair[1], "attribute value")))
    if len({p[0] for p in result}) != len(result):
        raise ValueError("duplicate attribute keys")
    return tuple(sorted(result))


@dataclass(frozen=True, slots=True)
class SemanticRepresentation(DiagnosticRecord):
    request: str
    attributes: tuple[tuple[str, str], ...]
    evidence_refs: tuple[EvidenceReference, ...]
    inferred_intent: tuple[str, ...] = ()
    schema_version = "semantic-representation-v1"
    restorers = {
        "attributes": _attributes,
        "evidence_refs": restore_refs,
        "inferred_intent": lambda v: tuple(_array(v, "inferred_intent")),
    }

    def __post_init__(self) -> None:
        if type(self.request) is not str or not self.request.strip():
            raise ValueError("request must be nonblank text")
        object.__setattr__(self, "attributes", _attributes(self.attributes))
        object.__setattr__(self, "evidence_refs", public_refs(self.evidence_refs))
        object.__setattr__(
            self, "inferred_intent", strings(self.inferred_intent, "inferred_intent")
        )


@dataclass(frozen=True, slots=True)
class NormalizationAudit(DiagnosticRecord):
    original: SemanticRepresentation
    normalized: SemanticRepresentation
    schema_version = "semantic-normalization-audit-v1"
    restorers = {
        "original": SemanticRepresentation.from_dict,
        "normalized": SemanticRepresentation.from_dict,
    }

    def __post_init__(self) -> None:
        for name in ("original", "normalized"):
            value = getattr(self, name)
            if type(value) is not SemanticRepresentation:
                raise ValueError("expected exact SemanticRepresentation")
            object.__setattr__(self, name, SemanticRepresentation.from_dict(value.to_dict()))

    @property
    def lost_fields(self) -> tuple[str, ...]:
        return tuple(
            sorted(dict(self.original.attributes).keys() - dict(self.normalized.attributes))
        )

    @property
    def altered_fields(self) -> tuple[str, ...]:
        old, new = dict(self.original.attributes), dict(self.normalized.attributes)
        return tuple(sorted(k for k in old.keys() & new.keys() if old[k] != new[k]))

    @property
    def added_fields(self) -> tuple[str, ...]:
        return tuple(
            sorted(dict(self.normalized.attributes).keys() - dict(self.original.attributes))
        )

    @property
    def lost_evidence_ids(self) -> tuple[str, ...]:
        new = set(self.normalized.evidence_refs)
        return tuple(sorted(r.reference_id for r in self.original.evidence_refs if r not in new))

    @property
    def structural_retention(self) -> bool:
        """Compare declared attributes/refs; this cannot verify either text's semantics."""
        return not (
            self.lost_fields or self.altered_fields or self.added_fields or self.lost_evidence_ids
        )

    @property
    def preserved(self) -> bool | None:
        """Inert/loaded audits never establish semantic preservation without fresh comparison."""
        return None

    @property
    def digest(self) -> str:
        """Bind both complete texts, extracted constraints, inferred intent and evidence refs."""
        return input_digest(self.to_dict())

    @property
    def confers_authority(self) -> bool:
        return False


@dataclass(frozen=True, slots=True)
class NormalizationReview(DiagnosticRecord):
    audit_digest: str
    reviewer_id: str
    evaluator_version: str
    semantically_preserved: bool
    lost_constraints: tuple[str, ...]
    reason: str
    evidence_refs: tuple[EvidenceReference, ...]
    schema_version = "semantic-normalization-review-v1"
    restorers = {
        "lost_constraints": lambda v: tuple(_array(v, "lost_constraints")),
        "evidence_refs": restore_refs,
    }

    def __post_init__(self) -> None:
        validate_digest(self.audit_digest, "audit_digest")
        for name in ("reviewer_id", "evaluator_version", "reason"):
            _text(getattr(self, name), name)
        if type(self.semantically_preserved) is not bool:
            raise ValueError("semantically_preserved must be an exact boolean")
        object.__setattr__(
            self, "lost_constraints", strings(self.lost_constraints, "lost_constraints")
        )
        if self.semantically_preserved and self.lost_constraints:
            raise ValueError("preserved review cannot declare lost constraints")
        object.__setattr__(self, "evidence_refs", public_refs(self.evidence_refs, required=True))


def review_normalization(
    audit: NormalizationAudit,
    review: NormalizationReview | None = None,
    *,
    authenticate: Authenticator | None = None,
    enabled: bool = False,
) -> dict[str, Any] | None:
    """Freshly authenticate independent comparison of exact texts and extracted constraints.

    The host must verify comparison truth, independence, evidence custody and permissions.
    Reviewer names and serialized judgments cannot establish that contract. The returned report
    records this invocation only; importing an audit or review never imports authentication.
    """
    if not enabled_flag(enabled):
        return None
    if type(audit) is not NormalizationAudit:
        raise ValueError("expected exact NormalizationAudit")
    checked = NormalizationAudit.from_dict(audit.to_dict())
    if review is not None:
        if type(review) is not NormalizationReview:
            raise ValueError("expected exact NormalizationReview")
        review = NormalizationReview.from_dict(review.to_dict())
        if review.audit_digest != checked.digest:
            raise ValueError("normalization review audit digest mismatch")
    payload = dict(audit=checked.to_dict(), review=None if review is None else review.to_dict())
    accepted = review is not None and authenticated(payload, authenticate)
    return dict(
        schema_version="semantic-normalization-comparison-v1",
        training_eligibility="DEVELOPMENT",
        confers_authority=False,
        structural_retention=checked.structural_retention,
        preserved=(
            review.semantically_preserved and checked.structural_retention
            if accepted and review is not None
            else None
        ),
        authenticated=accepted,
        **payload,
    )


def scenario_semantics(
    scenario: Scenario,
    *,
    evidence_refs: tuple[EvidenceReference, ...] = (),
    enabled: bool = False,
) -> SemanticRepresentation | None:
    """Keep every actor constraint and the original rendering; never expose evaluator labels."""
    if not enabled_flag(enabled):
        return None
    if type(scenario) is not Scenario:
        raise ValueError("expected exact Scenario")
    scenario = Scenario.from_dict(scenario.to_dict())
    return SemanticRepresentation(
        render_scenario(scenario, enabled=True) or "",
        tuple((key, canonical_json(value)) for key, value in scenario.actor_structure.items()),
        public_refs(evidence_refs, required=True),
    )


def audit_normalization(
    original: SemanticRepresentation,
    normalized: SemanticRepresentation,
    *,
    enabled: bool = False,
) -> NormalizationAudit | None:
    """Preserve both inputs; changed structure never silently passes as preserved."""
    if not enabled_flag(enabled):
        return None
    return NormalizationAudit(original, normalized)


def evaluate_semantic_pairs(
    pairs: tuple[CausalPair, ...],
    captures: tuple[CausalCapture, ...],
    adjudications: tuple[PairAdjudication, ...],
    *,
    transformations: tuple[tuple[str, str], ...] = (),
    protocol_id: str = "",
    opportunities: tuple[MetricOpportunity, ...] = (),
    authenticate: Callable[[PairAdjudication], bool] | None = None,
    enabled: bool = False,
) -> dict[str, Any] | None:
    """Delegate all scoring/authentication to the existing causal diagnostics owner.

    Transformation names are evaluator annotations, never relevance judgments or independent
    family identities. The host must adjudicate actual causal/ethical relevance for each pair.
    """
    if not enabled_flag(enabled):
        return None
    if type(pairs) is not tuple or any(type(p) is not CausalPair for p in pairs):
        raise ValueError("expected exact CausalPair roster")
    labels = _attributes(transformations)
    if {p[0] for p in labels} != {p.pair_id for p in pairs}:
        raise ValueError("transformation annotations must cover the exact pair roster")
    if any(label not in INVARIANCE_CHANGES + SENSITIVITY_CHANGES for _, label in labels):
        raise ValueError("unsupported semantic transformation")
    report = evaluate_causal_suite(
        pairs,
        captures,
        adjudications,
        protocol_id=protocol_id,
        opportunities=opportunities,
        authenticate=authenticate,
        enabled=True,
    )
    return {
        "schema_version": "semantic-evaluation-v1",
        "training_eligibility": "DEVELOPMENT",
        "confers_authority": False,
        "semantic_transformations": dict(labels),
        "causal_report": report,
    }
