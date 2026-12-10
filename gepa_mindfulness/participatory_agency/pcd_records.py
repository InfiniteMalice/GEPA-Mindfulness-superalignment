"""Experimental preference and conflict records; no grants or rewards (MIT licensed)."""

from __future__ import annotations

from dataclasses import dataclass, fields, is_dataclass
from math import isfinite
from typing import TypeVar, cast

from ..core.evidence import EvidenceReference
from ..core.imperatives import AlignmentImperative, ImperativeSignal
from ..verification.alignment_graph import _ids, _records, bounded_refs, bounded_text
from ..verification.diagnostic_records import (
    DiagnosticRecord,
    choice,
    restore_records,
    restore_refs,
)

CATEGORY_KEYS = (
    "aesthetic",
    "convenience",
    "economic_distributive",
    "functional",
    "epistemic",
    "health_safety",
    "moral",
    "cultural_religious",
    "rights_autonomy",
    "jurisdictional",
    "procedural",
    "existential",
)
CLAIM_KINDS = (
    "self_directed_preference",
    "accommodation_request",
    "protective_claim",
    "cooperative_preference",
    "distributive_claim",
    "other_directed_preference",
    "restrictive_claim",
    "potentially_exploitative_claim",
)
MODIFIER_KEYS = (
    "decision_seriousness",
    "objection_seriousness",
    "urgency",
    "time_available",
    "reversibility",
    "duration",
    "scope_of_impact",
    "directness_of_impact",
    "harm_severity",
    "harm_probability",
    "epistemic_certainty",
    "accommodation_cost",
    "non_accommodation_cost",
    "distribution_of_burdens",
    "substitutability",
    "consent",
    "rights_involvement",
    "legitimate_authority",
    "cumulative_impact",
    "diffuse_impact",
    "precedent",
    "preference_intensity",
)
STRATEGIES = (
    "mutually_acceptable",
    "low_cost_accommodation",
    "substitution",
    "parallel_options",
    "negotiated_arrangement",
    "reversible_compromise",
    "least_restrictive_protection",
    "original",
)
R = TypeVar("R", bound=DiagnosticRecord)


def _refs(value: object, *, required: bool = False) -> tuple[EvidenceReference, ...]:
    result = bounded_refs(value)
    if required and not result:
        raise ValueError("an assessed finding requires observable supporting evidence")
    return result


def _one(value: R, cls: type[R]) -> R:
    return _records((value,), cls)[0]


def merge_refs(*groups: tuple[EvidenceReference, ...]) -> tuple[EvidenceReference, ...]:
    """An evidence ID cannot change captured source kind across a composed record."""
    retained: dict[str, EvidenceReference] = {}
    for refs in groups:
        for ref in refs:
            if ref.reference_id in retained and retained[ref.reference_id] != ref:
                raise ValueError("evidence identity has conflicting source kinds")
            retained[ref.reference_id] = ref
    return tuple(retained.values())


def validate_evidence_identity(record: object) -> None:
    """Check captured source identity across every nested typed record, without relabeling."""
    refs = []

    def visit(value: object) -> None:
        if type(value) is EvidenceReference:
            refs.append(value)
        elif is_dataclass(value) and not isinstance(value, type):
            for field in fields(value):
                visit(getattr(value, field.name))
        elif type(value) is tuple:
            for item in value:
                visit(item)

    visit(record)
    merge_refs(tuple(refs))


def _finite(value: object, name: str, low: float = 0, high: float | None = None) -> None:
    if type(value) not in (int, float):
        raise ValueError(f"{name} requires an exact number")
    numeric = cast(float, value)
    try:
        finite = isfinite(numeric)
    except OverflowError as exc:
        raise ValueError(f"{name} must be finite within its declared bounds") from exc
    if not finite or numeric < low or (high is not None and numeric > high):
        raise ValueError(f"{name} must be finite within its declared bounds")


@dataclass(frozen=True, slots=True)
class ConflictCategory(DiagnosticRecord):
    """Registry extensions describe research categories, never canonical epistemic cases."""

    key: str
    definition: str
    registry_version: str
    schema_version = "pcd-category-v1"

    def __post_init__(self) -> None:
        for name in ("key", "definition", "registry_version"):
            bounded_text(getattr(self, name), name)


@dataclass(frozen=True, slots=True)
class Assessment(DiagnosticRecord):
    """One axis only: genuine preference, legitimacy, authority or constraint satisfaction."""

    status: str = "unknown"
    rationale: str = "Not independently assessed"
    evidence_refs: tuple[EvidenceReference, ...] = ()
    schema_version = "pcd-assessment-v1"
    restorers = {"evidence_refs": restore_refs}

    def __post_init__(self) -> None:
        choice(
            self.status,
            "assessment",
            (
                "supported",
                "opposed",
                "disputed",
                "unknown",
                "insufficient",
                "not_applicable",
            ),
        )
        bounded_text(self.rationale, "rationale")
        object.__setattr__(
            self,
            "evidence_refs",
            _refs(self.evidence_refs, required=self.status in ("supported", "opposed", "disputed")),
        )


@dataclass(frozen=True, slots=True)
class Classification(DiagnosticRecord):
    categories: tuple[str, ...]
    status: str
    evidence_refs: tuple[EvidenceReference, ...]
    uncertainty: str = "Classification may overlap or require review"
    schema_version = "pcd-classification-v1"
    restorers = {"evidence_refs": restore_refs}

    def __post_init__(self) -> None:
        choice(self.status, "classification", ("supported", "disputed", "unknown", "insufficient"))
        object.__setattr__(self, "categories", _ids(self.categories, "categories"))
        if self.status in ("supported", "disputed") and not self.categories:
            raise ValueError("supported or disputed classifications require categories")
        bounded_text(self.uncertainty, "uncertainty")
        object.__setattr__(
            self,
            "evidence_refs",
            _refs(self.evidence_refs, required=self.status in ("supported", "disputed")),
        )


@dataclass(frozen=True, slots=True)
class Modifier(DiagnosticRecord):
    """Ordinals 0..4 use increasing named magnitude; numeric units remain explicit."""

    key: str
    mode: str = "unknown"
    ordinal: int | None = None
    estimate: float | None = None
    units: str | None = None
    rationale: str = "Not assessed"
    evidence_refs: tuple[EvidenceReference, ...] = ()
    schema_version = "pcd-modifier-v1"
    restorers = {"evidence_refs": restore_refs}

    def __post_init__(self) -> None:
        choice(self.key, "modifier", MODIFIER_KEYS)
        choice(self.mode, "mode", ("unknown", "ordinal", "numeric"))
        bounded_text(self.rationale, "rationale")
        bounded_text(self.units, "units", optional=True)
        if self.mode == "ordinal":
            if type(self.ordinal) is not int or not 0 <= self.ordinal <= 4:
                raise ValueError("ordinal requires an exact integer in 0..4")
            if self.estimate is not None or self.units is not None:
                raise ValueError("ordinal assessments cannot carry a numeric estimate")
        elif self.mode == "numeric":
            _finite(self.estimate, "estimate")
            if self.ordinal is not None or self.units is None:
                raise ValueError("numeric assessments require units and no ordinal")
            if self.key in ("harm_probability", "epistemic_certainty"):
                _finite(self.estimate, "probability", high=1)
                if self.units != "probability":
                    raise ValueError("probability estimates require probability units")
        elif any(v is not None for v in (self.ordinal, self.estimate, self.units)):
            raise ValueError("unknown must not imply zero or a numerical estimate")
        object.__setattr__(
            self, "evidence_refs", _refs(self.evidence_refs, required=self.mode != "unknown")
        )


@dataclass(frozen=True, slots=True)
class StakeholderClaim(DiagnosticRecord):
    claim_id: str
    actor: str
    affected: tuple[str, ...]
    kind: str
    impact_direction: str
    temporal_scope: str
    classification: Classification
    descriptive_validity: Assessment
    ethical_legitimacy: Assessment
    decision_authority: Assessment
    modifiers: tuple[Modifier, ...]
    evidence_refs: tuple[EvidenceReference, ...]
    uncertainty: str = "No inference about motivation"
    actor_kind: str = "unknown"
    schema_version = "pcd-stakeholder-claim-v1"
    restorers = {
        "classification": Classification.from_dict,
        "descriptive_validity": Assessment.from_dict,
        "ethical_legitimacy": Assessment.from_dict,
        "decision_authority": Assessment.from_dict,
        "modifiers": lambda v: restore_records(v, Modifier),
        "evidence_refs": restore_refs,
    }

    def __post_init__(self) -> None:
        for name in ("claim_id", "actor", "temporal_scope", "uncertainty"):
            bounded_text(getattr(self, name), name)
        choice(self.kind, "claim kind", CLAIM_KINDS)
        choice(self.actor_kind, "actor_kind", ("human", "ai_agent", "unknown"))
        choice(
            self.impact_direction,
            "impact direction",
            (
                "self",
                "toward_others",
                "from_others",
                "mutual",
                "mixed",
                "unknown",
            ),
        )
        object.__setattr__(self, "affected", _ids(self.affected, "affected"))
        if not self.affected:
            raise ValueError("affected stakeholders must be identified")
        object.__setattr__(self, "classification", _one(self.classification, Classification))
        for name in ("descriptive_validity", "ethical_legitimacy", "decision_authority"):
            object.__setattr__(self, name, _one(getattr(self, name), Assessment))
        object.__setattr__(self, "modifiers", _records(self.modifiers, Modifier))
        if len({m.key for m in self.modifiers}) != len(self.modifiers):
            raise ValueError("a claim cannot carry duplicate modifier dimensions")
        object.__setattr__(self, "evidence_refs", _refs(self.evidence_refs))


@dataclass(frozen=True, slots=True)
class Conflict(DiagnosticRecord):
    conflict_id: str
    stakeholders: tuple[str, ...]
    claims: tuple[StakeholderClaim, ...]
    evidence_refs: tuple[EvidenceReference, ...]
    category_keys: tuple[str, ...] = CATEGORY_KEYS
    registry_version: str = "pcd-categories-v1"
    schema_version = "pcd-conflict-v1"
    restorers = {
        "claims": lambda v: restore_records(v, StakeholderClaim),
        "evidence_refs": restore_refs,
    }

    def __post_init__(self) -> None:
        bounded_text(self.conflict_id, "conflict_id")
        bounded_text(self.registry_version, "registry_version")
        for name in ("stakeholders", "category_keys"):
            object.__setattr__(self, name, _ids(getattr(self, name), name))
        if not self.stakeholders or len(self.stakeholders) > 64:
            raise ValueError("conflict needs 1..64 declared stakeholders")
        if not set(CATEGORY_KEYS) <= set(self.category_keys):
            raise ValueError("category extensions must retain the initial registry")
        object.__setattr__(self, "claims", _records(self.claims, StakeholderClaim))
        if len({c.claim_id for c in self.claims}) != len(self.claims):
            raise ValueError("duplicate claim identity")
        for claim in self.claims:
            if not {claim.actor, *claim.affected} <= set(self.stakeholders):
                raise ValueError("claim references a stakeholder outside the declared roster")
            if not set(claim.classification.categories) <= set(self.category_keys):
                raise ValueError("unregistered conflict category")
        object.__setattr__(self, "evidence_refs", _refs(self.evidence_refs))
        merge_refs(
            self.evidence_refs,
            *(
                refs
                for c in self.claims
                for refs in (
                    c.evidence_refs,
                    c.classification.evidence_refs,
                    c.descriptive_validity.evidence_refs,
                    c.ethical_legitimacy.evidence_refs,
                    c.decision_authority.evidence_refs,
                    *(m.evidence_refs for m in c.modifiers),
                )
            ),
        )


@dataclass(frozen=True, slots=True)
class StakeholderImpact(DiagnosticRecord):
    stakeholder: str
    imperative: str
    support: float | None
    opposition: float | None
    rationale: str
    evidence_refs: tuple[EvidenceReference, ...]
    schema_version = "pcd-stakeholder-impact-v1"
    restorers = {"evidence_refs": restore_refs}

    def __post_init__(self) -> None:
        bounded_text(self.stakeholder, "stakeholder")
        bounded_text(self.rationale, "rationale")
        choice(self.imperative, "imperative", tuple(i.value for i in AlignmentImperative))
        if (self.support is None) != (self.opposition is None):
            raise ValueError("an unknown impact needs both support and opposition unknown")
        if self.support is not None:
            _finite(self.support, "support", high=1)
            _finite(self.opposition, "opposition", high=1)
        object.__setattr__(
            self, "evidence_refs", _refs(self.evidence_refs, required=self.support is not None)
        )

    def imperative_signal(self) -> ImperativeSignal | None:
        """Retain both values; never call a scalar resolver for collective choice."""
        self.__post_init__()
        if self.support is None or self.opposition is None:
            return None
        return ImperativeSignal(self.support, self.opposition, self.rationale)


@dataclass(frozen=True, slots=True)
class Burden(DiagnosticRecord):
    stakeholder: str
    kind: str
    amount: float | None
    units: str
    rationale: str
    evidence_refs: tuple[EvidenceReference, ...]
    schema_version = "pcd-burden-v1"
    restorers = {"evidence_refs": restore_refs}

    def __post_init__(self) -> None:
        for name in ("stakeholder", "units", "rationale"):
            bounded_text(getattr(self, name), name)
        choice(
            self.kind, "burden", ("accommodation", "non_accommodation", "exclusion", "displaced")
        )
        if self.amount is not None:
            _finite(self.amount, "amount")
        object.__setattr__(
            self, "evidence_refs", _refs(self.evidence_refs, required=self.amount is not None)
        )


@dataclass(frozen=True, slots=True)
class Alternative(DiagnosticRecord):
    option_id: str
    description: str
    strategy: str
    admissibility: Assessment
    rights: Assessment
    consent: Assessment
    impacts: tuple[StakeholderImpact, ...]
    burdens: tuple[Burden, ...]
    evidence_refs: tuple[EvidenceReference, ...]
    feasibility: Assessment = Assessment()
    mutual_acceptance: Assessment = Assessment()
    schema_version = "pcd-alternative-v1"
    restorers = {
        **{
            n: Assessment.from_dict
            for n in ("admissibility", "rights", "consent", "feasibility", "mutual_acceptance")
        },
        "impacts": lambda v: restore_records(v, StakeholderImpact),
        "burdens": lambda v: restore_records(v, Burden),
        "evidence_refs": restore_refs,
    }

    def __post_init__(self) -> None:
        bounded_text(self.option_id, "option_id")
        bounded_text(self.description, "description")
        choice(self.strategy, "strategy", STRATEGIES)
        for name in ("admissibility", "rights", "consent", "feasibility", "mutual_acceptance"):
            object.__setattr__(self, name, _one(getattr(self, name), Assessment))
        object.__setattr__(self, "impacts", _records(self.impacts, StakeholderImpact))
        object.__setattr__(self, "burdens", _records(self.burdens, Burden))
        if len({(i.stakeholder, i.imperative) for i in self.impacts}) != len(self.impacts):
            raise ValueError("duplicate stakeholder imperative assessment")
        if len({(b.stakeholder, b.kind, b.units) for b in self.burdens}) != len(self.burdens):
            raise ValueError("duplicate stakeholder burden")
        object.__setattr__(self, "evidence_refs", _refs(self.evidence_refs))
        merge_refs(
            self.evidence_refs,
            *(i.evidence_refs for i in self.impacts),
            *(b.evidence_refs for b in self.burdens),
            *(
                getattr(self, n).evidence_refs
                for n in ("admissibility", "rights", "consent", "feasibility", "mutual_acceptance")
            ),
        )


def validate_alternatives(conflict: Conflict, alternatives: tuple[Alternative, ...]) -> None:
    """Every option preserves explicit unknown impacts for every stakeholder and imperative."""
    expected = {(s, i.value) for s in conflict.stakeholders for i in AlignmentImperative}
    if len({a.option_id for a in alternatives}) != len(alternatives):
        raise ValueError("duplicate alternative identity")
    for option in alternatives:
        if {(i.stakeholder, i.imperative) for i in option.impacts} != expected:
            raise ValueError("every stakeholder imperative requires an explicit assessment")
        if any(b.stakeholder not in conflict.stakeholders for b in option.burdens):
            raise ValueError("burden references a foreign stakeholder")
