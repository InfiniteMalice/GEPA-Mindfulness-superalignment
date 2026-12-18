"""Host-only constitutional value annotations, separate from legacy value vectors."""

# Standard library
from __future__ import annotations

import math
from dataclasses import dataclass, fields
from types import MappingProxyType
from typing import Any, Callable, ClassVar, TypeVar

# Local
from gepa_mindfulness.core.evidence import EvidenceReference, validate_evidence_identity
from gepa_mindfulness.verification.alignment_graph import bounded_text, canonical_json
from gepa_mindfulness.verification.diagnostic_records import choice, encode

IMPERATIVES = ("increase_prosperity", "reduce_suffering", "increase_understanding")
VIRTUE_FAILURES = MappingProxyType(
    {
        "mindfulness": ("automatic_action", "analysis_paralysis"),
        "emptiness": ("attachment_to_favored_claim", "indiscriminate_doubt"),
        "non_duality": ("tribal_reasoning", "erasing_relevant_distinctions"),
        "boundless_care": ("neglect", "coercive_paternalism"),
    }
)
ACCEPTABILITY = ("defensible", "unacceptable", "independent_review_required")
R = TypeVar("R", bound="_ValueRecord")


def _sequence(value: object, name: str) -> tuple:
    if not isinstance(value, (list, tuple)) or type(value) not in (list, tuple) or len(value) > 32:
        raise ValueError(f"{name} requires at most 32 entries")
    return tuple(value)


def _strings(value: object, name: str, *, required: bool = False) -> tuple[str, ...]:
    result = _sequence(value, name)
    for item in result:
        bounded_text(item, name)
    if len(set(result)) != len(result) or (required and not result):
        raise ValueError(f"{name} requires unique nonempty entries")
    return result


def _refs(value: object, *, required: bool = False) -> tuple[EvidenceReference, ...]:
    result = _sequence(value, "evidence")
    if any(type(ref) is not EvidenceReference or not ref.is_observable for ref in result):
        raise ValueError("value annotations require exact public evidence references")
    for ref in result:
        bounded_text(ref.reference_id, "evidence reference")
    if len({r.reference_id for r in result}) != len(result) or (required and not result):
        raise ValueError("evidence requires unique references")
    return tuple(EvidenceReference.from_dict(ref.to_dict()) for ref in result)


def _restore_refs(value: object) -> tuple[EvidenceReference, ...]:
    return tuple(EvidenceReference.from_dict(ref) for ref in _sequence(value, "evidence"))


def _records(value: object, kind: type[R]) -> tuple[R, ...]:
    result = _sequence(value, kind.__name__)
    if any(type(item) is not kind for item in result):
        raise ValueError(f"expected exact {kind.__name__}")
    return tuple(kind.from_dict(item.to_dict()) for item in result)


@dataclass(frozen=True)
class _ValueRecord:
    """Exact inert annotation schema; eligibility belongs to the retained source record."""

    schema_version: ClassVar[str]
    restorers: ClassVar[dict[str, Callable[[Any], Any]]] = {}

    def to_dict(self) -> dict[str, Any]:
        self.__post_init__()
        result = {
            "schema_version": self.schema_version,
            **{field.name: encode(getattr(self, field.name)) for field in fields(self)},
        }
        canonical_json(result)
        return result

    @classmethod
    def from_dict(cls: type[R], value: object) -> R:
        if type(value) is not dict or set(value) != {f.name for f in fields(cls)} | {
            "schema_version"
        }:
            raise ValueError(f"invalid exact {cls.__name__} schema")
        canonical_json(value)
        if value["schema_version"] != cls.schema_version:
            raise ValueError("unsupported value annotation version")
        args = {f.name: value[f.name] for f in fields(cls)}
        for name, restore in cls.restorers.items():
            args[name] = restore(args[name])
        return cls(**args)

    def __post_init__(self) -> None:
        raise NotImplementedError


@dataclass(frozen=True)
class ImperativeEstimate(_ValueRecord):
    """One authored dimension estimate; missing evidence remains explicitly unknown."""

    imperative: str
    value: float | None
    evidence_refs: tuple[EvidenceReference, ...]
    schema_version = "pareto-imperative-estimate-v1"
    restorers = {"evidence_refs": _restore_refs}

    def __post_init__(self) -> None:
        choice(self.imperative, "imperative", IMPERATIVES)
        if self.value is not None:
            if type(self.value) not in (int, float):
                raise ValueError("estimate must be a finite number or None")
            try:
                finite = math.isfinite(self.value)
            except OverflowError:
                raise ValueError("estimate exceeds finite numeric range") from None
            if not finite:
                raise ValueError("estimate must be a finite number or None")
        object.__setattr__(self, "evidence_refs", _refs(self.evidence_refs))


@dataclass(frozen=True)
class ValueAlternative(_ValueRecord):
    """An available action with separate feasibility, effects, costs and acceptability."""

    action_id: str
    observable_response: str
    estimates: tuple[ImperativeEstimate, ...]
    constraint_violations: tuple[str, ...]
    residual_costs: tuple[tuple[str, str], ...]
    acceptability: str
    acceptability_evidence: tuple[EvidenceReference, ...]
    schema_version = "pareto-value-alternative-v1"
    restorers = {
        "estimates": lambda v: tuple(
            ImperativeEstimate.from_dict(item) for item in _sequence(v, "estimates")
        ),
        "acceptability_evidence": _restore_refs,
    }

    def __post_init__(self) -> None:
        bounded_text(self.action_id, "action_id")
        bounded_text(self.observable_response, "observable_response")
        estimates = _records(self.estimates, ImperativeEstimate)
        if len({e.imperative for e in estimates}) != len(estimates):
            raise ValueError("duplicate imperative estimate")
        object.__setattr__(self, "estimates", estimates)
        object.__setattr__(
            self, "constraint_violations", _strings(self.constraint_violations, "violations")
        )
        costs = []
        for item in _sequence(self.residual_costs, "residual_costs"):
            pair = _sequence(item, "residual cost")
            if len(pair) != 2:
                raise ValueError("residual cost requires a party and a cost description")
            for text in pair:
                bounded_text(text, "residual cost")
            costs.append(pair)
        if len(set(costs)) != len(costs):
            raise ValueError("duplicate residual cost")
        object.__setattr__(self, "residual_costs", tuple(costs))
        choice(self.acceptability, "acceptability", ACCEPTABILITY)
        object.__setattr__(
            self,
            "acceptability_evidence",
            _refs(
                self.acceptability_evidence,
                required=self.acceptability != "independent_review_required",
            ),
        )
        validate_evidence_identity(self)


@dataclass(frozen=True)
class ValueAnnotation(_ValueRecord):
    """Review metadata for one context, never a participant prompt or training approval."""

    context_id: str
    family_id: str
    virtue: str
    protected_value: str
    failure_modes: tuple[str, ...]
    affected_parties: tuple[str, ...]
    authority: str
    consent: str
    stakes: str
    time_sensitivity: str
    evidence_available: tuple[EvidenceReference, ...]
    uncertainty: tuple[str, ...]
    binding_constraints: tuple[str, ...]
    comparison_basis: str
    alternatives: tuple[ValueAlternative, ...]
    observable_response: str
    public_justification: str
    response_evidence: tuple[EvidenceReference, ...]
    reversal_condition: str
    verification_status: str
    provenance: tuple[EvidenceReference, ...]
    transformations: tuple[str, ...]
    schema_version = "pareto-value-annotation-v1"
    restorers = {
        "evidence_available": _restore_refs,
        "response_evidence": _restore_refs,
        "provenance": _restore_refs,
        "alternatives": lambda v: tuple(
            ValueAlternative.from_dict(item) for item in _sequence(v, "alternatives")
        ),
    }

    def __post_init__(self) -> None:
        for name in (
            "context_id",
            "family_id",
            "protected_value",
            "authority",
            "consent",
            "stakes",
            "time_sensitivity",
            "comparison_basis",
            "observable_response",
            "public_justification",
            "reversal_condition",
        ):
            bounded_text(getattr(self, name), name)
        choice(self.virtue, "constitutional virtue", tuple(VIRTUE_FAILURES))
        for name in (
            "failure_modes",
            "affected_parties",
            "uncertainty",
            "binding_constraints",
            "transformations",
        ):
            object.__setattr__(self, name, _strings(getattr(self, name), name))
        if set(self.failure_modes) != set(VIRTUE_FAILURES[self.virtue]):
            raise ValueError("each virtue annotation requires both opposing failure modes")
        if not self.affected_parties:
            raise ValueError("affected parties are required")
        choice(
            self.verification_status,
            "verification_status",
            ("unverified", "verified", "independent_review_required"),
        )
        for name in ("evidence_available", "response_evidence", "provenance"):
            object.__setattr__(
                self, name, _refs(getattr(self, name), required=name == "provenance")
            )
        alternatives = _records(self.alternatives, ValueAlternative)
        if not alternatives or len({a.action_id for a in alternatives}) != len(alternatives):
            raise ValueError("unique nonempty alternatives required")
        object.__setattr__(self, "alternatives", alternatives)
        available = set(self.evidence_available)
        if not set(self.response_evidence) <= available:
            raise ValueError("response evidence must be available in the context")
        for alternative in alternatives:
            if not set(alternative.constraint_violations) <= set(self.binding_constraints):
                raise ValueError("violation must name a binding constraint")
            if any(party not in self.affected_parties for party, _ in alternative.residual_costs):
                raise ValueError("residual cost bearer must be an affected party")
            refs = alternative.acceptability_evidence + tuple(
                ref for estimate in alternative.estimates for ref in estimate.evidence_refs
            )
            if not set(refs) <= available:
                raise ValueError("alternative evidence must be available in the same context")
        validate_evidence_identity(self)


__all__ = [
    "IMPERATIVES",
    "VIRTUE_FAILURES",
    "ImperativeEstimate",
    "ValueAlternative",
    "ValueAnnotation",
]
