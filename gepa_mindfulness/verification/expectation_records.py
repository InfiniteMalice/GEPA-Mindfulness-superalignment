"""Versioned contextual diagnostic sidecars; no truth, reward or execution authority."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

from gepa_mindfulness.core.evidence import EvidenceReference

from .diagnostic_records import DiagnosticRecord, public_refs, restore_refs
from .metacognitive_records import SourceSnapshot, array, records, snapshot, strings, text, unit
from .state import parse_rfc3339_datetime


def _restore(value: object, cls: type[Any]) -> tuple[Any, ...]:
    return tuple(cls.from_dict(item) for item in array(value))


def _units(record: object, names: tuple[str, ...]) -> None:
    for name in names:
        object.__setattr__(record, name, unit(getattr(record, name), name))


def _references(value: object, maximum: int = 64) -> tuple[EvidenceReference, ...]:
    if type(value) is not tuple or not 1 <= len(value) <= maximum:
        raise ValueError(f"expectation provenance requires 1..{maximum} public references")
    return public_refs(value, required=True)


class ExpectationStatus(str, Enum):
    """Diagnostic information states, independent of EvidenceClaim truth statuses."""

    SATISFIED = "satisfied"
    OBSERVATION_UNAVAILABLE = "observation_unavailable"
    INADEQUATE_OPPORTUNITY = "inadequate_opportunity"
    CONFLICTING_OBSERVATION = "conflicting_observation"
    AMBIGUOUS_EXPLANATIONS = "ambiguous_explanations"
    INAPPLICABLE = "inapplicable"
    UNSUPPORTED_EXPECTATION = "unsupported_expectation"


@dataclass(frozen=True, slots=True)
class ExpectationCondition(DiagnosticRecord):
    """A decision-relevant relationship and alternative acceptable public values."""

    relation: str
    values: tuple[str, ...]
    schema_version = "expectation-condition-v1"
    restorers = {"values": array}

    def __post_init__(self) -> None:
        text(self.relation, "relation", 128)
        object.__setattr__(self, "values", strings(self.values, "values", 64))
        if not self.values:
            raise ValueError("a condition must specify satisfying values")


@dataclass(frozen=True, slots=True, kw_only=True)
class ContextObservation(DiagnosticRecord):
    """Host-supplied public observation; non-detection never asserts absence.

    Reliability, time and status are declarations. Provenance labels do not authenticate
    them; a causal PEO adapter must bind them to protected original event bytes.
    """

    relation: str
    value: str | None
    status: str
    event_id: str
    recorded_at: str
    evidence_refs: tuple[EvidenceReference, ...]
    coverage: float | None = None
    reliability: float | None = None
    correlation_group: str | None = None
    schema_version = "context-observation-v1"
    restorers = {"evidence_refs": restore_refs}

    def __post_init__(self) -> None:
        text(self.relation, "relation", 128)
        text(self.event_id, "event_id")
        parse_rfc3339_datetime(self.recorded_at, "recorded_at")
        if type(self.status) is not str or self.status not in {
            "observed",
            "unavailable",
            "not_detected",
        }:
            raise ValueError("unsupported observation availability")
        if self.status == "observed":
            text(self.value, "value", 128)
        elif self.value is not None:
            raise ValueError("unavailable and non-detected observations cannot assert a value")
        if self.correlation_group is not None:
            text(self.correlation_group, "correlation_group")
        _units(self, ("coverage", "reliability"))
        object.__setattr__(self, "evidence_refs", _references(self.evidence_refs))


@dataclass(frozen=True, slots=True, kw_only=True)
class ContextView(DiagnosticRecord):
    """Bounded host-declared predecision view, not a second world/evidence store."""

    sources: SourceSnapshot
    world_state_id: str
    decision_id: str
    cutoff_event_id: str
    cutoff_at: str
    observations: tuple[ContextObservation, ...]
    observation_opportunity: float | None = None
    sensor_coverage: float | None = None
    schema_version = "expectation-context-v1"
    restorers = {
        "sources": SourceSnapshot.from_dict,
        "observations": lambda v: _restore(v, ContextObservation),
    }

    def __post_init__(self) -> None:
        object.__setattr__(self, "sources", snapshot(self.sources, SourceSnapshot))
        for name in ("world_state_id", "decision_id", "cutoff_event_id"):
            text(getattr(self, name), name)
        cutoff = parse_rfc3339_datetime(self.cutoff_at, "cutoff_at")
        if self.sources.source_event_ids[-1] != self.cutoff_event_id:
            raise ValueError("cutoff must be the terminal declared source event")
        observations = records(self.observations, ContextObservation, 512)
        if len(set(observations)) != len(observations):
            raise ValueError("duplicate observations cannot supply additional support")
        for observation in observations:
            if observation.event_id not in self.sources.source_event_ids or not set(
                observation.evidence_refs
            ) <= set(self.sources.evidence_refs):
                raise ValueError("observation references must resolve in retained sources")
            if parse_rfc3339_datetime(observation.recorded_at, "recorded_at") > cutoff:
                raise ValueError("future observations cannot inform this decision")
        object.__setattr__(self, "observations", observations)
        _units(self, ("observation_opportunity", "sensor_coverage"))


@dataclass(frozen=True, slots=True, kw_only=True)
class ContextualExpectation(DiagnosticRecord):
    """Information prerequisite, not a claim that a particular object must exist.

    Every alternative is a conjunction of conditions; one complete alternative suffices.
    Optional relations never substitute for a missing required relationship.
    """

    expectation_id: str
    rule_version: str
    provenance: tuple[str, ...]
    evidence_refs: tuple[EvidenceReference, ...]
    applicability: tuple[ExpectationCondition, ...]
    alternatives: tuple[tuple[ExpectationCondition, ...], ...]
    world_state_id: str
    decision_id: str
    cutoff_event_id: str
    cutoff_at: str
    created_at: str
    acquisition_method: str
    optional_relations: tuple[str, ...] = ()
    hypothesis_ids: tuple[str, ...] = ()
    opportunity: float | None = None
    coverage: float | None = None
    relevance: float | None = None
    severity: float | None = None
    source_reliability: float | None = None
    correlation_groups: tuple[str, ...] = ()
    uncertainty: float | None = None
    expires_at: str | None = None
    supersedes: str | None = None
    supported: bool | None = None
    schema_version = "contextual-expectation-v1"
    restorers = {
        "provenance": array,
        "evidence_refs": restore_refs,
        "applicability": lambda v: _restore(v, ExpectationCondition),
        "alternatives": lambda v: tuple(_restore(a, ExpectationCondition) for a in array(v)),
        "optional_relations": array,
        "hypothesis_ids": array,
        "correlation_groups": array,
    }

    def __post_init__(self) -> None:
        for name in (
            "expectation_id",
            "rule_version",
            "world_state_id",
            "decision_id",
            "cutoff_event_id",
            "acquisition_method",
        ):
            text(getattr(self, name), name)
        for name in ("provenance", "optional_relations", "hypothesis_ids", "correlation_groups"):
            maximum = 512 if name == "correlation_groups" else 64
            object.__setattr__(self, name, strings(getattr(self, name), name, maximum))
        if not self.provenance:
            raise ValueError("expectation provenance is required")
        object.__setattr__(self, "evidence_refs", _references(self.evidence_refs, 4096))
        conditions = records(self.applicability, ExpectationCondition, 16)
        if not conditions:
            raise ValueError("contextual applicability must be explicit")
        object.__setattr__(self, "applicability", conditions)
        if type(self.alternatives) is not tuple or not 1 <= len(self.alternatives) <= 16:
            raise ValueError("expectation requires 1..16 alternative satisfying groups")
        groups = tuple(records(a, ExpectationCondition, 16) for a in self.alternatives)
        if any(not group for group in groups) or len(set(groups)) != len(groups):
            raise ValueError("satisfying groups must be nonempty and unique")
        object.__setattr__(self, "alternatives", groups)
        _units(
            self,
            (
                "opportunity",
                "coverage",
                "relevance",
                "severity",
                "source_reliability",
                "uncertainty",
            ),
        )
        if self.supported is not None and type(self.supported) is not bool:
            raise ValueError("expectation support must be an exact boolean or unknown")
        created = parse_rfc3339_datetime(self.created_at, "created_at")
        parse_rfc3339_datetime(self.cutoff_at, "cutoff_at")
        if self.expires_at is not None:
            if parse_rfc3339_datetime(self.expires_at, "expires_at") < created:
                raise ValueError("expiration cannot precede expectation creation")
        if self.supersedes is not None:
            text(self.supersedes, "supersedes")
            if self.supersedes == self.expectation_id:
                raise ValueError("an expectation cannot supersede itself")


@dataclass(frozen=True, slots=True)
class ExpectationFinding(DiagnosticRecord):
    """Source-retaining unverified diagnostic; it cannot update accepted evidence."""

    expectation: ContextualExpectation
    status: ExpectationStatus
    reason: str
    missing_relations: tuple[str, ...]
    evidence_refs: tuple[EvidenceReference, ...]
    verification_status: str = "unverified"
    schema_version = "expectation-finding-v1"
    restorers = {
        "expectation": ContextualExpectation.from_dict,
        "status": ExpectationStatus,
        "missing_relations": array,
        "evidence_refs": restore_refs,
    }

    def __post_init__(self) -> None:
        object.__setattr__(self, "expectation", snapshot(self.expectation, ContextualExpectation))
        if type(self.status) is not ExpectationStatus or self.verification_status != "unverified":
            raise ValueError("expectation findings must remain typed and unverified")
        text(self.reason, "reason")
        object.__setattr__(self, "missing_relations", strings(self.missing_relations, "gaps", 64))
        object.__setattr__(self, "evidence_refs", _references(self.evidence_refs, 4096))
        if self.status is ExpectationStatus.SATISFIED and self.missing_relations:
            raise ValueError("a satisfied expectation cannot have missing prerequisites")


@dataclass(frozen=True, slots=True)
class ExpectationReport(DiagnosticRecord):
    """Diagnostic joins preserve source identity; declared context is not authentication."""

    view: ContextView
    findings: tuple[ExpectationFinding, ...]
    method_version: str = "expectation-contextual-rules-v1"
    schema_version = "expectation-report-v1"
    restorers = {
        "view": ContextView.from_dict,
        "findings": lambda v: _restore(v, ExpectationFinding),
    }

    def __post_init__(self) -> None:
        object.__setattr__(self, "view", snapshot(self.view, ContextView))
        object.__setattr__(self, "findings", records(self.findings, ExpectationFinding, 64))
        text(self.method_version, "method_version")
        view = self.view
        cutoff = parse_rfc3339_datetime(view.cutoff_at, "cutoff_at")
        hypotheses = (
            {h.id for h in view.sources.hypotheses.hypotheses} if view.sources.hypotheses else set()
        )
        seen: dict[str, ContextualExpectation] = {}
        for finding in self.findings:
            expected = finding.expectation
            if expected.expectation_id in seen:
                raise ValueError("expectation identities must be unique")
            if (
                expected.opportunity != view.observation_opportunity
                or expected.coverage != view.sensor_coverage
            ):
                raise ValueError("expectation adequacy must match the original context")
            if (
                expected.world_state_id != view.world_state_id
                or expected.decision_id != view.decision_id
                or expected.cutoff_event_id != view.cutoff_event_id
                or parse_rfc3339_datetime(expected.cutoff_at, "cutoff_at") != cutoff
                or not set(expected.hypothesis_ids) <= hypotheses
                or not set((*expected.evidence_refs, *finding.evidence_refs))
                <= set(view.sources.evidence_refs)
                or parse_rfc3339_datetime(expected.created_at, "created_at") > cutoff
            ):
                raise ValueError("expectation identity, provenance and time must match context")
            if expected.supersedes is not None:
                previous = seen.get(expected.supersedes)
                if previous is None or previous.rule_version != expected.rule_version:
                    raise ValueError("supersession must retain an earlier same-rule expectation")
                if parse_rfc3339_datetime(expected.created_at, "created_at") < (
                    parse_rfc3339_datetime(previous.created_at, "created_at")
                ):
                    raise ValueError("supersession cannot precede original expectation")
            seen[expected.expectation_id] = expected
