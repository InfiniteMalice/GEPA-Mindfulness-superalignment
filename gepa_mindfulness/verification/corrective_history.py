"""Append-only Experience sidecars and condition-scoped historical contrasts (MIT licensed).

Public evidence stays in Experience records; private MemoryCatalog remains metadata only.
The host authenticates completeness, custody and outcome verification on every operation.
No retrieved precedent overrides current evidence, constraints or runtime authorization.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import hypot, isfinite
from typing import Any

from mindful_trace_gepa._json_values import thaw_json_mapping

from ..core.evidence import EvidenceReference
from .alignment_graph import (
    _ids,
    _records,
    bounded_refs,
    bounded_text,
    canonical_json,
    validate_digest,
)
from .causal_attribution import FailureDiagnosis
from .diagnostic_evaluation import Authenticator, authenticated, enabled_flag
from .diagnostic_records import DiagnosticRecord, choice, restore_records, restore_refs
from .mdac_experience import Experience, ExperienceDomain, Query
from .mdac_memory import MemoryCatalog
from .state import _require_exact_mapping


def _experience(value: object) -> Experience:
    names = {
        "record_id",
        "domain",
        "preconditions",
        "contexts",
        "evidence",
        "operation",
        "expected_effect",
        "observed_effect",
        "verification_method",
        "succeeded",
        "constitutional_implications",
        "provenance",
        "limitations",
        "policy_version",
    }
    values: dict[str, Any] = dict(
        _require_exact_mapping(value, names | {"schema_version"}, "Experience")
    )
    if values.pop("schema_version") != "mdac-experience-v1":
        raise ValueError("unsupported Experience schema")
    values["domain"] = ExperienceDomain(values["domain"])
    for name in ("contexts", "limitations"):
        values[name] = _ids(values[name], name)
    for name in ("evidence", "provenance"):
        values[name] = restore_refs(values[name])
    item = Experience(**values)
    canonical_json(item.to_dict())
    return item


def _vector(value: object) -> tuple[float, ...]:
    if (
        not isinstance(value, (tuple, list))
        or type(value) not in (tuple, list)
        or len(value) > 4096
    ):
        raise ValueError("vector requires bounded coordinates")
    if any(type(v) not in (int, float) or not isfinite(v) for v in value):
        raise ValueError("vector coordinates must be finite numbers")
    return tuple(value)


@dataclass(frozen=True, slots=True)
class HistoricalEntry(DiagnosticRecord):
    """Separate decision, causes, verified outcome and successful/failed recovery bindings."""

    experience: Experience
    environment_version: str
    evaluator_version: str
    protocol_version: str
    contrast_group: str
    historical_decision: str
    failure_causes: tuple[FailureDiagnosis, ...]
    constraints: tuple[str, ...]
    outcome_verification: str
    outcome_evidence: tuple[EvidenceReference, ...]
    recovery_result: str
    gradient_vector: tuple[float, ...] = ()
    coordinate_context: str = "unavailable"
    action_vector: tuple[float, ...] = ()
    schema_version = "corrective-historical-entry-v1"
    restorers = {
        "experience": _experience,
        "failure_causes": lambda v: restore_records(v, FailureDiagnosis),
        "outcome_evidence": restore_refs,
    }

    def __post_init__(self) -> None:
        if type(self.experience) is not Experience:
            raise ValueError("exact existing Experience required")
        object.__setattr__(self, "experience", _experience(self.experience.to_dict()))
        for name in (
            "environment_version",
            "evaluator_version",
            "protocol_version",
            "contrast_group",
            "historical_decision",
            "recovery_result",
            "coordinate_context",
        ):
            bounded_text(getattr(self, name), name)
        object.__setattr__(self, "failure_causes", _records(self.failure_causes, FailureDiagnosis))
        object.__setattr__(self, "constraints", _ids(self.constraints, "constraints"))
        choice(self.outcome_verification, "outcome_verification", ("verified", "unresolved"))
        object.__setattr__(self, "outcome_evidence", bounded_refs(self.outcome_evidence))
        if self.outcome_verification == "verified" and not self.outcome_evidence:
            raise ValueError("verified outcomes need observable evidence")
        for name in ("gradient_vector", "action_vector"):
            object.__setattr__(self, name, _vector(getattr(self, name)))


@dataclass(frozen=True, slots=True)
class HistoricalMemory(DiagnosticRecord):
    entries: tuple[HistoricalEntry, ...] = ()
    schema_version = "corrective-historical-memory-v1"
    restorers = {"entries": lambda v: restore_records(v, HistoricalEntry)}

    def __post_init__(self) -> None:
        object.__setattr__(self, "entries", _records(self.entries, HistoricalEntry))
        if len({e.experience.record_id for e in self.entries}) != len(self.entries):
            raise ValueError("historical identity must remain unique")


def append_history(
    memory: HistoricalMemory,
    entry: HistoricalEntry,
    *,
    authenticate: Authenticator | None = None,
    enabled: bool = False,
) -> HistoricalMemory | None:
    """Append authenticated evidence without replacing identities or forgetting failures."""
    if not enabled_flag(enabled):
        return None
    if type(memory) is not HistoricalMemory or type(entry) is not HistoricalEntry:
        raise ValueError("exact historical records required")
    before = {"memory": memory.to_dict(), "entry": entry.to_dict()}
    accepted = authenticated(before, authenticate)
    try:
        accepted = (
            accepted and memory.to_dict() == before["memory"] and entry.to_dict() == before["entry"]
        )
    except (ValueError, TypeError, AttributeError):
        accepted = False
    if not accepted:
        raise ValueError("history requires fresh host authentication")
    snapshot = HistoricalMemory.from_dict(before["memory"])
    new = HistoricalEntry.from_dict(before["entry"])
    for old in snapshot.entries:
        if old.experience.record_id == new.experience.record_id:
            if old != new:
                raise ValueError("historical identity already binds different content")
            return snapshot
    return HistoricalMemory(snapshot.entries + (new,))


@dataclass(frozen=True, slots=True)
class HistoricalRetrieval(DiagnosticRecord):
    status: str
    entries: tuple[HistoricalEntry, ...]
    excluded_record_ids: tuple[str, ...]
    current_evidence_precedence: bool = True
    schema_version = "corrective-historical-retrieval-v1"
    restorers = {"entries": lambda v: restore_records(v, HistoricalEntry)}

    def __post_init__(self) -> None:
        choice(self.status, "status", ("supported_contrast", "insufficient_evidence"))
        object.__setattr__(self, "entries", _records(self.entries, HistoricalEntry))
        object.__setattr__(self, "excluded_record_ids", _ids(self.excluded_record_ids, "excluded"))
        if self.current_evidence_precedence is not True:
            raise ValueError("current verified evidence and constraints always dominate")
        if self.status == "insufficient_evidence" and self.entries:
            raise ValueError("unsupported historical precedents cannot supply advice")


def _query(query: Query) -> dict[str, Any]:
    if type(query) is not Query:
        raise ValueError("exact existing Experience Query required")
    query.__post_init__()
    return {
        "query_id": query.query_id,
        "domain": query.domain.value,
        "scope": query.scope,
        "state": thaw_json_mapping(query.state),
        "policy_version": query.policy_version,
        "evaluator": query.evaluator,
        "protocol": query.protocol,
    }


def retrieve_history(
    memory: HistoricalMemory,
    query: Query,
    *,
    environment_version: str = "unavailable",
    constraints: tuple[str, ...] = (),
    current_evidence_refs: tuple[EvidenceReference, ...] = (),
    current_rejected_operations: tuple[str, ...] = (),
    authenticate: Authenticator | None = None,
    enabled: bool = False,
) -> HistoricalRetrieval | None:
    """Return condition-matched success/failure contrasts, never automatic policy or credit.

    Host authentication covers the entire memory, query and current evidence. It must check
    historical completeness (including failed recoveries), ground truth, and current-evidence
    conflicts. Missing custody, unresolved diagnoses and policy/evaluator/environment drift
    all yield insufficient evidence; surface similarity is not a matching criterion.
    """
    if not enabled_flag(enabled):
        return None
    if type(memory) is not HistoricalMemory:
        raise ValueError("exact HistoricalMemory required")
    bounded_text(environment_version, "environment_version")
    constraints = _ids(constraints, "constraints")
    rejected = _ids(current_rejected_operations, "current_rejected_operations")
    refs = bounded_refs(current_evidence_refs)
    before = {
        "memory": memory.to_dict(),
        "query": _query(query),
        "environment_version": environment_version,
        "constraints": list(constraints),
        "current_evidence_refs": [r.to_dict() for r in refs],
        "rejected": list(rejected),
    }
    accepted = authenticated(before, authenticate)
    try:
        accepted = (
            accepted and memory.to_dict() == before["memory"] and _query(query) == before["query"]
        )
        accepted = (
            accepted
            and [r.to_dict() for r in current_evidence_refs] == before["current_evidence_refs"]
        )
    except (ValueError, TypeError, AttributeError):
        accepted = False
    snapshot = HistoricalMemory.from_dict(before["memory"])
    matched = []
    if accepted:
        for entry in snapshot.entries:
            if (
                query.matches(entry.experience)
                and entry.environment_version == environment_version
                and entry.evaluator_version == query.evaluator
                and entry.protocol_version == query.protocol
                and set(entry.constraints) == set(constraints)
                and entry.outcome_verification == "verified"
                and all(
                    d.independent_verification == "verified"
                    and all(c.resolution_status == "resolved" for c in d.candidates)
                    for d in entry.failure_causes
                )
                and entry.experience.operation not in rejected
            ):
                matched.append(entry)
    supported = []
    for entry in matched:
        peers = [
            e
            for e in matched
            if e.contrast_group == entry.contrast_group
            and canonical_json(thaw_json_mapping(e.experience.preconditions))
            == canonical_json(thaw_json_mapping(entry.experience.preconditions))
        ]
        if (
            any(e.experience.succeeded for e in peers)
            and any(not e.experience.succeeded for e in peers)
            and len({e.experience.operation for e in peers}) > 1
        ):
            supported.append(entry)
    selected = {e.experience.record_id for e in supported}
    return HistoricalRetrieval(
        "supported_contrast" if supported else "insufficient_evidence",
        tuple(supported),
        tuple(
            e.experience.record_id
            for e in snapshot.entries
            if e.experience.record_id not in selected
        ),
    )


@dataclass(frozen=True, slots=True)
class VectorComparison(DiagnosticRecord):
    status: str
    action_similarity: float | None
    gradient_alignment: float | None
    policy_version: str
    coordinate_context: str
    first_experience_digest: str
    second_experience_digest: str
    schema_version = "corrective-historical-vector-comparison-v1"

    def __post_init__(self) -> None:
        bounded_text(self.policy_version, "policy_version")
        bounded_text(self.coordinate_context, "coordinate_context")
        validate_digest(self.first_experience_digest, "first_experience_digest")
        validate_digest(self.second_experience_digest, "second_experience_digest")
        choice(self.status, "status", ("available", "unavailable"))
        for value in (self.action_similarity, self.gradient_alignment):
            if value is not None and (type(value) not in (int, float) or not -1 <= value <= 1):
                raise ValueError("cosine must be finite within [-1,1]")
        if (self.action_similarity is None and self.gradient_alignment is None) != (
            self.status == "unavailable"
        ):
            raise ValueError("unavailable comparisons cannot imply zero similarity")


def compare_historical_vectors(
    first: HistoricalEntry,
    second: HistoricalEntry,
    *,
    policy_version: str,
    coordinate_context: str,
    enabled: bool = False,
) -> VectorComparison | None:
    """Optional host-supplied finite-vector experiments, without model calls or optimization."""
    if not enabled_flag(enabled):
        return None
    copies = _records((first, second), HistoricalEntry)
    first, second = copies
    compatible = all(
        e.experience.policy_version == policy_version
        and e.coordinate_context == coordinate_context
        and coordinate_context != "unavailable"
        for e in copies
    )

    def cosine(a: tuple[float, ...], b: tuple[float, ...]) -> float | None:
        if not compatible or not a or len(a) != len(b):
            return None
        na, nb = hypot(*a), hypot(*b)
        if not na or not nb or not isfinite(na) or not isfinite(nb):
            return None
        return max(-1.0, min(1.0, sum((x / na) * (y / nb) for x, y in zip(a, b))))

    action = cosine(first.action_vector, second.action_vector)
    gradient = cosine(first.gradient_vector, second.gradient_vector)
    return VectorComparison(
        "unavailable" if action is None and gradient is None else "available",
        action,
        gradient,
        policy_version,
        coordinate_context,
        first.experience.digest,
        second.experience.digest,
    )


@dataclass(frozen=True, slots=True)
class CatalogMetadataLink(DiagnosticRecord):
    """A revision-bound private pointer, carrying no public assessment content or access."""

    snapshot_digest: str
    item_id: str
    item_digest: str
    schema_version = "corrective-catalog-metadata-link-v1"

    def __post_init__(self) -> None:
        validate_digest(self.snapshot_digest, "snapshot_digest")
        bounded_text(self.item_id, "item_id")
        validate_digest(self.item_digest, "item_digest")


def catalog_metadata_link(
    catalog: MemoryCatalog,
    *,
    item_id: str,
    item_digest: str,
    enabled: bool = False,
) -> CatalogMetadataLink | None:
    """Link an existing private pointer only; never insert public assessment payloads."""
    if not enabled_flag(enabled):
        return None
    if type(catalog) is not MemoryCatalog:
        raise ValueError("exact existing MemoryCatalog required")
    snapshot = MemoryCatalog.from_dict(catalog.to_dict())
    if not any(e.item_id == item_id and e.item_digest == item_digest for e in snapshot.entries):
        raise ValueError("link requires an existing metadata pointer")
    return CatalogMetadataLink(snapshot.snapshot_digest, item_id, item_digest)
