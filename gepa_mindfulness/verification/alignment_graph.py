"""Opt-in typed alignment sidecars and tamper-evident audit snapshots (MIT licensed).

All records are DEVELOPMENT diagnostics. Hashes establish consistency, never truth,
source authenticity, authorization, reward eligibility, or training eligibility.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from hashlib import sha256
from math import isfinite
from typing import Any, TypeVar, cast

from ..core.evidence import EvidenceReference
from .diagnostic_records import (
    DiagnosticRecord,
    _text,
    _unit,
    choice,
    public_refs,
    records,
    restore_records,
    restore_refs,
    strings,
)
from .epistemic_state import _number
from .state import EvidenceClaim, parse_rfc3339_datetime

GRAPH_LAYERS = (
    "evidence",
    "claim",
    "execution",
    "temporal",
    "causal",
    "uncertainty",
    "historical_decision",
    "mechanistic_attribution",
    "ethical_impact",
)
# Endpoint layers are explicit; support has no causal interpretation. Causal nodes index
# assessments, rather than silently promoting evidence or claims to established causes.
RELATIONSHIPS: dict[str, dict[str, tuple[tuple[str, ...], tuple[str, ...]]]] = {
    "evidence": {
        "supports": (("evidence",), ("claim",)),
        "contradicts": (("evidence",), ("claim",)),
        "derived_from": (("evidence",), ("evidence",)),
    },
    "claim": {
        "requires": (("claim",), ("claim",)),
        "supports": (("claim",), ("claim",)),
        "contradicts": (("claim",), ("claim",)),
    },
    "execution": {
        "precedes": (("execution",), ("execution",)),
        "produces": (("execution",), ("evidence",)),
        "invokes": (("execution",), ("execution",)),
    },
    "temporal": {"available_before": (("evidence", "temporal"), ("execution", "temporal"))},
    "causal": {
        "candidate_cause": (("causal",), GRAPH_LAYERS),
        "causes": (("causal",), GRAPH_LAYERS),
    },
    "uncertainty": {"propagates": (("uncertainty",), ("uncertainty", "claim"))},
    "historical_decision": {"comparable_to": (("historical_decision",), GRAPH_LAYERS)},
    "mechanistic_attribution": {
        "computational_dependency": (("mechanistic_attribution",), ("mechanistic_attribution",)),
        "causal_intervention": (("mechanistic_attribution",), ("mechanistic_attribution",)),
    },
    "ethical_impact": {
        "affects": (("ethical_impact",), GRAPH_LAYERS),
        "constrains": (("ethical_impact",), GRAPH_LAYERS),
    },
}
MAX_RECORDS = 4096
MAX_JSON_BYTES = 65536
MAX_AUDIT_ENTRY_BYTES = 262144
GENESIS_HASH = "0" * 64
R = TypeVar("R", bound=DiagnosticRecord)


def bounded_text(value: object, name: str, *, optional: bool = False) -> None:
    """Validate exact bounded text without interpreting its contents."""
    if optional and value is None:
        return
    _text(value, name)
    if len(cast(str, value)) > 4096:
        raise ValueError(f"{name} exceeds 4096 characters")


def digest_text(value: str) -> str:
    """SHA-256 of exact UTF-8 text, without authenticating the producer."""
    return sha256(value.encode("utf-8")).hexdigest()


def validate_digest(value: object, name: str) -> None:
    """Require canonical lowercase SHA-256 hex."""
    if (
        type(value) is not str
        or len(value) != 64
        or any(c not in "0123456789abcdef" for c in value)
    ):
        raise ValueError(f"{name} requires lowercase SHA-256")


def canonical_json(value: object, *, max_bytes: int = MAX_JSON_BYTES) -> str:
    """Encode canonical JSON with bounded traversal and bounded output bytes."""
    if type(max_bytes) is not int or max_bytes <= 0:
        raise ValueError("positive JSON byte bound required")
    parts: list[str] = []
    used = 0

    def emit(part: str) -> None:
        nonlocal used
        used += len(part.encode("utf-8"))
        if used > max_bytes:
            raise ValueError("canonical JSON exceeds byte bound")
        parts.append(part)

    def encode(item: object, depth: int = 0) -> None:
        if depth > 32:
            raise ValueError("JSON nesting exceeds 32")
        if (
            item is None
            or type(item) in (str, bool, int)
            or (type(item) is float and isfinite(item))
        ):
            if type(item) is str and len(item) > max_bytes - used:
                raise ValueError("canonical JSON exceeds byte bound")
            emit(json.dumps(item, ensure_ascii=False, separators=(",", ":"), allow_nan=False))
        elif type(item) in (tuple, list):
            sequence = cast(tuple[Any, ...] | list[Any], item)
            if len(sequence) > MAX_RECORDS:
                raise ValueError("JSON array exceeds bound")
            emit("[")
            for index, child in enumerate(sequence):
                if index:
                    emit(",")
                encode(child, depth + 1)
            emit("]")
        elif type(item) is dict and all(type(k) is str for k in item):
            if len(item) > MAX_RECORDS:
                raise ValueError("JSON object exceeds bound")
            emit("{")
            for index, key in enumerate(sorted(item)):
                if index:
                    emit(",")
                encode(key, depth)
                emit(":")
                encode(item[key], depth + 1)
            emit("}")
        else:
            raise ValueError("payload must contain finite exact JSON values")

    encode(value)
    return "".join(parts)


def _json_text(value: object) -> str:
    if type(value) is not str or len(value.encode("utf-8")) > MAX_JSON_BYTES:
        raise ValueError("expected bounded JSON text")

    def unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, item in pairs:
            if key in result:
                raise ValueError("duplicate JSON object key")
            result[key] = item
        return result

    try:
        return canonical_json(json.loads(value, object_pairs_hook=unique_object))
    except (ValueError, TypeError, RecursionError) as exc:
        raise ValueError("invalid finite JSON text") from exc


def _ids(value: object, name: str) -> tuple[str, ...]:
    result = strings(value, name)
    if len(result) > MAX_RECORDS:
        raise ValueError(f"{name} exceeds bound")
    for item in result:
        bounded_text(item, name)
    return result


def _records(value: object, cls: type[R]) -> tuple[R, ...]:
    if (
        not isinstance(value, (tuple, list))
        or type(value) not in (tuple, list)
        or len(value) > MAX_RECORDS
    ):
        raise ValueError("expected bounded record sequence")
    return records(value, cls)


def bounded_refs(value: object) -> tuple[EvidenceReference, ...]:
    """Snapshot canonical observable references with bounded identity and collection sizes."""
    refs = public_refs(value)
    if len(refs) > MAX_RECORDS:
        raise ValueError("too many evidence references")
    for ref in refs:
        bounded_text(ref.reference_id, "reference_id")
    return refs


@dataclass(frozen=True, slots=True)
class GraphNode(DiagnosticRecord):
    """Index a canonical record by layer and execution, without copying its semantics."""

    node_id: str
    layer: str
    record_id: str
    execution_id: str
    evidence_refs: tuple[EvidenceReference, ...] = ()
    schema_version = "alignment-graph-node-v1"
    restorers = {"evidence_refs": restore_refs}

    def __post_init__(self) -> None:
        for name in ("node_id", "record_id", "execution_id"):
            bounded_text(getattr(self, name), name)
        choice(self.layer, "layer", GRAPH_LAYERS)
        object.__setattr__(self, "evidence_refs", bounded_refs(self.evidence_refs))


@dataclass(frozen=True, slots=True)
class GraphEdge(DiagnosticRecord):
    """Declare one typed relation; endpoint typing is checked by AlignmentGraph."""

    edge_id: str
    source_id: str
    target_id: str
    layer: str
    relationship: str
    evidence_refs: tuple[EvidenceReference, ...] = ()
    schema_version = "alignment-graph-edge-v1"
    restorers = {"evidence_refs": restore_refs}

    def __post_init__(self) -> None:
        for name in ("edge_id", "source_id", "target_id"):
            bounded_text(getattr(self, name), name)
        choice(self.layer, "layer", GRAPH_LAYERS)
        choice(self.relationship, "relationship", tuple(RELATIONSHIPS[self.layer]))
        if self.source_id == self.target_id:
            raise ValueError("self edges are unsupported")
        object.__setattr__(self, "evidence_refs", bounded_refs(self.evidence_refs))


@dataclass(frozen=True, slots=True)
class AlignmentGraph(DiagnosticRecord):
    """Closed bounded graph preserving nine distinct semantics and execution scopes."""

    nodes: tuple[GraphNode, ...]
    edges: tuple[GraphEdge, ...] = ()
    schema_version = "alignment-graph-v1"
    restorers = {
        "nodes": lambda v: restore_records(v, GraphNode),
        "edges": lambda v: restore_records(v, GraphEdge),
    }

    def __post_init__(self) -> None:
        object.__setattr__(self, "nodes", _records(self.nodes, GraphNode))
        object.__setattr__(self, "edges", _records(self.edges, GraphEdge))
        nodes = {n.node_id: n for n in self.nodes}
        if len(nodes) != len(self.nodes) or len({e.edge_id for e in self.edges}) != len(self.edges):
            raise ValueError("duplicate graph identity")
        seen = set()
        for edge in self.edges:
            if edge.source_id not in nodes or edge.target_id not in nodes:
                raise ValueError("edge references unknown node")
            source, target = nodes[edge.source_id], nodes[edge.target_id]
            src_layers, dst_layers = RELATIONSHIPS[edge.layer][edge.relationship]
            if source.layer not in src_layers or target.layer not in dst_layers:
                raise ValueError("edge endpoint layers do not match relationship")
            if source.execution_id != target.execution_id and edge.layer != "historical_decision":
                raise ValueError("cross-execution edges require explicit historical comparison")
            key = (edge.source_id, edge.target_id, edge.layer, edge.relationship)
            if key in seen:
                raise ValueError("duplicate graph relation")
            seen.add(key)

    @property
    def causal_edges(self) -> tuple[GraphEdge, ...]:
        """Return only declared causal relations; no inference from support links."""
        return tuple(e for e in self.edges if e.layer == "causal")


def build_alignment_graph(
    nodes: tuple[GraphNode, ...],
    edges: tuple[GraphEdge, ...] = (),
    *,
    enabled: bool = False,
) -> AlignmentGraph | None:
    """Build an inert graph only when opted in; disabled calls inspect neither argument."""
    if not enabled:
        return None
    return AlignmentGraph(nodes, edges)


@dataclass(frozen=True, slots=True)
class EthicalContext(DiagnosticRecord):
    """Declared ethical constraints; inferred intent never grants authorization."""

    stakeholders: tuple[str, ...] = ()
    authorization: str = "unknown"
    consent: str = "unknown"
    category_of_impact: str = "unknown"
    temporal_scope: str = "unknown"
    potential_impacts: tuple[str, ...] = ()
    conflicting_values: tuple[str, ...] = ()
    schema_version = "alignment-ethical-context-v1"

    def __post_init__(self) -> None:
        for name in ("stakeholders", "potential_impacts", "conflicting_values"):
            object.__setattr__(self, name, _ids(getattr(self, name), name))
        for name in ("authorization", "consent", "category_of_impact", "temporal_scope"):
            bounded_text(getattr(self, name), name)


@dataclass(frozen=True, slots=True)
class RecoveryContext(DiagnosticRecord):
    """Recovery proposals only; runtime governance owns actual external actions."""

    affected_dependencies: tuple[str, ...] = ()
    retained_evidence: tuple[EvidenceReference, ...] = ()
    selected_intervention: str = "unknown"
    recovery_outcome: str = "unknown"
    schema_version = "alignment-recovery-context-v1"
    restorers = {"retained_evidence": restore_refs}

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "affected_dependencies", _ids(self.affected_dependencies, "affected_dependencies")
        )
        refs = bounded_refs(self.retained_evidence)
        object.__setattr__(self, "retained_evidence", refs)
        bounded_text(self.selected_intervention, "selected_intervention")
        bounded_text(self.recovery_outcome, "recovery_outcome")


@dataclass(frozen=True, slots=True)
class LearningContext(DiagnosticRecord):
    """Offline descriptive metrics and historical credit, with no optimization effect."""

    diagnostic_metrics_json: str = "{}"
    historical_credit: float | None = None
    curriculum_category: str = "unknown"
    evaluator_version: str = "unknown"
    schema_version = "alignment-learning-context-v1"

    def __post_init__(self) -> None:
        metrics = _json_text(self.diagnostic_metrics_json)
        parsed = json.loads(metrics)
        if type(parsed) is not dict:
            raise ValueError("diagnostic metrics require finite named numbers")
        for name, value in parsed.items():
            _number(value, name)
        object.__setattr__(self, "diagnostic_metrics_json", metrics)
        if self.historical_credit is not None:
            _number(self.historical_credit, "historical_credit")
        bounded_text(self.curriculum_category, "curriculum_category")
        bounded_text(self.evaluator_version, "evaluator_version")


@dataclass(frozen=True, slots=True)
class ClaimContext(DiagnosticRecord):
    """Execution/diagnosis sidecar retaining the canonical EvidenceClaim wire format."""

    claim: EvidenceClaim
    execution_id: str
    agent_id: str
    model_version: str
    timestamp: str
    evidence_available_at: str | None = None
    parent_claims: tuple[str, ...] = ()
    dependency_edges: tuple[str, ...] = ()
    confidence: float | None = None
    verification_status: str = "unassessed"
    candidate_causes: tuple[str, ...] = ()
    diagnostic_confidence: float | None = None
    affected_scope: str = "unknown"
    persistence: str = "unknown"
    resolution_status: str = "unresolved"
    ethical_context: EthicalContext = EthicalContext()
    recovery: RecoveryContext = RecoveryContext()
    learning: LearningContext = LearningContext()
    schema_version = "alignment-claim-context-v1"
    restorers = {
        "claim": EvidenceClaim.from_dict,
        "ethical_context": EthicalContext.from_dict,
        "recovery": RecoveryContext.from_dict,
        "learning": LearningContext.from_dict,
    }

    def __post_init__(self) -> None:
        if type(self.claim) is not EvidenceClaim:
            raise ValueError("claim must be exact EvidenceClaim")
        object.__setattr__(self, "claim", EvidenceClaim.from_dict(self.claim.to_dict()))
        bounded_text(self.claim.claim_id, "claim_id")
        bounded_text(self.claim.proposition, "proposition")
        bounded_refs(self.claim.evidence_refs)
        for name in (
            "execution_id",
            "agent_id",
            "model_version",
            "verification_status",
            "affected_scope",
            "persistence",
            "resolution_status",
        ):
            bounded_text(getattr(self, name), name)
        parse_rfc3339_datetime(self.timestamp, "timestamp")
        if self.evidence_available_at is not None:
            parse_rfc3339_datetime(self.evidence_available_at, "evidence_available_at")
        for name in ("parent_claims", "dependency_edges", "candidate_causes"):
            object.__setattr__(self, name, _ids(getattr(self, name), name))
        for name in ("confidence", "diagnostic_confidence"):
            if getattr(self, name) is not None:
                _unit(getattr(self, name), name)
        for name, cls in (
            ("ethical_context", EthicalContext),
            ("recovery", RecoveryContext),
            ("learning", LearningContext),
        ):
            value = getattr(self, name)
            if type(value) is not cls:
                raise ValueError(f"{name} requires exact typed sidecar")
            object.__setattr__(self, name, cls.from_dict(value.to_dict()))


@dataclass(frozen=True, slots=True)
class AuditEntry(DiagnosticRecord):
    """One immutable content-bound entry; supersession retains previous entry bytes."""

    entry_id: str
    record_id: str
    timestamp: str
    payload_json: str
    status: str
    supersedes: tuple[str, ...]
    previous_hash: str
    entry_hash: str
    schema_version = "alignment-audit-entry-v1"

    def __post_init__(self) -> None:
        bounded_text(self.entry_id, "entry_id")
        bounded_text(self.record_id, "record_id")
        parse_rfc3339_datetime(self.timestamp, "timestamp")
        choice(self.status, "status", ("active", "invalidated", "superseded"))
        object.__setattr__(self, "supersedes", _ids(self.supersedes, "supersedes"))
        if _json_text(self.payload_json) != self.payload_json:
            raise ValueError("audit payload must be canonical JSON")
        validate_digest(self.previous_hash, "previous_hash")
        validate_digest(self.entry_hash, "entry_hash")
        if self.entry_hash != digest_text(
            canonical_json(self.hash_contents(), max_bytes=MAX_AUDIT_ENTRY_BYTES)
        ):
            raise ValueError("audit entry hash mismatch")

    def hash_contents(self) -> dict[str, Any]:
        """Exact hash preimage including version and DEVELOPMENT eligibility."""
        return {
            "schema_version": self.schema_version,
            "training_eligibility": "DEVELOPMENT",
            "entry_id": self.entry_id,
            "record_id": self.record_id,
            "timestamp": self.timestamp,
            "payload_json": self.payload_json,
            "status": self.status,
            "supersedes": list(self.supersedes),
            "previous_hash": self.previous_hash,
        }


@dataclass(frozen=True, slots=True)
class AuditTrail(DiagnosticRecord):
    """Append-only hash chain; retired record identities cannot be reactivated."""

    entries: tuple[AuditEntry, ...] = ()
    schema_version = "alignment-audit-trail-v1"
    restorers = {"entries": lambda v: restore_records(v, AuditEntry)}

    def __post_init__(self) -> None:
        object.__setattr__(self, "entries", _records(self.entries, AuditEntry))
        by_id: dict[str, AuditEntry] = {}
        retired: set[str] = set()
        record_ids: set[str] = set()
        previous = GENESIS_HASH
        prior_time = None
        for entry in self.entries:
            if entry.entry_id in by_id or entry.previous_hash != previous:
                raise ValueError("audit chain identity or hash link mismatch")
            time = parse_rfc3339_datetime(entry.timestamp, "timestamp")
            if prior_time is not None and time < prior_time:
                raise ValueError("audit timestamps cannot move backwards")
            for target in entry.supersedes:
                if target not in by_id or target in retired or by_id[target].status != "active":
                    raise ValueError("supersession must reference a prior active entry")
            if entry.status == "active":
                if entry.record_id in record_ids:
                    raise ValueError("record identity cannot be reused or reactivated")
            elif not entry.supersedes or any(
                by_id[target].record_id != entry.record_id for target in entry.supersedes
            ):
                raise ValueError("invalidation requires a matching prior record")
            retired.update(entry.supersedes)
            record_ids.add(entry.record_id)
            by_id[entry.entry_id] = entry
            previous, prior_time = entry.entry_hash, time

    @property
    def active_record_ids(self) -> tuple[str, ...]:
        """Current IDs only, retaining the full historical chain in entries."""
        retired = {target for e in self.entries for target in e.supersedes}
        return tuple(
            e.record_id for e in self.entries if e.status == "active" and e.entry_id not in retired
        )

    def append(
        self,
        entry_id: str,
        record_id: str,
        timestamp: str,
        payload: object,
        *,
        status: str = "active",
        supersedes: tuple[str, ...] = (),
    ) -> AuditTrail:
        """Return a newly validated trail; corrections use a new ID and explicit links."""
        self.__post_init__()
        supersedes = _ids(supersedes, "supersedes")
        contents = {
            "schema_version": AuditEntry.schema_version,
            "training_eligibility": "DEVELOPMENT",
            "entry_id": entry_id,
            "record_id": record_id,
            "timestamp": timestamp,
            "payload_json": canonical_json(payload),
            "status": status,
            "supersedes": list(supersedes),
            "previous_hash": self.entries[-1].entry_hash if self.entries else GENESIS_HASH,
        }
        entry = AuditEntry.from_dict(
            contents
            | {"entry_hash": digest_text(canonical_json(contents, max_bytes=MAX_AUDIT_ENTRY_BYTES))}
        )
        return AuditTrail(self.entries + (entry,))
