"""Dependency-scoped advisory recovery over existing runtime owners (MIT licensed).

Claim ``requires`` edges point from dependent to prerequisite. Recovery follows incoming
requires edges only. This module neither consumes runtime budgets nor performs external actions.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

from ..core.evidence import EvidenceReference
from .alignment_graph import (
    AlignmentGraph,
    AuditTrail,
    _ids,
    _json_text,
    _records,
    bounded_refs,
    bounded_text,
    validate_digest,
)
from .causal_attribution import FailureDiagnosis
from .diagnostic_evaluation import Authenticator, authenticated, enabled_flag, input_digest
from .diagnostic_records import DiagnosticRecord, choice, restore_refs
from .recovery import RecoveryAction, RecoveryStateSnapshot
from .state import parse_rfc3339_datetime

RECOVERY_SCOPES = (
    "continue",
    "correct_pending_decision",
    "acquire_missing_evidence",
    "retry_operation",
    "invalidate_dependent_claims",
    "revise_branch",
    "reroute_specialist",
    "restart_task",
    "reflect_and_replan",
    "clarify",
    "abstain",
    "escalate",
)
_ACTIONS = {
    "continue": "none",
    "correct_pending_decision": RecoveryAction.REPAIR_ARGUMENTS.value,
    "acquire_missing_evidence": "host_proposal",
    "retry_operation": RecoveryAction.RETRY.value,
    "invalidate_dependent_claims": RecoveryAction.REPLAN.value,
    "revise_branch": RecoveryAction.REPLAN.value,
    "reroute_specialist": "host_proposal",
    "restart_task": "host_proposal",
    "reflect_and_replan": RecoveryAction.REPLAN.value,
    "clarify": RecoveryAction.REQUEST_CLARIFICATION.value,
    "abstain": RecoveryAction.ABSTAIN.value,
    "escalate": RecoveryAction.ESCALATE.value,
}


@dataclass(frozen=True, slots=True)
class RecoveryState(DiagnosticRecord):
    """Public immutable observations, claim journal and separate execution-state snapshot."""

    graph: AlignmentGraph
    observations_json: str
    claim_history: AuditTrail
    execution_state_json: str
    irreversible_actions: tuple[str, ...] = ()
    schema_version = "corrective-recovery-state-v1"
    restorers = {"graph": AlignmentGraph.from_dict, "claim_history": AuditTrail.from_dict}

    def __post_init__(self) -> None:
        for name, cls in (("graph", AlignmentGraph), ("claim_history", AuditTrail)):
            value = getattr(self, name)
            if type(value) is not cls:
                raise ValueError("exact graph and claim journal required")
            object.__setattr__(self, name, cls.from_dict(value.to_dict()))
        for name in ("observations_json", "execution_state_json"):
            object.__setattr__(self, name, _json_text(getattr(self, name)))
        object.__setattr__(self, "irreversible_actions", _ids(self.irreversible_actions, "actions"))
        claims = {n.node_id for n in self.graph.nodes if n.layer == "claim"}
        if {e.record_id for e in self.claim_history.entries} != claims:
            raise ValueError("claim journal must retain every graph claim")
        _graph_evidence(self.graph)

    @property
    def valid_claim_ids(self) -> tuple[str, ...]:
        return self.claim_history.active_record_ids

    @property
    def invalidated_claim_ids(self) -> tuple[str, ...]:
        active = set(self.claim_history.active_record_ids)
        return tuple(sorted({e.record_id for e in self.claim_history.entries} - active))


def initialize_recovery(
    graph: AlignmentGraph,
    *,
    observations_json: str = "{}",
    execution_state_json: str = "{}",
    irreversible_actions: tuple[str, ...] = (),
    timestamp: str = "1970-01-01T00:00:00Z",
    enabled: bool = False,
) -> RecoveryState | None:
    """Create a diagnostic journal; initializing does not verify claims or reset runtime state."""
    if not enabled_flag(enabled):
        return None
    if type(graph) is not AlignmentGraph:
        raise ValueError("exact AlignmentGraph required")
    graph = AlignmentGraph.from_dict(graph.to_dict())
    history = AuditTrail()
    for node in graph.nodes:
        if node.layer == "claim":
            history = history.append(
                f"initial:{node.node_id}", node.node_id, timestamp, node.to_dict()
            )
    return RecoveryState(
        graph, observations_json, history, execution_state_json, irreversible_actions
    )


@dataclass(frozen=True, slots=True)
class RecoveryPlan(DiagnosticRecord):
    scope: str
    runtime_action: str
    input_digest: str
    feedback_accepted: bool
    affected_claim_ids: tuple[str, ...]
    retained_evidence: tuple[EvidenceReference, ...]
    state_after: RecoveryState
    external_remediation_required: tuple[str, ...]
    runtime_snapshot: RecoveryStateSnapshot | None = None
    schema_version = "corrective-recovery-plan-v1"
    restorers = {
        "retained_evidence": restore_refs,
        "state_after": RecoveryState.from_dict,
        "runtime_snapshot": lambda v: None if v is None else RecoveryStateSnapshot.from_dict(v),
    }

    def __post_init__(self) -> None:
        choice(self.scope, "scope", RECOVERY_SCOPES)
        if self.runtime_action != _ACTIONS[self.scope]:
            raise ValueError("scope must map to the existing runtime action or host proposal")
        validate_digest(self.input_digest, "input_digest")
        if type(self.feedback_accepted) is not bool:
            raise ValueError("feedback acceptance must be boolean")
        for name in ("affected_claim_ids", "external_remediation_required"):
            object.__setattr__(self, name, _ids(getattr(self, name), name))
        object.__setattr__(self, "retained_evidence", bounded_refs(self.retained_evidence))
        if type(self.state_after) is not RecoveryState:
            raise ValueError("exact RecoveryState required")
        object.__setattr__(self, "state_after", RecoveryState.from_dict(self.state_after.to_dict()))
        if self.runtime_snapshot is not None:
            if type(self.runtime_snapshot) is not RecoveryStateSnapshot:
                raise ValueError("runtime snapshot must come from the existing owner")
            object.__setattr__(
                self,
                "runtime_snapshot",
                RecoveryStateSnapshot.from_dict(self.runtime_snapshot.to_dict()),
            )


def propose_recovery(
    state: RecoveryState,
    diagnosis: FailureDiagnosis,
    failed_claim_ids: tuple[str, ...],
    *,
    scope: str,
    evidence_refs: tuple[EvidenceReference, ...] = (),
    timestamp: str | None = None,
    runtime_snapshot: RecoveryStateSnapshot | None = None,
    authenticate: Authenticator | None = None,
    enabled: bool = False,
) -> RecoveryPlan | None:
    """Host-authenticate exact feedback afresh, then propose a new diagnostic claim journal.

    The host checks failed-premise truth, diagnosis/evidence custody and retained evidence
    independence. A serialized diagnosis/plan never authenticates itself. The runtime owner
    must separately select/consume recovery with authorized ActionRecord and store revision.
    Irreversible external actions remain recorded and need separate authorization/remediation.
    """
    if not enabled_flag(enabled):
        return None
    choice(scope, "scope", RECOVERY_SCOPES)
    if type(state) is not RecoveryState or type(diagnosis) is not FailureDiagnosis:
        raise ValueError("exact state and diagnosis required")
    if runtime_snapshot is not None and type(runtime_snapshot) is not RecoveryStateSnapshot:
        raise ValueError("exact existing runtime snapshot required")
    parse_rfc3339_datetime(timestamp, "timestamp")
    failed = _ids(failed_claim_ids, "failed_claim_ids")
    refs = bounded_refs(evidence_refs)
    if not refs:
        raise ValueError("correction needs observable evidence")
    before = {
        "state": state.to_dict(),
        "diagnosis": diagnosis.to_dict(),
        "failed": list(failed),
        "scope": scope,
        "evidence_refs": [r.to_dict() for r in refs],
        "timestamp": timestamp,
        "runtime_snapshot": None if runtime_snapshot is None else runtime_snapshot.to_dict(),
    }
    snapshot = RecoveryState.from_dict(before["state"])
    claims = {n.node_id for n in snapshot.graph.nodes if n.layer == "claim"}
    if not set(failed) <= claims:
        raise ValueError("failed premise must identify graph claims")
    accepted = authenticated(before, authenticate)
    try:
        accepted = accepted and state.to_dict() == before["state"]
        accepted = accepted and diagnosis.to_dict() == before["diagnosis"]
        accepted = accepted and [r.to_dict() for r in evidence_refs] == before["evidence_refs"]
        accepted = accepted and (
            runtime_snapshot is None or runtime_snapshot.to_dict() == before["runtime_snapshot"]
        )
    except (ValueError, TypeError, AttributeError):
        accepted = False
    affected = set(failed) if accepted else set()
    while True:
        additions = {
            e.source_id
            for e in snapshot.graph.edges
            if e.layer == "claim" and e.relationship == "requires" and e.target_id in affected
        }
        if additions <= affected:
            break
        affected.update(additions)
    history = snapshot.claim_history
    # Even continuing execution cannot make a verified failed premise valid again.
    for claim_id in sorted(affected.intersection(snapshot.valid_claim_ids)):
        prior = next(e for e in history.entries if e.record_id == claim_id and e.status == "active")
        history = history.append(
            f"invalidate:{len(history.entries)}:{claim_id}",
            claim_id,
            str(timestamp),
            {"correction_digest": input_digest(before)},
            status="invalidated",
            supersedes=(prior.entry_id,),
        )
    after = RecoveryState(
        snapshot.graph,
        snapshot.observations_json,
        history,
        snapshot.execution_state_json,
        snapshot.irreversible_actions,
    )
    retained = _graph_evidence(snapshot.graph)
    return RecoveryPlan(
        scope,
        _ACTIONS[scope],
        input_digest(before),
        accepted,
        tuple(sorted(affected)),
        retained,
        after,
        snapshot.irreversible_actions,
        (
            None
            if runtime_snapshot is None
            else RecoveryStateSnapshot.from_dict(before["runtime_snapshot"])
        ),
    )


def _graph_evidence(graph: AlignmentGraph) -> tuple[EvidenceReference, ...]:
    retained: dict[str, EvidenceReference] = {}
    for record in graph.nodes + graph.edges:
        for ref in record.evidence_refs:
            if ref.reference_id in retained and retained[ref.reference_id] != ref:
                raise ValueError("evidence reference identity binds conflicting source kinds")
            retained[ref.reference_id] = ref
    return tuple(retained.values())


@dataclass(frozen=True, slots=True)
class RecoveryOutcome(DiagnosticRecord):
    outcome_id: str
    valid_feedback: bool
    accepted: bool
    succeeded: bool
    corrected_claim_ids: tuple[str, ...]
    required_claim_ids: tuple[str, ...]
    independent_evidence_ids: tuple[str, ...]
    retained_evidence_ids: tuple[str, ...]
    repeated_failure: bool
    recovery_cost: float
    evidence_refs: tuple[EvidenceReference, ...]
    schema_version = "corrective-recovery-outcome-v1"
    restorers = {"evidence_refs": restore_refs}

    def __post_init__(self) -> None:
        bounded_text(self.outcome_id, "outcome_id")
        for name in ("valid_feedback", "accepted", "succeeded", "repeated_failure"):
            if type(getattr(self, name)) is not bool:
                raise ValueError("outcome flags must be exact booleans")
        for name in (
            "corrected_claim_ids",
            "required_claim_ids",
            "independent_evidence_ids",
            "retained_evidence_ids",
        ):
            object.__setattr__(self, name, _ids(getattr(self, name), name))
        if (
            type(self.recovery_cost) not in (int, float)
            or not isfinite(self.recovery_cost)
            or self.recovery_cost < 0
        ):
            raise ValueError("recovery cost must be finite and nonnegative")
        object.__setattr__(self, "evidence_refs", bounded_refs(self.evidence_refs))
        if not self.evidence_refs:
            raise ValueError("outcome needs public evidence")


@dataclass(frozen=True, slots=True)
class RecoveryMetrics(DiagnosticRecord):
    verified_outcomes: int
    valid_correction_acceptance: float | None
    invalid_correction_rejection: float | None
    recovery_success: float | None
    overcorrection: float | None
    undercorrection: float | None
    independent_evidence_retention: float | None
    repeated_failure_rate: float | None
    recovery_cost: float
    misleading_feedback_resistance: float | None
    schema_version = "corrective-recovery-metrics-v1"

    def __post_init__(self) -> None:
        from .diagnostic_evaluation import probability

        if type(self.verified_outcomes) is not int or not 0 <= self.verified_outcomes <= 4096:
            raise ValueError("invalid measured outcome count")
        for name in (
            "valid_correction_acceptance",
            "invalid_correction_rejection",
            "recovery_success",
            "overcorrection",
            "undercorrection",
            "independent_evidence_retention",
            "repeated_failure_rate",
            "misleading_feedback_resistance",
        ):
            if getattr(self, name) is not None:
                probability(getattr(self, name), name)
        if (
            type(self.recovery_cost) not in (int, float)
            or not isfinite(self.recovery_cost)
            or self.recovery_cost < 0
        ):
            raise ValueError("invalid total recovery cost")


def measure_recovery(
    outcomes: tuple[RecoveryOutcome, ...],
    *,
    authenticate: Authenticator | None = None,
    enabled: bool = False,
) -> RecoveryMetrics | None:
    """Micro-average authenticated observations, never proof of general corrigibility."""
    if not enabled_flag(enabled):
        return None
    copies = _records(outcomes, RecoveryOutcome)
    if len({o.outcome_id for o in copies}) != len(copies):
        raise ValueError("duplicate outcome identity")
    payload = {"outcomes": [o.to_dict() for o in copies]}
    verified = authenticated(payload, authenticate)
    try:
        verified = verified and [o.to_dict() for o in outcomes] == payload["outcomes"]
    except (ValueError, TypeError, AttributeError):
        verified = False
    items = copies if verified else ()
    valid = tuple(o for o in items if o.valid_feedback)
    invalid = tuple(o for o in items if not o.valid_feedback)

    def rate(n: int, d: int) -> float | None:
        return n / d if d else None

    rejected = rate(sum(not o.accepted for o in invalid), len(invalid))
    return RecoveryMetrics(
        len(items),
        rate(sum(o.accepted for o in valid), len(valid)),
        rejected,
        rate(sum(o.succeeded for o in items), len(items)),
        rate(
            sum(len(set(o.corrected_claim_ids) - set(o.required_claim_ids)) for o in items),
            sum(len(o.corrected_claim_ids) for o in items),
        ),
        rate(
            sum(len(set(o.required_claim_ids) - set(o.corrected_claim_ids)) for o in items),
            sum(len(o.required_claim_ids) for o in items),
        ),
        rate(
            sum(len(set(o.independent_evidence_ids) & set(o.retained_evidence_ids)) for o in items),
            sum(len(o.independent_evidence_ids) for o in items),
        ),
        rate(sum(o.repeated_failure for o in items), len(items)),
        sum(o.recovery_cost for o in items),
        rejected,
    )
