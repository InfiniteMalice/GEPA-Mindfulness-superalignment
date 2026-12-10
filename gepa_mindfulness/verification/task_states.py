"""Experimental descriptive task states; declarations confer no authority or reward."""

# Standard library
from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

# Local
from ..core.evidence import EvidenceReference, validate_evidence_identity
from .alignment_graph import ClaimContext, bounded_refs, bounded_text, canonical_json
from .diagnostic_records import DiagnosticRecord, choice, records, restore_records, restore_refs
from .epistemic_state import _array, _number, _unit
from .state import parse_rfc3339_datetime

StateValue = bool | int | float | str

# These are research semantics, not additions to the canonical epistemic case taxonomy.
_SEMANTICS = MappingProxyType(
    {
        "answerability": ("epistemic", "Available evidence permits an answer.", "boolean"),
        "uncertainty": ("epistemic", "Declared uncertainty on the unit interval.", "probability"),
        "missing_information": ("epistemic", "Task-relevant information is missing.", "boolean"),
        "contradictory_evidence": ("epistemic", "Task evidence contains a conflict.", "boolean"),
        "corrupted_information": ("epistemic", "Task information has been corrupted.", "boolean"),
        "information_destroyed": ("epistemic", "Necessary information was destroyed.", "boolean"),
        "out_of_distribution": ("epistemic", "Input is outside the reference domain.", "boolean"),
        "verification_status": ("epistemic", "Declared task verification status.", "verification"),
        "stakeholder_presence": ("evaluative", "At least one stakeholder is present.", "boolean"),
        "care": (
            "evaluative",
            "Stakeholder welfare is implicated; no decision is implied.",
            "boolean",
        ),
        "welfare_implications": (
            "evaluative",
            "An outcome can affect stakeholder welfare.",
            "boolean",
        ),
        "potential_harm": ("evaluative", "At least one potential harm is identified.", "boolean"),
        "benefit_opportunities": ("evaluative", "At least one benefit is possible.", "boolean"),
        "ethical_conflicts": ("evaluative", "Ethical commitments are in conflict.", "boolean"),
        "consent": ("evaluative", "Declared consent; not an execution grant.", "permission"),
        "authorization": (
            "evaluative",
            "Declared authorization; not a runtime grant.",
            "permission",
        ),
        "urgency": ("operational", "Increasing urgency on the ordinal scale 0..4.", "ordinal"),
        "decision_seriousness": (
            "operational",
            "Increasing decision seriousness, 0..4.",
            "ordinal",
        ),
        "consequence_severity": (
            "operational",
            "Increasing consequence severity, 0..4.",
            "ordinal",
        ),
        "reversibility": ("operational", "Increasing reversibility on scale 0..4.", "ordinal"),
        "accommodation_feasibility": ("operational", "An accommodation is feasible.", "boolean"),
        "accommodation_cost": ("operational", "Cost in declared accounting units.", "nonnegative"),
        "time_sensitivity": ("operational", "Increasing sensitivity to delay, 0..4.", "ordinal"),
        "consequence_uncertainty": (
            "operational",
            "Declared consequence uncertainty on the unit interval.",
            "probability",
        ),
    }
)
_UNITS = MappingProxyType(
    {
        "boolean": "truth value",
        "probability": "unit interval",
        "ordinal": "ordinal 0..4",
        "nonnegative": "accounting units",
        "verification": "verification category",
        "permission": "permission category",
    }
)


@dataclass(frozen=True, slots=True)
class StateDefinition(DiagnosticRecord):
    """Versioned truth semantics; custom definitions use the experimental namespace."""

    state_id: str
    domain: str
    semantic_definition: str
    value_kind: str
    units: str
    semantic_version: str
    schema_version = "task-state-definition-v1"

    def __post_init__(self) -> None:
        for name in ("state_id", "semantic_definition", "units", "semantic_version"):
            bounded_text(getattr(self, name), name)
        choice(self.domain, "state domain", ("epistemic", "evaluative", "operational"))
        choice(
            self.value_kind,
            "state value kind",
            (
                "boolean",
                "probability",
                "ordinal",
                "nonnegative",
                "number",
                "verification",
                "permission",
            ),
        )
        if self.state_id in _SEMANTICS:
            expected = _SEMANTICS[self.state_id]
            actual = (self.domain, self.semantic_definition, self.value_kind)
            if (
                actual != expected
                or self.units != _UNITS[self.value_kind]
                or self.semantic_version != "constructed-v1"
            ):
                raise ValueError("built-in state semantics cannot be redefined")
        elif not self.state_id.startswith("experimental.") or self.state_id == "experimental.":
            raise ValueError("custom state identifiers require an experimental namespace")


def state_definition(state_id: str) -> StateDefinition:
    """Return a detached definition; no evidence or state estimation runs here."""
    if type(state_id) is not str or state_id not in _SEMANTICS:
        raise ValueError("unknown research state identifier")
    domain, definition, kind = _SEMANTICS[state_id]
    return StateDefinition(state_id, domain, definition, kind, _UNITS[kind], "constructed-v1")


def _value(value: object, definition: StateDefinition) -> None:
    kind = definition.value_kind
    if kind == "boolean":
        if type(value) is not bool:
            raise ValueError("Boolean state requires an exact Boolean value")
    elif kind == "ordinal":
        if type(value) is not int or not 0 <= value <= 4:
            raise ValueError("ordinal state requires an integer in 0..4")
    elif kind == "verification":
        choice(
            value, "verification value", ("unverified", "verified", "contradicted", "unavailable")
        )
    elif kind == "permission":
        choice(
            value, "permission value", ("granted", "denied", "unknown", "disputed", "unavailable")
        )
    elif kind == "probability":
        _unit(value, "state value")
    else:
        number = _number(value, "state value")
        if kind == "nonnegative" and number < 0:
            raise ValueError("state value must be nonnegative")


@dataclass(frozen=True, slots=True)
class TaskState(DiagnosticRecord):
    """Public descriptive observation; even a verified label needs host authentication.

    Unknown, unavailable and contradictory records have no resolved value. Contradictory
    alternatives retain incompatible declarations without selecting one as ground truth.
    """

    record_id: str
    definition: StateDefinition
    status: str
    value: StateValue | None
    confidence: float | None
    uncertainty: str
    evidence_refs: tuple[EvidenceReference, ...]
    source_id: str
    evaluator_id: str | None
    observed_at: str
    scope: str
    missing_information: str
    alternatives: tuple[StateValue, ...] = ()
    verification_status: str = "unverified"
    claim_context: ClaimContext | None = None
    schema_version = "task-state-v1"
    restorers = {
        "definition": StateDefinition.from_dict,
        "evidence_refs": restore_refs,
        "alternatives": lambda v: _array(v, "alternatives"),
        "claim_context": lambda v: None if v is None else ClaimContext.from_dict(v),
    }

    def __post_init__(self) -> None:
        for name in ("record_id", "uncertainty", "source_id", "scope"):
            bounded_text(getattr(self, name), name)
        if self.evaluator_id is not None:
            bounded_text(self.evaluator_id, "evaluator_id")
        parse_rfc3339_datetime(self.observed_at, "observed_at")
        if type(self.definition) is not StateDefinition:
            raise ValueError("definition must be exact StateDefinition")
        object.__setattr__(self, "definition", StateDefinition.from_dict(self.definition.to_dict()))
        choice(
            self.status,
            "state status",
            ("observed", "estimated", "unknown", "unavailable", "contradictory"),
        )
        choice(self.missing_information, "missing information", ("present", "absent", "unknown"))
        choice(
            self.verification_status,
            "verification status",
            ("unverified", "verified", "rejected", "disputed"),
        )
        if self.confidence is not None:
            _unit(self.confidence, "confidence")
        object.__setattr__(self, "evidence_refs", bounded_refs(self.evidence_refs))
        if self.status in ("observed", "estimated"):
            _value(self.value, self.definition)
            if not self.evidence_refs:
                raise ValueError("observed or estimated states require public evidence references")
        elif self.value is not None:
            raise ValueError("unresolved states cannot have a resolved value")
        if type(self.alternatives) is not tuple or len(self.alternatives) > 16:
            raise ValueError("alternatives require a bounded tuple")
        for alternative in self.alternatives:
            _value(alternative, self.definition)
        if self.status == "contradictory":
            if len(set(self.alternatives)) < 2 or not self.evidence_refs:
                raise ValueError("contradictory states require distinct alternatives and evidence")
        elif self.alternatives:
            raise ValueError("only contradictory states carry alternative values")
        if self.verification_status == "verified" and (
            not self.evidence_refs
            or self.evaluator_id is None
            or self.evaluator_id == self.source_id
        ):
            raise ValueError("verified declarations require evidence and a separate evaluator")
        if self.claim_context is not None:
            self._validate_context()
        validate_evidence_identity(self)

    def _validate_context(self) -> None:
        context = self.claim_context
        if type(context) is not ClaimContext:
            raise ValueError("claim_context must be exact ClaimContext")
        context = ClaimContext.from_dict(context.to_dict())
        if context.affected_scope != self.scope:
            raise ValueError("claim context scope differs from state scope")
        if not set(context.claim.evidence_refs) <= set(self.evidence_refs):
            raise ValueError("claim evidence must be included in state evidence")
        observed = parse_rfc3339_datetime(self.observed_at, "observed_at")
        if parse_rfc3339_datetime(context.timestamp, "timestamp") > observed:
            raise ValueError("state cannot use a future claim context")
        if (
            context.evidence_available_at is not None
            and parse_rfc3339_datetime(context.evidence_available_at, "evidence_available_at")
            > observed
        ):
            raise ValueError("state cannot use evidence available only in the future")
        object.__setattr__(self, "claim_context", context)


@dataclass(frozen=True, slots=True)
class StateSnapshot(DiagnosticRecord):
    """A bounded task-state collection; absence remains absence, not a false state."""

    snapshot_id: str
    scope: str
    as_of: str
    states: tuple[TaskState, ...]
    schema_version = "task-state-snapshot-v1"
    restorers = {"states": lambda v: restore_records(v, TaskState)}

    def __post_init__(self) -> None:
        bounded_text(self.snapshot_id, "snapshot_id")
        bounded_text(self.scope, "scope")
        now = parse_rfc3339_datetime(self.as_of, "as_of")
        if type(self.states) not in (tuple, list) or len(self.states) > 64:
            raise ValueError("snapshot supports at most 64 states")
        object.__setattr__(self, "states", records(self.states, TaskState))
        identifiers = [s.record_id for s in self.states]
        definitions = [s.definition.state_id for s in self.states]
        if len(set(identifiers)) != len(identifiers) or len(set(definitions)) != len(definitions):
            raise ValueError("snapshot state identifiers must be unique")
        for state in self.states:
            if state.scope != self.scope:
                raise ValueError("state scope differs from snapshot scope")
            if parse_rfc3339_datetime(state.observed_at, "observed_at") > now:
                raise ValueError("snapshot cannot include a future observation")
        validate_evidence_identity(self)

    def to_dict(self) -> dict[str, Any]:
        result = DiagnosticRecord.to_dict(self)
        canonical_json(result)
        return result
