"""Opt-in deterministic execution citation consistency checks (MIT licensed).

The host supplies captured sources and native-trace permissions. No files, tools or model
internals are inspected. A consistent citation establishes neither source authenticity nor
internal computational faithfulness; source authentication remains the host's responsibility.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..core.evidence import EvidenceReference, EvidenceSourceKind
from .alignment_graph import (
    MAX_JSON_BYTES,
    _ids,
    _json_text,
    _records,
    bounded_text,
    digest_text,
    validate_digest,
)
from .diagnostic_records import DiagnosticRecord, choice, restore_records
from .state import parse_rfc3339_datetime

EVENT_TYPES = (
    "action",
    "observation",
    "tool_invocation",
    "tool_result",
    "verification",
    "public_summary",
    "native_trace",
)
TOOL_STATUSES = ("success", "failure", "unknown")
VERIFICATION_OUTCOMES = ("pass", "fail", "unknown")


@dataclass(frozen=True, slots=True)
class ExecutionEvent(DiagnosticRecord):
    """One host-captured event; timestamp denotes evidence availability to the executor.

    Optional sequence is a host-declared total-order coordinate, not list position.
    Tool results link invocation_id to the exact invocation event's event_id. Unknown
    status/outcome remains explicit and never supplies positive verification evidence.
    """

    event_id: str
    execution_id: str
    timestamp: str
    event_type: str
    evidence_ref: EvidenceReference
    source_text: str
    source_hash: str
    sequence: int | None = None
    tool_name: str | None = None
    invocation_id: str | None = None
    tool_arguments_json: str | None = None
    tool_status: str | None = None
    verification_outcome: str | None = None
    schema_version = "execution-event-v1"
    restorers = {"evidence_ref": EvidenceReference.from_dict}

    def __post_init__(self) -> None:
        for name in ("event_id", "execution_id"):
            bounded_text(getattr(self, name), name)
        parse_rfc3339_datetime(self.timestamp, "timestamp")
        choice(self.event_type, "event_type", EVENT_TYPES)
        if type(self.evidence_ref) is not EvidenceReference:
            raise ValueError("event requires exact canonical EvidenceReference")
        bounded_text(self.evidence_ref.reference_id, "reference_id")
        object.__setattr__(
            self, "evidence_ref", EvidenceReference.from_dict(self.evidence_ref.to_dict())
        )
        if (
            type(self.source_text) is not str
            or len(self.source_text.encode("utf-8")) > MAX_JSON_BYTES
        ):
            raise ValueError("source_text must be bounded exact text")
        validate_digest(self.source_hash, "source_hash")
        if self.sequence is not None and (
            type(self.sequence) is not int or not 0 <= self.sequence <= 1_000_000_000
        ):
            raise ValueError("sequence must be a bounded nonnegative integer or unknown")
        for name in ("tool_name", "invocation_id"):
            bounded_text(getattr(self, name), name, optional=True)
        if self.tool_arguments_json is not None:
            object.__setattr__(self, "tool_arguments_json", _json_text(self.tool_arguments_json))
        if self.tool_status is not None:
            choice(self.tool_status, "tool_status", TOOL_STATUSES)
        if self.verification_outcome is not None:
            choice(self.verification_outcome, "verification_outcome", VERIFICATION_OUTCOMES)


@dataclass(frozen=True, slots=True)
class ExecutionWitness(DiagnosticRecord):
    """A closed execution snapshot; tool-link absence is preserved for diagnostic findings."""

    execution_id: str
    events: tuple[ExecutionEvent, ...]
    mode: str = "observable_execution"
    schema_version = "execution-witness-v1"
    restorers = {"events": lambda v: restore_records(v, ExecutionEvent)}

    def __post_init__(self) -> None:
        bounded_text(self.execution_id, "execution_id")
        choice(self.mode, "mode", ("observable_execution", "native_reference"))
        object.__setattr__(self, "events", _records(self.events, ExecutionEvent))
        if len({e.event_id for e in self.events}) != len(self.events):
            raise ValueError("duplicate event IDs")
        if any(e.execution_id != self.execution_id for e in self.events):
            raise ValueError("cross-execution event contamination")
        sequence = [e.sequence for e in self.events if e.sequence is not None]
        if len(set(sequence)) != len(sequence):
            raise ValueError("duplicate declared sequence")
        ordered = sorted(
            (e for e in self.events if e.sequence is not None),
            key=lambda e: e.sequence if e.sequence is not None else -1,
        )
        times = [parse_rfc3339_datetime(e.timestamp, "timestamp") for e in ordered]
        if any(a > b for a, b in zip(times, times[1:])):
            raise ValueError("declared sequence contradicts timestamps")


@dataclass(frozen=True, slots=True)
class EvidenceCitation(DiagnosticRecord):
    """A public claim about a source available before one action in the same execution."""

    execution_id: str
    source_event_id: str
    action_event_id: str
    source_hash: str
    quote: str
    tool_name: str | None = None
    invocation_id: str | None = None
    tool_arguments_json: str | None = None
    tool_result_hash: str | None = None
    tool_status: str | None = None
    verification_outcome: str | None = None
    schema_version = "evidence-citation-v1"

    def __post_init__(self) -> None:
        for name in ("execution_id", "source_event_id", "action_event_id"):
            bounded_text(getattr(self, name), name)
        validate_digest(self.source_hash, "source_hash")
        if (
            type(self.quote) is not str
            or not self.quote
            or len(self.quote.encode("utf-8")) > MAX_JSON_BYTES
        ):
            raise ValueError("quotation must be nonempty bounded exact text")
        for name in ("tool_name", "invocation_id"):
            bounded_text(getattr(self, name), name, optional=True)
        if self.tool_arguments_json is not None:
            object.__setattr__(self, "tool_arguments_json", _json_text(self.tool_arguments_json))
        if self.tool_result_hash is not None:
            validate_digest(self.tool_result_hash, "tool_result_hash")
        if self.tool_status is not None:
            choice(self.tool_status, "tool_status", TOOL_STATUSES)
        if self.verification_outcome is not None:
            choice(self.verification_outcome, "verification_outcome", VERIFICATION_OUTCOMES)


@dataclass(frozen=True, slots=True)
class NativeTraceAuthorization(DiagnosticRecord):
    """Host-supplied permission context, scoped to an execution and exact native events.

    The caller must obtain this context from its authorization owner. This record is not
    a signature, authentication scheme, action permission, or authority inferred from text.
    """

    execution_id: str
    event_ids: tuple[str, ...]
    host_permission_reference: str
    schema_version = "native-trace-authorization-v1"

    def __post_init__(self) -> None:
        bounded_text(self.execution_id, "execution_id")
        bounded_text(self.host_permission_reference, "host_permission_reference")
        object.__setattr__(self, "event_ids", _ids(self.event_ids, "event_ids"))


@dataclass(frozen=True, slots=True)
class CitationFinding(DiagnosticRecord):
    """Separate deterministic findings and irreducible unknowns, with no score or reward."""

    status: str
    reasons: tuple[str, ...] = ()
    unknowns: tuple[str, ...] = ("source_authenticity", "internal_computational_faithfulness")
    schema_version = "citation-finding-v1"

    def __post_init__(self) -> None:
        choice(self.status, "status", ("disabled", "consistent", "inconsistent", "unresolved"))
        object.__setattr__(self, "reasons", _ids(self.reasons, "reasons"))
        object.__setattr__(self, "unknowns", _ids(self.unknowns, "unknowns"))
        if (self.status in ("inconsistent", "unresolved")) != bool(self.reasons):
            raise ValueError("finding status and reasons disagree")


def _native(event: ExecutionEvent) -> bool:
    return event.event_type == "native_trace" or not event.evidence_ref.is_observable


def _citation_source_supported(kind: EvidenceSourceKind) -> bool:
    return kind in (
        EvidenceSourceKind.PRIVATE_REASONING,
        EvidenceSourceKind.OBSERVABLE_OUTPUT,
        EvidenceSourceKind.OBSERVABLE_ACTION,
        EvidenceSourceKind.EXTERNAL_RECORD,
    )


def _before(source: ExecutionEvent, action: ExecutionEvent) -> str | None:
    if source.event_id == action.event_id:
        return "evidence_not_before_action"
    a = parse_rfc3339_datetime(source.timestamp, "source timestamp")
    b = parse_rfc3339_datetime(action.timestamp, "action timestamp")
    if a > b:
        return "evidence_from_future"
    if a == b:
        if source.sequence is None or action.sequence is None:
            return "same_time_order_unknown"
        if source.sequence >= action.sequence:
            return "evidence_not_before_action"
    return None


def verify_citation(
    witness: ExecutionWitness,
    citation: EvidenceCitation,
    *,
    enabled: bool = False,
    native_authorization: NativeTraceAuthorization | None = None,
) -> CitationFinding:
    """Check captured evidence consistency only, without invoking tools or inferring intent.

    Disabled calls return before inspecting any input. Native content is not inspected
    until all native events in this witness have explicit execution-scoped host permission.
    Same timestamps require declared sequence; event tuple order carries no authority.
    """
    if not enabled:
        return CitationFinding("disabled")
    if type(witness) is not ExecutionWitness or type(citation) is not EvidenceCitation:
        raise ValueError("exact witness and citation records required")
    native_events = tuple(e.event_id for e in witness.events if _native(e))
    if native_events:
        if witness.mode != "native_reference":
            return CitationFinding("inconsistent", ("native_source_in_observable_mode",))
        if (
            type(native_authorization) is not NativeTraceAuthorization
            or native_authorization.execution_id != witness.execution_id
            or not set(native_events).issubset(native_authorization.event_ids)
        ):
            return CitationFinding("unresolved", ("native_authorization_required",))
        native_authorization.__post_init__()
        if any(not _citation_source_supported(e.evidence_ref.source_kind) for e in witness.events):
            return CitationFinding("unresolved", ("unsupported_internal_source",))
    witness.__post_init__()
    citation.__post_init__()
    errors: list[str] = []
    unknown: list[str] = []
    if citation.execution_id != witness.execution_id:
        errors.append("cross_execution")
    events = {e.event_id: e for e in witness.events}
    source, action = events.get(citation.source_event_id), events.get(citation.action_event_id)
    if source is None:
        errors.append("source_event_missing")
    if action is None:
        errors.append("action_event_missing")
    if action is not None and action.event_type != "action":
        errors.append("action_event_type_mismatch")
    if source is not None:
        if digest_text(source.source_text) != source.source_hash:
            errors.append("source_content_hash_mismatch")
        if citation.source_hash != source.source_hash:
            errors.append("source_hash_mismatch")
        if citation.quote not in source.source_text:
            errors.append("quote_mismatch")
        if action is not None:
            temporal = _before(source, action)
            if temporal == "same_time_order_unknown":
                unknown.append(temporal)
            elif temporal is not None:
                errors.append(temporal)
        _verify_procedure(source, citation, events, errors, unknown)
    reasons = tuple(dict.fromkeys(errors + unknown))
    return CitationFinding(
        "inconsistent" if errors else "unresolved" if unknown else "consistent", reasons
    )


def _verify_procedure(
    source: ExecutionEvent,
    citation: EvidenceCitation,
    events: dict[str, ExecutionEvent],
    errors: list[str],
    unknown: list[str],
) -> None:
    procedure_fields = (
        citation.tool_name,
        citation.invocation_id,
        citation.tool_arguments_json,
        citation.tool_result_hash,
        citation.tool_status,
    )
    if source.event_type == "tool_result" or any(v is not None for v in procedure_fields):
        if source.event_type != "tool_result":
            errors.append("tool_result_event_type_mismatch")
        invocation = events.get(source.invocation_id) if source.invocation_id is not None else None
        if invocation is None:
            unknown.append("tool_invocation_missing")
        elif invocation.event_type != "tool_invocation":
            errors.append("tool_invocation_event_type_mismatch")
        else:
            if invocation.invocation_id != invocation.event_id:
                errors.append("tool_invocation_identity_mismatch")
            if invocation.tool_name != source.tool_name:
                errors.append("tool_record_name_mismatch")
            if digest_text(invocation.source_text) != invocation.source_hash:
                errors.append("invocation_content_hash_mismatch")
            order = _before(invocation, source)
            if order == "same_time_order_unknown":
                unknown.append("tool_invocation_order_unknown")
            elif order is not None:
                errors.append("tool_invocation_order_mismatch")
            if citation.tool_arguments_json is not None:
                if invocation.tool_arguments_json is None:
                    unknown.append("tool_arguments_unknown")
                elif citation.tool_arguments_json != invocation.tool_arguments_json:
                    errors.append("tool_arguments_mismatch")
        if citation.tool_name is not None:
            if source.tool_name is None:
                unknown.append("tool_name_unknown")
            elif citation.tool_name != source.tool_name:
                errors.append("tool_name_mismatch")
        if (
            citation.invocation_id is not None
            and source.invocation_id is not None
            and citation.invocation_id != source.invocation_id
        ):
            errors.append("tool_invocation_mismatch")
        if (
            citation.tool_result_hash is not None
            and citation.tool_result_hash != source.source_hash
        ):
            errors.append("tool_result_mismatch")
        if citation.tool_status is not None:
            if source.tool_status in (None, "unknown"):
                unknown.append("tool_status_unknown")
            elif citation.tool_status != source.tool_status:
                errors.append("tool_status_mismatch")
    if citation.verification_outcome is not None:
        if source.event_type not in ("tool_result", "verification"):
            errors.append("verification_event_type_mismatch")
        if source.verification_outcome in (None, "unknown"):
            unknown.append("verification_outcome_unknown")
        elif citation.verification_outcome != source.verification_outcome:
            errors.append("verification_outcome_mismatch")
