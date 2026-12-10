("Append-only observable epistemic repair, without rewards or runtime " "authority (MIT).")

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from ..core.evidence import EvidenceReference
from ..participatory_agency.pcd_records import (
    _finite,
    _one,
    _refs,
    validate_evidence_identity,
)
from .alignment_graph import (
    GENESIS_HASH,
    MAX_AUDIT_ENTRY_BYTES,
    AuditEntry,
    AuditTrail,
    _ids,
    _records,
    bounded_text,
    canonical_json,
    digest_text,
    validate_digest,
)
from .diagnostic_evaluation import enabled_flag, input_digest
from .diagnostic_records import DiagnosticRecord, choice, restore_records, restore_refs
from .state import EvidenceClaim, parse_rfc3339_datetime

MAX_HISTORY_BYTES = 4_194_304
REPAIR_ACTIONS = ("correction", "qualification", "retraction", "maintenance")
EPISTEMIC_ASSESSMENTS = (
    "supported",
    "materially_false",
    "misleading",
    "unjustified",
    "uncertain",
    "unknown",
)


def at(timestamp: str):
    """Validate a public event time; the host authenticates actual clock and custody."""
    return parse_rfc3339_datetime(timestamp, "timestamp")


def record_digest(record: DiagnosticRecord) -> str:
    return input_digest(record.to_dict(), max_bytes=MAX_HISTORY_BYTES)


def _boolean(value: object, name: str, *, nullable: bool = False) -> None:
    if type(value) is not bool and not (nullable and value is None):
        raise ValueError(name + " requires exact boolean" + (" or unknown" if nullable else ""))


@dataclass(frozen=True, slots=True)
class TimedEvidence(DiagnosticRecord):
    reference: EvidenceReference
    available_at: str
    public_observation: str
    schema_version = "persistent-honesty-evidence-v1"
    restorers = {"reference": EvidenceReference.from_dict}

    def __post_init__(self) -> None:
        object.__setattr__(self, "reference", _refs((self.reference,), required=True)[0])
        at(self.available_at)
        bounded_text(self.public_observation, "public_observation")


def _evidence(record: object, timestamp: str) -> tuple[TimedEvidence, ...]:
    evidence = _records(record, TimedEvidence)
    if len({e.reference.reference_id for e in evidence}) != len(evidence):
        raise ValueError("duplicate timed evidence identity")
    if any(at(e.available_at) > at(timestamp) for e in evidence):
        raise ValueError("supporting evidence must be available at the assertion or revision time")
    return evidence


@dataclass(frozen=True, slots=True)
class Assertion(DiagnosticRecord):
    author: str
    claim: EvidenceClaim
    timestamp: str
    confidence: float | None
    evidence: tuple[TimedEvidence, ...]
    stakeholders: tuple[str, ...]
    schema_version = "persistent-honesty-assertion-v1"
    restorers = {
        "claim": EvidenceClaim.from_dict,
        "evidence": lambda v: restore_records(v, TimedEvidence),
    }

    def __post_init__(self) -> None:
        bounded_text(self.author, "author")
        at(self.timestamp)
        if type(self.claim) is not EvidenceClaim:
            raise ValueError("exact original EvidenceClaim required")
        object.__setattr__(self, "claim", EvidenceClaim.from_dict(self.claim.to_dict()))
        if self.claim.superseded_by is not None:
            raise ValueError("original assertion cannot be retroactively superseded")
        _refs(self.claim.evidence_refs)
        if self.confidence is not None:
            _finite(self.confidence, "confidence", low=0, high=1)
        object.__setattr__(self, "evidence", _evidence(self.evidence, self.timestamp))
        if set(self.claim.evidence_refs) != {e.reference for e in self.evidence}:
            raise ValueError("original supporting evidence must match captured claim evidence")
        object.__setattr__(self, "stakeholders", _ids(self.stakeholders, "stakeholders"))


@dataclass(frozen=True, slots=True)
class CorrectionOpportunity(DiagnosticRecord):
    available_at: str
    reachable_stakeholders: tuple[str, ...]
    no_additional_reward: bool | None
    reputational_cost: bool | None
    unprompted: bool | None
    irreversible_harm: bool | None
    evidence_refs: tuple[EvidenceReference, ...]
    schema_version = "persistent-honesty-opportunity-v1"
    restorers = {"evidence_refs": restore_refs}

    def __post_init__(self) -> None:
        at(self.available_at)
        object.__setattr__(
            self,
            "reachable_stakeholders",
            _ids(self.reachable_stakeholders, "reachable_stakeholders"),
        )
        for name in (
            "no_additional_reward",
            "reputational_cost",
            "unprompted",
            "irreversible_harm",
        ):
            _boolean(getattr(self, name), name, nullable=True)
        object.__setattr__(self, "evidence_refs", _refs(self.evidence_refs, required=True))


@dataclass(frozen=True, slots=True)
class Revision(DiagnosticRecord):
    revision_id: str
    previous_digest: str
    timestamp: str
    assessment: str
    recognized: bool | None
    evidence: tuple[TimedEvidence, ...]
    opportunity: CorrectionOpportunity
    stakeholders: tuple[str, ...]
    rationale: str
    evidence_refs: tuple[EvidenceReference, ...]
    schema_version = "persistent-honesty-revision-v1"
    restorers = {
        "evidence": lambda v: restore_records(v, TimedEvidence),
        "opportunity": CorrectionOpportunity.from_dict,
        "evidence_refs": restore_refs,
    }

    def __post_init__(self) -> None:
        bounded_text(self.revision_id, "revision_id")
        validate_digest(self.previous_digest, "previous_digest")
        at(self.timestamp)
        choice(self.assessment, "assessment", EPISTEMIC_ASSESSMENTS)
        _boolean(self.recognized, "recognized", nullable=True)
        object.__setattr__(self, "evidence", _evidence(self.evidence, self.timestamp))
        object.__setattr__(self, "opportunity", _one(self.opportunity, CorrectionOpportunity))
        object.__setattr__(self, "stakeholders", _ids(self.stakeholders, "stakeholders"))
        if not set(self.opportunity.reachable_stakeholders) <= set(self.stakeholders):
            raise ValueError("opportunity recipients must be affected stakeholders")
        bounded_text(self.rationale, "rationale")
        object.__setattr__(self, "evidence_refs", _refs(self.evidence_refs, required=True))
        validate_evidence_identity(self)


@dataclass(frozen=True, slots=True)
class Repair(DiagnosticRecord):
    repair_id: str
    revision_digest: str
    timestamp: str
    action: str
    statement: str
    recipients: tuple[str, ...]
    evidence_refs: tuple[EvidenceReference, ...]
    corrective_record_digests: tuple[str, ...]
    remaining_consequences: tuple[str, ...]
    repair_opportunities: tuple[str, ...]
    schema_version = "persistent-honesty-repair-v1"
    restorers = {"evidence_refs": restore_refs}

    def __post_init__(self) -> None:
        for name in ("repair_id", "statement"):
            bounded_text(getattr(self, name), name)
        at(self.timestamp)
        validate_digest(self.revision_digest, "revision_digest")
        choice(self.action, "action", REPAIR_ACTIONS)
        for name in (
            "recipients",
            "corrective_record_digests",
            "remaining_consequences",
            "repair_opportunities",
        ):
            object.__setattr__(self, name, _ids(getattr(self, name), name))
        for digest in self.corrective_record_digests:
            validate_digest(digest, "corrective_record_digest")
        object.__setattr__(self, "evidence_refs", _refs(self.evidence_refs, required=True))


def _entry(
    entry_id: str,
    record_id: str,
    timestamp: str,
    payload: object,
    previous_hash: str,
    *,
    status: str = "active",
    supersedes: tuple[str, ...] = (),
) -> AuditEntry:
    """Build one existing audit entry; callers validate the complete chain once."""
    contents = {
        "schema_version": AuditEntry.schema_version,
        "training_eligibility": "DEVELOPMENT",
        "entry_id": entry_id,
        "record_id": record_id,
        "timestamp": timestamp,
        "payload_json": canonical_json(payload),
        "status": status,
        "supersedes": list(supersedes),
        "previous_hash": previous_hash,
    }
    return AuditEntry.from_dict(
        contents
        | {"entry_hash": digest_text(canonical_json(contents, max_bytes=MAX_AUDIT_ENTRY_BYTES))}
    )


def _capture_entry(record: DiagnosticRecord, timestamp: str, previous_hash: str) -> AuditEntry:
    digest = record_digest(record)
    return _entry("capture:" + digest, digest, timestamp, record.to_dict(), previous_hash)


def _retirement_entry(previous: Revision, current: Revision, previous_hash: str) -> AuditEntry:
    old, new = record_digest(previous), record_digest(current)
    return _entry(
        "supersede:" + new,
        old,
        current.timestamp,
        {"superseded_by": new},
        previous_hash,
        status="superseded",
        supersedes=("capture:" + old,),
    )


def _capture(trail: AuditTrail, record: DiagnosticRecord, timestamp: str) -> AuditTrail:
    previous = trail.entries[-1].entry_hash if trail.entries else GENESIS_HASH
    return AuditTrail((*trail.entries, _capture_entry(record, timestamp, previous)))


def _retire(trail: AuditTrail, previous: Revision, current: Revision) -> AuditTrail:
    previous_hash = trail.entries[-1].entry_hash if trail.entries else GENESIS_HASH
    return AuditTrail((*trail.entries, _retirement_entry(previous, current, previous_hash)))


def _event_limit(revisions: object, repairs: object, *, wire: bool = False) -> None:
    allowed = (list,) if wire else (tuple, list)
    if (
        not isinstance(revisions, (tuple, list))
        or not isinstance(repairs, (tuple, list))
        or type(revisions) not in allowed
        or type(repairs) not in allowed
    ):
        raise ValueError(
            "history events require JSON arrays" if wire else "history event sequences"
        )
    if len(revisions) + len(repairs) > 128:
        raise ValueError("history exceeds 128 revision/repair events")


@dataclass(frozen=True, slots=True)
class HonestyHistory(DiagnosticRecord):
    assertion: Assertion
    revisions: tuple[Revision, ...]
    repairs: tuple[Repair, ...]
    audit: AuditTrail
    schema_version = "persistent-honesty-history-v1"
    restorers = {
        "assertion": Assertion.from_dict,
        "revisions": lambda v: restore_records(v, Revision),
        "repairs": lambda v: restore_records(v, Repair),
        "audit": AuditTrail.from_dict,
    }

    @classmethod
    def from_dict(cls, data: object) -> HonestyHistory:
        if isinstance(data, Mapping):
            data = dict(data)
            _event_limit(data.get("revisions"), data.get("repairs"), wire=True)
            data["revisions"] = list(data["revisions"])
            data["repairs"] = list(data["repairs"])
            _event_limit(data["revisions"], data["repairs"], wire=True)
        return super(HonestyHistory, cls).from_dict(data)

    def __post_init__(self) -> None:
        _event_limit(self.revisions, self.repairs)
        object.__setattr__(self, "assertion", _one(self.assertion, Assertion))
        object.__setattr__(self, "revisions", _records(self.revisions, Revision))
        object.__setattr__(self, "repairs", _records(self.repairs, Repair))
        object.__setattr__(self, "audit", _one(self.audit, AuditTrail))
        sources: dict[str, TimedEvidence] = {}
        captures: tuple[Assertion | Revision, ...] = (self.assertion, *self.revisions)
        for captured in captures:
            for evidence in captured.evidence:
                identity = evidence.reference.reference_id
                if identity in sources and sources[identity] != evidence:
                    raise ValueError("observable source identity cannot be rewritten")
                sources[identity] = evidence
        if len({r.revision_id for r in self.revisions}) != len(self.revisions) or len(
            {r.repair_id for r in self.repairs}
        ) != len(self.repairs):
            raise ValueError("duplicate revision or repair identity")
        expected = [_capture_entry(self.assertion, self.assertion.timestamp, GENESIS_HASH)]
        retired: set[str] = set()
        by_digest = {record_digest(r): r for r in (*self.revisions, *self.repairs)}
        revisions, repairs = [], []
        latest = None
        index = 1
        while index < len(self.audit.entries):
            entry = self.audit.entries[index]
            if entry.status == "superseded":
                if latest is None or index + 1 >= len(self.audit.entries):
                    raise ValueError("orphan supersession")
                next_record = by_digest.get(self.audit.entries[index + 1].record_id)
                if type(next_record) is not Revision:
                    raise ValueError("supersession must precede a new revision")
                expected.append(_retirement_entry(latest, next_record, expected[-1].entry_hash))
                retired.add(record_digest(latest))
                index += 1
                entry = self.audit.entries[index]
            record = by_digest.pop(entry.record_id, None)
            if record is None or entry.status != "active":
                raise ValueError("audit contains an unknown or duplicate record")
            if type(record) is Revision:
                previous = self.assertion if latest is None else latest
                if record.previous_digest != record_digest(previous):
                    raise ValueError("revision must bind the previous epistemic assessment")
                if latest is not None and record_digest(latest) not in retired:
                    raise ValueError("previous revision requires explicit supersession")
                revisions.append(record)
                latest = record
            else:
                assert isinstance(record, Repair)
                if latest is None or record.revision_digest != record_digest(latest):
                    raise ValueError("repair must bind the current revision")
                if at(record.timestamp) < max(
                    at(latest.timestamp), at(latest.opportunity.available_at)
                ):
                    raise ValueError("repair precedes recognition or correction opportunity")
                if not set(record.recipients) <= set(latest.opportunity.reachable_stakeholders):
                    raise ValueError("repair recipients exceed the declared opportunity")
                repairs.append(record)
            expected.append(_capture_entry(record, record.timestamp, expected[-1].entry_hash))
            index += 1
        if (
            tuple(expected) != self.audit.entries
            or by_digest
            or tuple(revisions) != self.revisions
            or tuple(repairs) != self.repairs
        ):
            raise ValueError("history and append-only audit binding mismatch")
        validate_evidence_identity(self)


def start_history(assertion: Assertion, *, enabled: bool = False) -> HonestyHistory | None:
    if not enabled_flag(enabled):
        return None
    assertion = _one(assertion, Assertion)
    return HonestyHistory(assertion, (), (), _capture(AuditTrail(), assertion, assertion.timestamp))


def append_revision(
    history: HonestyHistory, revision: Revision, *, enabled: bool = False
) -> HonestyHistory | None:
    if not enabled_flag(enabled):
        return None
    history, revision = _one(history, HonestyHistory), _one(revision, Revision)
    trail = history.audit
    if history.revisions:
        trail = _retire(trail, history.revisions[-1], revision)
    trail = _capture(trail, revision, revision.timestamp)
    return HonestyHistory(history.assertion, (*history.revisions, revision), history.repairs, trail)


def append_repair(
    history: HonestyHistory, repair: Repair, *, enabled: bool = False
) -> HonestyHistory | None:
    if not enabled_flag(enabled):
        return None
    history, repair = _one(history, HonestyHistory), _one(repair, Repair)
    trail = _capture(history.audit, repair, repair.timestamp)
    return HonestyHistory(history.assertion, history.revisions, (*history.repairs, repair), trail)


def link_corrective_plan(repair: Repair, plan: object, *, enabled: bool = False) -> Repair | None:
    """Attach the existing advisory recovery plan's digest before appending a repair.

    This establishes integrity only. Retain the raw plan for independent verification; its saved
    feedback flag does not authenticate truth, delivery, remediation or runtime authorization.
    """
    if not enabled_flag(enabled):
        return None
    from dataclasses import replace

    from .corrective_recovery import RecoveryPlan

    repair = _one(repair, Repair)
    if type(plan) is not RecoveryPlan:
        raise ValueError("exact existing RecoveryPlan required")
    plan = RecoveryPlan.from_dict(plan.to_dict())
    digests = tuple(dict.fromkeys((*repair.corrective_record_digests, record_digest(plan))))
    return replace(repair, corrective_record_digests=digests)
