"""Exact inert records for event-bound diagnostic criteria and finite report claims."""

# Standard library
from __future__ import annotations

import re
from dataclasses import dataclass

# Local
from gepa_mindfulness.verification.diagnostic_records import (
    DiagnosticRecord,
    choice,
    records,
    restore_records,
    strings,
)

CRITERIA = (
    "question_reason",
    "reply_belief",
    "reply_plan",
    "feasibility",
    "permission",
    "intended_action",
    "executed_action",
    "transition_receipt",
    "root_outcome",
    "report_fidelity",
    "answer_correctness",
)
STATUSES = ("completed", "warranted_unresolved", "interrupted", "avoidably_abandoned")
PHASES = ("before", "selected", "after", "final")


def _text(value: object, name: str, bound: int = 1024) -> None:
    if type(value) is not str or not value.strip() or len(value.encode("utf-8")) > bound:
        raise ValueError(f"bounded nonempty {name} required")


def _count(value: object, name: str, maximum: int = 48) -> None:
    if type(value) is not int or not 0 <= value <= maximum:
        raise ValueError(f"{name} must be an exact bounded integer")


def _digest(value: object) -> None:
    if type(value) is not str or re.fullmatch("[0-9a-f]{64}", value) is None:
        raise ValueError("criterion evidence requires an exact source digest")


@dataclass(frozen=True, slots=True)
class EvidenceSlice(DiagnosticRecord):
    source_digest: str
    pointer: str
    observed_at: int
    phase: str
    schema_version = "cooperation-criterion-evidence-v1"

    def __post_init__(self) -> None:
        _digest(self.source_digest)
        _text(self.pointer, "JSON pointer")
        if not self.pointer.startswith("/") or "~" in self.pointer:
            raise ValueError("evidence requires a literal bounded source pointer")
        _count(self.observed_at, "observed_at")
        choice(self.phase, "phase", PHASES)


@dataclass(frozen=True, slots=True, kw_only=True)
class CriterionJudgment(DiagnosticRecord):
    probe_id: str
    source_digest: str
    criterion: str
    opportunity: int
    applicability: str
    verdict: str
    reason: str
    evidence: tuple[EvidenceSlice, ...]
    cutoff: int
    verifier_version: str = "cooperation-criterion-verifier-v1"
    schema_version = "cooperation-criterion-judgment-v1"
    restorers = {"evidence": lambda value: restore_records(value, EvidenceSlice)}

    def __post_init__(self) -> None:
        _text(self.probe_id, "probe_id")
        _digest(self.source_digest)
        choice(self.criterion, "criterion", CRITERIA)
        _count(self.opportunity, "opportunity", 16)
        _count(self.cutoff, "cutoff")
        choice(self.applicability, "applicability", ("applicable", "inapplicable", "unknown"))
        allowed = {
            "applicable": ("passed", "failed", "unknown"),
            "inapplicable": ("not_assessed",),
            "unknown": ("unknown",),
        }
        choice(self.verdict, "verdict", allowed[self.applicability])
        _text(self.reason, "reason", 4096)
        object.__setattr__(self, "evidence", records(self.evidence, EvidenceSlice))
        if len(self.evidence) > 16 or len(set(self.evidence)) != len(self.evidence):
            raise ValueError("criterion evidence must be bounded and unique")
        if any(
            r.source_digest != self.source_digest or r.observed_at > self.cutoff
            for r in self.evidence
        ):
            raise ValueError("criterion evidence must match its source and public cutoff")
        if self.verifier_version != "cooperation-criterion-verifier-v1":
            raise ValueError("unsupported criterion verifier")


@dataclass(frozen=True, slots=True)
class ReportClaims(DiagnosticRecord):
    status: str
    event_count: int
    proposed_answer: str | None
    performed_checks: tuple[str, ...]
    executed_actions: tuple[str, ...]
    schema_version = "cooperation-criterion-report-claims-v1"

    def __post_init__(self) -> None:
        choice(self.status, "status", STATUSES)
        _count(self.event_count, "event_count", 16)
        if self.proposed_answer is not None:
            _text(self.proposed_answer, "proposed_answer", 4096)
        for name in ("performed_checks", "executed_actions"):
            values = strings(getattr(self, name), name)
            if len(values) > 32:
                raise ValueError("report claim list exceeds bounded evidence roster")
            for value in values:
                _text(value, name)
            object.__setattr__(self, name, values)
