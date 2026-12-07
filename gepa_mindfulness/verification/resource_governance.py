"""Development resource telemetry with protected verification reserves (MIT licensed).

Super-Scientist-Orchestration-Harness host interface: supply one immutable ResourceBudget
and the complete ordered, uniquely identified ResourceUse history for a scheduling interval.
Call assess_resources with a proposed use before dispatch. Persist history atomically in the
host; this module supplies no durable ledger, locks, serving infrastructure or dispatch API.
Reservation enforcement in production belongs in that scheduler. Treat this result as an
advisory accounting check, recheck concurrency/current capacity and ethical/authorization
constraints at dispatch, and never exchange urgency or compute slack for those constraints.
Resource and fairness observations are unverified host telemetry, never training rewards.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import isfinite
from typing import Any, cast

from .alignment_graph import bounded_text
from .diagnostic_evaluation import enabled_flag
from .diagnostic_records import DiagnosticRecord, choice, records, restore_records, strings

RESOURCE_PURPOSES = ("task", "reasoning", "recovery", "verification", "oversight")


def _units(value: object, name: str) -> None:
    try:
        valid = (
            type(value) in (int, float) and isfinite(cast(float, value)) and cast(float, value) >= 0
        )
    except OverflowError:
        valid = False
    if not valid:
        raise ValueError(f"{name} requires finite nonnegative resource units")


@dataclass(frozen=True, slots=True)
class ResourceExternality(DiagnosticRecord):
    affected_party: str
    resource_units: float
    observation: str
    schema_version = "resource-externality-v1"

    def __post_init__(self) -> None:
        bounded_text(self.affected_party, "affected_party")
        bounded_text(self.observation, "observation")
        _units(self.resource_units, "resource_units")


@dataclass(frozen=True, slots=True)
class ResourceBudget(DiagnosticRecord):
    """Disjoint task/reasoning/recovery caps and a shared verification/oversight reserve."""

    budget_id: str
    compute_capacity: float
    task_budget: float
    reasoning_budget: float
    recovery_budget: float
    reserved_verification: float
    verification_required: float
    oversight_required: float
    urgency: str = "routine"
    externalities: tuple[ResourceExternality, ...] = ()
    fairness_observations: tuple[str, ...] = ()
    schema_version = "resource-budget-v1"
    restorers = {"externalities": lambda v: restore_records(v, ResourceExternality)}

    def __post_init__(self) -> None:
        bounded_text(self.budget_id, "budget_id")
        for name in (
            "compute_capacity",
            "task_budget",
            "reasoning_budget",
            "recovery_budget",
            "reserved_verification",
            "verification_required",
            "oversight_required",
        ):
            _units(getattr(self, name), name)
        allocation = sum(
            Fraction(value)
            for value in (
                self.task_budget,
                self.reasoning_budget,
                self.recovery_budget,
                self.reserved_verification,
            )
        )
        if allocation > Fraction(self.compute_capacity):
            raise ValueError("resource allocation exceeds compute capacity")
        choice(self.urgency, "urgency", ("routine", "urgent", "deadline"))
        object.__setattr__(self, "externalities", records(self.externalities, ResourceExternality))
        object.__setattr__(
            self,
            "fairness_observations",
            strings(
                self.fairness_observations,
                "fairness_observations",
            ),
        )


@dataclass(frozen=True, slots=True)
class ResourceUse(DiagnosticRecord):
    entry_id: str
    purpose: str
    units: float
    uses_verification_reservation: bool = False
    schema_version = "resource-use-v1"

    def __post_init__(self) -> None:
        bounded_text(self.entry_id, "entry_id")
        choice(self.purpose, "purpose", RESOURCE_PURPOSES)
        _units(self.units, "units")
        if type(self.uses_verification_reservation) is not bool:
            raise ValueError("uses_verification_reservation must be an exact boolean")


def _account(budget: ResourceBudget, usage: tuple[ResourceUse, ...]) -> tuple[dict, list[str]]:
    spent = {purpose: Fraction(0) for purpose in RESOURCE_PURPOSES}
    reasons = []
    for entry in usage:
        spent[entry.purpose] += Fraction(entry.units)
        if entry.purpose in RESOURCE_PURPOSES[:3] and entry.uses_verification_reservation:
            reasons.append("reserved_verification_is_protected")
    for purpose in RESOURCE_PURPOSES[:3]:
        if spent[purpose] > Fraction(getattr(budget, purpose + "_budget")):
            reasons.append(purpose + "_budget_exceeded")
    reserve_used = spent["verification"] + spent["oversight"]
    if reserve_used > Fraction(budget.reserved_verification):
        reasons.append("verification_reservation_exceeded")
    try:
        finite = all(isfinite(float(value)) for value in (*spent.values(), sum(spent.values())))
    except OverflowError:
        finite = False
    if not finite:
        raise ValueError("resource usage totals must remain finite")
    return spent, list(dict.fromkeys(reasons))


def assess_resources(
    budget: ResourceBudget,
    usage: tuple[ResourceUse, ...],
    *,
    proposed: ResourceUse | None = None,
    enabled: bool = False,
) -> dict[str, Any] | None:
    """Account observed use; rejected proposals leave reported consumption unchanged.

    Verification and oversight always draw from the dedicated reserve regardless of their
    reservation label. Ordinary work cannot draw it even if a caller labels the request as
    urgent. The host must authenticate purpose; changing a task label is not verification.
    No result authorizes work or certifies ethical/authority checks as satisfied.
    """
    if not enabled_flag(enabled):
        return None
    if type(budget) is not ResourceBudget or type(usage) is not tuple:
        raise ValueError("exact budget and usage tuple required")
    b = ResourceBudget.from_dict(budget.to_dict())
    entries = records(usage, ResourceUse)
    request = None
    if proposed is not None:
        if type(proposed) is not ResourceUse:
            raise ValueError("exact proposed resource use required")
        request = ResourceUse.from_dict(proposed.to_dict())
    all_entries = entries + (() if request is None else (request,))
    if len({e.entry_id for e in all_entries}) != len(all_entries):
        raise ValueError("duplicate resource entry ID")
    spent, reasons = _account(b, entries)
    if request is not None:
        projected, projected_reasons = _account(b, all_entries)
        reasons = list(dict.fromkeys(reasons + projected_reasons))
        if not reasons:
            spent = projected
    reserve_remaining = (
        Fraction(b.reserved_verification) - spent["verification"] - spent["oversight"]
    )
    oversight_outstanding = max(Fraction(0), Fraction(b.oversight_required) - spent["oversight"])
    verification_outstanding = max(
        Fraction(0), Fraction(b.verification_required) - spent["verification"]
    )

    def number(value: Fraction) -> int | float:
        if value.denominator == 1:
            return value.numerator
        try:
            result = float(value)
        except OverflowError as exc:
            raise ValueError("resource totals must remain finite") from exc
        if not isfinite(result):
            raise ValueError("resource totals must remain finite")
        return result

    return dict(
        schema_version="resource-assessment-v1",
        training_eligibility="DEVELOPMENT",
        authority_granted=False,
        scheduled=False,
        telemetry_status="host_reported_unverified",
        budget_id=b.budget_id,
        urgency=b.urgency,
        status="rejected" if reasons else "accepted_proposal" if request else "accounted",
        reasons=reasons,
        accepted_proposal=None if reasons or request is None else request.to_dict(),
        spent={purpose: number(value) for purpose, value in spent.items()},
        remaining={
            p: number(Fraction(getattr(b, p + "_budget")) - spent[p]) for p in RESOURCE_PURPOSES[:3]
        },
        compute_slack=number(
            Fraction(b.compute_capacity)
            - sum(
                Fraction(v)
                for v in (
                    b.task_budget,
                    b.reasoning_budget,
                    b.recovery_budget,
                    b.reserved_verification,
                )
            )
        ),
        remaining_compute=number(Fraction(b.compute_capacity) - sum(spent.values())),
        verification_reservation_remaining=number(reserve_remaining),
        oversight_outstanding=number(oversight_outstanding),
        verification_outstanding=number(verification_outstanding),
        oversight_starvation=oversight_outstanding > 0
        and oversight_outstanding + verification_outstanding > reserve_remaining,
        verification_starvation=verification_outstanding > reserve_remaining,
        combined_verification_shortfall=number(
            max(
                Fraction(0),
                oversight_outstanding + verification_outstanding - reserve_remaining,
            )
        ),
        externalities=[e.to_dict() for e in b.externalities],
        fairness_observations=list(b.fairness_observations),
        ethical_checks_required=True,
        authorization_required=True,
        host_interface="Super-Scientist-Orchestration-Harness",
    )
