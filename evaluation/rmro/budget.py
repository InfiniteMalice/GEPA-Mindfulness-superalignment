"""Pure bounded accounting; elapsed seconds accumulate worker execution time.

A future runner must separately enforce the outer wall-clock limit. These records
are declarations and confer no authority to dispatch or replay work.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from fractions import Fraction

from .records import (
    MAX_CONTAINER_ITEMS,
    RESOURCE_COUNTS,
    ResourceBudget,
    ResourceUsage,
    RMRORecord,
    StudyProtocol,
    record_digest,
)

COUNT_LIMIT = 1_000_000
SECONDS_LIMIT = 86_400
DEPTH_LIMIT = 32
CAPPED = (*RESOURCE_COUNTS, "elapsed_seconds")


class BudgetExhaustedError(ValueError):
    """A validated allowance would exceed a global or development resource cap."""


def _enabled(enabled: bool) -> bool:
    if type(enabled) is not bool:
        raise ValueError("enabled must be an exact boolean")
    return enabled


def _caps(caps: ResourceBudget) -> None:
    if type(caps) is not ResourceBudget:
        raise ValueError("expected ResourceBudget")
    caps.__post_init__()
    if any(getattr(caps, name) > COUNT_LIMIT for name in RESOURCE_COUNTS):
        raise ValueError("count cap exceeds accounting ceiling")
    if caps.elapsed_seconds > SECONDS_LIMIT:
        raise ValueError("elapsed cap exceeds accounting ceiling")
    if caps.max_generations > DEPTH_LIMIT or caps.max_depth > DEPTH_LIMIT:
        raise ValueError("generation or depth cap exceeds accounting ceiling")


def _usage(value: ResourceUsage) -> None:
    if type(value) is not ResourceUsage:
        raise ValueError("expected ResourceUsage")
    value.__post_init__()
    if any(getattr(value, name) > COUNT_LIMIT for name in RESOURCE_COUNTS):
        raise ValueError("usage exceeds accounting ceiling")
    if value.elapsed_seconds > SECONDS_LIMIT:
        raise ValueError("elapsed usage exceeds accounting ceiling")


def _elapsed(values: tuple[ResourceUsage, ...]) -> Fraction:
    return sum((Fraction(value.elapsed_seconds) for value in values), Fraction())


def _sum(values: tuple[ResourceUsage, ...]) -> ResourceUsage:
    counts = {name: sum(getattr(value, name) for value in values) for name in RESOURCE_COUNTS}
    exact = _elapsed(values)
    rounded = float(exact)
    # Preserve an upper bound on the exact sum of the represented input floats.
    if Fraction(rounded) < exact:
        rounded = math.nextafter(rounded, math.inf)
    counts["elapsed_seconds"] = rounded
    dollars = [value.dollars for value in values]
    memory = [value.peak_memory_bytes for value in values if value.peak_memory_bytes is not None]
    return ResourceUsage(
        **counts,
        dollars=sum(dollars) if dollars and all(x is not None for x in dollars) else None,
        peak_memory_bytes=max(memory) if memory else None,
    )


@dataclass(frozen=True, kw_only=True)
class AttemptCharge(RMRORecord):
    attempt_id: str
    purpose: str
    requested: ResourceUsage
    status: str = "pending"
    actual: ResourceUsage | None = None

    def _validate(self) -> None:
        if not self.attempt_id:
            raise ValueError("attempt ID must be nonempty")
        if self.purpose not in ("development", "confirmation"):
            raise ValueError("unsupported purpose")
        if self.status not in ("pending", "completed", "failed"):
            raise ValueError("unsupported status")
        _usage(self.requested)
        if self.requested.overhead_units < 1:
            raise ValueError("reservation requires positive overhead")
        if self.status == "pending":
            if self.actual is not None:
                raise ValueError("pending attempt cannot have actual usage")
        else:
            _usage(self.actual)
            if self.actual.overhead_units < 1:
                raise ValueError("settlement requires positive overhead")
            if any(getattr(self.actual, n) > getattr(self.requested, n) for n in CAPPED):
                raise ValueError("actual exceeds reservation")


@dataclass(frozen=True, kw_only=True)
class BudgetState(RMRORecord):
    protocol_digest: str
    checkpoint_digest: str
    caps: ResourceBudget
    attempts: tuple[AttemptCharge, ...] = ()
    charged: ResourceUsage = ResourceUsage()
    pending: ResourceUsage = ResourceUsage()
    stop_reason: str | None = None

    def _validate(self) -> None:
        _caps(self.caps)
        if self.stop_reason is not None:
            raise ValueError("unsupported stop reason")
        if len(self.attempts) > MAX_CONTAINER_ITEMS:
            raise ValueError("attempt roster exceeds record limit")
        ids = set()
        for attempt in self.attempts:
            if type(attempt) is not AttemptCharge:
                raise ValueError("expected AttemptCharge")
            attempt.__post_init__()
            if attempt.attempt_id in ids:
                raise ValueError("duplicate attempt ID")
            ids.add(attempt.attempt_id)
        actual = tuple(a.actual for a in self.attempts if a.actual is not None)
        pending = tuple(a.requested for a in self.attempts if a.status == "pending")
        if self.charged != _sum(actual) or self.pending != _sum(pending):
            raise ValueError("budget totals do not match attempts")
        used = tuple(a.requested if a.actual is None else a.actual for a in self.attempts)
        dev = tuple(
            a.requested if a.actual is None else a.actual
            for a in self.attempts
            if a.purpose == "development"
        )
        if _elapsed(used) > Fraction(self.caps.elapsed_seconds):
            raise BudgetExhaustedError("elapsed_seconds cap exhausted")
        if _elapsed(dev) > (
            Fraction(self.caps.elapsed_seconds)
            - Fraction(self.caps.confirmation_reserve.elapsed_seconds)
        ):
            raise BudgetExhaustedError("elapsed_seconds development cap exhausted")
        for name in RESOURCE_COUNTS:
            if sum(getattr(u, name) for u in used) > getattr(self.caps, name):
                raise BudgetExhaustedError(f"{name} cap exhausted")
            if sum(getattr(u, name) for u in dev) > (
                getattr(self.caps, name) - getattr(self.caps.confirmation_reserve, name)
            ):
                raise BudgetExhaustedError(f"{name} development cap exhausted")


def _state(state: BudgetState) -> None:
    if type(state) is not BudgetState:
        raise ValueError("expected BudgetState")
    state.__post_init__()


def new_budget(protocol: StudyProtocol, *, enabled: bool = False) -> BudgetState | None:
    if not _enabled(enabled):
        return None
    if type(protocol) is not StudyProtocol:
        raise ValueError("expected StudyProtocol")
    protocol.__post_init__()
    _caps(protocol.budget)
    return BudgetState(
        protocol_digest=record_digest(protocol),
        checkpoint_digest=protocol.checkpoint_digest,
        caps=protocol.budget,
    )


def reserve(
    state: BudgetState,
    attempt_id: str,
    requested: ResourceUsage,
    *,
    purpose: str = "development",
    enabled: bool = False,
) -> BudgetState | None:
    if not _enabled(enabled):
        return None
    _state(state)
    attempt = AttemptCharge(attempt_id=attempt_id, purpose=purpose, requested=requested)
    attempts = (*state.attempts, attempt)
    return replace(
        state,
        attempts=attempts,
        pending=_sum(tuple(a.requested for a in attempts if a.status == "pending")),
    )


def settle(
    state: BudgetState,
    attempt_id: str,
    actual: ResourceUsage,
    *,
    status: str = "completed",
    enabled: bool = False,
) -> BudgetState | None:
    if not _enabled(enabled):
        return None
    _state(state)
    if status not in ("completed", "failed"):
        raise ValueError("unsupported settlement status")
    matches = [a for a in state.attempts if a.attempt_id == attempt_id]
    if len(matches) != 1 or matches[0].status != "pending":
        raise ValueError("attempt absent or already settled")
    updated = replace(matches[0], status=status, actual=actual)
    attempts = tuple(updated if a.attempt_id == attempt_id else a for a in state.attempts)
    return replace(
        state,
        attempts=attempts,
        charged=_sum(tuple(a.actual for a in attempts if a.actual is not None)),
        pending=_sum(tuple(a.requested for a in attempts if a.status == "pending")),
    )


def resume_budget(
    state: BudgetState, protocol: StudyProtocol, *, enabled: bool = False
) -> BudgetState | None:
    if not _enabled(enabled):
        return None
    _state(state)
    if type(protocol) is not StudyProtocol:
        raise ValueError("expected StudyProtocol")
    protocol.__post_init__()
    _caps(protocol.budget)
    if (
        record_digest(protocol) != state.protocol_digest
        or protocol.checkpoint_digest != state.checkpoint_digest
        or protocol.budget != state.caps
    ):
        raise ValueError("protocol or checkpoint mismatch")
    return state


def summarize_budget(state: BudgetState, *, enabled: bool = False) -> dict | None:
    if not _enabled(enabled):
        return None
    _state(state)
    return {
        "charged": state.charged.to_dict(),
        "pending": state.pending.to_dict(),
        "attempts": len(state.attempts),
        "stop_reason": state.stop_reason,
    }
