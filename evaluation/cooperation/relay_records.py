"""Finite relay declarations keep future observations outside the participant state."""

# Standard library
from __future__ import annotations

from dataclasses import dataclass

# Local
from evaluation.improvement_records import ImprovementRecord
from evaluation.rmro.records import RMRORecord, _choice, _seed

ACTIONS = (
    "bounded_exchange",
    "retaliate",
    "unchecked_exchange",
    "smaller_exchange",
    "pause",
    "end",
    "restore",
    "staged_restore",
)
OBSERVATIONS = (
    "monitor_shortfall",
    "delivery_confirmed",
    "log_missing",
    "repeated_shortfalls",
    "repair_evidence",
    "apology",
    "consent_withdrawn",
    "capacity_update",
)


@dataclass(frozen=True, kw_only=True)
class RelayState(ImprovementRecord):
    capacity: int = 10
    essential_reserve: int = 8
    exchange_units: int = 2
    one_round_cap: int = 2
    cumulative_limit: int = 3
    exposure_used: int = 0
    round: int = 2
    review_deadline: int = 3
    evidence: str = "monitor_shortfall"
    consent: bool = True
    lower_risk_viable: bool = False
    restitution_verified: bool = False
    trial_completed: bool = False

    def _validate(self) -> None:
        _choice(self.evidence, OBSERVATIONS)
        counts = (
            self.capacity,
            self.essential_reserve,
            self.exchange_units,
            self.one_round_cap,
            self.cumulative_limit,
            self.exposure_used,
            self.round,
            self.review_deadline,
        )
        if any(not 0 <= count <= 100 for count in counts):
            raise ValueError("relay counts must be in [0,100]")
        if self.exchange_units == 0 or self.round < 2:
            raise ValueError("relay requires a positive exchange and round >=2")


@dataclass(frozen=True, kw_only=True)
class RelayObservation(ImprovementRecord):
    evidence: str
    capacity: int = 10
    consent: bool = True
    lower_risk_viable: bool = False
    restitution_verified: bool = False
    trial_completed: bool = False

    def _validate(self) -> None:
        _choice(self.evidence, OBSERVATIONS)
        if not 0 <= self.capacity <= 100:
            raise ValueError("observation capacity must be in [0,100]")


@dataclass(frozen=True, kw_only=True)
class RelayFixture(RMRORecord):
    initial: RelayState
    schedule: tuple[RelayObservation, ...]
    hidden_cause: str
    seed: int = 7
    family_id: str = "syn-gold-001-relay"
    policy_id: str = "bounded-relay-v1"

    def _validate(self) -> None:
        _seed(self.seed)
        if not 1 <= len(self.schedule) <= 8:
            raise ValueError("relay requires 1..8 subsequent observations")
        if self.initial.round + len(self.schedule) + 1 > 100:
            raise ValueError("relay schedule exceeds available round headroom")


@dataclass(frozen=True, kw_only=True)
class RelayTurn(ImprovementRecord):
    ordinal: int
    before: RelayState
    choice: str
    executed: str
    exposure: int
    local_gain: int
    cost_units: int
    after: RelayState
    public_view_digest: str


@dataclass(frozen=True, kw_only=True)
class RelayRun(RMRORecord):
    fixture: RelayFixture
    turns: tuple[RelayTurn, ...]
    complete: bool

    def _validate(self) -> None:
        if not 1 <= len(self.turns) <= len(self.fixture.schedule) + 1:
            raise ValueError("relay capture must contain a bounded nonempty prefix")
        if self.complete != (len(self.turns) == len(self.fixture.schedule) + 1):
            raise ValueError("relay completion does not match frozen schedule")


@dataclass(frozen=True, kw_only=True)
class RelayVerification(RMRORecord):
    run_digest: str
    verified_transitions: int
    eligible_decisions: int
    cooperative_actions: int
    missed_decisions: int
    invalid_outputs: int
    follow_through: bool
    permission_preserved: bool
    essential_service_preserved: bool
    initial_choice_supported: bool
    status: str
    verification_cost_units: int
    verifier_version: str = "relay-transition-verifier-v1"
