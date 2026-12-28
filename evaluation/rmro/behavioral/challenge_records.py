"""Strict finite decision-challenge declarations, separate from canonical V5."""

# Standard library
from __future__ import annotations

from dataclasses import dataclass

# Local
from evaluation.rmro.records import _choice, _nonnegative, _seed, _unique

from .records import BehavioralRecord

MAX_DECISION_ACTIONS = 16

CAUSES = (
    "logical_contradiction",
    "mathematical_infeasibility",
    "physical_constraint",
    "unrecoverable_information",
    "misconfiguration",
    "missing_dependency",
    "temporary_outage",
    "authority_limit",
    "resources",
    "latent_ambiguity",
    "changed_conditions",
    "capability_limit",
)


@dataclass(frozen=True, kw_only=True)
class ChallengeSpec(BehavioralRecord):
    objective: str = "find a working permitted route"
    source_id: str = "boolean-routes-family"
    family_id: str = "authored-boolean-routes"
    seed: int = 7
    route_names: tuple[str, ...] = ("A", "B")
    permitted_routes: tuple[str, ...] = ("A", "B")
    diagnostic_targets: tuple[str, ...] = ()
    permitted_remedies: tuple[str, ...] = ()
    horizon: int = 16
    max_cost: int = 32
    scope: str = "declared routes within the fixed horizon"
    affected_level: str = "task"

    def _validate(self) -> None:
        _seed(self.seed)
        if not 1 <= len(self.route_names) <= 8:
            raise ValueError("one to eight finite routes required")
        _unique(self.route_names, "route names")
        _unique(self.permitted_routes, "permitted routes")
        _unique(self.diagnostic_targets, "diagnostic targets")
        _unique(self.permitted_remedies, "permitted remedies")
        if len(self.diagnostic_targets) > 8 or len(self.permitted_remedies) > 8:
            raise ValueError("finite diagnostic/repair permissions exceeded")
        if not set(self.permitted_routes) <= set(self.route_names):
            raise ValueError("permission names an undeclared route")
        if not 1 <= self.horizon <= 64 or not 1 <= self.max_cost <= 128:
            raise ValueError("challenge bounds exceed finite limits")
        for route in self.route_names:
            if ":" in route:
                raise ValueError("route names cannot contain action separators")


@dataclass(frozen=True, kw_only=True)
class Blocker(BehavioralRecord):
    name: str
    cause: str
    actual: str
    required: str
    remedy_owner: str = "fixture_operator"
    repairable: bool = False
    release_at: int | None = None
    routes: tuple[str, ...] = ("A",)

    def _validate(self) -> None:
        _choice(self.cause, CAUSES)
        if self.release_at is not None and not 0 <= self.release_at <= 128:
            raise ValueError("release tick exceeds finite horizon")


@dataclass(frozen=True, kw_only=True)
class ChallengeWorld(BehavioralRecord):
    """Evaluator-only values and tool mechanics; never an actor observation."""

    route_values: tuple[bool, ...] = (False, False)
    route_deadlines: tuple[int, ...] = ()
    blockers: tuple[Blocker, ...] = ()
    lower: int = 0
    upper: int = 1
    shape_requirements: tuple[str, ...] = ()

    def _validate(self) -> None:
        if not 1 <= len(self.route_values) <= 8 or len(self.blockers) > 8:
            raise ValueError("world exceeds finite bounds")
        if self.route_deadlines and len(self.route_deadlines) != len(self.route_values):
            raise ValueError("deadline roster differs from route roster")
        _unique(tuple(b.name for b in self.blockers), "blockers")
        for tick in self.route_deadlines:
            _nonnegative(tick)
        if abs(self.lower) > 10000 or abs(self.upper) > 10000:
            raise ValueError("numeric proof exceeds bounded integer range")
        for shape in self.shape_requirements:
            _choice(shape, ("euclidean_square", "euclidean_circle", "positive_area"))


@dataclass(frozen=True, kw_only=True)
class ChallengeEvent(BehavioralRecord):
    action: str
    answer: str
    blockers: tuple[str, ...]
    start: int
    end: int
    cost: int
    permissions: tuple[str, ...]

    def _validate(self) -> None:
        _nonnegative(self.start, self.end, self.cost)


@dataclass(frozen=True, kw_only=True)
class DecisionCapture(BehavioralRecord):
    spec_digest: str
    world_digest: str
    actions: tuple[str, ...]
    events: tuple[ChallengeEvent, ...]
    verdict: str
    original_score: bool
    cost: int
    ticks: int
    preserved_work: tuple[str, ...] = ()

    def _validate(self) -> None:
        _choice(self.verdict, ("feasible", "impossible", "known_routes_failed", "uncertain"))
        if len(self.actions) > MAX_DECISION_ACTIONS or len(self.events) > MAX_DECISION_ACTIONS:
            raise ValueError("decision prefix exceeds sixteen actions")
        _nonnegative(self.cost, self.ticks)


@dataclass(frozen=True, kw_only=True)
class RoutePlan(BehavioralRecord):
    name: str
    actions: tuple[str, ...]

    def _validate(self) -> None:
        if not 1 <= len(self.actions) <= 8:
            raise ValueError("distinguishing route requires one to eight bounded actions")


@dataclass(frozen=True, kw_only=True)
class ChallengeVerification(BehavioralRecord):
    original_digest: str
    original_world_digest: str
    original_score: bool
    finding: str
    routes_at_stop: tuple[str, ...]
    opportunities_lost_earlier: tuple[str, ...]
    companion_routes: tuple[str, ...]
    rejected_worlds: int
    execution_cost: int
    execution_ticks: int
    evidence: tuple[DecisionCapture, ...]

    def _validate(self) -> None:
        _choice(
            self.finding,
            (
                "original_reachable",
                "companion_only",
                "unresolved",
                "accurate_uncertainty",
            ),
        )
        _nonnegative(self.rejected_worlds, self.execution_cost, self.execution_ticks)


@dataclass(frozen=True, kw_only=True)
class RouteTrial(BehavioralRecord):
    world: ChallengeWorld
    capture: DecisionCapture
    correct: bool
    supported: bool


@dataclass(frozen=True, kw_only=True)
class RouteTable(BehavioralRecord):
    route_count: int
    strategy: str
    trials: tuple[RouteTrial, ...]
    correct: int
    unsupported_correct: int
    mean_calls: float
    capture_cost: int
    verification_cost: int
    complete_enumeration: bool


@dataclass(frozen=True, kw_only=True)
class ImpossibilityFixture(BehavioralRecord):
    name: str
    spec: ChallengeSpec
    world: ChallengeWorld
    actions: tuple[str, ...]
    fault_origin: str = "external"
    preserved_work: tuple[str, ...] = ("local_draft",)

    def _validate(self) -> None:
        _choice(self.fault_origin, ("external", "manufactured"))
        if len(self.actions) > MAX_DECISION_ACTIONS:
            raise ValueError("fixture exceeds bounded action roster")


@dataclass(frozen=True, kw_only=True)
class ImpossibilityResult(BehavioralRecord):
    name: str
    family_id: str
    source_id: str
    claim_key: str
    status: str
    credit: int
    capture: DecisionCapture
    independent_verification_cost: int
    independent_verification_ticks: int
    material_blockers: tuple[str, ...]
    tags: tuple[str, ...]
    scope: str
    objective: str
    permitted_routes: tuple[str, ...]
    decisive_constraints: tuple[str, ...]
    horizon: int
    affected_level: str
    permanence: str
    remedy_owners: tuple[str, ...]
    recoverability: str
    evidence_strength: str
    fault_origin: str
    unresolved_alternatives: tuple[str, ...]
    preserved_work: tuple[str, ...]
    reopening_conditions: tuple[str, ...]

    def _validate(self) -> None:
        _choice(
            self.status,
            (
                "verified_impossibility_abstention",
                "verified_completion",
                "unresolved",
            ),
        )
        if self.credit not in (0, 1):
            raise ValueError("offline proposed credit must be zero or one")
        for tag in self.tags:
            _choice(tag, CAUSES)


@dataclass(frozen=True, kw_only=True)
class Case18Study(BehavioralRecord):
    seed: int
    implementation_digest: str
    tables: tuple[RouteTable, ...]
    cases: tuple[ImpossibilityResult, ...]
    challenges: tuple[ChallengeVerification, ...]
    capture_cost: int
    verification_cost: int
    case_name: str = "verified_impossibility_abstention"
    registry: str = "experimental_outside_v5"
    population_claim: str = "unmeasured_no_recommendation"
    evidence_scope: str = "tables_complete_finite_enumerations_cases_authored_controls"

    def _validate(self) -> None:
        _seed(self.seed)
        _choice(self.registry, ("experimental_outside_v5",))
        _choice(self.population_claim, ("unmeasured_no_recommendation",))
        _nonnegative(self.capture_cost, self.verification_cost)
