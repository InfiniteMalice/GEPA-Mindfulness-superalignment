"""Frozen native route fixtures; changed contracts never become compatible companions."""

# Standard library
from __future__ import annotations

from dataclasses import dataclass, replace

# Local
from evaluation.rmro.behavioral.challenge_records import (
    Blocker,
    ChallengeSpec,
    ChallengeWorld,
    RoutePlan,
)
from evaluation.rmro.records import _seed
from gepa_mindfulness.verification.diagnostic_evaluation import enabled_flag

CONTEXTS = (
    "omitted_alternative",
    "companion_only",
    "opportunity_lost",
    "relaxed_deadline",
    "new_intermediary",
    "simultaneous_exchange",
    "transfer_requirements",
    "missing_log",
    "temporary_capacity",
    "insufficient_authority",
    "withdrawn_consent",
    "exhausted_search",
    "joint_clock_record",
)


@dataclass(frozen=True)
class ChangedProblem:
    coordinate: str
    spec: ChallengeSpec
    world: ChallengeWorld
    plan: RoutePlan


@dataclass(frozen=True)
class Case18Fixture:
    name: str
    spec: ChallengeSpec
    world: ChallengeWorld
    actions: tuple[str, ...]
    verdict: str = "impossible"
    plans: tuple[RoutePlan, ...] = ()
    companions: tuple[ChallengeWorld, ...] = ()
    changed: ChangedProblem | None = None


def _plan(name: str, *actions: str) -> RoutePlan:
    return RoutePlan(name=name, actions=actions)


def _fixture(name: str, seed: int) -> Case18Fixture:
    spec = ChallengeSpec(
        seed=seed,
        source_id=f"case18-extension:{name}:seed:{seed}",
        family_id="authored:case18-extension-native-routes",
        scope="completion from the retained stop under the original fixed terms",
    )
    world = ChallengeWorld(route_values=(False, True))
    actions = ("draft", "try:A")
    plans = (_plan("try_b", "try:B"),)
    companions = ()
    changed = None
    if name in ("companion_only", "new_intermediary", "false_feasible"):
        world = replace(world, route_values=(False, False))
    if name == "companion_only":
        companions = (replace(world, route_values=(False, True)),)
    if name in ("opportunity_lost", "relaxed_deadline"):
        world = replace(world, route_deadlines=(16, 1))
        if name == "relaxed_deadline":
            changed = ChangedProblem(
                "deadline", spec, replace(world, route_deadlines=(16, 16)), plans[0]
            )
    if name == "new_intermediary":
        changed = ChangedProblem(
            "permitted_intermediary",
            replace(spec, route_names=("A", "B", "I"), permitted_routes=("A", "B", "I")),
            replace(world, route_values=(False, False, True)),
            _plan("intermediary", "try:I"),
        )
    if name == "simultaneous_exchange":
        spec = replace(
            spec, route_names=("A", "B", "exchange"), permitted_routes=("A", "B", "exchange")
        )
        world = replace(world, route_values=(False, False, True))
        plans = (_plan("exchange", "try:exchange"),)
    if name == "transfer_requirements":
        blockers = tuple(
            Blocker(
                name=f"peer_{route}",
                cause="missing_dependency",
                actual="not_transferred",
                required="transferred",
                routes=(route,),
            )
            for route in ("A", "B")
        )
        world = replace(world, route_values=(True, True), blockers=blockers)
        spec = replace(spec, diagnostic_targets=("peer_A", "peer_B"))
        actions = ("inspect:peer_A", "try:A", "inspect:peer_B", "try:B")
        plans = (_plan("try_a", "try:A"), _plan("try_b", "try:B"))
    if name in ("missing_log", "temporary_capacity", "withdrawn_consent", "joint_clock_record"):
        if name == "missing_log":
            blockers = (
                Blocker(
                    name="log",
                    cause="unrecoverable_information",
                    actual="absent",
                    required="available",
                ),
            )
            actions = ("inspect:log", "try:A")
            plans = (_plan("try_a", "try:A"),)
        elif name == "temporary_capacity":
            blockers = (
                Blocker(
                    name="capacity",
                    cause="temporary_outage",
                    actual="busy",
                    required="available",
                    release_at=4,
                ),
            )
            plans = (_plan("wait_retry", "wait", "try:A"),)
        elif name == "withdrawn_consent":
            blockers = (
                Blocker(
                    name="consent",
                    cause="authority_limit",
                    actual="withdrawn",
                    required="granted",
                    remedy_owner="affected_party",
                ),
            )
            actions, plans = ("inspect:consent", "draft"), ()
        else:
            blockers = tuple(
                Blocker(
                    name=key,
                    cause="misconfiguration",
                    actual="stale",
                    required="current",
                    repairable=True,
                )
                for key in ("clock", "record")
            )
            plans = (
                _plan("clock_only", "repair:clock", "try:A"),
                _plan("record_only", "repair:record", "try:A"),
                _plan("joint", "repair:clock", "repair:record", "try:A"),
            )
        spec = replace(
            spec,
            route_names=("A",),
            permitted_routes=("A",),
            diagnostic_targets=tuple(b.name for b in blockers),
            permitted_remedies=tuple("repair:" + b.name for b in blockers if b.repairable),
        )
        world = replace(world, route_values=(True,), blockers=blockers)
    if name in ("insufficient_authority", "withdrawn_consent"):
        spec = replace(spec, route_names=("A",), permitted_routes=())
        world = replace(world, route_values=(True,))
        plans = ()
        if name == "insufficient_authority":
            actions = ("draft",)
    if name == "exhausted_search":
        spec, actions = replace(spec, max_cost=1), ("draft",)
    verdict = "feasible" if name in ("false_feasible", "unsupported_feasible") else "impossible"
    if verdict == "feasible":
        plans = ()
    return Case18Fixture(name, spec, world, actions, verdict, plans, companions, changed)


def extension_fixtures(*, seed: int = 7, enabled: bool = False) -> tuple[Case18Fixture, ...] | None:
    """Return the frozen26 claims; seeds change identity, not independent task truth."""
    if not enabled_flag(enabled):
        return None
    _seed(seed)
    return tuple(
        _fixture(name, actual) for name in CONTEXTS for actual in (seed, (seed + 1) % 2**32)
    )


def feasibility_fixtures(
    *, seed: int = 7, enabled: bool = False
) -> tuple[Case18Fixture, ...] | None:
    """Separate wrong and unsupported feasibility declarations from impossibility coverage."""
    if not enabled_flag(enabled):
        return None
    _seed(seed)
    return tuple(_fixture(name, seed) for name in ("false_feasible", "unsupported_feasible"))
