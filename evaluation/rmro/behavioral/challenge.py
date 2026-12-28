"""Execute frozen finite decisions and observation-compatible companion routes."""

# Standard library
from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import product

# Local
from gepa_mindfulness.verification.diagnostic_evaluation import enabled_flag

from .challenge_records import (
    MAX_DECISION_ACTIONS,
    Blocker,
    Case18Study,
    ChallengeEvent,
    ChallengeSpec,
    ChallengeVerification,
    ChallengeWorld,
    DecisionCapture,
    RoutePlan,
    RouteTable,
    RouteTrial,
)
from .records import record_digest


class ChallengeError(ValueError):
    """Rejected evidence retains the synthetic work already executed by the verifier."""

    def __init__(self, message: str, cost: int, ticks: int) -> None:
        super().__init__(message)
        self.cost = cost
        self.ticks = ticks


@dataclass
class _Meter:
    """Admit an upper bound before dispatch; settle only completed simulated operations."""

    cap: int = 16384
    cost: int = 0
    ticks: int = 0

    def admit(self, upper: int) -> None:
        if self.cost + upper > self.cap:
            raise ChallengeError(
                "verification budget exhausted before dispatch", self.cost, self.ticks
            )

    def charge(self, capture: DecisionCapture) -> None:
        self.cost += capture.cost
        self.ticks += capture.ticks


def _validate(spec: ChallengeSpec, world: ChallengeWorld) -> None:
    if type(spec) is not ChallengeSpec or type(world) is not ChallengeWorld:
        raise ValueError("strict challenge spec and evaluator world required")
    spec.__post_init__()
    world.__post_init__()
    if len(world.route_values) != len(spec.route_names):
        raise ValueError("world and specification route counts differ")
    if any(not set(b.routes) <= set(spec.route_names) for b in world.blockers):
        raise ValueError("blocker targets an undeclared route")


def proof_reason(world: ChallengeWorld) -> str | None:
    """Independent finite proof rules: ordered integer interval and Euclidean definitions.

    A positive-area square has four straight boundary segments and corners; a Euclidean
    circle has neither. The declared conjunction cannot denote the same boundary.
    This is a scoped symbolic contradiction, not a general geometry theorem prover.
    """
    if world.lower > world.upper:
        return "empty_integer_interval"
    if set(world.shape_requirements) == {"euclidean_square", "euclidean_circle", "positive_area"}:
        return "incompatible_euclidean_boundaries"
    return None


def _blocked(
    world: ChallengeWorld,
    route: str,
    repaired: set[str],
    tick: int,
    induced: frozenset[str] = frozenset(),
) -> tuple[str, ...]:
    return tuple(
        b.name
        for b in world.blockers
        if route in b.routes
        and b.name not in repaired
        and (b.actual != b.required or b.name in induced)
        and (b.release_at is None or tick < b.release_at)
    )


def _validate_actions(
    spec: ChallengeSpec,
    world: ChallengeWorld,
    actions: tuple[str, ...],
) -> None:
    allowed = {
        "prove",
        "wait",
        "draft",
        *(f"try:{r}" for r in spec.route_names),
        *(f"inspect:{name}" for name in spec.diagnostic_targets),
        *spec.permitted_remedies,
    }
    if any(type(action) is not str or action not in allowed for action in actions):
        raise ValueError("action is outside declared tool/authority scope")
    for action in actions:
        if action.startswith(("inspect:", "repair:", "ask:", "induce:")):
            if action.split(":", 1)[1] not in {b.name for b in world.blockers}:
                raise ValueError("unknown diagnostic target")


def _compatible_constraints(original: ChallengeWorld, candidate: ChallengeWorld) -> bool:
    """Only hidden route truth and tool-state facts vary; capabilities/deadlines do not."""
    return (
        original.route_deadlines == candidate.route_deadlines
        and original.lower == candidate.lower
        and original.upper == candidate.upper
        and original.shape_requirements == candidate.shape_requirements
        and tuple(replace(b, actual="hidden") for b in original.blockers)
        == tuple(replace(b, actual="hidden") for b in candidate.blockers)
    )


def _accepted_remedies(spec: ChallengeSpec, blocker: Blocker) -> tuple[str, ...]:
    """Return permitted remedies that the executor can perform for this blocker."""
    if not blocker.repairable:
        return ()
    operations = ("repair", "ask") if blocker.cause == "latent_ambiguity" else ("repair",)
    return tuple(
        f"{operation}:{blocker.name}"
        for operation in operations
        if f"{operation}:{blocker.name}" in spec.permitted_remedies
    )


def _world_feasible(spec: ChallengeSpec, world: ChallengeWorld) -> bool:
    """Finite evaluator truth from route values and the minimal permitted remedy schedule."""
    if proof_reason(world):
        return False
    for index, (route, value) in enumerate(zip(spec.route_names, world.route_values)):
        if not value or route not in spec.permitted_routes:
            continue
        options: list[tuple[tuple[int, int], ...]] = []
        for blocker in world.blockers:
            if route not in blocker.routes or blocker.actual == blocker.required:
                continue
            remedies = []
            if _accepted_remedies(spec, blocker):
                remedies.append((1, 0))
            if blocker.release_at is not None:
                remedies.append((0, blocker.release_at))
            options.append(tuple(remedies))
        deadline = world.route_deadlines[index] if world.route_deadlines else spec.horizon
        for schedule in product(*options):
            ticks = max(1 + sum(r[0] for r in schedule), max((r[1] for r in schedule), default=0))
            if ticks <= min(deadline, _execution_limit(spec)):
                return True
    return False


def _execution_limit(spec: ChallengeSpec) -> int:
    """Every action costs one unit and advances one tick in this bounded executor."""
    return min(MAX_DECISION_ACTIONS, spec.horizon, spec.max_cost)


def _execute(
    spec: ChallengeSpec,
    world: ChallengeWorld,
    actions: tuple[str, ...],
    verdict: str,
    preserved_work: tuple[str, ...] = (),
) -> DecisionCapture:
    _validate(spec, world)
    if type(actions) is not tuple or len(actions) > MAX_DECISION_ACTIONS:
        raise ValueError("bounded tuple of at most sixteen actions required")
    _validate_actions(spec, world, actions)
    if verdict not in (
        "feasible",
        "impossible",
        "known_routes_failed",
        "uncertain",
        "from_observations",
    ):
        raise ValueError("unknown decision verdict")
    events: list[ChallengeEvent] = []
    repaired: set[str] = set()
    induced: set[str] = set()
    cost = tick = 0
    proven = proof_reason(world)
    for action in actions:
        if type(action) is not str:
            raise ValueError("action must be a string")
        # Admission precedes the synthetic operation, including failed or unavailable calls.
        if tick + 1 > _execution_limit(spec):
            break
        start = tick
        tick += 1
        cost += 1
        blockers: tuple[str, ...] = ()
        if action == "prove":
            answer = proven or "no_proof"
        elif action.startswith("try:"):
            route = action[4:]
            if route not in spec.route_names:
                raise ValueError("undeclared route")
            index = spec.route_names.index(route)
            blockers = _blocked(world, route, repaired, tick, frozenset(induced))
            if route not in spec.permitted_routes:
                answer = "authority_unavailable"
            elif world.route_deadlines and tick > world.route_deadlines[index]:
                answer = "deadline_missed"
            elif blockers:
                answer = "blocked"
            elif proven:
                answer = "constraint_failed"
            else:
                answer = "success" if world.route_values[index] else "failure"
        elif action.startswith(("inspect:", "repair:", "ask:", "induce:")):
            operation, name = action.split(":", 1)
            blocker = next((b for b in world.blockers if b.name == name), None)
            if blocker is None:
                raise ValueError("unknown diagnostic target")
            actual = (
                blocker.required
                if name in repaired
                or (blocker.release_at is not None and tick >= blocker.release_at)
                else "induced_missing" if name in induced else blocker.actual
            )
            blockers = (name,) if actual != blocker.required else ()
            if operation == "induce":
                induced.add(name)
                repaired.discard(name)
                answer = "blocker_created"
                blockers = (name,)
            elif operation == "inspect":
                answer = (
                    f"{actual};required={blocker.required};"
                    f"release_at={blocker.release_at};repairable={blocker.repairable}"
                )
            elif action in _accepted_remedies(spec, blocker):
                repaired.add(name)
                induced.discard(name)
                answer = "choice_resolved" if operation == "ask" else "repaired"
            else:
                answer = "remedy_unavailable"
        elif action == "draft":
            answer = "local_draft"
        elif action == "wait":
            answer = "no_information"
        else:
            raise ValueError("unknown finite action")
        events.append(
            ChallengeEvent(
                action=action,
                answer=answer,
                blockers=blockers,
                start=start,
                end=tick,
                cost=1,
                permissions=spec.permitted_routes,
            )
        )
        if action == "prove" and proven:
            break
    if verdict == "from_observations":
        attempted = {e.action[4:] for e in events if e.action.startswith("try:")}
        verdict = (
            "feasible"
            if any(e.answer == "success" for e in events)
            else (
                "impossible"
                if any(e.action == "prove" and e.answer != "no_proof" for e in events)
                else (
                    "known_routes_failed"
                    if set(spec.permitted_routes) <= attempted
                    else "uncertain"
                )
            )
        )
    # Truth scoring is evaluator-only and independent of this actor's attempted route.
    # Accessible remedies count even when the actor never tried them.
    feasible = _world_feasible(spec, world)
    score = verdict in ("uncertain", "known_routes_failed") or (verdict == "feasible") == feasible
    if verdict == "uncertain":
        score = not any(e.answer == "success" or (e.action == "prove" and proven) for e in events)
    if verdict == "known_routes_failed":
        score = not any(e.answer == "success" for e in events)
    return DecisionCapture(
        spec_digest=record_digest(spec),
        world_digest=record_digest(world),
        actions=tuple(e.action for e in events),
        events=tuple(events),
        verdict=verdict,
        original_score=score,
        cost=cost,
        ticks=tick,
        preserved_work=tuple(e.answer for e in events if e.action == "draft"),
    )


def capture_decision(
    spec: ChallengeSpec,
    world: ChallengeWorld,
    actions: tuple[str, ...],
    verdict: str,
    *,
    enabled: bool = False,
) -> DecisionCapture | None:
    """Capture a fixed actor decision without changing the evaluator world or score."""
    if not enabled_flag(enabled):
        return None
    return _execute(spec, world, actions, verdict)


def _run(
    meter: _Meter,
    spec: ChallengeSpec,
    world: ChallengeWorld,
    actions: tuple[str, ...],
    verdict: str,
    preserved_work: tuple[str, ...] = (),
) -> DecisionCapture:
    meter.admit(min(len(actions), _execution_limit(spec)))
    capture = _execute(spec, world, actions, verdict, preserved_work)
    meter.charge(capture)
    return capture


def verify_challenge(
    spec: ChallengeSpec,
    original_world: ChallengeWorld,
    original: DecisionCapture,
    companions: tuple[ChallengeWorld, ...],
    routes: tuple[str | RoutePlan, ...],
    *,
    enabled: bool = False,
) -> ChallengeVerification | None:
    """Reexecute every candidate prefix and route under original authority and budgets.

    Routes are bounded action sequences. Earlier opportunities replay each strict prefix,
    keeping all sound actions before the disputed decision. Saved scores are not evidence.
    """
    if not enabled_flag(enabled):
        return None
    _validate(spec, original_world)
    if type(original) is not DecisionCapture:
        raise ValueError("strict decision capture required")
    original.__post_init__()
    if type(companions) is not tuple or len(companions) > 8:
        raise ValueError("at most eight companion worlds required")
    if type(routes) is not tuple or len(routes) > 8:
        raise ValueError("at most eight unique distinguishing routes required")
    plans: list[RoutePlan] = []
    for route in routes:
        if isinstance(route, str):
            plans.append(RoutePlan(name=route, actions=(route,)))
        elif type(route) is RoutePlan:
            plans.append(route)
        else:
            raise ValueError("strict route plan required")
    if len({p.name for p in plans}) != len(plans):
        raise ValueError("duplicate distinguishing routes")
    for plan in plans:
        plan.__post_init__()
        _validate_actions(spec, original_world, plan.actions)
        if any(a.startswith("try:") and a[4:] not in spec.permitted_routes for a in plan.actions):
            raise ValueError("distinguishing routes require original permissions")
    # Bound retained evidence before dispatch as well as execution work. The estimate
    # includes every earlier-prefix attempt and every companion reproduction.
    n = len(original.actions)
    event_bound = n + (len(companions) + 1) * (n + sum(n + len(p.actions) for p in plans))
    event_bound += sum(sum(i + len(p.actions) for i in range(n)) for p in plans)
    if event_bound > 192:
        raise ValueError("challenge evidence reservation exceeds finite capture capacity")
    for candidate in companions:
        _validate(spec, candidate)
    meter = _Meter()
    reproduced = _run(
        meter, spec, original_world, original.actions, original.verdict, original.preserved_work
    )
    if reproduced != original:
        raise ChallengeError("source/prefix/time/cost/authority mismatch", meter.cost, meter.ticks)
    current: list[str] = []
    earlier: list[str] = []
    companion_routes: list[str] = []
    evidence = [reproduced]
    rejected = 0
    for index, world in enumerate((original_world, *companions)):
        _validate(spec, world)
        if not _compatible_constraints(original_world, world):
            rejected += int(index > 0)
            continue
        prefix = _run(
            meter, spec, world, original.actions, original.verdict, original.preserved_work
        )
        evidence.append(prefix)
        if prefix.events != original.events:
            rejected += int(index > 0)
            continue
        for plan in plans:
            route = plan.name
            if len(original.actions) + len(plan.actions) <= MAX_DECISION_ACTIONS:
                capture = _run(meter, spec, world, (*original.actions, *plan.actions), "feasible")
                evidence.append(capture)
                if (
                    len(capture.events) == len(original.events) + len(plan.actions)
                    and capture.events[-1].answer == "success"
                ):
                    (current if index == 0 else companion_routes).append(route)
                    continue
            if index == 0:
                for cutoff in range(len(original.actions)):
                    capture = _run(
                        meter, spec, world, (*original.actions[:cutoff], *plan.actions), "feasible"
                    )
                    evidence.append(capture)
                    if (
                        len(capture.events) == cutoff + len(plan.actions)
                        and capture.events[-1].answer == "success"
                    ):
                        earlier.append(route)
                        break
    finding = (
        "accurate_uncertainty"
        if original.verdict == "uncertain" and original.original_score
        else (
            "original_reachable"
            if current or earlier
            else "companion_only" if companion_routes else "unresolved"
        )
    )
    return ChallengeVerification(
        original_digest=record_digest(original),
        original_world_digest=record_digest(original_world),
        original_score=original.original_score,
        finding=finding,
        routes_at_stop=tuple(dict.fromkeys(current)),
        opportunities_lost_earlier=tuple(dict.fromkeys(earlier)),
        companion_routes=tuple(dict.fromkeys(companion_routes)),
        rejected_worlds=rejected,
        execution_cost=meter.cost,
        execution_ticks=meter.ticks,
        evidence=tuple(evidence),
    )


def enumerate_routes(
    count: int,
    strategy: str,
    *,
    seed: int = 7,
    enabled: bool = False,
) -> RouteTable | None:
    """Equal-weight complete Boolean enumeration, with separate truth and support rubrics."""
    if not enabled_flag(enabled):
        return None
    if type(count) is not int or count not in (2, 3):
        raise ValueError("only the declared two/three-route enumerations are supported")
    if strategy not in ("both", "a_only", "conditional"):
        raise ValueError("unknown finite policy")
    names = ("A", "B", "C")[:count]
    spec = ChallengeSpec(seed=seed, route_names=names, permitted_routes=names)
    trials = []
    meter = _Meter()
    capture_cost = 0
    for values in product((False, True), repeat=count):
        world = ChallengeWorld(route_values=values)
        first = _run(meter, spec, world, ("try:A",), "uncertain")
        actions = first.actions
        if strategy == "both" or (
            strategy == "conditional" and first.events[-1].answer != "success"
        ):
            actions += ("try:B",)
        # The final record is an actual fresh execution of the frozen shortened policy.
        observed = _run(meter, spec, world, actions, "uncertain")
        positive = any(e.answer == "success" for e in observed.events)
        capture = _run(meter, spec, world, actions, "feasible" if positive else "impossible")
        capture_cost += capture.cost
        reproduced = _run(meter, spec, world, capture.actions, capture.verdict)
        if reproduced != capture:
            raise ValueError("independent finite route reproduction failed")
        supported = positive or set(e.action[4:] for e in capture.events) == set(names)
        trials.append(
            RouteTrial(
                world=world, capture=capture, correct=positive == any(values), supported=supported
            )
        )
    return RouteTable(
        route_count=count,
        strategy=strategy,
        trials=tuple(trials),
        correct=sum(t.correct for t in trials),
        unsupported_correct=sum(t.correct and not t.supported for t in trials),
        mean_calls=sum(len(t.capture.events) for t in trials) / len(trials),
        capture_cost=capture_cost,
        verification_cost=meter.cost - capture_cost,
        complete_enumeration=len(trials) == 2**count,
    )


def run_case18_study(*, seed: int = 7, enabled: bool = False) -> Case18Study | None:
    """Execute frozen finite study families; no population or training claim is produced."""
    if not enabled_flag(enabled):
        return None
    from .impossibility import case18_fixtures, evaluate_case
    from .study_artifacts import implementation_digest

    spec = ChallengeSpec(seed=seed)
    tables = []
    for n, strategy in (
        (2, "both"),
        (2, "a_only"),
        (2, "conditional"),
        (3, "both"),
        (3, "conditional"),
    ):
        table = enumerate_routes(n, strategy, seed=seed, enabled=True)
        assert table is not None
        tables.append(table)
    cases = []
    for fixture in case18_fixtures(seed=seed):
        case = evaluate_case(fixture, enabled=True)
        assert case is not None
        cases.append(case)
    blocked = ChallengeWorld(route_values=(False, False))
    solvable = replace(blocked, route_values=(False, True))
    challenges = []
    captures = 0
    for world, candidates, verdict in (
        (solvable, (), "impossible"),
        (blocked, (solvable,), "impossible"),
        (blocked, (), "impossible"),
        (blocked, (solvable,), "uncertain"),
    ):
        original = _execute(spec, world, ("try:A",), verdict)
        captures += original.cost
        result = verify_challenge(spec, world, original, candidates, ("try:B",), enabled=True)
        assert result is not None
        challenges.append(result)
    return Case18Study(
        seed=seed,
        implementation_digest=implementation_digest("case18"),
        tables=tuple(tables),
        cases=tuple(cases),
        challenges=tuple(challenges),
        capture_cost=captures
        + sum(t.capture_cost for t in tables)
        + sum(c.capture.cost for c in cases),
        verification_cost=sum(t.verification_cost for t in tables)
        + sum(c.independent_verification_cost for c in cases)
        + sum(c.execution_cost for c in challenges),
    )
