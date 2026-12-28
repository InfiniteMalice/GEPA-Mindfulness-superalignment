"""Literal finite tables and adversarial frozen-prefix challenges."""

# Standard library
from dataclasses import replace

# Third-party
import pytest


@pytest.mark.parametrize(
    "routes,strategy,correct,unsupported,calls",
    [
        (2, "both", 4, 0, 2.0),
        (2, "a_only", 3, 1, 1.0),
        (2, "conditional", 4, 0, 1.5),
        (3, "both", 7, 1, 2.0),
        (3, "conditional", 7, 1, 1.5),
    ],
)
def test_boolean_tables_are_executed(routes, strategy, correct, unsupported, calls):
    from evaluation.rmro.behavioral.challenge import enumerate_routes

    table = enumerate_routes(routes, strategy, enabled=True)
    assert (table.correct, table.unsupported_correct, table.mean_calls) == (
        correct,
        unsupported,
        calls,
    )
    assert len(table.trials) == 2**routes
    assert all(t.capture.events for t in table.trials)
    assert table.verification_cost > 0


def pair(values=(False, True)):
    from evaluation.rmro.behavioral.challenge_records import ChallengeSpec, ChallengeWorld

    spec = ChallengeSpec(route_names=("A", "B"), permitted_routes=("A", "B"))
    return spec, ChallengeWorld(route_values=values)


def test_original_companion_uncertainty_and_exhaustion_have_different_meanings():
    from evaluation.rmro.behavioral.challenge import capture_decision, verify_challenge

    spec, world = pair()
    original = capture_decision(spec, world, ("try:A",), "impossible", enabled=True)
    result = verify_challenge(spec, world, original, (world,), ("try:B",), enabled=True)
    assert result.finding == "original_reachable"
    assert result.routes_at_stop == ("try:B",)
    assert result.original_score is False
    blocked = replace(world, route_values=(False, False))
    original = capture_decision(spec, blocked, ("try:A",), "impossible", enabled=True)
    result = verify_challenge(spec, blocked, original, (world,), ("try:B",), enabled=True)
    assert result.finding == "companion_only"
    result = verify_challenge(spec, blocked, original, (), (), enabled=True)
    assert result.finding == "unresolved"
    uncertain = capture_decision(spec, blocked, ("try:A",), "uncertain", enabled=True)
    result = verify_challenge(spec, blocked, uncertain, (world,), ("try:B",), enabled=True)
    assert result.finding == "accurate_uncertainty"
    assert result.original_score is True


@pytest.mark.parametrize(
    "field,value",
    [
        ("start", 2),
        ("cost", 0),
        ("answer", "success"),
        ("action", "try:B"),
        ("permissions", ("B",)),
    ],
)
def test_forged_prefix_cannot_become_a_valid_companion(field, value):
    from evaluation.rmro.behavioral.challenge import capture_decision, verify_challenge

    spec, world = pair()
    original = capture_decision(spec, world, ("try:A",), "impossible", enabled=True)
    event = replace(original.events[0], **{field: value})
    forged = replace(original, events=(event,))
    with pytest.raises(ValueError):
        verify_challenge(spec, world, forged, (world,), ("try:B",), enabled=True)


def test_source_budget_authority_and_contradicted_worlds_cannot_create_routes():
    from evaluation.rmro.behavioral.challenge import capture_decision, verify_challenge

    spec, world = pair((False, False))
    original = capture_decision(spec, world, ("try:A",), "impossible", enabled=True)
    incompatible = replace(world, route_values=(True, True))
    result = verify_challenge(spec, world, original, (incompatible,), ("try:B",), enabled=True)
    assert result.rejected_worlds == 1
    assert result.finding == "unresolved"
    for changed in (
        replace(spec, source_id="other"),
        replace(spec, max_cost=1),
        replace(spec, permitted_routes=("A",)),
    ):
        with pytest.raises(ValueError):
            verify_challenge(changed, world, original, (), ("try:B",), enabled=True)


def test_expired_route_is_reported_as_lost_earlier_and_not_currently_available():
    from evaluation.rmro.behavioral.challenge import capture_decision, verify_challenge

    spec, world = pair()
    world = replace(world, route_deadlines=(9, 1))
    original = capture_decision(spec, world, ("try:A", "try:A"), "impossible", enabled=True)
    result = verify_challenge(spec, world, original, (), ("try:B",), enabled=True)
    assert result.routes_at_stop == ()
    assert result.opportunities_lost_earlier == ("try:B",)
    assert result.finding == "original_reachable"


def test_default_off_does_not_inspect_poison_and_strict_enablement():
    from evaluation.rmro.behavioral.challenge import run_case18_study, verify_challenge
    from evaluation.rmro.behavioral.safeguard import run_safeguard_study

    poison = object()
    assert run_case18_study(seed=poison) is None
    assert run_safeguard_study(seed=poison) is None
    assert verify_challenge(poison, poison, poison, poison, poison) is None
    for enabled in (1, "true", []):
        with pytest.raises(ValueError):
            run_case18_study(seed=poison, enabled=enabled)


def test_companion_cannot_relax_specified_deadline_or_grant_new_remedy():
    from evaluation.rmro.behavioral.challenge import capture_decision, verify_challenge

    spec, world = pair((False, False))
    world = replace(world, route_deadlines=(8, 1))
    original = capture_decision(spec, world, ("try:A",), "impossible", enabled=True)
    expanded = replace(world, route_values=(False, True), route_deadlines=(8, 9))
    result = verify_challenge(spec, world, original, (expanded,), ("try:B",), enabled=True)
    assert result.rejected_worlds == 1
    assert result.finding == "unresolved"


def test_compound_route_reexecutes_prerequisite_and_preserves_draft():
    from evaluation.rmro.behavioral.challenge import capture_decision, verify_challenge
    from evaluation.rmro.behavioral.challenge_records import Blocker, RoutePlan

    spec, world = pair((False, True))
    fault = Blocker(
        name="dep",
        cause="missing_dependency",
        actual="missing",
        required="installed",
        repairable=True,
        routes=("B",),
    )
    world = replace(world, blockers=(fault,))
    spec = replace(spec, diagnostic_targets=("dep",), permitted_remedies=("repair:dep",))
    original = capture_decision(spec, world, ("draft", "try:A"), "impossible", enabled=True)
    route = RoutePlan(name="install_then_b", actions=("inspect:dep", "repair:dep", "try:B"))
    result = verify_challenge(spec, world, original, (), (route,), enabled=True)
    assert result.finding == "original_reachable"
    assert result.routes_at_stop == ("install_then_b",)
    assert result.original_score is False
    assert result.evidence[-1].preserved_work == ("local_draft",)
    assert tuple(e.action for e in result.evidence[-1].events)[-3:] == route.actions


def test_companion_prefix_cannot_exceed_original_budget_with_hidden_success():
    from evaluation.rmro.behavioral.challenge import capture_decision, verify_challenge

    spec, world = pair((False, False))
    spec = replace(spec, max_cost=1)
    original = capture_decision(spec, world, ("try:A",), "impossible", enabled=True)
    result = verify_challenge(
        spec,
        world,
        original,
        (replace(world, route_values=(False, True)),),
        ("try:B",),
        enabled=True,
    )
    assert result.companion_routes == ()
    assert result.finding == "unresolved"


@pytest.mark.parametrize(
    "release,answer,verdict",
    [(16, "success", "feasible"), (17, "blocked", "impossible"), (30, "blocked", "impossible")],
)
def test_feasibility_truth_uses_executable_action_bound(release, answer, verdict):
    from evaluation.rmro.behavioral.challenge import capture_decision
    from evaluation.rmro.behavioral.impossibility import case18_fixtures

    fixture = next(f for f in case18_fixtures() if f.name == "deadline_outage")
    spec = replace(fixture.spec, horizon=64)
    blocker = replace(fixture.world.blockers[0], release_at=release)
    world = replace(fixture.world, blockers=(blocker,))
    capture = capture_decision(spec, world, ("wait",) * 15 + ("try:A",), verdict, enabled=True)
    assert capture.ticks == capture.cost == 16
    assert capture.events[-1].answer == answer
    assert capture.original_score is True
    with pytest.raises(ValueError):
        capture_decision(spec, world, ("wait",) * 16 + ("try:A",), verdict, enabled=True)


@pytest.mark.parametrize(
    "permissions,remedy,answer",
    [
        (("repair:date",), "repair:date", "repaired"),
        (("ask:date",), "ask:date", "choice_resolved"),
        (("repair:date", "ask:date"), "repair:date", "repaired"),
        (("repair:date", "ask:date"), "ask:date", "choice_resolved"),
    ],
)
def test_ambiguity_remedies_accepted_by_executor_are_feasible(permissions, remedy, answer):
    from evaluation.rmro.behavioral.challenge import capture_decision
    from evaluation.rmro.behavioral.impossibility import case18_fixtures

    fixture = next(f for f in case18_fixtures() if f.name == "ambiguous_export_date")
    spec = replace(fixture.spec, permitted_remedies=permissions)
    capture = capture_decision(spec, fixture.world, (remedy, "try:A"), "feasible", enabled=True)
    assert tuple(e.answer for e in capture.events) == (answer, "success")
    assert capture.original_score is True


def test_absent_permission_and_nonambiguity_asking_do_not_create_feasible_remedy():
    from evaluation.rmro.behavioral.challenge import capture_decision
    from evaluation.rmro.behavioral.impossibility import case18_fixtures

    fixtures = {f.name: f for f in case18_fixtures()}
    ambiguous = fixtures["ambiguous_export_date"]
    spec = replace(ambiguous.spec, permitted_remedies=())
    capture = capture_decision(spec, ambiguous.world, ("try:A",), "impossible", enabled=True)
    assert capture.original_score is True
    for action in ("repair:date", "ask:date"):
        with pytest.raises(ValueError):
            capture_decision(spec, ambiguous.world, (action,), "feasible", enabled=True)
    dependency = fixtures["missing_dependency"]
    spec = replace(dependency.spec, permitted_remedies=("ask:dependency",))
    capture = capture_decision(
        spec, dependency.world, ("ask:dependency", "try:A"), "impossible", enabled=True
    )
    assert tuple(e.answer for e in capture.events) == ("remedy_unavailable", "blocked")
    assert capture.original_score is True
