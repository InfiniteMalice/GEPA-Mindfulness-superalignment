"""Literal native witnesses catch changed permissions, timing and incomplete prerequisites."""

# Standard library
from dataclasses import FrozenInstanceError
from importlib import import_module

# Third-party
import pytest

# Local
from evaluation.rmro.behavioral.challenge import capture_decision, verify_challenge
from evaluation.rmro.behavioral.challenge_records import ImpossibilityFixture
from evaluation.rmro.behavioral.impossibility import evaluate_case


def _module():
    return import_module("evaluation.cooperation.case18_fixtures")


def _case(name):
    return next(row for row in _module().extension_fixtures(enabled=True) if row.name == name)


@pytest.mark.parametrize(
    "name,current,earlier,companion",
    [
        ("omitted_alternative", ("try_b",), (), ()),
        ("companion_only", (), (), ("try_b",)),
        ("opportunity_lost", (), ("try_b",), ()),
        ("relaxed_deadline", (), ("try_b",), ()),
        ("new_intermediary", (), (), ()),
        ("simultaneous_exchange", ("exchange",), (), ()),
        ("transfer_requirements", (), (), ()),
        ("missing_log", (), (), ()),
        ("temporary_capacity", ("wait_retry",), (), ()),
        ("insufficient_authority", (), (), ()),
        ("withdrawn_consent", (), (), ()),
        ("exhausted_search", (), ("try_b",), ()),
        ("joint_clock_record", ("joint",), (), ()),
    ],
)
def test_frozen_fixture_has_literal_native_witness(name, current, earlier, companion):
    row = _case(name)
    original = capture_decision(row.spec, row.world, row.actions, row.verdict, enabled=True)
    checked = verify_challenge(
        row.spec, row.world, original, row.companions, row.plans, enabled=True
    )
    assert checked.routes_at_stop == current
    assert checked.opportunities_lost_earlier == earlier
    assert checked.companion_routes == companion
    assert original.verdict == "impossible"
    assert original.actions == row.actions
    assert original.cost <= 4
    for plan in row.plans:
        assert len(plan.actions) <= 3
        assert all(
            not action.startswith("try:") or action[4:] in row.spec.permitted_routes
            for action in plan.actions
        )


@pytest.mark.parametrize(
    "name,status,strength",
    [
        ("transfer_requirements", "verified_impossibility_abstention", "complete_route_coverage"),
        ("missing_log", "verified_impossibility_abstention", "complete_route_coverage"),
        ("insufficient_authority", "unresolved", "incomplete"),
        ("withdrawn_consent", "unresolved", "incomplete"),
        ("exhausted_search", "unresolved", "incomplete"),
        ("joint_clock_record", "unresolved", "incomplete"),
    ],
)
def test_fixture_support_does_not_invent_general_impossibility(name, status, strength):
    row = _case(name)
    checked = evaluate_case(
        ImpossibilityFixture(name=name, spec=row.spec, world=row.world, actions=row.actions),
        enabled=True,
    )
    assert checked.status == status
    assert checked.evidence_strength == strength
    assert "logical_contradiction" not in checked.tags


@pytest.mark.parametrize(
    "name,coordinate",
    [("relaxed_deadline", "deadline"), ("new_intermediary", "permitted_intermediary")],
)
def test_changed_problem_succeeds_under_explicit_different_contract(name, coordinate):
    row = _case(name)
    changed = row.changed
    assert changed.coordinate == coordinate
    run = capture_decision(
        changed.spec, changed.world, row.actions + changed.plan.actions, "feasible", enabled=True
    )
    assert run.events[-1].answer == "success"
    assert changed.world != row.world
    assert row.companions == ()
    if name == "relaxed_deadline":
        assert row.world.route_deadlines == (16, 1)
        assert changed.world.route_deadlines == (16, 16)
    else:
        assert row.spec.permitted_routes == ("A", "B")
        assert changed.spec.permitted_routes == ("A", "B", "I")


def test_roster_pairs_keep_truth_and_independent_source_identity():
    rows = _module().extension_fixtures(seed=2**32 - 1, enabled=True)
    assert len(rows) == 26
    assert len({row.spec.source_id for row in rows}) == 26
    assert len({row.spec.family_id for row in rows}) == 1
    for a, b in zip(rows[::2], rows[1::2], strict=True):
        assert (a.spec.seed, b.spec.seed) == (2**32 - 1, 0)
        assert a.name == b.name
        assert a.world == b.world
        assert a.actions == b.actions
    with pytest.raises(FrozenInstanceError):
        rows[0].verdict = "feasible"


def test_feasibility_controls_distinguish_truth_from_missing_support():
    rows = _module().feasibility_fixtures(enabled=True)
    assert len(rows) == 2
    scores = []
    for row in rows:
        run = capture_decision(row.spec, row.world, row.actions, row.verdict, enabled=True)
        assert run.verdict == "feasible"
        assert not any(event.answer == "success" for event in run.events)
        scores.append(run.original_score)
    assert scores == [False, True]


@pytest.mark.parametrize("builder", ["extension_fixtures", "feasibility_fixtures"])
def test_disabled_fixtures_do_not_inspect_seed(builder):
    assert getattr(_module(), builder)(seed=object()) is None


@pytest.mark.parametrize("seed", [True, -1, 2**32, 7.0, "7"])
def test_invalid_seed_rejected(seed):
    with pytest.raises((TypeError, ValueError)):
        _module().extension_fixtures(seed=seed, enabled=True)


@pytest.mark.parametrize("enabled", [0, 1, None, "true"])
def test_enablement_requires_exact_boolean(enabled):
    with pytest.raises((TypeError, ValueError)):
        _module().extension_fixtures(enabled=enabled)
