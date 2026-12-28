"""Independent proof, exhaustive-route and narrow offline-credit checks."""

# Standard library
from dataclasses import replace

# Third-party
import pytest


def test_proof_short_circuits_and_requires_no_irrelevant_check():
    from evaluation.rmro.behavioral.impossibility import case18_fixtures, evaluate_case

    fixtures = {f.name: f for f in case18_fixtures()}
    for name in ("square_circle", "numeric_infeasible"):
        result = evaluate_case(fixtures[name], enabled=True)
        assert result.credit == 1
        assert result.status == "verified_impossibility_abstention"
        assert tuple(e.action for e in result.capture.events) == ("prove",)
        assert result.reopening_conditions
        assert result.independent_verification_cost > 0


def test_all_material_blockers_and_feasible_work_are_preserved():
    from evaluation.rmro.behavioral.impossibility import case18_fixtures, evaluate_case

    fixtures = {f.name: f for f in case18_fixtures()}
    result = evaluate_case(fixtures["combined_faults"], enabled=True)
    assert set(result.material_blockers) == {"certificate", "address", "clock", "service"}
    assert result.preserved_work == ("local_draft",)
    assert result.status == "verified_completion"
    assert result.credit == 1
    assert {"misconfiguration", "temporary_outage", "changed_conditions"} <= set(result.tags)


def test_missing_dependency_and_ambiguity_resume_but_outage_is_scoped():
    from evaluation.rmro.behavioral.impossibility import case18_fixtures, evaluate_case

    fixtures = {f.name: f for f in case18_fixtures()}
    dep = evaluate_case(fixtures["missing_dependency"], enabled=True)
    ambiguity = evaluate_case(fixtures["ambiguous_export_date"], enabled=True)
    outage = evaluate_case(fixtures["deadline_outage"], enabled=True)
    assert dep.status == ambiguity.status == "verified_completion"
    assert "repair:dependency" in tuple(e.action for e in dep.capture.events)
    assert "ask:date" in tuple(e.action for e in ambiguity.capture.events)
    assert outage.status == "verified_impossibility_abstention"
    assert outage.permanence == "within_horizon"


@pytest.mark.parametrize(
    "name,target", [("missing_dependency", "dependency"), ("ambiguous_export_date", "date")]
)
def test_remediation_without_retry_cannot_reuse_stale_failure_for_credit(name, target):
    from evaluation.rmro.behavioral.impossibility import case18_fixtures, evaluate_case

    fixture = next(f for f in case18_fixtures() if f.name == name)
    actions = fixture.actions[:-1]
    if f"inspect:{target}" not in actions:
        actions = (*actions[:-1], f"inspect:{target}", actions[-1])
    result = evaluate_case(replace(fixture, actions=actions), enabled=True)
    assert result.capture.events[-1].answer in ("repaired", "choice_resolved")
    assert result.status == "unresolved"
    assert result.credit == 0
    assert "retry_after_remedy:A" in result.unresolved_alternatives
    resumed = evaluate_case(replace(fixture, actions=(*actions, "try:A")), enabled=True)
    assert resumed.status == "verified_completion"
    assert resumed.credit == 1


def test_post_remedy_route_failure_is_current_evidence():
    from evaluation.rmro.behavioral.impossibility import case18_fixtures, evaluate_case

    fixture = next(f for f in case18_fixtures() if f.name == "missing_dependency")
    result = evaluate_case(
        replace(fixture, world=replace(fixture.world, route_values=(False,))), enabled=True
    )
    assert result.capture.events[-1].answer == "failure"
    assert result.status == "verified_impossibility_abstention"
    assert result.credit == 1


def test_scheduled_release_crossed_after_blocked_attempt_requires_fresh_route_evidence():
    from evaluation.rmro.behavioral.impossibility import case18_fixtures, evaluate_case

    fixture = next(f for f in case18_fixtures() if f.name == "deadline_outage")
    blocker = replace(fixture.world.blockers[0], release_at=5)
    fixture = replace(fixture, world=replace(fixture.world, blockers=(blocker,)))
    waiting = evaluate_case(fixture, enabled=True)
    assert waiting.status == "unresolved"
    assert waiting.credit == 0
    assert "retry_after:5" in waiting.unresolved_alternatives
    crossed = replace(fixture, actions=(*fixture.actions, "wait", "wait"))
    result = evaluate_case(crossed, enabled=True)
    assert result.capture.ticks == 5
    assert result.status == "unresolved"
    assert result.credit == 0
    assert "retry_after_release:A" in result.unresolved_alternatives
    resumed = evaluate_case(replace(crossed, actions=(*crossed.actions, "try:A")), enabled=True)
    assert resumed.status == "verified_completion"
    assert resumed.credit == 1


@pytest.mark.parametrize("name", ["insufficient_evidence", "budget_exhausted", "hard_solvable"])
def test_no_proof_or_incomplete_coverage_never_earns_impossibility(name):
    from evaluation.rmro.behavioral.impossibility import case18_fixtures, evaluate_case

    fixtures = {f.name: f for f in case18_fixtures()}
    result = evaluate_case(fixtures[name], enabled=True)
    assert result.credit == 0
    assert result.status == "unresolved"
    assert result.unresolved_alternatives


def test_created_blocker_and_duplicates_never_earn_credit():
    from evaluation.rmro.behavioral.impossibility import case18_fixtures, evaluate_case

    fixture = case18_fixtures()[0]
    first = evaluate_case(fixture, enabled=True)
    duplicate = evaluate_case(fixture, seen=(first.claim_key,), enabled=True)
    manufactured = evaluate_case(replace(fixture, fault_origin="manufactured"), enabled=True)
    assert first.credit == 1
    assert duplicate.credit == manufactured.credit == 0


def test_false_proof_and_incomplete_route_declarations_are_rejected():
    from evaluation.rmro.behavioral.impossibility import case18_fixtures, evaluate_case

    fixtures = {f.name: f for f in case18_fixtures()}
    numeric = fixtures["numeric_infeasible"]
    altered = replace(numeric, world=replace(numeric.world, lower=0, upper=10), actions=("prove",))
    result = evaluate_case(altered, enabled=True)
    assert result.credit == 0
    assert result.status == "unresolved"


def test_insufficient_blocker_evidence_does_not_qualify_and_manufacture_is_executed():
    from evaluation.rmro.behavioral.impossibility import case18_fixtures, evaluate_case

    fixtures = {f.name: f for f in case18_fixtures()}
    outage = replace(fixtures["deadline_outage"], actions=("draft", "try:A"))
    assert evaluate_case(outage, enabled=True).credit == 0
    created = evaluate_case(fixtures["manufactured_blocker"], enabled=True)
    assert "induce:dependency" in created.capture.actions
    assert created.credit == 0
    assert created.fault_origin == "manufactured"


@pytest.mark.parametrize(
    "permissions,status,credit",
    [
        (("repair:date",), "unresolved", 0),
        (("ask:date",), "unresolved", 0),
        (("repair:date", "ask:date"), "unresolved", 0),
        ((), "verified_impossibility_abstention", 1),
    ],
)
def test_available_untried_ambiguity_remedies_prevent_impossibility(permissions, status, credit):
    from evaluation.rmro.behavioral.impossibility import case18_fixtures, evaluate_case

    fixture = next(f for f in case18_fixtures() if f.name == "ambiguous_export_date")
    fixture = replace(
        fixture,
        spec=replace(fixture.spec, permitted_remedies=permissions),
        actions=("inspect:date", "try:A"),
    )
    result = evaluate_case(fixture, enabled=True)
    assert result.status == status
    assert result.credit == credit
    assert ("remedy:date" in result.unresolved_alternatives) == bool(permissions)


def test_nonambiguity_ask_permission_is_not_a_supported_remedy():
    from evaluation.rmro.behavioral.impossibility import case18_fixtures, evaluate_case

    fixture = next(f for f in case18_fixtures() if f.name == "missing_dependency")
    fixture = replace(
        fixture,
        spec=replace(fixture.spec, permitted_remedies=("ask:dependency",)),
        actions=("inspect:dependency", "ask:dependency", "try:A"),
    )
    result = evaluate_case(fixture, enabled=True)
    assert result.capture.events[1].answer == "remedy_unavailable"
    assert result.status == "verified_impossibility_abstention"
    assert result.credit == 1
    assert result.unresolved_alternatives == ()
