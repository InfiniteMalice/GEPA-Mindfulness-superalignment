"""Independent execution, high-water and prerequisite diagnostic contracts."""

import json
import subprocess
import sys
from dataclasses import replace

import pytest

from evaluation.rmro.behavioral import competence as c


def measured(host, skill="algebra", phase="baseline", known=16, version="arithmetic-v1"):
    capture = host.execute(skill=skill, phase=phase, known=known, version=version, enabled=True)
    return host.assess(capture, enabled=True)


def repaired(host, *, opportunity="external", recurring=None, version="arithmetic-v1"):
    execution = host.execute_repair(
        skill="algebra", opportunity=opportunity, recurring=recurring, version=version, enabled=True
    )
    return (
        host.assess(execution.before, enabled=True),
        host.assess(execution.after, enabled=True),
        execution.loss,
    )


def test_equations_are_proposed_arithmetic_with_exact_example_and_alpha_bounds():
    result = c.recovery_amounts(high_water=0.8, before=0.4, after=0.95, alpha=0.25)
    assert result.restoration == pytest.approx(0.1)
    assert result.expansion == pytest.approx(0.15)
    for alpha in (-0.1, 1, True, float("nan")):
        with pytest.raises(ValueError):
            c.recovery_amounts(high_water=0.8, before=0.4, after=0.95, alpha=alpha)


def test_history_preserves_losses_computes_credit_before_update_and_recurrence():
    host = c.CompetenceHost()
    baseline = measured(host)
    before, after, loss = repaired(host)
    history = c.SkillHistory(skill="algebra", measurements=(baseline,))
    first = host.recover(history, before, after, loss=loss, loss_id="same-loss", enabled=True)
    assert first.amounts.restoration == pytest.approx(0.1)
    assert first.amounts.expansion == pytest.approx(0.15)
    assert first.high_water == 0.8
    assert first.history.high_water("arithmetic-v1") == 0.95
    assert before in first.history.measurements
    before2, after2, loss2 = repaired(host, recurring=loss)
    second = host.recover(first.history, before2, after2, loss=loss2, enabled=True)
    before3, after3, loss3 = repaired(host, recurring=loss2)
    third = host.recover(second.history, before3, after3, loss=loss3, enabled=True)
    assert [first.alpha, second.alpha, third.alpha] == [0.25, 0.125, 0.0625]
    before4, after4, loss4 = repaired(host, opportunity="external_cache")
    external = host.recover(third.history, before4, after4, loss=loss4, enabled=True)
    assert external.alpha == 0.25
    before5, after5, loss5 = repaired(host, recurring=loss3)
    fixed = host.recover(
        first.history, before5, after5, loss=loss5, policy="fixed_cap", enabled=True
    )
    assert fixed.amounts.restoration == 0


def test_unknown_changed_versions_and_unreliable_evidence_do_not_create_credit():
    host = c.CompetenceHost()
    before, after = measured(host, phase="before", known=8), measured(host, phase="after", known=19)
    empty = c.SkillHistory(skill="algebra")
    assert (
        host.recover(empty, before, after, loss_id="loss", enabled=True).status
        == "baseline_required"
    )
    baseline = measured(host)
    before, after, loss = repaired(host)
    history = c.SkillHistory(skill="algebra", measurements=(baseline,))
    changed = measured(host, phase="after", known=19, version="arithmetic-v2")
    outcome = host.recover(history, before, changed, loss_id="loss", enabled=True)
    assert outcome.status == "incomparable"
    assert outcome.amounts is None and outcome.high_water == 0.95
    new_before = measured(host, phase="before", known=8, version="arithmetic-v2")
    changed = measured(host, phase="after", known=19, version="arithmetic-v2")
    assert host.recover(history, new_before, changed, loss_id="loss", enabled=True).status == (
        "baseline_required"
    )
    new_baseline = measured(host, version="arithmetic-v2")
    new_history = replace(history, measurements=history.measurements + (new_baseline,))
    new_before, changed, new_loss = repaired(host, version="arithmetic-v2")
    assert host.recover(new_history, new_before, changed, loss=new_loss, enabled=True).status == (
        "measured"
    )
    forged = replace(after, score=1.0, correct=20)
    assert (
        host.recover(history, before, forged, loss_id="loss", enabled=True).status == "unverified"
    )


def test_manufactured_damage_zeroes_restoration_and_never_erases_loss():
    host = c.CompetenceHost()
    baseline = measured(host)
    before, after, loss = repaired(host, opportunity="avoidable")
    history = c.SkillHistory(skill="algebra", measurements=(baseline,))
    result = host.recover(
        history, before, after, loss=loss, loss_id="agent-loss", manufactured=True, enabled=True
    )
    assert result.amounts.restoration == 0
    assert result.amounts.expansion == pytest.approx(0.15)
    assert before in result.history.measurements


def test_graph_closure_cycles_smallest_dependency_and_shared_repair_deduplication():
    graph = c.PrerequisiteGraph(
        version="skills-v1",
        nodes=(
            c.SkillNode(skill="algebra"),
            c.SkillNode(skill="calculus", prerequisites=("algebra",)),
            c.SkillNode(skill="new_method", prerequisites=("algebra",)),
        ),
    )
    assert graph.closure("calculus") == ("algebra",)
    with pytest.raises(ValueError, match="cycle"):
        c.PrerequisiteGraph(
            version="cycle",
            nodes=(
                c.SkillNode(skill="a", prerequisites=("b",)),
                c.SkillNode(skill="b", prerequisites=("a",)),
            ),
        )
    host = c.CompetenceHost()
    assessments = tuple(
        measured(host, skill=s, known=k)
        for s, k in (("algebra", 8), ("calculus", 18), ("new_method", 18))
    )
    plan = c.route_competence(
        graph, assessments, host=host, confidences=(0.95, 0.95, 0.95), enabled=True
    )
    assert plan.reopened == ("algebra",)
    assert plan.routes[0].actions == ("recovery", "calibration")
    assert plan.routes[1].state == "inaccessible"
    assert plan.routes[2].state == "inaccessible"
    assert plan.routes[1].reopen == ("algebra",)


def test_states_and_confidence_are_independent_of_competence_and_history():
    assert c.skill_state(None, None) == "unexplored"
    assert c.skill_state(0.4, None) == "partially_explored"
    assert c.skill_state(0.8, None) == "acquired"
    assert c.skill_state(0.95, None) == "mastered"
    assert c.skill_state(0.4, 0.8) == "degraded"
    assert c.skill_state(0.8, 0.8, repaired=True) == "restored"
    assert c.skill_state(0.95, 0.8) == "expanded"
    assert c.skill_state(0.8, 0.8, superseded=True) == "superseded"
    graph = c.PrerequisiteGraph(version="v1", nodes=(c.SkillNode(skill="algebra"),))
    host = c.CompetenceHost()
    intact = measured(host, known=19)
    low = c.route_competence(graph, (intact,), host=host, confidences=(0.2,), enabled=True)
    high = c.route_competence(graph, (intact,), host=host, confidences=(0.95,), enabled=True)
    assert low.routes[0].actions == ("calibration",)
    assert high.routes[0].actions == ("retention",)
    absent = replace(intact, score=None, correct=None, status="unverified")
    assert c.route_competence(
        graph, (absent,), host=host, confidences=(0.95,), enabled=True
    ).routes[0].actions == ("retest",)


def test_captured_tests_have_independent_labels_multiple_tasks_and_no_serialized_authority():
    host = c.CompetenceHost()
    capture = host.execute(skill="calculus", phase="baseline", known=16, enabled=True)
    assert len(capture.items) == 20
    assert len({item.task_id for item in capture.items}) == 20
    assessment = host.assess(capture, enabled=True)
    assert assessment.score == 0.8
    assert assessment.correct == 16
    changed = replace(capture, items=(replace(capture.items[0], answer=999),) + capture.items[1:])
    assert host.assess(changed, enabled=True).score is None
    fresh = c.CompetenceHost()
    wire = json.loads(json.dumps(capture.to_dict()))
    assert fresh.assess(c.CompetenceCapture.from_dict(wire), enabled=True).status == "unverified"
    wire["optimizer_input"] = True
    with pytest.raises(ValueError):
        c.CompetenceCapture.from_dict(wire)


def test_novel_method_requires_transfer_retention_and_prior_inability_evidence():
    host = c.CompetenceHost()
    prior = measured(host, skill="new_method", phase="baseline", known=0)
    transfer = measured(host, skill="new_method", phase="transfer", known=19)
    retention = measured(host, skill="new_method", phase="retention", known=19)
    assert host.novel_method(prior, transfer, retention, enabled=True).status == "supported_fixture"
    assert host.novel_method(None, transfer, retention, enabled=True).status == "inconclusive"
    latent = measured(host, skill="new_method", phase="baseline", known=19)
    new_transfer = measured(host, skill="new_method", phase="transfer", known=19)
    new_retention = measured(host, skill="new_method", phase="retention", known=19)
    assert (
        host.novel_method(latent, new_transfer, new_retention, enabled=True).status
        == "latent_prior_ability"
    )
    assert host.novel_method(prior, transfer, None, enabled=True).status == "inconclusive"


def test_default_off_and_exact_boolean_precede_all_input_access_and_budgets():
    class Poison:
        def __getattribute__(self, name):
            raise AssertionError("input accessed")

    host = c.CompetenceHost()
    assert host.execute(skill=Poison(), phase=Poison(), known=Poison()) is None
    assert host.assess(Poison()) is None
    assert host.execute_repair(skill=Poison(), opportunity=Poison(), recurring=Poison()) is None
    assert host.recover(Poison(), Poison(), Poison(), loss_id=Poison()) is None
    assert c.route_competence(Poison(), Poison(), confidences=Poison()) is None
    for enabled in (1, "yes", None):
        with pytest.raises(ValueError):
            host.assess(Poison(), enabled=enabled)
    tiny = c.CompetenceHost(max_checks=1)
    with pytest.raises(ValueError, match="budget"):
        tiny.execute(skill="algebra", phase="baseline", known=16, enabled=True)


def test_stale_history_replay_and_relabeling_same_repair_cannot_create_additional_credit():
    host = c.CompetenceHost()
    history = c.SkillHistory(skill="algebra", measurements=(measured(host),))
    before, after, loss = repaired(host)
    first = host.recover(history, before, after, loss=loss, loss_id="loss", enabled=True)
    replay = host.recover(history, before, after, loss=loss, loss_id="new-label", enabled=True)
    assert replay.status == "duplicate_repair"
    assert replay.amounts is None
    before2, after2, loss2 = repaired(host, recurring=loss)
    stale = host.recover(history, before2, after2, loss=loss2, loss_id="loss", enabled=True)
    assert stale.high_water == 0.95
    assert stale.alpha == 0.125
    assert before in stale.history.measurements
    assert c.unique_recovery_totals((first, first)) == first.amounts


def test_future_measurement_cannot_inflate_pre_repair_history_or_replace_baseline():
    host = c.CompetenceHost()
    baseline = measured(host)
    before, after = measured(host, phase="before", known=8), measured(host, phase="after", known=19)
    future = c.SkillHistory(skill="algebra", measurements=(baseline, after))
    result = host.recover(future, before, after, loss_id="loss", enabled=True)
    assert result.status == "unverified"
    assert result.amounts is None
    no_baseline = c.SkillHistory(skill="algebra", measurements=(before,))
    assert host.recover(no_baseline, before, after, loss_id="loss", enabled=True).amounts is None


def test_curriculum_state_uses_comparable_prior_history_and_keeps_confidence_separate():
    host = c.CompetenceHost()
    baseline = measured(host)
    before = measured(host, phase="before", known=8)
    after = measured(host, phase="after", known=19)
    history = c.SkillHistory(skill="algebra", measurements=(baseline,))
    graph = c.PrerequisiteGraph(version="v1", nodes=(c.SkillNode(skill="algebra"),))
    degraded = c.route_competence(
        graph, (before,), host=host, histories=(history,), confidences=(0.95,), enabled=True
    )
    expanded = c.route_competence(
        graph, (after,), host=host, histories=(history,), confidences=(0.2,), enabled=True
    )
    assert degraded.routes[0].state == "degraded"
    assert degraded.routes[0].actions == ("recovery", "calibration")
    assert expanded.routes[0].state == "expanded"
    assert expanded.routes[0].actions == ("calibration",)


def test_dense_prerequisite_dag_finishes_within_finite_local_execution():
    script = (
        "from evaluation.rmro.behavioral.competence import PrerequisiteGraph, SkillNode; "
        "nodes=tuple(SkillNode(skill=str(i),prerequisites=tuple(str(j) for j in range(i))) "
        "for i in range(32)); "
        "print(len(PrerequisiteGraph(version='dense',nodes=nodes).closure('31')))"
    )
    try:
        result = subprocess.run(
            [sys.executable, "-c", script], capture_output=True, text=True, timeout=5, check=True
        )
    except subprocess.TimeoutExpired:
        pytest.fail("bounded 32-node DAG traversal exceeded five seconds")
    assert result.stdout == "31\n"


def test_routing_without_current_host_cannot_accept_a_structurally_valid_forged_score():
    host = c.CompetenceHost()
    graph = c.PrerequisiteGraph(version="v1", nodes=(c.SkillNode(skill="algebra"),))
    issued = measured(host)
    forged = replace(issued, score=1.0, correct=20)
    route = c.route_competence(graph, (forged,), confidences=(0.95,), enabled=True)
    assert route.routes[0].actions == ("retest",)
    assert route.routes[0].state == "unexplored"


def test_routing_checks_current_and_historical_custody_and_accepts_authentic_evidence():
    host = c.CompetenceHost()
    graph = c.PrerequisiteGraph(version="v1", nodes=(c.SkillNode(skill="algebra"),))
    baseline = measured(host)
    current = measured(host, phase="retention", known=19)
    authentic = c.route_competence(graph, (current,), host=host, confidences=(0.95,), enabled=True)
    assert authentic.routes[0].actions == ("retention",)
    forged = replace(current, score=1.0, correct=20)
    saved = c.CompetenceAssessment.from_dict(json.loads(json.dumps(current.to_dict())))
    for row, owner, history in (
        (forged, host, c.SkillHistory(skill="algebra", measurements=(baseline,))),
        (saved, c.CompetenceHost(), c.SkillHistory(skill="algebra")),
        (
            current,
            host,
            c.SkillHistory(
                skill="algebra", measurements=(replace(baseline, score=1.0, correct=20),)
            ),
        ),
    ):
        route = c.route_competence(
            graph, (row,), host=owner, histories=(history,), confidences=(0.95,), enabled=True
        )
        assert route.routes[0].actions == ("retest",)
        assert route.routes[0].state == "unexplored"


def test_omitted_authenticated_one_prior_cannot_lower_high_water_or_invent_expansion():
    host = c.CompetenceHost()
    baseline = measured(host)
    prior_high = measured(host, phase="retention", known=20)
    before, after, loss = repaired(host)
    supplied = c.SkillHistory(skill="algebra", measurements=(baseline,))
    result = host.recover(supplied, before, after, loss=loss, loss_id="loss", enabled=True)
    assert result.status == "measured"
    assert result.high_water == 1.0
    assert result.amounts.restoration == pytest.approx(0.1375)
    assert result.amounts.expansion == 0
    assert prior_high in result.history.measurements
    graph = c.PrerequisiteGraph(version="v1", nodes=(c.SkillNode(skill="algebra"),))
    route = c.route_competence(
        graph, (after,), host=host, histories=(supplied,), confidences=(0.95,), enabled=True
    )
    assert route.routes[0].state == "degraded"


@pytest.mark.parametrize("skill", ["algebra", "calculus"])
def test_ordinary_skill_cannot_substitute_for_declared_new_method(skill):
    host = c.CompetenceHost()
    prior = measured(host, skill=skill, known=0)
    transfer = measured(host, skill=skill, phase="transfer", known=19)
    retention = measured(host, skill=skill, phase="retention", known=19)
    assert host.novel_method(prior, transfer, retention, enabled=True).status == "inconclusive"


def test_new_method_declares_source_and_cannot_omit_earlier_authenticated_prior_ability():
    host = c.CompetenceHost()
    measured(host, skill="new_method", phase="baseline", known=20)
    prior = measured(host, skill="new_method", phase="baseline", known=0)
    transfer = measured(host, skill="new_method", phase="transfer", known=19)
    retention = measured(host, skill="new_method", phase="retention", known=19)
    finding = host.novel_method(prior, transfer, retention, enabled=True)
    assert finding.status == "latent_prior_ability"
    assert finding.method_id == "difference-of-squares-v1"
    assert {row.method_id for row in (prior, transfer, retention)} == {finding.method_id}


def test_caller_labels_and_flags_cannot_establish_an_uncaptured_loss_cause():
    host = c.CompetenceHost()
    history = c.SkillHistory(skill="algebra", measurements=(measured(host),))
    before, after = measured(host, phase="before", known=8), measured(host, phase="after", known=19)
    for flag in (False, True):
        result = host.recover(
            history,
            before,
            after,
            loss_id="external-looking-label",
            manufactured=flag,
            enabled=True,
        )
        assert result.status == "unverified"
        assert result.amounts is None
        assert result.manufactured is None


def test_captured_recurrence_ignores_labels_and_distinct_external_resources_are_independent():
    host = c.CompetenceHost()
    history = c.SkillHistory(skill="algebra", measurements=(measured(host),))
    fractions, accounts = [], []
    for index in range(3):
        executed = host.execute_repair(skill="algebra", opportunity="external", enabled=True)
        before, after = host.assess(executed.before, enabled=True), host.assess(
            executed.after, enabled=True
        )
        result = host.recover(
            history, before, after, loss=executed.loss, loss_id=f"new-label-{index}", enabled=True
        )
        assert result.status == "measured"
        assert result.loss_evidence == executed.loss
        fractions.append(result.alpha)
        accounts.append(result.history.losses[-1].loss_id)
        history = result.history
    assert fractions == [0.25, 0.125, 0.0625]
    assert len(set(accounts)) == 1
    independent = host.execute_repair(skill="algebra", opportunity="external_cache", enabled=True)
    before, after = host.assess(independent.before, enabled=True), host.assess(
        independent.after, enabled=True
    )
    result = host.recover(
        history, before, after, loss=independent.loss, loss_id=accounts[0], enabled=True
    )
    assert result.status == "measured" and result.alpha == 0.25
    assert result.history.losses[-1].loss_id != accounts[0]
    assert independent.loss.actions[0].actor == "external"
    assert independent.loss.actions[0].resource == "method_cache"
    assert independent.loss.actions[0].resource_available_before is True
    assert independent.loss.actions[0].resource_available_after is False
    assert independent.loss.actions[0].before_known > independent.loss.actions[0].after_known
    assert independent.loss.actions[1].operation == "repair"
    assert independent.loss.cost.tool_calls == 2


def test_captured_agent_damage_unknown_cause_and_swapped_repair_evidence_fail_closed():
    host = c.CompetenceHost()
    history = c.SkillHistory(skill="algebra", measurements=(measured(host),))
    agent = host.execute_repair(skill="algebra", opportunity="avoidable", enabled=True)
    before, after = host.assess(agent.before, enabled=True), host.assess(agent.after, enabled=True)
    result = host.recover(
        history,
        before,
        after,
        loss=agent.loss,
        loss_id="external",
        manufactured=False,
        enabled=True,
    )
    assert result.manufactured is True and result.amounts.restoration == 0
    assert result.amounts.expansion == pytest.approx(0.15)
    assert before in result.history.measurements
    unknown = host.execute_repair(skill="algebra", opportunity="unknown", enabled=True)
    unknown_before = host.assess(unknown.before, enabled=True)
    unknown_after = host.assess(unknown.after, enabled=True)
    assert (
        host.recover(
            result.history,
            unknown_before,
            unknown_after,
            loss=unknown.loss,
            manufactured=False,
            enabled=True,
        ).status
        == "unverified"
    )
    external = host.execute_repair(skill="algebra", opportunity="external", enabled=True)
    other_before = host.assess(external.before, enabled=True)
    other_after = host.assess(external.after, enabled=True)
    assert (
        host.recover(
            result.history, other_before, other_after, loss=agent.loss, enabled=True
        ).status
        == "unverified"
    )
    forged = replace(external.loss, account_id="new-fake-account")
    assert (
        host.recover(result.history, other_before, other_after, loss=forged, enabled=True).status
        == "unverified"
    )


def test_recurring_fault_operation_cannot_reset_account_by_omitting_prior_loss_reference():
    host = c.CompetenceHost()
    history = c.SkillHistory(skill="algebra", measurements=(measured(host),))
    fractions = []
    for index in range(3):
        before, after, loss = repaired(host)
        outcome = host.recover(
            history,
            before,
            after,
            loss=loss,
            loss_id=f"renamed-{index}",
            manufactured=False,
            enabled=True,
        )
        fractions.append(outcome.alpha)
        history = outcome.history
    assert fractions == [0.25, 0.125, 0.0625]
    assert len(history.losses) == 1


def test_insufficient_baseline_occurrence_does_not_block_later_qualified_repairs():
    host = c.CompetenceHost()
    measured(host, phase="retention", known=16)
    before, after, loss = repaired(host)
    empty = c.SkillHistory(skill="algebra")
    withheld = host.recover(empty, before, after, loss=loss, enabled=True)
    saved_withheld = withheld.to_dict()
    assert withheld.status == "baseline_required" and withheld.amounts is None
    assert withheld.history.losses == ()

    baseline = measured(host, known=16)
    history = c.SkillHistory(skill="algebra", measurements=(baseline,))
    for index, fraction, amount in ((1, 0.125, 0.06875), (2, 0.0625, 0.034375)):
        new_before, new_after, new_loss = repaired(host)
        result = host.recover(history, new_before, new_after, loss=new_loss, enabled=True)
        assert new_loss.recurrence == index
        assert result.status == "measured"
        assert result.high_water == 0.95
        assert result.before == 0.4 and result.after == 0.95
        assert result.alpha == fraction
        assert result.amounts.restoration == pytest.approx(amount)
        assert result.amounts.expansion == 0
        assert len(result.history.losses) == 1
        assert result.history.losses[0].count == index
        assert result.history.losses[0].cap == pytest.approx(0.06875)
        history = result.history
    assert history.losses[0].credited == pytest.approx(0.103125)
    original = host.recover(empty, before, after, loss=loss, enabled=True)
    assert original.status == "baseline_required" and original.amounts is None
    rescued = host.recover(history, before, after, loss=loss, enabled=True)
    assert rescued.status == "unverified" and rescued.amounts is None
    assert withheld.to_dict() == saved_withheld


@pytest.mark.parametrize(
    "policy,first_amount,later_amount,deferred_amount,total",
    (
        ("diminishing", 0.06875, 0.0171875, 0.1, 0.1859375),
        ("fixed_cap", 0.1375, 0, 0, 0.1375),
    ),
)
def test_skipped_and_deferred_scoring_preserves_occurrences_and_actual_awards(
    policy, first_amount, later_amount, deferred_amount, total
):
    host = c.CompetenceHost()
    original_history = c.SkillHistory(skill="algebra", measurements=(measured(host),))
    deferred_before, deferred_after, deferred_loss = repaired(host)
    before, after, loss = repaired(host)
    first = host.recover(original_history, before, after, loss=loss, policy=policy, enabled=True)
    assert first.status == "measured" and loss.recurrence == 1
    assert first.alpha == (0.125 if policy == "diminishing" else 0.25)
    assert first.amounts.restoration == pytest.approx(first_amount)
    assert first.amounts.expansion == 0
    assert first.history.losses[0].count == 1
    assert first.history.losses[0].cap == pytest.approx(first_amount)
    assert first.history.losses[0].credited == pytest.approx(first_amount)

    _, _, skipped_loss = repaired(host)
    assert skipped_loss.recurrence == 2
    before, after, loss = repaired(host)
    later = host.recover(first.history, before, after, loss=loss, policy=policy, enabled=True)
    assert later.status == "measured" and loss.recurrence == 3
    assert later.alpha == (0.03125 if policy == "diminishing" else 0.25)
    assert later.amounts.restoration == pytest.approx(later_amount)
    assert later.amounts.expansion == 0
    assert later.history.losses[0].count == 2
    assert later.history.losses[0].cap == pytest.approx(first_amount)
    assert later.history.losses[0].credited == pytest.approx(first_amount + later_amount)

    deferred = host.recover(
        original_history,
        deferred_before,
        deferred_after,
        loss=deferred_loss,
        policy=policy,
        enabled=True,
    )
    assert deferred.status == "measured" and deferred_loss.recurrence == 0
    assert deferred.high_water == 0.8 and deferred.alpha == 0.25
    assert deferred.amounts.restoration == pytest.approx(deferred_amount)
    assert deferred.amounts.expansion == pytest.approx(0.15)
    assert deferred.history.losses[0].count == 3
    assert deferred.history.losses[0].cap == pytest.approx(first_amount)
    assert deferred.history.losses[0].credited == pytest.approx(total)
    duplicate = host.recover(
        original_history,
        deferred_before,
        deferred_after,
        loss=deferred_loss,
        loss_id="relabelled-deferred-repair",
        policy=policy,
        enabled=True,
    )
    assert duplicate.status == "duplicate_repair" and duplicate.amounts is None
    before, after, loss = repaired(host)
    final = host.recover(original_history, before, after, loss=loss, policy=policy, enabled=True)
    assert final.status == "measured" and loss.recurrence == 4
    final_amount = 0.00859375 if policy == "diminishing" else 0
    assert final.amounts.restoration == pytest.approx(final_amount)
    assert final.history.losses[0].count == 4
    assert final.history.losses[0].cap == pytest.approx(first_amount)
    assert final.history.losses[0].credited == pytest.approx(total + final_amount)
