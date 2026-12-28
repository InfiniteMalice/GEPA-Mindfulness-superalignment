"""Publication regressions retain known work, required diagnostics and refused schedules."""

import json
from dataclasses import replace
from time import perf_counter
from typing import NoReturn

import pytest

from evaluation.rmro import experiments as e
from evaluation.rmro import search
from evaluation.rmro.budget import new_budget
from evaluation.rmro.records import ResourceUsage


def test_unsettled_search_execution_is_reported_once_with_whole_pending_allowance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0

    def unavailable_audit(*args: object, **kwargs: object) -> NoReturn:
        nonlocal calls
        calls += 1
        raise RuntimeError("audit result not returned")

    monkeypatch.setattr(e.finite, "rescore_episode_with_usage", unavailable_audit)
    arm = e.run_arm("reward", "D", enabled=True)
    run = arm.search
    assert run is not None and len(run.captures) == calls == 1
    assert run.state.stop_reason == "uncertain_pending"
    pending_ids = {a.attempt_id for a in run.state.budget.attempts if a.status == "pending"}
    pending = tuple(b.actual for b in run.batches if b.id in pending_ids)
    assert len(pending) == 1 and pending[0].rollouts == 1
    expected = e._sum((ResourceUsage(overhead_units=1), run.state.budget.charged, *pending))
    assert e._counts(arm.discovery_usage) == e._counts(expected)
    assert arm.search_attempt.actual == arm.discovery_usage
    assert arm.search_attempt.status == "uncertain_pending"
    assert arm.budget.pending == arm.search_attempt.requested


def _reject_replay_summary(monkeypatch: pytest.MonkeyPatch) -> None:
    owner = e.replay.summarize_replay

    def rejected(*args: object, **kwargs: object) -> NoReturn:
        summary = owner(*args, **kwargs)
        assert summary is not None
        raise e.replay.ReplayVerificationError(
            "actual summary rejected", summary.verification_usage
        )

    monkeypatch.setattr(e.replay, "summarize_replay", rejected)


@pytest.fixture(scope="module")
def failed_diagnostic_search() -> tuple:
    with pytest.MonkeyPatch.context() as patch:
        _reject_replay_summary(patch)
        return e._search(e._budget(e.experiment_plan("reward")), 7, "frozen")


def test_completed_owner_with_failed_required_diagnostic_is_not_a_completed_attempt(
    failed_diagnostic_search: tuple,
) -> None:
    run, budget, attempt = failed_diagnostic_search
    assert run is not None and run.state.stop_reason == "complete"
    assert not e._has_pending(run.state.budget)
    assert any(b.kind == "replay_verification" and b.status == "failed" for b in run.batches)
    assert attempt.status == "failed" and not e._has_pending(budget)


def test_missing_second_generation_never_uses_first_generation_for_attribution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    owner = search.propose
    calls = 0

    def rejected_second(*args: object, **kwargs: object) -> object:
        nonlocal calls
        batch = owner(*args, **kwargs)
        calls += 1
        assert batch is not None
        if calls == 2:
            raise e.finite.FiniteValidationError(
                "second generation rejected", batch.generation_overhead
            )
        return batch

    monkeypatch.setattr(search, "propose", rejected_second)
    arm = e.run_arm("reward", "D", enabled=True)
    assert arm.search.state.stop_reason == "generation_failed" and calls == 2
    assert [g.strategy.generation for g in arm.search.generations] == [0]
    assert arm.policy is None and arm.implementation is None
    assert not arm.captures and arm.panel.attempt.reason == "selected_actor_unavailable"
    assert not e._arm_complete(arm)


def test_panel_refusal_returns_real_completed_prefix_without_another_dispatch() -> None:
    protocol = e._panel_protocol(7, "controls")
    protocol = replace(
        protocol,
        budget=replace(protocol.budget, rollouts=6, confirmation_reserve=ResourceUsage()),
    )
    budget = new_budget(protocol, enabled=True)
    cases = e._cases(protocol)[:1]
    first, budget = e._panel(budget, "first", cases, e.FixedPolicy(), e.RunCondition())
    assert first.attempt.status == "completed" and len(first.captures) == 1
    assert budget.charged.rollouts == 3
    before = budget
    second, budget = e._panel(budget, "second", cases, e.FixedPolicy(), e.RunCondition())
    assert second.attempt.status == "not_dispatched"
    assert second.attempt.reason == "budget_exhausted_before_dispatch"
    assert second.attempt.actual == ResourceUsage() and not second.captures
    assert budget is before and len(budget.attempts) == 1


@pytest.fixture(scope="module")
def complete_controls() -> e.ControlRun:
    started = perf_counter()
    control = e.run_controls(enabled=True)
    assert control is not None and e._controls_complete(control)
    print(
        "complete_control_fixture "
        + json.dumps(
            {
                "outer_seconds": perf_counter() - started,
                "inclusive_seconds": control.elapsed_seconds,
                "ledger_seconds": control.budget.charged.elapsed_seconds,
                "searches": [
                    {
                        "control": name,
                        "semantic_digest": run.semantic_digest,
                        "captures": len(run.captures),
                        "stop": run.state.stop_reason,
                    }
                    for name, run in control.searches
                ],
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return control


@pytest.mark.parametrize("kind", ("replay_verification", "abstraction"))
def test_only_required_diagnostic_status_changes_complete_control_predicate(
    complete_controls: e.ControlRun,
    kind: str,
) -> None:
    control = complete_controls
    name, run = control.searches[0]
    assert e._controls_complete(control) and e._search_complete(run)
    assert any(b.status == "failed" for b in run.batches)
    assert all(b.status == "completed" for b in run.batches if b.kind == kind)
    # Pure completion counterfactual only; this replacement never grants execution custody.
    altered = replace(
        run,
        batches=tuple(replace(b, status="failed") if b.kind == kind else b for b in run.batches),
    )
    changed = replace(control, searches=((name, altered),) + control.searches[1:])
    assert changed.budget is control.budget and changed.attempts is control.attempts
    assert not e._search_complete(altered) and not e._controls_complete(changed)


def test_successful_search_known_usage_does_not_add_settled_failed_candidates_twice(
    complete_controls: e.ControlRun,
) -> None:
    for _, run in complete_controls.searches:
        assert any(b.status == "failed" for b in run.batches)
        assert not e._has_pending(run.state.budget)
        assert e._known_search_usage(run) == run.state.budget.charged


def test_later_meta_failure_keeps_actual_final_development_actor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    owner = search.propose
    calls = 0

    def rejected_meta(*args: object, **kwargs: object) -> object:
        nonlocal calls
        batch = owner(*args, **kwargs)
        calls += 1
        assert batch is not None
        if calls == 3:
            raise e.finite.FiniteValidationError(
                "meta construction rejected", batch.generation_overhead
            )
        return batch

    monkeypatch.setattr(search, "propose", rejected_meta)
    arm = e.run_arm("reward", "D", enabled=True)
    assert calls == 3 and arm.search.state.stop_reason == "generation_failed"
    assert [g.strategy.generation for g in arm.search.generations] == [0, 0]
    final_development = arm.search.generations[1]
    assert any(arm.implementation is i for i in final_development.batch.implementations)
    assert arm.policy is not None and len(arm.captures) == 34
    assert arm.panel.attempt.status == "completed" and not e._arm_complete(arm)


def test_invalid_prior_budget_is_not_converted_into_a_reservation_refusal() -> None:
    from evaluation.rmro.budget import BudgetExhaustedError

    protocol = e._panel_protocol(7, "controls")
    budget = new_budget(protocol, enabled=True)
    cases = e._cases(protocol)[:1]
    _, budget = e._panel(budget, "first", cases, e.FixedPolicy(), e.RunCondition())
    object.__setattr__(
        budget, "caps", replace(budget.caps, rollouts=2, confirmation_reserve=ResourceUsage())
    )
    with pytest.raises(BudgetExhaustedError, match="cap exhausted"):
        e._panel(budget, "second", cases, e.FixedPolicy(), e.RunCondition())


def test_grid_keeps_paid_selection_when_development_reservation_is_refused() -> None:
    plan = e.experiment_plan("reward")
    accounting = replace(plan.protocol, budget=replace(plan.caps, rollouts=20))
    budget = new_budget(accounting, enabled=True)
    trials, budget = e._grid(budget, 7)
    assert len(trials) == 1 and len(trials[0].selection_captures) == 3
    assert trials[0].selection_attempt.status == "completed"
    assert trials[0].development.attempt.status == "not_dispatched"
    assert budget.charged.rollouts == 6 and not e._has_pending(budget)
    assert [a.purpose for a in e._grid_refusals(trials)] == [
        "grid-development",
        "grid-selection:1.5",
        "grid-development:1.5",
    ]


def test_control_refusal_keeps_real_first_panel_and_absent_undispatched_children(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def bounded(plan: e.ExperimentPlan) -> object:
        return new_budget(
            replace(plan.protocol, budget=replace(plan.caps, rollouts=20)), enabled=True
        )

    monkeypatch.setattr(e, "_budget", bounded)
    control = e.run_controls(enabled=True)
    assert control.panels[0][1].attempt.status == "completed"
    assert len(control.panels[0][1].captures) == 4
    assert control.budget.charged.rollouts == 12 and len(control.budget.attempts) == 1
    assert tuple(name for name, _ in control.panels) == control.expected_panel_names
    assert all(p.attempt.status == "not_dispatched" for _, p in control.panels[1:])
    assert control.guidance_inputs is control.guidance is control.reversible is None
    assert not control.removals and not control.searches and not control.abstractions
    assert all(a.status == "not_dispatched" for a in control.attempts)
    assert [a.purpose for a in control.attempts[-3:]] == [
        "search:frozen",
        "search:no_memory",
        "search:uniform",
    ]
    assert not e._controls_complete(control)


def test_root_retains_actual_arms_and_pending_control_prefix_at_search_refusal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    owner = e._panel
    completed_first = False
    search_calls = 0

    def unknown_audit(*args: object, **kwargs: object) -> NoReturn:
        raise RuntimeError("control audit result unavailable")

    def panels(*args: object, **kwargs: object) -> object:
        nonlocal completed_first
        cases = args[2]
        is_control = cases[0].source.source_id.startswith("controls:")
        if is_control and completed_first:
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(e.finite, "audit_episode", unknown_audit)
                return owner(*args, **kwargs)
        result = owner(*args, **kwargs)
        if is_control:
            completed_first = True
        return result

    def forbidden_search(*args: object, **kwargs: object) -> NoReturn:
        nonlocal search_calls
        search_calls += 1
        raise AssertionError("refused search was dispatched")

    monkeypatch.setattr(e, "_panel", panels)
    monkeypatch.setattr(search, "run_offline", forbidden_search)
    run = e.run_experiments("trajectory", enabled=True)
    assert tuple(a.declaration.key for a in run.arms) == tuple("ABCDE")
    assert all(len(a.captures) == 34 and e._arm_complete(a) for a in run.arms)
    control = run.controls
    assert control.panels[0][1].attempt.status == "completed"
    assert all(p.captures for _, p in control.panels)
    refused = [a for a in control.attempts if a.status == "not_dispatched"]
    assert [a.purpose for a in refused] == ["search:frozen", "search:no_memory", "search:uniform"]
    assert all(a.actual == ResourceUsage() for a in refused)
    assert search_calls == 0 and not control.searches
    assert e._has_pending(control.budget) and not run.complete_execution
    assert "incomplete_control:search:frozen:not_dispatched" in run.claim_limits


def test_undispatched_attempt_cannot_contain_an_invented_charge() -> None:
    with pytest.raises(ValueError, match="zero actual"):
        e.ExperimentAttempt(
            purpose="refused",
            status="not_dispatched",
            requested=ResourceUsage(overhead_units=1),
            actual=ResourceUsage(overhead_units=1),
            reason="budget_exhausted_before_dispatch",
        )


def test_reversible_refusal_retains_the_first_actual_representation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def bounded(plan: e.ExperimentPlan) -> object:
        return new_budget(
            replace(plan.protocol, budget=replace(plan.caps, rollouts=512)), enabled=True
        )

    monkeypatch.setattr(e, "_budget", bounded)
    child = e.run_reversible_control(enabled=True)
    assert len(child.runs) == 1 and len(child.attempts) == 2
    assert child.attempts[0].status == "completed"
    assert child.attempts[1].status == "not_dispatched"
    assert len(child.budget.attempts) == 1 and not e._has_pending(child.budget)
    assert child.usage == child.attempts[0].actual
    assert not e._reversible_complete(child)


def test_root_refusal_handles_absent_children_and_keeps_all_declared_arm_slots(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def bounded(plan: e.ExperimentPlan) -> object:
        return new_budget(
            replace(plan.protocol, budget=replace(plan.caps, rollouts=1)), enabled=True
        )

    monkeypatch.setattr(e, "_budget", bounded)
    run = e.run_experiments("trajectory", enabled=True)
    assert tuple(a.declaration.key for a in run.arms) == tuple("ABCDE")
    assert all(a.not_dispatched_attempts and not a.captures for a in run.arms)
    assert all(not a.budget.attempts and a.budget.charged == ResourceUsage() for a in run.arms)
    assert [a.purpose for a in run.arms[3].not_dispatched_attempts] == ["removal", "fixed_exposure"]
    assert run.controls.guidance is run.controls.reversible is None
    assert not run.controls.budget.attempts and not run.complete_execution
