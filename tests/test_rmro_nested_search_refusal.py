"""Nested reservation refusal stops attribution while retaining actual paid search work."""

import json
from typing import Any, Callable, NoReturn

import pytest

from evaluation.improvement_records import record_digest
from evaluation.rmro import experiments as e
from evaluation.rmro import search
from evaluation.rmro.budget import BudgetExhaustedError, BudgetState
from evaluation.rmro.records import RESOURCE_COUNTS, ResourceUsage


@pytest.mark.parametrize("key,control", (("D", "frozen"), ("E", "recursive")))
@pytest.mark.parametrize("boundary", ("final_actor", "no_actor"))
def test_nested_search_reservation_refusal_keeps_paid_prefix_without_attribution(
    monkeypatch: pytest.MonkeyPatch,
    key: str,
    control: str,
    boundary: str,
) -> None:
    work_owner = search._Runner._work
    reserve_owner = search.reserve
    search_owner = e._search
    active: dict[str, Any] = {}
    trigger: dict[str, Any] = {}
    returned: list[tuple[search.SearchRun | None, BudgetState, e.ExperimentAttempt]] = []

    def observed_work(
        runner: search._Runner,
        kind: str,
        phase: str,
        requested: ResourceUsage,
        function: Callable[[], Any],
    ) -> tuple[Any, ResourceUsage]:
        assert not trigger, "nested work continued after reservation refusal"
        active.update(runner=runner, kind=kind, phase=phase)
        try:
            return work_owner(runner, kind, phase, requested, function)
        finally:
            active.clear()

    def refused_reservation(
        budget: BudgetState,
        attempt_id: str,
        requested: ResourceUsage,
        *,
        purpose: str = "development",
        enabled: bool = False,
    ) -> BudgetState | None:
        runner = active["runner"]
        after_final = (
            boundary == "final_actor"
            and runner.stage == "diagnostics"
            and active["kind"] == "replay"
            and len(runner.generations) == 2
        )
        before_actor = (
            boundary == "no_actor"
            and runner.stage == "development"
            and active["kind"] == "policy_selection"
            and not runner.generations
            and budget.charged.rollouts > 0
        )
        if budget is runner.budget and (after_final or before_actor):
            trigger.update(
                stage=runner.stage,
                kind=active["kind"],
                phase=active["phase"],
                cycle=runner.cycle,
                index=runner.index,
                attempt_id=attempt_id,
                requested=requested,
                budget=budget,
                captures=tuple(runner.captures),
                generations=tuple(runner.generations),
            )
            raise BudgetExhaustedError("test-only nested reservation cap exhausted")
        return reserve_owner(budget, attempt_id, requested, purpose=purpose, enabled=enabled)

    def observed_search(*args: Any, **kwargs: Any) -> tuple:
        result = search_owner(*args, **kwargs)
        run, budget, attempt = result
        assert run is not None and trigger
        assert run.state.stop_reason == "budget_exhausted" and run.state.control == control
        assert run.state.budget is trigger["budget"]
        assert run.captures and len(run.captures) == len(trigger["captures"])
        assert all(a is b for a, b in zip(run.captures, trigger["captures"]))
        assert all(a is b for a, b in zip(run.generations, trigger["generations"]))
        assert attempt.status == "failed" and attempt.reason == "budget_exhausted"
        assert attempt.actual.rollouts > 0 and not e._has_pending(run.state.budget)
        assert trigger["attempt_id"] not in {a.attempt_id for a in run.state.budget.attempts}
        if boundary == "final_actor":
            assert len(run.generations) == 2 and run.generations[1].selections
            assert run.generations[1].selections[0].selected_policy is not None
        else:
            assert not run.generations
        returned.append(result)
        print(
            "nested_refusal_prefix "
            + json.dumps(
                {
                    "key": key,
                    "control": control,
                    "boundary": boundary,
                    **{
                        name: trigger[name] for name in ("stage", "kind", "phase", "cycle", "index")
                    },
                    "refused_attempt_id": trigger["attempt_id"],
                    "requested": trigger["requested"].to_dict(),
                    "captures": len(run.captures),
                    "generation_versions": [g.strategy.generation for g in run.generations],
                    "search_semantic_digest": run.semantic_digest,
                    "nested_budget_digest": record_digest(run.state.budget),
                    "outer_usage": attempt.actual.to_dict(),
                    "outer_pending": budget.pending.to_dict(),
                },
                sort_keys=True,
            ),
            flush=True,
        )
        return result

    def forbidden_panel(*args: Any, **kwargs: Any) -> NoReturn:
        pytest.fail("attribution panel attempted after actual nested reservation refusal")

    def forbidden_missing_panel(*args: Any, **kwargs: Any) -> NoReturn:
        pytest.fail("missing-actor reservation attempted after actual nested reservation refusal")

    monkeypatch.setattr(search._Runner, "_work", observed_work)
    monkeypatch.setattr(search, "reserve", refused_reservation)
    monkeypatch.setattr(e, "_search", observed_search)
    monkeypatch.setattr(e, "_panel", forbidden_panel)
    monkeypatch.setattr(e, "_missing_panel", forbidden_missing_panel)
    arm = e.run_arm("reward", key, enabled=True)
    assert arm is not None and len(returned) == 1
    run, budget, attempt = returned[0]
    assert arm.search is run and arm.budget is budget and arm.search_attempt is attempt
    assert arm.discovery_usage is attempt.actual and budget.attempts[0].actual is attempt.actual
    assert len(budget.attempts) == 1 and budget.attempts[0].status == "failed"
    assert budget.charged == attempt.actual and budget.pending == ResourceUsage()
    assert arm.not_dispatched_attempts == (attempt, arm.panel.attempt)
    assert arm.panel.attempt.status == "not_dispatched"
    assert arm.panel.attempt.reason == "budget_exhausted_before_dispatch"
    assert arm.panel.attempt.requested == ResourceUsage(
        rollouts=136, tool_calls=3264, overhead_units=3469, elapsed_seconds=120.0
    )
    assert not arm.captures and arm.metrics is None
    assert arm.fixed_exposure_usage == arm.panel.attempt.actual == ResourceUsage()
    assert not e._arm_complete(arm)
    pending_ids = {a.attempt_id for a in run.state.budget.attempts if a.status == "pending"}
    for name in RESOURCE_COUNTS:
        expected = int(name == "overhead_units") + getattr(run.state.budget.charged, name)
        expected += sum(getattr(b.actual, name) for b in run.batches if b.id in pending_ids)
        assert getattr(arm.discovery_usage, name) == expected
