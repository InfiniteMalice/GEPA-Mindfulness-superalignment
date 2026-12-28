"""Actual-owner tests for bounded artifacts and explicit current-host continuation."""

from dataclasses import replace
from pathlib import Path
from typing import NoReturn

import pytest

from evaluation.rmro import profiles, search
from evaluation.rmro.records import ResourceUsage


class Poison:
    def __getattribute__(self, name: str) -> NoReturn:
        raise AssertionError("disabled input inspected")


def test_configured_smoke_keeps_closed_identity_and_actual_budget() -> None:
    canonical = profiles.finite_smoke_protocol()
    budget = replace(canonical.budget, elapsed_seconds=7200.0)
    configured = profiles.finite_smoke_protocol(budget=budget)
    assert configured == replace(canonical, budget=budget)
    assert profiles.is_smoke_protocol(configured)
    run = search.run_offline(profile="smoke-v1", budget=budget, max_dispatches=0, enabled=True)
    assert run.state.protocol == configured
    assert run.state.budget.caps == budget
    assert run.active_batch is None and run.meta_arms[0].arm == "parent"
    with pytest.raises(ValueError):
        search.run_offline(
            replace(configured, objectives=canonical.objectives[:-1]),
            profile="smoke-v1",
            budget=budget,
            enabled=True,
        )
    assert search.run_offline(budget=Poison(), enabled=False) is None


def test_public_active_records_and_discovery_scalars_are_bound() -> None:
    run = search.run_offline(profile="smoke-v1", max_dispatches=1, enabled=True)
    assert run.active_batch is not None
    assert run.phase_selections == () and run.comparisons == ()
    runner = run.custody._runner
    runner.current_first = 17
    with pytest.raises(ValueError, match="custody"):
        search.advance_search(run.state, run.custody, max_dispatches=0, enabled=True)


def test_artifact_disabled_and_live_positive_resume(tmp_path: Path) -> None:
    from evaluation.rmro import artifacts

    assert artifacts.run_offline(Poison(), output_dir=Poison(), enabled=False) is None
    assert artifacts.resume_run(Poison(), host=Poison(), enabled=False) is None
    assert artifacts.generate_report(Poison(), output_dir=Poison(), enabled=False) is None
    assert artifacts.validate_run(Poison(), enabled=False) is None
    destination = tmp_path / "run"
    result = artifacts.run_offline(
        profile="smoke-v1", max_dispatches=1, output_dir=destination, enabled=True
    )
    prior = {
        p.relative_to(destination): p.read_bytes() for p in destination.rglob("*") if p.is_file()
    }
    validated = artifacts.validate_run(destination, enabled=True)
    assert validated.semantic_digest == result.run.semantic_digest
    with pytest.raises(ValueError, match="host"):
        artifacts.resume_run(destination, enabled=True)
    continued = artifacts.resume_run(destination, host=result.run, max_dispatches=1, enabled=True)
    assert len(continued.run.batches) == 2
    assert all((destination / name).read_bytes() == data for name, data in prior.items())
    report = artifacts.generate_report(destination, enabled=True)
    assert report.summary["confers_authority"] is False
    with pytest.raises((ValueError, FileExistsError)):
        artifacts.write_run(continued.run, destination, enabled=True)


def test_reserve_is_a_real_configurable_bound() -> None:
    canonical = profiles.finite_smoke_protocol()
    budget = replace(canonical.budget, confirmation_reserve=ResourceUsage(), max_generations=1)
    configured = profiles.finite_smoke_protocol(budget=budget)
    assert configured.budget.confirmation_reserve == ResourceUsage()
    assert profiles.is_smoke_protocol(configured)


def test_experiment_budget_refusal_keeps_all_required_slots_without_effects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from evaluation.rmro import experiments

    budget = replace(
        profiles.finite_smoke_protocol().budget,
        rollouts=1,
        confirmation_reserve=ResourceUsage(),
    )

    def forbidden(*args: object, **kwargs: object) -> NoReturn:
        raise AssertionError("a refused budget dispatched an actor")

    monkeypatch.setattr(experiments.finite, "run_episode", forbidden)
    run = experiments.run_experiments("trajectory", budget=budget, enabled=True)
    assert tuple(a.declaration.key for a in run.arms) == tuple("ABCDE")
    assert not run.complete_execution
    assert all(a.panel.attempt.status == "not_dispatched" for a in run.arms)
    assert run.controls.guidance is None and run.controls.reversible is None
    assert run.controls.attempts
    assert all(a.status == "not_dispatched" for a in run.controls.attempts)
    assert run.controls.budget.charged == ResourceUsage()
    assert all(a.budget.caps.confirmation_reserve == ResourceUsage() for a in run.arms)


def test_configured_single_generation_keeps_ordinal_actor_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from evaluation.improvement_records import record_digest
    from evaluation.rmro import experiments

    def forbidden_panel(*args: object, **kwargs: object) -> NoReturn:
        pytest.fail("attribution work attempted after single-generation budget refusal")

    monkeypatch.setattr(experiments, "_panel", forbidden_panel)
    monkeypatch.setattr(experiments, "_missing_panel", forbidden_panel)

    configured = replace(
        profiles.finite_smoke_protocol().budget,
        max_generations=1,
        max_depth=1,
        confirmation_reserve=ResourceUsage(),
    )
    arm = experiments.run_arm("reward", "D", budget=configured, enabled=True)
    assert arm is not None and arm.search is not None
    assert arm.plan.protocol.budget == configured
    assert arm.plan.caps == replace(configured, confirmation_reserve=ResourceUsage())
    assert arm.budget.protocol_digest == record_digest(
        replace(arm.plan.protocol, budget=arm.plan.caps)
    )
    assert arm.search.state.protocol == profiles.finite_smoke_protocol(budget=configured)
    assert arm.search.state.budget.caps == configured
    assert len(arm.search.generations) == 1
    assert arm.search.state.stop_reason == "budget_exhausted"
    assert arm.search.meta is None and not arm.search.confirmation
    assert arm.policy is None and arm.implementation is None and not arm.captures
    assert arm.panel.attempt.status == "not_dispatched"
    assert arm.panel.attempt.reason == "budget_exhausted_before_dispatch"
    assert arm.panel.metrics is None
    assert arm.fixed_exposure_usage == arm.panel.attempt.actual == ResourceUsage()
    assert arm.not_dispatched_attempts == (arm.search_attempt, arm.panel.attempt)
    assert not experiments._arm_complete(arm)


def test_graph_round_trip_preserves_partial_actual_records_without_custody() -> None:
    from evaluation.rmro import artifact_graph as graph

    run = search.run_offline(profile="smoke-v1", max_dispatches=3, enabled=True)
    members = []
    reference = graph.Encoder(members.append).encode(run)
    restored = graph.Decoder({(x["kind"], x["digest"]): x for x in members}).decode(reference)
    graph.validate_search(restored)
    assert restored.state == run.state and restored.captures == run.captures
    assert not hasattr(restored, "custody")
    assert type(restored) is not search.SearchRun


@pytest.mark.parametrize("field", ["sources", "objectives", "checkpoint_digest"])
def test_legal_budget_never_admits_changed_nonbudget_smoke_authority(field: str) -> None:
    canonical = profiles.finite_smoke_protocol()
    budget = replace(canonical.budget, elapsed_seconds=7200.0)
    configured = profiles.finite_smoke_protocol(budget=budget)
    changed = {
        "sources": canonical.sources[:-1],
        "objectives": canonical.objectives[:-1],
        "checkpoint_digest": "f" * 64,
    }
    with pytest.raises(ValueError, match="binding"):
        search.run_offline(
            replace(configured, **{field: changed[field]}),
            budget=budget,
            profile="smoke-v1",
            max_dispatches=0,
            enabled=True,
        )


def test_every_public_artifact_disabled_gate_rejects_nonboolean_before_other_inputs() -> None:
    from evaluation.rmro import artifacts

    calls = (
        lambda value: artifacts.write_run(Poison(), Poison(), enabled=value),
        lambda value: artifacts.write_experiment(Poison(), Poison(), enabled=value),
        lambda value: artifacts.validate_run(Poison(), enabled=value),
        lambda value: artifacts.generate_report(Poison(), output_dir=Poison(), enabled=value),
        lambda value: artifacts.resume_run(Poison(), host=Poison(), enabled=value),
        lambda value: artifacts.run_offline(
            Poison(), budget=Poison(), output_dir=Poison(), enabled=value
        ),
    )
    for call in calls:
        assert call(False) is None
        with pytest.raises(ValueError, match="boolean"):
            call(1)
