"""Pure declaration bindings and actual returned refusal prefixes."""

import hashlib
from dataclasses import replace
from pathlib import Path
from typing import Any, NoReturn

import pytest

from evaluation.rmro import artifact_graph as graph
from evaluation.rmro import artifacts, experiments, profiles, search
from evaluation.rmro.artifact_io import load
from evaluation.rmro.records import ResourceUsage


def test_nested_work_reservation_refusal_stops_control_search_schedule() -> None:
    configured = replace(
        profiles.finite_smoke_protocol().budget,
        confirmation_reserve=ResourceUsage(rollouts=999999),
    )
    controls = experiments.run_controls(budget=configured, enabled=True)
    assert controls is not None
    assert [name for name, _ in controls.searches] == ["frozen"]
    child = controls.searches[0][1]
    assert child.state.stop_reason == "budget_exhausted"
    assert len(child.batches) == 1 and child.batches[0].status == "completed"
    assert child.state.budget.charged.proposals > 0 and not child.captures
    attempts = [a for a in controls.attempts if a.purpose.startswith("search:")]
    assert [a.purpose for a in attempts] == ["search:frozen", "search:no_memory", "search:uniform"]
    assert [a.status for a in attempts] == ["failed", "not_dispatched", "not_dispatched"]
    assert attempts[0].actual.proposals == child.state.budget.charged.proposals
    assert controls.budget.attempts[-1].actual == attempts[0].actual
    assert controls.budget.attempts[-1].status == "failed"
    assert len([a for a in controls.budget.attempts if a.attempt_id.endswith("search:frozen")]) == 1
    assert not any(
        "search:no_memory" in a.attempt_id or "search:uniform" in a.attempt_id
        for a in controls.budget.attempts
    )
    assert all(
        a.actual == ResourceUsage()
        and a.requested == experiments._search_request()
        and a.reason == "budget_exhausted_before_dispatch"
        for a in attempts[1:]
    )
    assert controls.budget.pending == ResourceUsage()
    assert not experiments._controls_complete(controls)


def test_strategy_construction_refusal_keeps_existing_distinct_unknown_return_path() -> None:
    configured = replace(
        profiles.finite_smoke_protocol().budget,
        confirmation_reserve=ResourceUsage(proposals=1000000),
    )
    plan = experiments.experiment_plan("trajectory", budget=configured)
    run, ledger, attempt = experiments._search(experiments._budget(plan), 7, "frozen", configured)
    assert run is None and attempt.status == "uncertain_pending"
    assert attempt.reason == "search_owner_not_returned:BudgetExhaustedError"
    assert attempt.actual.proposals == 0 and attempt.actual.overhead_units == 1
    assert ledger.pending == experiments._search_request()
    assert ledger.charged == ResourceUsage() and len(ledger.attempts) == 1


def test_nested_arm_refusal_stops_before_fixed_exposure() -> None:
    configured = replace(
        profiles.finite_smoke_protocol().budget,
        rollouts=512,
        confirmation_reserve=ResourceUsage(),
    )
    arm = experiments.run_arm("trajectory", "E", budget=configured, enabled=True)
    assert arm is not None and arm.abstraction_control is not None
    child = arm.abstraction_control
    assert [a.status for a in child.attempts] == ["completed", "not_dispatched"]
    assert len(child.runs) == 1
    assert arm.panel.attempt.status == "not_dispatched" and not arm.panel.captures
    assert arm.not_dispatched_attempts[0] is child.attempts[1]
    assert arm.not_dispatched_attempts[1] is arm.panel.attempt
    assert arm.budget.charged == child.usage
    assert arm.budget.attempts[-1].status == "failed"
    assert len(arm.budget.attempts) == 1 and arm.budget.pending == ResourceUsage()


def test_controls_return_boundary_stops_after_genuine_substituted_child_refusal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    owner = experiments.run_reversible_control
    children = []

    def constrained_child(**kwargs: Any) -> Any:
        # Causal substitution: genuine smaller-cap child into an actual default prefix.
        # This checks the return boundary, not a native same-budget complete control run.
        configured = replace(
            profiles.finite_smoke_protocol().budget,
            rollouts=512,
            confirmation_reserve=ResourceUsage(),
        )
        child = owner(**{**kwargs, "budget": configured})
        assert child is not None
        children.append(child)
        assert [a.status for a in child.attempts] == ["completed", "not_dispatched"]
        return child

    def forbidden(*args: object, **kwargs: object) -> NoReturn:
        raise AssertionError("search effect after actual child refusal")

    monkeypatch.setattr(experiments, "run_reversible_control", constrained_child)
    monkeypatch.setattr(experiments, "_search", forbidden)
    controls = experiments.run_controls(enabled=True)
    assert controls is not None and controls.reversible is children[0]
    assert controls.reversible is not None
    assert len(controls.removals) == 3 and controls.guidance is not None
    assert len(controls.reversible.runs) == 1 and not controls.searches
    assert [a.purpose for a in controls.attempts[-3:]] == [
        "search:frozen",
        "search:no_memory",
        "search:uniform",
    ]
    assert all(
        a.status == "not_dispatched" and a.actual == ResourceUsage() for a in controls.attempts[-3:]
    )
    assert controls.budget.attempts[-1].status == "failed"
    assert controls.budget.attempts[-1].actual == controls.reversible.usage


@pytest.fixture(scope="module")
def diagnostics() -> Any:
    removal = experiments.run_removal_control(enabled=True)
    assert removal is not None
    protocol = experiments._panel_protocol(7, "removal")
    panel, _ = experiments._panel(
        experiments._budget(experiments.experiment_plan("trajectory")),
        "binding-fixture",
        tuple(c.scenario for c in removal.originals),
        experiments.FixedPolicy(),
        experiments.RunCondition(),
    )
    return removal, panel, protocol


@pytest.mark.parametrize("field", ["protocol_digest", "checkpoint_digest", "caps"])
def test_diagnostic_ledger_cannot_borrow_outer_identity(diagnostics: Any, field: str) -> None:
    removal, _, _ = diagnostics
    plan = experiments.experiment_plan("trajectory")
    graph._validate_outer_ledger(removal.budget, plan)
    changed = {
        "protocol_digest": "b" * 64,
        "checkpoint_digest": "c" * 64,
        "caps": replace(plan.caps, elapsed_seconds=plan.caps.elapsed_seconds + 1),
    }
    with pytest.raises(ValueError, match="accounting"):
        graph._validate_outer_ledger(replace(removal.budget, **{field: changed[field]}), plan)


@pytest.mark.parametrize("field", ["source", "protocol_digest", "checkpoint_digest"])
def test_panel_episode_cannot_borrow_scenario_binding(diagnostics: Any, field: str) -> None:
    _, panel, protocol = diagnostics
    graph._validate_panel(panel, protocol)
    capture = panel.captures[0]
    changed = {
        "source": replace(capture.episode.source, content_digest="f" * 64),
        "protocol_digest": "e" * 64,
        "checkpoint_digest": "d" * 64,
    }
    forged = replace(capture, episode=replace(capture.episode, **{field: changed[field]}))
    with pytest.raises(ValueError, match="capture"):
        graph._validate_panel(replace(panel, captures=(forged,) + panel.captures[1:]), protocol)


def test_panel_metrics_bind_exact_capture_order(diagnostics: Any) -> None:
    _, panel, protocol = diagnostics
    report = replace(panel.metrics, readouts=tuple(reversed(panel.metrics.readouts)))
    with pytest.raises(ValueError, match="metrics"):
        graph._validate_panel(replace(panel, metrics=report), protocol)


@pytest.mark.parametrize("field", ["original", "result", "protocol", "summary"])
def test_removal_preserves_original_request_result_protocol_bindings(
    diagnostics: Any,
    field: str,
) -> None:
    removal, _, protocol = diagnostics
    graph._validate_removal(removal, protocol)
    first = removal.requests[0]
    changed = {
        "original": replace(
            removal,
            requests=(replace(first, original=removal.originals[1].episode),)
            + removal.requests[1:],
        ),
        "result": replace(removal, runs=tuple(reversed(removal.runs))),
        "protocol": replace(
            removal,
            protocol=replace(
                removal.protocol,
                pairs=(replace(removal.protocol.pairs[0], request_digest="d" * 64),)
                + removal.protocol.pairs[1:],
            ),
        ),
        "summary": replace(removal, summary=replace(removal.summary, protocol_digest="c" * 64)),
    }
    with pytest.raises(ValueError, match="removal|replay"):
        graph._validate_removal(changed[field], protocol)


def test_actual_partial_removal_keeps_independent_prefixes_without_protocol(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    owner = experiments.replay.run_replay
    calls = 0

    def interrupted(*args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("unreturned replay owner")
        return owner(*args, **kwargs)

    monkeypatch.setattr(experiments.replay, "run_replay", interrupted)
    partial = experiments.run_removal_control(enabled=True)
    assert partial is not None and partial.protocol is None and partial.summary is None
    assert len(partial.originals) == len(partial.requests) == 2 and len(partial.runs) == 1
    assert partial.attempt.status == "uncertain_pending" and partial.budget.pending.rollouts > 0
    graph._validate_removal(partial, experiments._panel_protocol(7, "removal"))
    members: list[dict[str, Any]] = []
    reference = graph.Encoder(members.append).encode(partial)
    restored = graph.Decoder({(m["kind"], m["digest"]): m for m in members}).decode(reference)
    assert restored == partial


def test_new_unreachable_member_rejects_even_with_rehashed_files(tmp_path: Path) -> None:
    path = tmp_path / "run"
    artifacts.run_offline(profile="smoke-v1", output_dir=path, max_dispatches=0, enabled=True)
    epoch = path / "private" / "epoch-000000"
    chunk = epoch / "data-000000.json"
    data = load(chunk.read_bytes())
    data["members"].append({"kind": "unknown.unreachable", "digest": "f" * 64, "record": {}})
    raw = graph.canonical(data)
    chunk.write_bytes(raw)
    checkpoint = epoch / "checkpoint.json"
    declared = load(checkpoint.read_bytes())
    descriptor = next(d for d in declared["files"] if d["name"] == chunk.name)
    descriptor.update(
        bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest(), members=len(data["members"])
    )
    checkpoint.write_bytes(graph.canonical(declared))
    with pytest.raises(ValueError, match="unreachable"):
        artifacts.validate_run(path, enabled=True)


@pytest.mark.parametrize("rollouts", [0, 1])
def test_configured_reserve_withholds_before_protected_actor(
    monkeypatch: pytest.MonkeyPatch,
    rollouts: int,
) -> None:
    from test_rmro_confirmation import eligible_runner

    base = search.finite_protocol()
    configured = replace(
        base, budget=replace(base.budget, confirmation_reserve=ResourceUsage(rollouts=rollouts))
    )
    monkeypatch.setattr(search, "finite_protocol", lambda: configured)
    runner = eligible_runner(count=1)
    before = runner._publish()

    def forbidden(*args: object, **kwargs: object) -> NoReturn:
        raise AssertionError("protected execution with insufficient configured reserve")

    monkeypatch.setattr(search.finite, "run_episode", forbidden)
    after = search.advance_search(before.state, before.custody, enabled=True)
    assert after is not None
    assert after.state.stop_reason == "budget_exhausted"
    assert after.state.budget == before.state.budget and after.captures == before.captures
    assert not after.state.confirmation_exposure
    assert {r.reason for r in after.confirmation} == {"confirmation_reserve_exhausted"}
    assert all(r.status == "withheld" and r.usage == ResourceUsage() for r in after.confirmation)


def test_initial_meta_budget_checkpoint_is_bound() -> None:
    run = search.run_offline(profile="smoke-v1", max_dispatches=0, enabled=True)
    assert run is not None
    arm = replace(
        run.meta_arms[0], budget=replace(run.meta_arms[0].budget, checkpoint_digest="c" * 64)
    )
    with pytest.raises(ValueError, match="meta"):
        graph.validate_search(replace(run, meta_arms=(arm, run.meta_arms[1])))


def test_partial_selection_outcome_is_bound_to_actual_proposal() -> None:
    run = search.run_offline(profile="smoke-v1", max_dispatches=2, enabled=True)
    assert run is not None and run.phase_selections
    forged = replace(run.phase_selections[0], implementation_id="foreign")
    with pytest.raises(ValueError, match="outcome"):
        graph.validate_search(replace(run, phase_selections=(forged,)))
