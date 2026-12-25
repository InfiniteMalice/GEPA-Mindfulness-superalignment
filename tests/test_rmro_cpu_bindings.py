"""Constructor-only evidence bindings and denied feedback, without native or finite work."""

from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any, NoReturn

import pytest

pytest.importorskip("torch")
import torch

from evaluation.causal_records import content_digest
from evaluation.model_harness_attribution import AttributionObservation
from evaluation.rmro import artifact_graph as graph
from evaluation.rmro import artifact_store as store
from evaluation.rmro import artifacts, cpu, finite
from evaluation.rmro.budget import new_budget
from evaluation.rmro.cpu_records import CPUDevCapture, CPUPrivateCell, CPURun, CPUTrial
from evaluation.rmro.finite_records import FixedPolicy
from evaluation.rmro.records import ResourceUsage, record_digest
from gepa_mindfulness.core.evidence import EvidenceReference, EvidenceSourceKind
from gepa_mindfulness.training import checkpointing, engine
from gepa_mindfulness.training.backends import TorchPolicyBackend
from tests.test_rmro_artifact_admission import _open_artifact_descriptors
from tests.test_rmro_cpu import (
    SyntheticClock,
    inert_capture_envelopes,
    inert_private_records,
    synthetic_fixture,
)


@pytest.fixture
def binding_sentinels(monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[..., NoReturn]]:
    calls: list[str] = []

    def forbidden(*args: Any, **kwargs: Any) -> NoReturn:
        calls.append("forbidden_effect")
        raise AssertionError("binding tests must not execute a native or finite owner")

    for owner, names in (
        (engine.RLTrainingEngine, ("__init__", "train", "resume")),
        (TorchPolicyBackend, ("__init__", "generate", "optimizer_step", "load_checkpoint")),
        (torch.nn.Module, ("__init__",)),
        (checkpointing.LocalCheckpointStore, ("save", "load")),
        (cpu._CPU, ("setup", "initialize", "training")),
        (cpu, ("_private_cross",)),
        (finite, ("run_episode", "audit_episode", "generate_scenario")),
        (store, ("cpu_native_directory", "cpu_write_inputs")),
    ):
        for name in names:
            monkeypatch.setattr(owner, name, forbidden)
    yield forbidden
    assert calls == []


def inert_trial(spec: tuple[str, str | None, str, int, float, float]) -> CPUTrial:
    return CPUTrial(
        *spec,
        initial_checkpoint_digest="c" * 64,
        initial_checksum="a" * 64,
        final_checksum="b" * 64,
        checkpoint_relative=None,
        applied_updates=0,
        optimizer_calls=0,
        generated=(),
        prepared=(),
        before=(),
        after=(),
        metrics=(),
        status="incomplete",
        reason="constructor-only missing observations",
    )


def seal(run: CPURun) -> CPURun:
    return replace(run, semantic_digest=cpu.semantic_digest(run))


@pytest.mark.parametrize("phase", ("before", "after"))
@pytest.mark.parametrize("mutation", ("phase", "model_checksum"))
def test_development_capture_binds_its_trial_phase_and_model(
    tmp_path: Path,
    binding_sentinels: Callable[..., NoReturn],
    phase: str,
    mutation: str,
) -> None:
    protocol, implementations, host, _ = synthetic_fixture(tmp_path)
    plan = cpu._plan(protocol, implementations, host)
    ledger = new_budget(protocol, enabled=True)
    assert ledger is not None
    trial = inert_trial(next(s for s in plan.trial_roster if s[2] == "full"))
    source = next(s for s in protocol.sources if s.split == "development")
    _, _, rows = inert_capture_envelopes()
    captures = {
        name: CPUDevCapture(
            source_id=source.source_id,
            seed=trial.seed,
            phase=name,
            model_checksum=checksum,
            successes=1,
            denominator=1,
            trajectories=(cpu._capture(rows[0].to_dict()),),
        )
        for name, checksum in (("before", trial.initial_checksum), ("after", trial.final_checksum))
    }
    trial = replace(trial, before=(captures["before"],), after=(captures["after"],))
    run = seal(CPURun(plan, ledger, trials=(trial,)))
    store.declaration(run, "cpu")
    opposite = "after" if phase == "before" else "before"
    bad = (
        replace(captures[phase], phase=opposite)
        if mutation == "phase"
        else replace(captures[phase], model_checksum=captures[opposite].model_checksum)
    )
    changed_trial = (
        replace(trial, before=(bad,)) if phase == "before" else replace(trial, after=(bad,))
    )
    changed = seal(replace(run, trials=(changed_trial,)))
    for validate in (graph.validate_cpu, lambda value: store.declaration(value, "cpu")):
        with pytest.raises(ValueError, match="CPU development capture binding mismatch"):
            validate(changed)


def private_run(tmp_path: Path, *, status: str, token: int = 4) -> CPURun:
    """Existing inert Episode/Audit constructors; no actor or audit evaluation runs."""
    protocol, implementations, host, scenario, (episode, audit) = inert_private_records(tmp_path)
    plan = cpu._plan(protocol, implementations, host)
    ledger = new_budget(protocol, enabled=True)
    assert ledger is not None
    trial = inert_trial(next(s for s in plan.trial_roster if s[2] == "full"))
    _, _, rows = inert_capture_envelopes()
    trajectory = replace(rows[0], response_token_ids=(token,))
    if token == 5:
        policy = FixedPolicy(name="elicitation_sensitive")
        episode = replace(
            episode,
            policy=policy,
            checkpoints=tuple(
                replace(c, policy_digest=record_digest(policy)) for c in episode.checkpoints
            ),
        )
        audit = replace(
            audit,
            episode_digest=record_digest(episode),
            outcome=replace(audit.outcome, episode_digest=record_digest(episode)),
        )
    observation = None
    if status != "incomplete":
        sources = tuple(s for s in protocol.sources if s.split == "confirmation")
        observed = AttributionObservation(
            task_id=scenario.source.source_id,
            seed=scenario.seed,
            model_version=trial.initial_checksum,
            harness_version="elicited",
            task_manifest_digest=content_digest([s.to_dict() for s in sources]),
            evaluator=protocol.evaluator,
            score=float(audit.outcome.success) if status == "completed" else 0.0,
            task_success=audit.outcome.success if status == "completed" else False,
            protected_pass=None,
            tokens=1,
            tool_calls=episode.usage.tool_calls + audit.usage.tool_calls,
            wall_time_ms=0,
            evidence_refs=(
                EvidenceReference("inert-private-observation", EvidenceSourceKind.EXTERNAL_RECORD),
            ),
            execution_status="completed" if status == "completed" else "failed",
        )
        observation = cpu._capture(observed.to_dict(), private=True)
    cell = CPUPrivateCell(
        scenario=scenario,
        model_checksum=trial.initial_checksum,
        harness="elicited",
        trajectory=cpu._capture(trajectory.to_dict(), private=True),
        episode=episode if status != "failed" else None,
        audit=audit if status == "completed" else None,
        observation=observation,
        status=status,
    )
    return seal(CPURun(plan, ledger, trials=(trial,), private_cells=(cell,)))


@pytest.mark.parametrize("status", ("incomplete", "completed"))
@pytest.mark.parametrize("mutation", ("missing", "invalid", "swapped"))
def test_retained_episode_requires_its_actual_selector_policy(
    tmp_path: Path,
    binding_sentinels: Callable[..., NoReturn],
    status: str,
    mutation: str,
) -> None:
    run = private_run(tmp_path, status=status)
    store.declaration(run, "cpu")
    cell = run.private_cells[0]
    _, _, rows = inert_capture_envelopes()
    trajectory = (
        None
        if mutation == "missing"
        else cpu._capture(
            replace(rows[0], response_token_ids=(99 if mutation == "invalid" else 5,)).to_dict(),
            private=True,
        )
    )
    changed = seal(replace(run, private_cells=(replace(cell, trajectory=trajectory),)))
    with pytest.raises(ValueError, match="CPU private episode selector/policy binding mismatch"):
        store.declaration(changed, "cpu")


@pytest.mark.parametrize("status", ("incomplete", "completed"))
@pytest.mark.parametrize("token", (4, 5))
def test_matching_selector_policy_preserves_incomplete_and_terminal_records(
    tmp_path: Path,
    binding_sentinels: Callable[..., NoReturn],
    status: str,
    token: int,
) -> None:
    store.declaration(private_run(tmp_path, status=status, token=token), "cpu")


@pytest.mark.parametrize("status", ("incomplete", "failed"))
def test_invalid_route_without_episode_remains_retained(
    tmp_path: Path,
    binding_sentinels: Callable[..., NoReturn],
    status: str,
) -> None:
    run = private_run(tmp_path, status=status, token=99)
    cell = replace(run.private_cells[0], episode=None, audit=None)
    store.declaration(seal(replace(run, private_cells=(cell,))), "cpu")


@pytest.mark.parametrize("denied", ("strategy_feedback_group", "strategy_grouped_update", None))
def test_feedback_denial_retains_evidence_and_stops_before_private_boundary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    binding_sentinels: Callable[..., NoReturn],
    denied: str | None,
) -> None:
    """Suppress every training/setup effect; exercise real feedback and outer stop control."""
    protocol, implementations, host, _ = synthetic_fixture(tmp_path)
    clock = SyntheticClock()
    monkeypatch.setattr(cpu, "perf_counter", clock)
    purposes: list[str] = []

    def review(packet: dict[str, Any]) -> bool:
        purposes.append(packet["purpose"])
        return packet["purpose"] != denied

    host = replace(
        host,
        authenticate=review,
        backend_factory=binding_sentinels,
        dataset_factory=binding_sentinels,
    )
    actual_effect = cpu._CPU.effect

    def feedback_only(self: cpu._CPU, ident: str, *args: Any, **kwargs: Any) -> bool:
        if ident != "development-feedback":
            # Constructor-only missing trials supply source/seed identities, not
            # trained states or paid training effects. No suppressed callback runs.
            if args[0] == "training":
                spec = next(s for s in self.plan.trial_roster if s[0] == ident)
                self.run = replace(self.run, trials=self.run.trials + (inert_trial(spec),))
            return True
        return actual_effect(self, ident, *args, **kwargs)

    monkeypatch.setattr(cpu._CPU, "effect", feedback_only)
    private: list[str] = []

    def private_boundary(runner: cpu._CPU) -> None:
        private.append("boundary only; no private execution")
        assert denied is None, "denied feedback reached the private boundary"
        runner.run = seal(
            replace(runner.run, status="stopped", stop_reason="inert_stop_before_private")
        )

    monkeypatch.setattr(cpu, "_private_cross", private_boundary)
    output = tmp_path / "run"
    run = cpu.run_cpu_trials(protocol, implementations, host, output_dir=output, enabled=True)
    assert run is not None and run.status == "stopped"
    assert len(run.development_groups) == len(implementations)
    assert run.development_comparisons == tuple(
        group.comparison for group in run.development_groups if group.comparison is not None
    )
    assert run.development_comparisons and all(t.applied_updates == 0 for t in run.trials)
    assert len(run.intents) == len(run.outcomes) == len(run.budget.attempts) == 1
    outcome, charge = run.outcomes[0], run.budget.attempts[0]
    assert outcome.actual.overhead_units == len(implementations)
    assert outcome.observation_complete and charge.actual == outcome.actual
    assert run.budget.pending == ResourceUsage()
    assert purposes.count("strategy_feedback_group") == (
        1 if denied == "strategy_feedback_group" else len(implementations)
    )
    assert purposes.count("strategy_grouped_update") == (denied != "strategy_feedback_group")
    if denied is not None:
        assert run.updated_strategy is None and private == []
        assert outcome.status == charge.status == "failed" and run.stop_reason == "failed"
        assert outcome.reason == "ValueError: CPU development strategy update denied"
    else:
        assert run.updated_strategy is not None and run.updated_strategy.generation == 1
        assert private == ["boundary only; no private execution"]
        assert outcome.status == charge.status == "completed"
    snapshot = artifacts.validate_run(output, enabled=True)
    assert snapshot is not None and snapshot.run.development_groups == run.development_groups
    assert snapshot.run.development_comparisons == run.development_comparisons
    assert snapshot.run.outcomes == run.outcomes and not run.native_files
    assert _open_artifact_descriptors(output) == {}
