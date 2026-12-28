"""Inert work exercises the real CPU request, setup, effect and accounting owners."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, NoReturn

import pytest

pytest.importorskip("torch")
import torch

from evaluation.improvement_records import record_digest
from evaluation.rmro import artifact_store as store
from evaluation.rmro import artifacts, cpu, finite
from evaluation.rmro.cpu_records import CPURun
from evaluation.rmro.records import (
    ResourceBudget,
    ResourceUsage,
    RewardImplementation,
    StudyProtocol,
)
from evaluation.rmro.strategy import initial_strategy, propose
from gepa_mindfulness.training import checkpointing, engine
from gepa_mindfulness.training.backends import TorchPolicyBackend
from tests.test_rmro_artifact_admission import _open_artifact_descriptors
from tests.test_rmro_cpu import SyntheticClock, inert_capture_envelopes, synthetic_fixture

_CPU_TRAINING = cpu._CPU.training


@dataclass(frozen=True)
class InertInputs:
    protocol: StudyProtocol
    implementations: tuple[RewardImplementation, ...]
    host: cpu.CPUHost
    payload: bytes
    calls: list[str]


@dataclass(frozen=True)
class TrialObservation:
    runner: cpu._CPU
    requested: ResourceUsage
    effect_completed: bool
    callbacks: tuple[str, ...]
    returned: CPURun


@pytest.fixture(autouse=True)
def no_native_effects(monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[..., NoReturn]]:
    calls: list[str] = []

    def forbidden(*args: Any, **kwargs: Any) -> NoReturn:
        calls.append("forbidden")
        raise AssertionError("reservation tests must not execute a native owner")

    for owner, names in (
        (engine.RLTrainingEngine, ("__init__", "train", "resume")),
        (torch.nn.Module, ("__init__",)),
        (
            TorchPolicyBackend,
            (
                "__init__",
                "generate",
                "evaluate",
                "backward",
                "optimizer_step",
                "load_checkpoint_bytes",
                "save_checkpoint",
            ),
        ),
        (checkpointing.LocalCheckpointStore, ("save", "load")),
        (cpu._CPU, ("initialize", "training")),
        (cpu, ("_feedback", "_private_cross", "_private_cell")),
        (finite, ("run_episode", "audit_episode", "generate_scenario")),
        (store, ("cpu_native_directory",)),
    ):
        for name in names:
            monkeypatch.setattr(owner, name, forbidden)
    yield forbidden
    assert calls == []


def inputs(
    tmp_path: Path,
    *,
    rows: int = 1,
    development: int = 2,
    settings: cpu.CPUSettings | None = None,
    budget: ResourceBudget | None = None,
    mode: str = "valid",
) -> InertInputs:
    protocol, _, host, _ = synthetic_fixture(tmp_path)
    pair = json.loads((tmp_path / "operator-pairs.jsonl").read_text())
    values = []
    for index in range(rows):
        value = {
            **pair,
            "source_case_id": f"inert-pair-{index}",
            "record_id": f"inert-pair-{index}:{pair['pair_rule']}",
            "metadata": {"training_eligibility": "TRAIN", "fixture": {"row": index}},
            "source_record": {"training_eligibility": "TRAIN"},
        }
        if mode == "hidden" and index == rows - 1:
            value["source_record"] = {"training_eligibility": "HIDDEN_EVAL"}
        if mode == "invalid_pair":
            value.pop("chosen")
        values.append(json.dumps(value, sort_keys=True) + "\n")
    if mode == "malformed":
        values[-1] = "{bad json\n"
    if mode == "blank":
        values.insert(1, "\n")
    payload = "".join(values).encode()
    digest = hashlib.sha256(payload).hexdigest()
    source = next(item for item in protocol.sources if item.split == "development")
    sources = [
        replace(item, content_digest=digest) if item.split == "train" else item
        for item in protocol.sources
        if item.split != "development"
    ]
    sources.extend(
        replace(
            source,
            source_id=f"inert-dev-{index}",
            family_id=f"inert-dev-{index}",
            content_digest=hashlib.sha256(f"inert-development-{index}".encode()).hexdigest(),
            parent_ids=(),
            dependency_ids=(),
        )
        for index in range(development)
    )
    protocol = replace(protocol, sources=tuple(sources), budget=budget or protocol.budget)
    batch = propose(initial_strategy(protocol), protocol, enabled=True)
    assert batch is not None
    calls: list[str] = []

    def dataset() -> bytes:
        calls.append("dataset")
        assert calls == ["dataset"], "the committed dataset must not be requested twice"
        return payload + b" " if mode == "digest_mismatch" else payload

    host = replace(
        host,
        protocol_digest=record_digest(protocol),
        implementation_digests=tuple(record_digest(item) for item in batch.implementations),
        dataset_digest=digest,
        settings=settings or cpu.CPUSettings(),
        dataset_factory=dataset,
    )
    return InertInputs(protocol, batch.implementations, host, payload, calls)


def known_usage(
    runner: cpu._CPU, rollouts: int, *, tokens: int | None = None, overhead: int = 1
) -> None:
    """Synthetic returned counters, without a model, optimizer or completed CPUTrial."""
    runner.rollouts = rollouts
    runner.tokens = rollouts if tokens is None else tokens
    runner.overhead = overhead
    clock = cpu.perf_counter
    assert isinstance(clock, SyntheticClock)
    clock.value += 0.25


def exercise_trial(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fixture: InertInputs,
    work: Callable[[cpu._CPU], None] | None,
    *,
    role: str = "anchor",
    prior: ResourceUsage | None = None,
    mutate_count: bool = False,
    before_target: Callable[[cpu._CPU, tuple], None] | None = None,
) -> TrialObservation:
    """Keep the declared roster; dispatch real setup and one real accounting effect."""
    monkeypatch.setattr(cpu, "perf_counter", SyntheticClock())
    callbacks: list[str] = []
    selected: list[tuple[cpu._CPU, ResourceUsage, bool]] = []
    original_effect = cpu._CPU.effect
    if work is not None:

        def inert_training(runner: cpu._CPU, spec: tuple) -> None:
            callbacks.append(spec[0])
            work(runner)

        monkeypatch.setattr(cpu._CPU, "training", inert_training)

    def select_effect(
        runner: cpu._CPU,
        ident: str,
        operation: str,
        seed: int,
        requested: ResourceUsage,
        callback: Callable[[], None],
        *,
        private: bool = False,
    ) -> bool:
        assert not private
        if ident == "dataset-inputs":
            return original_effect(runner, ident, operation, seed, requested, callback)
        if operation == "initialization":
            # No initialization effect is asserted or executed by this accounting fixture.
            if mutate_count:
                runner._training_request_count = 999
            return True
        assert operation == "training"
        spec = next(item for item in runner.plan.trial_roster if item[0] == ident)
        if spec[2] != role:
            return True
        assert not selected, "target trial was replayed"
        if prior is not None:

            def prior_work() -> None:
                known_usage(runner, prior.rollouts, tokens=prior.tokens)

            assert original_effect(
                runner, "inert-prior-work", "initialization", seed, prior, prior_work
            )
        if before_target is not None:
            before_target(runner, spec)
        completed = original_effect(runner, ident, operation, seed, requested, callback)
        selected.append((runner, requested, completed))
        # Deliberate test fence: a successful accounting callback is not a complete experiment.
        return False

    monkeypatch.setattr(cpu._CPU, "effect", select_effect)
    returned = cpu.run_cpu_trials(
        fixture.protocol,
        fixture.implementations,
        fixture.host,
        output_dir=tmp_path / "run",
        enabled=True,
    )
    assert returned is not None and len(selected) == 1
    runner, requested, completed = selected[0]
    assert returned.plan.protocol == fixture.protocol
    assert returned.plan.settings == fixture.host.settings
    assert returned.plan.trial_roster == cpu._trial_roster(
        fixture.protocol, fixture.implementations
    )
    assert len(returned.plan.trial_roster) == 24
    assert fixture.calls == ["dataset"]
    assert returned.status != "completed" and not returned.private_cells
    snapshot = artifacts.validate_run(runner.output, enabled=True)
    assert snapshot is not None
    assert snapshot.run.budget == returned.budget
    assert snapshot.run.outcomes == returned.outcomes
    assert _open_artifact_descriptors(runner.output) == {}
    return TrialObservation(runner, requested, completed, tuple(callbacks), returned)


def test_trial_reservation_covers_large_development_roster(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The fixed512 request wrongly labels ordinary544 returned units as an overrun."""
    fixture = inputs(
        tmp_path, development=15, settings=replace(cpu.CPUSettings(), evaluation_samples=16)
    )
    observed = exercise_trial(
        tmp_path, monkeypatch, fixture, lambda runner: known_usage(runner, 544)
    )
    assert observed.effect_completed, observed.returned.outcomes[-1]
    assert observed.requested.rollouts == observed.requested.tokens == 736
    outcome, charge = observed.returned.outcomes[-1], observed.returned.budget.attempts[-1]
    assert outcome.status == charge.status == "completed"
    assert outcome.actual.rollouts == outcome.actual.tokens == 544
    assert charge.actual == outcome.actual
    assert observed.returned.budget.pending == ResourceUsage()
    assert observed.returned.budget.charged.rollouts == 544
    assert len(observed.callbacks) == 1 and not observed.returned.trials


@pytest.mark.parametrize(
    "rows,development,samples,group,updates,expected,actual,role,mutate_count",
    (
        (1, 2, 4, 32, 2, 272, 80, "anchor", False),
        (2, 3, 7, 5, 3, 162, 57, "anchor", False),
        (1, 15, 16, 32, 4, 992, 608, "anchor", False),
        (1, 2, 4, 32, 2, 272, 80, "resume", True),
    ),
)
def test_trial_reservation_tracks_roster_samples_and_training_settings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    rows: int,
    development: int,
    samples: int,
    group: int,
    updates: int,
    expected: int,
    actual: int,
    role: str,
    mutate_count: bool,
) -> None:
    settings = cpu.CPUSettings(updates=updates, group_size=group, evaluation_samples=samples)
    fixture = inputs(tmp_path, rows=rows, development=development, settings=settings)
    observed = exercise_trial(
        tmp_path,
        monkeypatch,
        fixture,
        lambda runner: known_usage(runner, actual),
        role=role,
        mutate_count=mutate_count,
    )
    assert observed.requested == ResourceUsage(
        rollouts=expected,
        tokens=expected,
        training_updates=updates,
        overhead_units=128,
        elapsed_seconds=30.0,
    )
    assert observed.effect_completed and len(observed.callbacks) == 1
    assert observed.returned.budget.charged.rollouts == actual
    assert observed.returned.budget.charged.tokens == actual
    assert observed.returned.budget.pending == ResourceUsage()


@pytest.mark.parametrize(
    "rows,mode,expected,completed",
    (
        (1, "valid", 1, True),
        (3, "valid", 3, True),
        (2, "malformed", 0, False),
        (2, "hidden", 0, False),
        (2, "blank", 0, False),
        (1, "digest_mismatch", 0, False),
        (0, "empty", 0, True),
        (1, "invalid_pair", 1, True),
    ),
)
def test_setup_freezes_training_request_count_from_verified_payload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    rows: int,
    mode: str,
    expected: int,
    completed: bool,
) -> None:
    fixture = inputs(tmp_path, rows=rows, mode=mode)
    monkeypatch.setattr(cpu, "perf_counter", SyntheticClock())
    plan = cpu._plan(fixture.protocol, fixture.implementations, fixture.host)
    runner = cpu._CPU(plan, fixture.host, tmp_path / "run", 0.0)
    writer = store.begin(
        runner.output, fixture.protocol, "cpu", "native-cpu-v1", operation="snapshot"
    )
    runner._publish(writer)
    result = runner.effect(
        "dataset-inputs",
        "initialization",
        fixture.protocol.seed,
        ResourceUsage(overhead_units=2, elapsed_seconds=30.0),
        runner.setup,
    )
    assert result is completed
    assert fixture.calls == ["dataset"] and not runner.initial
    retained = runner.output / "native" / "inputs" / "pairs.jsonl"
    if completed:
        assert retained.read_bytes() == fixture.payload
        config = runner.config(runner.output / "unused", 11, 1.0, 0.0)
        assert config.algorithm.batch_size == config.algorithm.gradient_accumulation_steps == 1
        assert config.policy.max_new_tokens == 1 and config.dataset.format == "jsonl"
        if mode in ("empty", "invalid_pair"):
            with pytest.raises(
                ValueError if mode == "invalid_pair" else engine.EngineDependencyError
            ):
                engine._capture_dataset_snapshot(config, require_pairs=True, materialize=True)
        else:
            snapshot = engine._capture_dataset_snapshot(
                config, require_pairs=True, materialize=True
            )
            assert snapshot.payload == fixture.payload
            assert snapshot.sha256 == fixture.host.dataset_digest
            assert len(snapshot.requests) == expected
    else:
        assert not retained.exists()
        assert runner.run.outcomes[-1].status == "failed"
    assert runner.run.budget.pending == ResourceUsage()
    assert getattr(runner, "_training_request_count", None) == expected
    snapshot = artifacts.validate_run(runner.output, enabled=True)
    assert snapshot is not None and snapshot.run.budget == runner.run.budget
    assert _open_artifact_descriptors(runner.output) == {}


@pytest.mark.parametrize(
    "rows,preparations,expected,overhead", ((3, 24, 76, 128), (17, 136, 412, 136))
)
def test_multirow_skip_window_reservation_covers_all_preparations(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    rows: int,
    preparations: int,
    expected: int,
    overhead: int,
) -> None:
    """Each returned preparation can consume a whole batch window, including skipped groups."""
    fixture = inputs(
        tmp_path, rows=rows, settings=cpu.CPUSettings(group_size=3, evaluation_samples=1)
    )
    observed = exercise_trial(
        tmp_path,
        monkeypatch,
        fixture,
        lambda runner: known_usage(runner, expected, overhead=preparations),
    )
    assert observed.requested.rollouts == observed.requested.tokens == expected
    assert observed.requested.overhead_units == overhead
    assert observed.effect_completed
    outcome = observed.returned.outcomes[-1]
    assert outcome.actual.rollouts == outcome.actual.tokens == expected
    assert outcome.actual.overhead_units == preparations
    assert outcome.actual.training_updates == 0 and not observed.returned.trials
    assert observed.returned.budget.pending == ResourceUsage()


def test_resume_trial_evaluates_only_before_and_after(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    no_native_effects: Callable[..., NoReturn],
) -> None:
    """The real CPU orchestration ends incomplete; inert objects never claim learned updates."""
    fixture = inputs(
        tmp_path,
        rows=2,
        development=3,
        settings=cpu.CPUSettings(updates=4, group_size=3, evaluation_samples=2),
    )
    monkeypatch.setattr(cpu._CPU, "training", _CPU_TRAINING)
    _, _, rows = inert_capture_envelopes()
    payload = b"inert initialization; never deserialized"
    phases: list[str] = []
    invocations: list[tuple[str, int]] = []
    requests: list[Any] = []
    closed: list[str] = []
    restored: list[str] = []
    original_development = cpu._CPU.development

    class InertRNG:
        def clone(self) -> InertRNG:
            return self

    rng = InertRNG()
    monkeypatch.setattr(torch, "get_rng_state", lambda: rng)
    monkeypatch.setattr(torch, "set_rng_state", lambda value: restored.append("torch"))
    monkeypatch.setattr(cpu.random, "getstate", lambda: "inert-rng")
    monkeypatch.setattr(cpu.random, "setstate", lambda value: restored.append("python"))

    class InertBackend:
        def load_checkpoint_bytes(self, value: bytes) -> None:
            assert value is payload

        def policy_parameter_checksum(self) -> str:
            return "a" * 64

        generate = optimizer_step = no_native_effects

        def close(self) -> None:
            closed.append("closed")

    def development_generate(backend: Any, selected: tuple) -> tuple:
        assert isinstance(backend, InertBackend) and len(selected) == 1
        request = selected[0]
        requests.append(request)
        assert request.num_samples == 2
        return tuple(replace(row, case_id=request.case_id) for row in rows[:2])

    def development(runner: cpu._CPU, backend: Any, seed: int, phase: str) -> tuple:
        phases.append(phase)
        return original_development(runner, backend, seed, phase)

    monkeypatch.setattr(TorchPolicyBackend, "generate", development_generate)
    monkeypatch.setattr(cpu._CPU, "development", development)
    monkeypatch.setattr(
        cpu._CPU, "directory", lambda runner: runner.output / "native" / "inert-no-checkpoint"
    )

    class InertEngine:
        def __init__(self, config: Any, *, backend_factory: Callable[[Any], Any]) -> None:
            self.config, self.backend_factory = config, backend_factory
            self.batch_preparer_factory = no_native_effects

        def result(self, mode: str, steps: int) -> SimpleNamespace:
            invocations.append((mode, steps))
            backend = self.backend_factory(self.config)
            try:
                # Constructor-only metadata: no checkpoint file, optimizer or state was produced.
                manifest = checkpointing.CheckpointManifest(
                    path=Path(self.config.checkpoint.output_dir) / "checkpoint-00000000",
                    checkpoint_id="checkpoint-00000000",
                    global_step=0,
                    backend_step=0,
                    backend_format_version=1,
                    dataset_hash=fixture.host.dataset_digest,
                    config_hash="b" * 64,
                    parent_checkpoint=None,
                    artifact_hashes={"backend.pt": "c" * 64, "training_state.pt": "d" * 64},
                )
                return SimpleNamespace(checkpoint=manifest, log_directory=None)
            finally:
                backend.close()

        def train(self, *, max_steps: int) -> SimpleNamespace:
            return self.result("train", max_steps)

        def resume(self, checkpoint: Path, *, max_steps: int) -> SimpleNamespace:
            assert checkpoint.name == "checkpoint-00000000" and not checkpoint.exists()
            return self.result("resume", max_steps)

    monkeypatch.setattr(engine, "RLTrainingEngine", InertEngine)
    fixture = replace(
        fixture, host=replace(fixture.host, backend_factory=lambda config: InertBackend())
    )

    def initial(runner: cpu._CPU, spec: tuple) -> None:
        runner.initial[spec[3]] = (payload, store.sha(payload), "a" * 64)

    observed = exercise_trial(
        tmp_path, monkeypatch, fixture, None, role="resume", before_target=initial
    )
    assert invocations == [("train", 1), ("resume", 3)]
    assert phases == ["before", "after"] and len(requests) == 6
    assert closed == ["closed", "closed"] and restored == ["torch", "python"] * 2
    expected_sources = [s.source_id for s in fixture.protocol.sources if s.split == "development"]
    assert [request.case_id for request in requests] == expected_sources * 2
    assert observed.requested.rollouts == observed.requested.tokens == 108
    assert not observed.effect_completed
    outcome = observed.returned.outcomes[-1]
    assert outcome.status == "failed" and "requested CPU updates" in str(outcome.reason)
    assert outcome.actual.rollouts == outcome.actual.tokens == 12
    assert outcome.actual.training_updates == 0
    trial = observed.returned.trials[0]
    assert trial.status == "incomplete" and trial.applied_updates == trial.optimizer_calls == 0
    assert len(trial.before) == len(trial.after) == 3
    assert all(capture.denominator == 2 for capture in (*trial.before, *trial.after))
    assert observed.returned.budget.pending == ResourceUsage()
    assert tuple(item.relative_name for item in observed.returned.native_files) == (
        "native/inputs/pairs.jsonl",
    )


@pytest.mark.parametrize("field", ("rollouts", "tokens"))
@pytest.mark.parametrize("sufficient", (True, False))
def test_trial_reservation_respects_remaining_development_budget(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    field: str,
    sufficient: bool,
) -> None:
    fixture = inputs(tmp_path)
    # Seven settled units + request272 + protected confirmation64; one less must refuse.
    caps = replace(fixture.protocol.budget, **{field: 343 if sufficient else 342})
    protocol = replace(fixture.protocol, budget=caps)
    batch = propose(initial_strategy(protocol), protocol, enabled=True)
    assert batch is not None
    fixture = replace(
        fixture,
        protocol=protocol,
        implementations=batch.implementations,
        host=replace(
            fixture.host,
            protocol_digest=record_digest(protocol),
            implementation_digests=tuple(record_digest(item) for item in batch.implementations),
        ),
    )
    prior = ResourceUsage(**{field: 7}, overhead_units=1, elapsed_seconds=0.25)
    observed = exercise_trial(
        tmp_path, monkeypatch, fixture, lambda runner: known_usage(runner, 80), prior=prior
    )
    assert observed.effect_completed is sufficient
    assert len(observed.callbacks) == int(sufficient)
    outcome = observed.returned.outcomes[-1]
    assert observed.returned.budget.caps == caps
    assert observed.returned.budget.pending == ResourceUsage()
    if sufficient:
        assert outcome.status == "completed"
        assert getattr(observed.returned.budget.charged, field) == 87
    else:
        assert outcome.status == "not_dispatched" and outcome.reason == "reservation_refused"
        assert outcome.actual == ResourceUsage()
        assert observed.returned.stop_reason == "budget_exhausted"
        assert [charge.attempt_id for charge in observed.returned.budget.attempts] == [
            "dataset-inputs",
            "inert-prior-work",
        ]
        assert getattr(observed.returned.budget.charged, field) == 7


@pytest.mark.parametrize(
    "field,excess", (("rollouts", 273), ("tokens", 273), ("overhead_units", 129))
)
def test_actual_excess_retains_pending_and_cannot_replay(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    field: str,
    excess: int,
) -> None:
    fixture = inputs(tmp_path)

    def excess_work(runner: cpu._CPU) -> None:
        known_usage(
            runner,
            excess if field == "rollouts" else 1,
            tokens=excess if field == "tokens" else 1,
            overhead=excess if field == "overhead_units" else 1,
        )

    original_effect = cpu._CPU.effect
    observed = exercise_trial(tmp_path, monkeypatch, fixture, excess_work)
    assert not observed.effect_completed and len(observed.callbacks) == 1
    run = observed.returned
    outcome, charge = run.outcomes[-1], run.budget.attempts[-1]
    assert run.status == "stopped" and run.stop_reason == "overrun"
    assert outcome.status == "overrun" and outcome.reason == "measured_usage_exceeds_reservation"
    assert getattr(outcome.actual, field) == excess
    assert charge.status == "pending" and charge.actual is None
    assert charge.requested == observed.requested and run.budget.pending == observed.requested
    assert run.budget.charged.rollouts == run.budget.charged.tokens == 0
    with pytest.raises(ValueError, match="CPU artifacts restore no current host"):
        artifacts.resume_run(observed.runner.output, enabled=True)
    replay: list[str] = []
    with pytest.raises(ValueError, match="duplicate attempt"):
        original_effect(
            observed.runner,
            charge.attempt_id,
            "training",
            fixture.protocol.seeds[0],
            observed.requested,
            lambda: replay.append("replayed"),
        )
    assert replay == [] and observed.runner.run.budget == run.budget
