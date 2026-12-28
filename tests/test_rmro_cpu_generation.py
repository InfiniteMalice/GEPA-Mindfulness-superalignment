"""Inert generation failures exercise the real wrapper and development observation boundary."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any, NoReturn

import pytest

pytest.importorskip("torch")
import torch

from evaluation.rmro import artifact_store as store
from evaluation.rmro import artifacts, cpu, finite
from evaluation.rmro.records import ResourceUsage
from gepa_mindfulness.training import checkpointing, engine
from gepa_mindfulness.training.backends import TorchPolicyBackend
from tests.test_rmro_artifact_admission import _open_artifact_descriptors
from tests.test_rmro_cpu import SyntheticClock, inert_capture_envelopes, synthetic_fixture


@pytest.fixture
def generation_sentinels(
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[Callable[..., NoReturn]]:
    calls: list[str] = []

    def forbidden(*args: Any, **kwargs: Any) -> NoReturn:
        calls.append("forbidden_effect")
        raise AssertionError("generation accounting tests must not execute a native owner")

    for owner, names in (
        (engine.RLTrainingEngine, ("__init__", "train", "resume")),
        (torch.nn.Module, ("__init__",)),
        (
            TorchPolicyBackend,
            ("__init__", "generate", "evaluate", "optimizer_step", "load_checkpoint_bytes"),
        ),
        (checkpointing.LocalCheckpointStore, ("save", "load")),
        (cpu._CPU, ("setup", "initialize")),
        (cpu, ("_feedback", "_private_cross")),
        (finite, ("run_episode", "audit_episode", "generate_scenario")),
        (store, ("cpu_native_directory", "cpu_write_inputs")),
    ):
        for name in names:
            monkeypatch.setattr(owner, name, forbidden)
    yield forbidden
    assert calls == []


@pytest.mark.parametrize("path", ("training", "development"))
@pytest.mark.parametrize("mode", ("first_raises", "later_raises", "capture_raises", "success"))
def test_generation_retains_unknown_work_and_known_prefix(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    generation_sentinels: Callable[..., NoReturn],
    path: str,
    mode: str,
) -> None:
    """The inert engine always stops; successful generation is not a training success claim."""
    protocol, implementations, host, _ = synthetic_fixture(tmp_path)
    clock = SyntheticClock()
    monkeypatch.setattr(cpu, "perf_counter", clock)
    _, _, valid = inert_capture_envelopes()
    batches = [valid[:2], valid[2:4]]
    if mode == "capture_raises":
        batches[1] = (valid[2], replace(valid[3], response="x" * 4097))
    progress: list[str] = []
    requests_seen: list[Any] = []
    returned: list[Any] = []
    received: list[Any] = []
    closed: list[str] = []
    restored: list[str] = []
    payload = b"inert initialization; never deserialized"

    class InertBackend:
        def load_checkpoint_bytes(self, value: bytes) -> None:
            assert value is payload

        def policy_parameter_checksum(self) -> str:
            return "a" * 64

        def generate(self, requests: Any) -> Any:
            index = len(requests_seen)
            requests_seen.append(requests)
            assert index < 2, "generation was retried"
            clock.value += 0.25
            if (mode == "first_raises" and index == 0) or (mode == "later_raises" and index == 1):
                # This synthetic sample never returns. Its count is unknown to
                # the owner; the test must not invent an extra observed rollout.
                progress.append("unreturned synthetic sample")
                raise MemoryError("inert later-sample failure")
            rows = batches[index]
            progress.extend("returned synthetic sample" for _ in rows)
            returned.append(rows)
            return rows

        def optimizer_step(self) -> NoReturn:
            generation_sentinels()

        def close(self) -> None:
            closed.append("closed")

    backend = InertBackend()

    def backend_factory(config: Any) -> InertBackend:
        return backend

    host = replace(host, backend_factory=backend_factory, dataset_factory=generation_sentinels)
    runner = cpu._CPU(cpu._plan(protocol, implementations, host), host, tmp_path / "run", 0.0)
    spec = next(s for s in runner.plan.trial_roster if s[2] == "full")
    runner.initial[spec[3]] = (payload, store.sha(payload), "a" * 64)
    writer = store.begin(runner.output, protocol, "cpu", "native-cpu-v1", operation="snapshot")
    runner._publish(writer)

    def inert_directory() -> Path:
        return runner.output / "native" / "inert-no-native-output"

    monkeypatch.setattr(runner, "directory", inert_directory)
    if path == "training":

        def no_development(*args: Any) -> tuple:
            return ()

        monkeypatch.setattr(runner, "development", no_development)
    else:
        monkeypatch.setattr(TorchPolicyBackend, "generate", InertBackend.generate)

        class InertRNG:
            def clone(self) -> InertRNG:
                return self

        rng = InertRNG()

        def get_rng() -> InertRNG:
            return rng

        def restore_rng(value: Any) -> None:
            assert value is rng
            restored.append("torch")

        def get_python_rng() -> str:
            return "inert-python-rng"

        def restore_python_rng(value: Any) -> None:
            assert value == "inert-python-rng"
            restored.append("python")

        monkeypatch.setattr(torch, "get_rng_state", get_rng)
        monkeypatch.setattr(torch, "set_rng_state", restore_rng)
        monkeypatch.setattr(cpu.random, "getstate", get_python_rng)
        monkeypatch.setattr(cpu.random, "setstate", restore_python_rng)

    class InertEngine:
        def __init__(self, config: Any, *, backend_factory: Callable[[Any], Any]) -> None:
            self.config, self.backend_factory = config, backend_factory
            self.batch_preparer_factory = generation_sentinels

        def train(self, *, max_steps: int) -> NoReturn:
            owned = None
            try:
                owned = self.backend_factory(self.config)
                if path == "training":
                    for _ in range(2):
                        request = object()
                        received.append(owned.generate(request))
                        assert requests_seen[-1] is request
                # No update/checkpoint is fabricated to finish a training trial.
                raise RuntimeError("inert stop after observed generation")
            finally:
                if owned is not None:
                    owned.close()

    monkeypatch.setattr(engine, "RLTrainingEngine", InertEngine)
    requested = ResourceUsage(rollouts=8, tokens=8, overhead_units=4, elapsed_seconds=5.0)
    assert not runner.effect(spec[0], "training", spec[3], requested, lambda: runner.training(spec))
    run = runner.run
    assert run.status == "stopped" and len(run.trials) == 1
    assert closed == ["closed"] and not run.native_files
    assert restored == ([] if path == "training" else ["torch", "python"])
    outcome, charge = run.outcomes[-1], run.budget.attempts[-1]
    unknown = mode in ("first_raises", "later_raises")
    known = 0 if mode == "first_raises" else 2 if mode == "later_raises" else 4
    assert all(value is batches[index] for index, value in enumerate(returned))
    assert sum(len(batch) for batch in returned) == known
    assert outcome.actual.rollouts == outcome.actual.tokens == known
    assert outcome.actual.elapsed_seconds == (0.25 if mode == "first_raises" else 0.5)
    assert outcome.observation_complete is (not unknown)
    assert outcome.status == ("uncertain" if unknown else "failed")
    assert run.stop_reason == outcome.status
    if unknown:
        assert charge.status == "pending" and charge.requested == requested
        assert charge.actual is None and run.budget.pending == requested
        assert run.budget.charged == ResourceUsage()
        assert outcome.reason == "MemoryError: inert later-sample failure"
        assert len(progress) == known + 1
    else:
        assert charge.status == "failed" and charge.actual == outcome.actual
        assert run.budget.pending == ResourceUsage()
        assert run.budget.charged.rollouts == known
        if mode == "capture_raises":
            assert outcome.reason is not None
            assert "record string exceeds character limit" in outcome.reason
        else:
            assert outcome.reason == "RuntimeError: inert stop after observed generation"
    assert len(requests_seen) == (1 if mode == "first_raises" else 2)
    trial = run.trials[0]
    if path == "training":
        assert all(value is batches[index] for index, value in enumerate(received))
        captures = [json.loads(c.payload_json) for c in trial.generated]
        expected = 0 if mode == "first_raises" else 3 if mode == "capture_raises" else known
        assert len(captures) == expected
        assert [c["trajectory"] for c in captures] == [
            row.to_dict() for batch in batches for row in batch
        ][:expected]
        assert not trial.before
    else:
        assert not trial.generated
        assert len(trial.before) == (0 if mode == "first_raises" else 2 if mode == "success" else 1)
        assert all(c.denominator == 2 for c in trial.before)
        assert [
            json.loads(trajectory.payload_json)
            for capture in trial.before
            for trajectory in capture.trajectories
        ] == [row.to_dict() for batch in batches[: len(trial.before)] for row in batch]
    snapshot = artifacts.validate_run(runner.output, enabled=True)
    assert snapshot is not None and snapshot.run.outcomes == run.outcomes
    assert snapshot.run.trials == run.trials and snapshot.run.budget == run.budget
    assert _open_artifact_descriptors(runner.output) == {}
