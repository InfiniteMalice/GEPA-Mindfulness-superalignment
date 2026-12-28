"""Inert CPU callbacks exercise native commitments without executing a native owner."""

from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any, NoReturn

import pytest

pytest.importorskip("torch")
import torch

from evaluation.rmro import artifact_io as io
from evaluation.rmro import artifact_store as store
from evaluation.rmro import artifacts, cpu, finite
from evaluation.rmro.cpu_records import CPUTrial
from evaluation.rmro.records import ResourceUsage
from gepa_mindfulness.training.engine import RLTrainingEngine
from tests.test_rmro_artifact_admission import _open_artifact_descriptors
from tests.test_rmro_cpu import SyntheticClock, synthetic_fixture


@pytest.fixture
def no_native_effects(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    calls: list[str] = []

    def forbidden(*args: Any, **kwargs: Any) -> NoReturn:
        calls.append("forbidden")
        raise AssertionError("inventory tests must not execute a native owner")

    for owner, names in (
        (RLTrainingEngine, ("__init__", "train", "resume")),
        (torch.nn.Module, ("__init__",)),
        (cpu._CPU, ("setup", "initialize", "training")),
        (cpu, ("_feedback", "_private_cross")),
        (finite, ("run_episode", "audit_episode", "generate_scenario")),
    ):
        for name in names:
            monkeypatch.setattr(owner, name, forbidden)
    yield
    assert calls == []


def ready_native_runner(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> cpu._CPU:
    protocol, implementations, host, _ = synthetic_fixture(tmp_path)

    def forbidden_dataset() -> NoReturn:
        raise AssertionError("inventory tests must not consume the dataset")

    host = replace(host, dataset_factory=forbidden_dataset)
    clock = SyntheticClock()
    monkeypatch.setattr(cpu, "perf_counter", clock)
    runner = cpu._CPU(cpu._plan(protocol, implementations, host), host, tmp_path / "run", 0.0)
    writer = store.begin(runner.output, protocol, "cpu", "native-cpu-v1", operation="snapshot")
    directory = runner.output / "native" / "invocation-0001"
    directory.mkdir()
    (directory / "z-retained.bin").write_bytes(b"before")
    runner.run = replace(runner.run, native_files=store.cpu_native_inventory(runner.output))
    runner._publish(writer)
    return runner


def add_native_entry_overflow(output: Path) -> None:
    # Together with the retained invocation/file, these reach exactly 128 entries.
    for index in range(2):
        parent = output / "native" / f"zz-bound-{index}"
        parent.mkdir()
        for leaf in range(62):
            (parent / f"leaf-{leaf:02d}").mkdir()
    (output / "native/zz-bound-1/zz-excess/child").mkdir(parents=True)


def alter_native(runner: cpu._CPU, change: str) -> None:
    retained = runner.output / "native" / "invocation-0001" / "z-retained.bin"
    if change == "remove":
        retained.unlink()
    elif change == "grow":
        # This valid addition sorts before the earlier entry; extension is by name.
        directory = retained.with_name("a-new")
        directory.mkdir()
        (directory / "observation.bin").write_bytes(b"nested")
        retained.with_name("a-new.bin").write_bytes(b"new")
    elif change == "entry_overflow":
        add_native_entry_overflow(runner.output)
    else:
        retained.write_bytes(b"change")


@pytest.mark.parametrize("change", ("mutate", "remove", "grow", "overrun_mutate", "entry_overflow"))
def test_cpu_effect_preserves_native_commitments_and_incurred_evidence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    no_native_effects: None,
    change: str,
) -> None:
    if change == "entry_overflow":
        monkeypatch.setattr(io, "MAX_FILES", 128)
    runner = ready_native_runner(tmp_path, monkeypatch)
    original = runner.run.native_files
    observed: list[str] = []
    capture = cpu._capture({"inert_returned_observation": True})
    trial = CPUTrial(
        *runner.plan.trial_roster[0],
        initial_checkpoint_digest="a" * 64,
        initial_checksum="b" * 64,
        final_checksum="b" * 64,
        checkpoint_relative=None,
        applied_updates=0,
        optimizer_calls=0,
        generated=(capture,),
        prepared=(),
        before=(),
        after=(),
        metrics=(),
        status="incomplete",
        reason="inert fixture",
    )

    def observation() -> None:
        observed.append("once")
        runner.rollouts = 2 if change == "overrun_mutate" else 1
        runner.tokens = 1
        runner.run = replace(runner.run, trials=(trial,))
        alter_native(runner, change)
        clock = cpu.perf_counter
        assert isinstance(clock, SyntheticClock)
        clock.value += 0.25

    request = ResourceUsage(rollouts=1, tokens=1, overhead_units=2, elapsed_seconds=1.0)
    if change == "grow":
        assert runner.effect("inert", "initialization", 11, request, observation)
        snapshot = artifacts.validate_run(runner.output, enabled=True)
        assert snapshot is not None and len(snapshot.run.native_files) == 3
        assert snapshot.run.native_files[2:] == original
        assert snapshot.run.outcomes[-1].actual.rollouts == 1
    else:
        with pytest.raises(artifacts.ArtifactPublicationError) as failed:
            runner.effect("inert", "initialization", 11, request, observation)
        returned = failed.value.returned_run
        cause = (
            "native cumulative entry bound"
            if change == "entry_overflow"
            else "native immutable commitment"
        )
        assert cause in str(failed.value.__cause__)
        assert returned.status == "stopped" and returned.publication_uncertain
        assert returned.stop_reason == "native_inventory_mismatch"
        assert returned.native_files == original
        assert returned.trials == (trial,) and returned.trials[0].generated == (capture,)
        outcome = returned.outcomes[-1]
        assert outcome.status == "uncertain"
        assert outcome.actual.rollouts == (2 if change == "overrun_mutate" else 1)
        assert outcome.actual.tokens == 1 and outcome.actual.elapsed_seconds == 0.25
        charge = returned.budget.attempts[-1]
        assert charge.status == "pending" and charge.requested == request
        assert charge.actual is None and returned.budget.charged.rollouts == 0
        assert (runner.output / "private/epoch-000001/checkpoint.json").exists()
        assert (runner.output / "private/epoch-000002/intent.json").exists()
        assert not (runner.output / "private/epoch-000002/checkpoint.json").exists()
        with pytest.raises(store.IncompleteArtifactError, match="cannot replay"):
            artifacts.validate_run(runner.output, enabled=True)
        assert _open_artifact_descriptors(runner.output) == {}
        with pytest.raises(artifacts.ArtifactPublicationError):
            runner.effect("must-not-replay", "initialization", 11, request, observation)
    assert observed == ["once"]
    assert _open_artifact_descriptors(runner.output) == {}


@pytest.mark.parametrize("action", ("validate", "report"))
def test_cpu_public_readers_reject_native_entry_overflow_without_effects(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    no_native_effects: None,
    action: str,
) -> None:
    monkeypatch.setattr(io, "MAX_FILES", 128)
    runner = ready_native_runner(tmp_path, monkeypatch)
    add_native_entry_overflow(runner.output)
    before = {
        path.relative_to(runner.output): path.read_bytes()
        for path in runner.output.rglob("*")
        if path.is_file()
    }
    report = tmp_path / "report"
    with pytest.raises(ValueError, match="native cumulative entry bound"):
        if action == "validate":
            artifacts.validate_run(runner.output, enabled=True)
        else:
            artifacts.generate_report(runner.output, output_dir=report, enabled=True)
    assert not report.exists()
    assert _open_artifact_descriptors(runner.output) == {}
    assert all((runner.output / name).read_bytes() == content for name, content in before.items())


@pytest.mark.parametrize("change", ("mutate", "remove", "grow"))
def test_cpu_writer_rejects_native_rebaseline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    no_native_effects: None,
    change: str,
) -> None:
    runner = ready_native_runner(tmp_path, monkeypatch)
    source = store.ReadRun(runner.output)
    try:
        writer = source.append(None, None)
    finally:
        source.close()
    alter_native(runner, change)
    candidate = replace(runner.run, native_files=store.cpu_native_inventory(runner.output))
    try:
        if change == "grow":
            writer.finish(candidate)
        else:
            with pytest.raises(ValueError, match="native immutable commitment"):
                writer.finish(candidate)
    finally:
        writer.close()
    assert _open_artifact_descriptors(runner.output) == {}


@pytest.mark.parametrize("change", ("mutate", "remove"))
def test_cpu_reader_rejects_rehashed_historical_native_rebaseline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    no_native_effects: None,
    change: str,
) -> None:
    runner = ready_native_runner(tmp_path, monkeypatch)
    source = store.ReadRun(runner.output)
    try:
        writer = source.append(None, None)
    finally:
        source.close()
    alter_native(runner, change)
    candidate = replace(runner.run, native_files=store.cpu_native_inventory(runner.output))
    try:
        # Deliberately bypass only the writer's prior-commitment input to build a
        # hostile, correctly hashed graph. The reader gets no such bypass.
        writer.native_commitments = ()
        writer.finish(candidate)
    finally:
        writer.close()
    with pytest.raises(ValueError, match="native immutable commitment"):
        artifacts.validate_run(runner.output, enabled=True)
    assert _open_artifact_descriptors(runner.output) == {}
