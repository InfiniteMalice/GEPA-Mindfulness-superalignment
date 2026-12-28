"""Inert owner-boundary checks for publication retention and checkpoint coordinates."""

from __future__ import annotations

import hashlib
import os
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, NoReturn, cast

import pytest

pytest.importorskip("torch")
import torch

from evaluation.rmro import artifact_store as store
from evaluation.rmro import artifacts, cpu, finite
from evaluation.rmro.cpu_records import CPURun, CPUTrial
from evaluation.rmro.records import ResourceUsage
from gepa_mindfulness.training import checkpointing, engine
from gepa_mindfulness.training.backends import TorchPolicyBackend
from tests.test_rmro_artifact_admission import _open_artifact_descriptors
from tests.test_rmro_artifact_safety import _bytes
from tests.test_rmro_cpu import SyntheticClock, synthetic_fixture
from tests.test_rmro_cpu_inventory import ready_native_runner

TARGET = "inert-next-attempt"
REQUEST = ResourceUsage(rollouts=5, tokens=7, overhead_units=2, elapsed_seconds=1.0)


@pytest.fixture(autouse=True)
def no_native_effects(monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[..., NoReturn]]:
    calls: list[str] = []

    def forbidden(*args: Any, **kwargs: Any) -> NoReturn:
        calls.append("forbidden")
        raise AssertionError("prerequisite tests must not execute a native owner")

    for owner, names in (
        (torch.nn.Module, ("__init__",)),
        (engine.RLTrainingEngine, ("__init__", "train", "resume")),
        (
            TorchPolicyBackend,
            (
                "__init__",
                "generate",
                "evaluate",
                "backward",
                "optimizer_step",
                "save_checkpoint",
                "load_checkpoint",
                "load_checkpoint_bytes",
            ),
        ),
        (checkpointing.LocalCheckpointStore, ("save", "load")),
        (cpu._CPU, ("setup", "initialize")),
        (cpu, ("_feedback", "_private_cross", "_private_cell")),
        (finite, ("run_episode", "audit_episode", "generate_scenario")),
        (store, ("cpu_native_directory", "cpu_write_inputs")),
    ):
        for name in names:
            monkeypatch.setattr(owner, name, forbidden)
    yield forbidden
    assert calls == []


def paid_runner(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> cpu._CPU:
    """Real artifact/accounting owners retain known inert work, never a model update."""
    runner = ready_native_runner(tmp_path, monkeypatch)
    trial = CPUTrial(
        *runner.plan.trial_roster[0],
        initial_checkpoint_digest="a" * 64,
        initial_checksum="b" * 64,
        final_checksum="b" * 64,
        checkpoint_relative=None,
        applied_updates=0,
        optimizer_calls=0,
        generated=(cpu._capture({"inert_prior_observation": True}),),
        prepared=(),
        before=(),
        after=(),
        metrics=(),
        status="incomplete",
        reason="inert fixture; no model update",
    )

    def prior_work() -> None:
        runner.rollouts, runner.tokens, runner.overhead = 2, 3, 1
        runner.run = replace(runner.run, trials=(trial,))
        clock = cpu.perf_counter
        assert isinstance(clock, SyntheticClock)
        clock.value += 0.25

    assert runner.effect(
        "inert-prior-work",
        "initialization",
        11,
        ResourceUsage(rollouts=3, tokens=4, overhead_units=2, elapsed_seconds=1.0),
        prior_work,
    )
    assert runner.run.budget.charged.rollouts == 2
    assert runner.run.budget.charged.tokens == 3
    assert runner.run.budget.charged.elapsed_seconds == 0.25
    assert runner.run.budget.pending == ResourceUsage()
    assert len(runner.plan.trial_roster) == 24 and runner.run.trials == (trial,)
    return runner


@dataclass
class PendingFrontier:
    run: CPURun | None = None
    snapshot: store.ArtifactSnapshot | None = None
    files: dict[Path, bytes] = field(default_factory=dict)
    epoch: Path | None = None
    publications: int = 0
    armed: bool = False


def arm_after_pending(runner: cpu._CPU, monkeypatch: pytest.MonkeyPatch) -> PendingFrontier:
    frontier = PendingFrontier()
    publish = runner._publish

    def observed_publish(writer: store.Writer | None = None) -> None:
        frontier.publications += 1
        publish(writer)
        if frontier.run is None and runner.run.intents[-1].id == TARGET:
            source = store.ReadRun(runner.output)
            try:
                frontier.snapshot = source.snapshot
            finally:
                source.close()
            frontier.run = runner.run
            frontier.files = _bytes(runner.output)
            frontier.epoch = (
                runner.output / "private" / f"epoch-{frontier.snapshot.sequence + 1:06d}"
            )
            frontier.armed = True

    monkeypatch.setattr(runner, "_publish", observed_publish)
    return frontier


def assert_prefix_bytes(runner: cpu._CPU, frontier: PendingFrontier) -> None:
    assert frontier.run is not None and frontier.snapshot is not None and frontier.files
    assert all((runner.output / path).read_bytes() == data for path, data in frontier.files.items())


@pytest.mark.parametrize("boundary", ("read", "intent-file-sync", "epoch-sync", "reader-close"))
def test_dispatch_epoch_publication_failure_retains_live_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, boundary: str
) -> None:
    runner = paid_runner(tmp_path, monkeypatch)
    frontier = arm_after_pending(runner, monkeypatch)
    failure = OSError("injected dispatch publication failure: " + boundary)
    faults: list[str] = []
    callbacks: list[str] = []
    allocated: list[store.Writer] = []
    read, append, close, fsync = (
        store.ReadRun._read,
        store.ReadRun.append,
        store.ReadRun.close,
        os.fsync,
    )

    def fail() -> NoReturn:
        faults.append(boundary)
        raise failure

    def observed_read(source: store.ReadRun) -> store.ArtifactSnapshot:
        if frontier.armed and boundary == "read" and not faults:
            fail()
        return read(source)

    def observed_append(source: store.ReadRun, dispatches: Any, members: Any) -> store.Writer:
        writer = append(source, dispatches, members)
        if frontier.armed:
            allocated.append(writer)
        return writer

    def observed_close(source: store.ReadRun) -> None:
        close(source)
        if frontier.armed and boundary == "reader-close" and allocated and not faults:
            fail()

    def observed_sync(descriptor: int) -> None:
        if frontier.armed and not faults:
            assert frontier.epoch is not None
            target = os.readlink(f"/proc/self/fd/{descriptor}")
            if boundary == "intent-file-sync" and target == str(frontier.epoch / "intent.json"):
                fail()
            if (
                boundary == "epoch-sync"
                and target == str(frontier.epoch)
                and (frontier.epoch / "intent.json").exists()
            ):
                fail()
        fsync(descriptor)

    caught: Exception | None = None
    with monkeypatch.context() as patch:
        patch.setattr(store.ReadRun, "_read", observed_read)
        patch.setattr(store.ReadRun, "append", observed_append)
        patch.setattr(store.ReadRun, "close", observed_close)
        patch.setattr(os, "fsync", observed_sync)
        try:
            runner.effect(TARGET, "initialization", 11, REQUEST, lambda: callbacks.append("called"))
        except Exception as error:
            caught = error
        finally:
            leaked = _open_artifact_descriptors(runner.output)
            # Preserve the pre-cleanup observation on RED; clean only test-owned leaked FDs.
            print({"boundary": boundary, "descriptors_before_test_cleanup": leaked})
            for writer in allocated:
                if writer.root in leaked and writer.epoch in leaked:
                    writer.close()
    assert faults == [boundary] and callbacks == []
    assert isinstance(caught, artifacts.ArtifactPublicationError), repr(caught)
    assert caught.__cause__ is failure
    returned = caught.returned_run
    assert returned is runner.run and returned.publication_uncertain
    assert frontier.run is not None
    assert replace(returned, publication_uncertain=False) == frontier.run
    assert returned.budget.pending == REQUEST
    assert returned.budget.attempts[-1].attempt_id == TARGET
    assert returned.budget.attempts[-1].status == "pending"
    assert returned.budget.attempts[-1].actual is None
    assert returned.budget.charged.rollouts == 2 and returned.budget.charged.tokens == 3
    assert all(outcome.intent_id != TARGET for outcome in returned.outcomes)
    assert frontier.publications == 1 and leaked == {}
    assert_prefix_bytes(runner, frontier)
    assert frontier.epoch is not None
    if boundary == "read":
        assert not frontier.epoch.exists() and _bytes(runner.output) == frontier.files
        snapshot = cast(store.ArtifactSnapshot, artifacts.validate_run(runner.output, enabled=True))
        assert snapshot == frontier.snapshot and not snapshot.run.publication_uncertain
        assert snapshot.run.budget == returned.budget
        with pytest.raises(ValueError, match="CPU artifacts restore no current host"):
            artifacts.resume_run(runner.output, enabled=True)
    else:
        assert (frontier.epoch / "intent.json").exists()
        assert not (frontier.epoch / "checkpoint.json").exists()
        for action in (artifacts.validate_run, artifacts.resume_run):
            with pytest.raises(store.IncompleteArtifactError, match="cannot replay"):
                action(runner.output, enabled=True)
    with pytest.raises(ValueError, match="duplicate attempt"):
        runner.effect(TARGET, "initialization", 11, REQUEST, lambda: callbacks.append("replayed"))
    assert callbacks == [] and frontier.publications == 1
    assert _open_artifact_descriptors(runner.output) == {}


@pytest.mark.parametrize("boundary", ("after-read", "after-append"))
def test_dispatch_epoch_deadline_keeps_pending_without_callback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, boundary: str
) -> None:
    runner = paid_runner(tmp_path, monkeypatch)
    frontier = arm_after_pending(runner, monkeypatch)
    read, append = store.ReadRun._read, store.ReadRun.append
    crossed: list[str] = []
    callbacks: list[str] = []

    def cross() -> None:
        crossed.append(boundary)
        clock = cpu.perf_counter
        assert isinstance(clock, SyntheticClock)
        clock.value = 151.0

    def observed_read(source: store.ReadRun) -> store.ArtifactSnapshot:
        result = read(source)
        if frontier.armed and boundary == "after-read" and not crossed:
            cross()
        return result

    def observed_append(source: store.ReadRun, dispatches: Any, members: Any) -> store.Writer:
        result = append(source, dispatches, members)
        if frontier.armed and boundary == "after-append" and not crossed:
            cross()
        return result

    monkeypatch.setattr(store.ReadRun, "_read", observed_read)
    monkeypatch.setattr(store.ReadRun, "append", observed_append)
    assert not runner.effect(
        TARGET, "initialization", 11, REQUEST, lambda: callbacks.append("called")
    )
    assert crossed == [boundary] and callbacks == []
    assert runner.run.status == "stopped" and runner.run.stop_reason == "outer_elapsed_cap"
    assert not runner.run.publication_uncertain
    assert runner.run.budget.pending == REQUEST
    assert runner.run.budget.charged.rollouts == 2 and runner.run.budget.charged.tokens == 3
    outcome = runner.run.outcomes[-1]
    assert outcome.intent_id == TARGET and outcome.status == "not_executed"
    assert outcome.actual == ResourceUsage()
    assert frontier.publications == 2
    assert_prefix_bytes(runner, frontier)
    snapshot = artifacts.validate_run(runner.output, enabled=True)
    assert snapshot is not None and snapshot.run.outcomes == runner.run.outcomes
    assert snapshot.run.budget == runner.run.budget
    assert _open_artifact_descriptors(runner.output) == {}


def test_cpu_finish_failure_retains_returned_paid_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner = paid_runner(tmp_path, monkeypatch)
    frontier = arm_after_pending(runner, monkeypatch)
    finish = store.Writer.finish
    failure = OSError("injected finish failure after known returned work")
    callbacks: list[str] = []

    def rejected(writer: store.Writer, run: CPURun) -> store.ArtifactSnapshot:
        if frontier.armed:
            raise failure
        return finish(writer, run)

    def work() -> None:
        callbacks.append("once")
        runner.rollouts = runner.tokens = runner.overhead = 1
        clock = cpu.perf_counter
        assert isinstance(clock, SyntheticClock)
        clock.value += 0.25

    monkeypatch.setattr(store.Writer, "finish", rejected)
    with pytest.raises(artifacts.ArtifactPublicationError) as failed:
        runner.effect(TARGET, "initialization", 11, REQUEST, work)
    returned = failed.value.returned_run
    assert failed.value.__cause__ is failure
    assert returned is runner.run and returned.publication_uncertain
    assert callbacks == ["once"] and frontier.publications == 2
    assert returned.budget.pending == ResourceUsage()
    assert returned.budget.charged.rollouts == 3 and returned.budget.charged.tokens == 4
    outcome, charge = returned.outcomes[-1], returned.budget.attempts[-1]
    assert outcome.intent_id == charge.attempt_id == TARGET
    assert outcome.status == charge.status == "completed"
    assert outcome.actual == charge.actual
    assert outcome.actual.rollouts == outcome.actual.tokens == 1
    assert outcome.actual.elapsed_seconds == 0.25
    assert frontier.run is not None and returned.trials == frontier.run.trials
    assert_prefix_bytes(runner, frontier)
    assert frontier.epoch is not None and (frontier.epoch / "intent.json").exists()
    assert not (frontier.epoch / "checkpoint.json").exists()
    for action in (artifacts.validate_run, artifacts.resume_run):
        with pytest.raises(store.IncompleteArtifactError, match="cannot replay"):
            action(runner.output, enabled=True)
    assert _open_artifact_descriptors(runner.output) == {}


class PublicationAbort(BaseException):
    """An inert interruption sentinel, distinct from an ordinary publication failure."""


@dataclass
class PublicationProbe:
    runner: cpu._CPU
    prefix: dict[Path, bytes]
    writers: list[store.Writer] = field(default_factory=list)
    closed: list[store.Writer] = field(default_factory=list)
    finished: list[store.Writer] = field(default_factory=list)
    callbacks: list[str] = field(default_factory=list)
    origins: list[str] = field(default_factory=list)
    active: bool = False
    writer: store.Writer | None = None
    before_fault: CPURun | None = None
    faults: int = 0

    def fail(self, failure: BaseException) -> NoReturn:
        self.faults += 1
        self.before_fault = self.runner.run
        clock = cpu.perf_counter
        assert isinstance(clock, SyntheticClock)
        clock.value += 0.125
        raise failure

    def work(self) -> None:
        self.callbacks.append("once")
        self.runner.rollouts = self.runner.tokens = self.runner.overhead = 1
        clock = cpu.perf_counter
        assert isinstance(clock, SyntheticClock)
        clock.value += 0.25


def publication_probe(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> PublicationProbe:
    runner = paid_runner(tmp_path, monkeypatch)
    probe = PublicationProbe(runner, _bytes(runner.output))
    publish, append = runner._publish, store.ReadRun.append
    finish, close = artifacts._finish, store.Writer.close

    def observed_publish(writer: store.Writer | None = None) -> None:
        probe.active = True
        probe.origins.append("allocated" if writer is None else "supplied")
        probe.writer = writer
        if writer is not None:
            probe.writers.append(writer)
        try:
            publish(writer)
        finally:
            probe.active = False

    def observed_append(source: store.ReadRun, dispatches: Any, members: Any) -> store.Writer:
        writer = append(source, dispatches, members)
        if probe.active:
            probe.writer = writer
            probe.writers.append(writer)
        return writer

    def observed_finish(writer: store.Writer, run: Any, path: Path) -> store.ArtifactSnapshot:
        probe.finished.append(writer)
        return finish(writer, run, path)

    def observed_close(writer: store.Writer) -> None:
        if writer in probe.writers:
            probe.closed.append(writer)
        close(writer)

    monkeypatch.setattr(runner, "_publish", observed_publish)
    monkeypatch.setattr(store.ReadRun, "append", observed_append)
    monkeypatch.setattr(artifacts, "_finish", observed_finish)
    monkeypatch.setattr(store.Writer, "close", observed_close)
    return probe


def assert_publication_failure(
    probe: PublicationProbe, failure: BaseException, *, finish_owned: bool
) -> None:
    caught: BaseException | None = None
    try:
        probe.runner.effect(TARGET, "initialization", 11, REQUEST, probe.work)
    except BaseException as error:
        caught = error
    finally:
        leaked = _open_artifact_descriptors(probe.runner.output)
        closed_before_cleanup = tuple(probe.closed)
        print({"descriptors_before_test_cleanup": leaked})
        # Preserve RED's leak observation, then close only this test's owned descriptors.
        for writer in probe.writers:
            if (
                not any(writer is closed for closed in closed_before_cleanup)
                and writer.root in leaked
                and writer.epoch in leaked
            ):
                writer.close()
    assert probe.faults == 1 and probe.before_fault is not None
    if isinstance(failure, Exception):
        assert isinstance(caught, artifacts.ArtifactPublicationError)
        assert caught.__cause__ is failure and caught.returned_run is probe.runner.run
    else:
        assert caught is failure
    before, returned = probe.before_fault, probe.runner.run
    assert returned.publication_uncertain
    for name in (
        "budget",
        "intents",
        "outcomes",
        "trials",
        "native_files",
        "status",
        "stop_reason",
    ):
        assert getattr(returned, name) == getattr(before, name)
    assert returned.publication_seconds == before.publication_seconds + 0.125
    assert returned.last_publication_seconds == 0.125
    assert returned.observation_boundary == "post_publication"
    clock = cpu.perf_counter
    assert isinstance(clock, SyntheticClock)
    assert returned.elapsed_seconds == clock.value
    assert returned.orchestration_seconds == 0.125
    assert all(
        (probe.runner.output / path).read_bytes() == data for path, data in probe.prefix.items()
    )
    assert probe.writer is not None
    assert (probe.writer in probe.finished) is finish_owned
    supplied = probe.origins[-1] == "supplied"
    assert probe.callbacks == (["once"] if supplied else [])
    assert returned.budget.charged.rollouts == (3 if supplied else 2)
    assert returned.budget.charged.tokens == (4 if supplied else 3)
    assert returned.budget.pending == (ResourceUsage() if supplied else REQUEST)
    epoch = probe.runner.output / "private" / f"epoch-{probe.writer.sequence:06d}"
    assert (epoch / "intent.json").exists() and not (epoch / "checkpoint.json").exists()
    with pytest.raises(store.IncompleteArtifactError, match="cannot replay"):
        artifacts.validate_run(probe.runner.output, enabled=True)
    with pytest.raises(ValueError, match="duplicate attempt"):
        probe.runner.effect(TARGET, "initialization", 11, REQUEST, probe.work)
    assert probe.callbacks == (["once"] if supplied else [])
    assert leaked == {}
    assert all(closed_before_cleanup.count(writer) == 1 for writer in probe.writers)
    assert _open_artifact_descriptors(probe.runner.output) == {}


@pytest.mark.parametrize(
    "boundary,interrupted",
    (
        ("reader-close", False),
        ("reader-close", True),
        ("pre-observe", False),
        ("pre-observe", True),
    ),
    ids=(
        "allocated-reader-close-ordinary",
        "allocated-reader-close-base",
        "supplied-pre-observe-ordinary",
        "supplied-pre-observe-base",
    ),
)
def test_publish_pre_finish_failure_closes_owned_writer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, boundary: str, interrupted: bool
) -> None:
    probe = publication_probe(tmp_path, monkeypatch)
    failure = (
        PublicationAbort("inert publication interruption") if interrupted else OSError(boundary)
    )
    close, observe = store.ReadRun.close, probe.runner._observe

    def rejected_close(source: store.ReadRun) -> None:
        close(source)
        if boundary == "reader-close" and probe.active and probe.writer is not None:
            if probe.origins[-1] == "allocated" and not probe.faults:
                probe.fail(failure)

    def rejected_observe(phase: str) -> None:
        if boundary == "pre-observe" and phase == "pre_publication" and probe.active:
            if probe.origins[-1] == "supplied" and not probe.faults:
                probe.fail(failure)
        observe(phase)

    monkeypatch.setattr(store.ReadRun, "close", rejected_close)
    monkeypatch.setattr(probe.runner, "_observe", rejected_observe)
    assert_publication_failure(probe, failure, finish_owned=False)


def test_publish_success_transfers_cleanup_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    probe = publication_probe(tmp_path, monkeypatch)
    assert probe.runner.effect(TARGET, "initialization", 11, REQUEST, probe.work)
    assert probe.origins == ["allocated", "supplied"] and len(probe.writers) == 2
    assert probe.finished == probe.writers and probe.closed == probe.writers
    assert probe.callbacks == ["once"] and probe.faults == 0
    assert not probe.runner.run.publication_uncertain
    assert probe.runner.run.budget.pending == ResourceUsage()
    assert probe.runner.run.budget.charged.rollouts == 3
    assert probe.runner.run.budget.charged.tokens == 4
    assert all(
        (probe.runner.output / path).read_bytes() == data for path, data in probe.prefix.items()
    )
    snapshot = artifacts.validate_run(probe.runner.output, enabled=True)
    assert snapshot is not None and snapshot.run.budget == probe.runner.run.budget
    assert snapshot.run.outcomes == probe.runner.run.outcomes
    assert _open_artifact_descriptors(probe.runner.output) == {}


@pytest.mark.parametrize("origin", ("allocated", "supplied"))
@pytest.mark.parametrize("interrupted", (False, True), ids=("ordinary", "base"))
def test_publish_finish_failure_preserves_cleanup_owner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, origin: str, interrupted: bool
) -> None:
    probe = publication_probe(tmp_path, monkeypatch)
    failure = PublicationAbort("inert finish interruption") if interrupted else OSError("finish")
    finish = store.Writer.finish

    def rejected_finish(writer: store.Writer, run: Any) -> store.ArtifactSnapshot:
        if probe.active and probe.origins[-1] == origin and not probe.faults:
            probe.fail(failure)
        return finish(writer, run)

    monkeypatch.setattr(store.Writer, "finish", rejected_finish)
    assert_publication_failure(probe, failure, finish_owned=True)


if TYPE_CHECKING:
    _ConcretePath = Path
else:
    _ConcretePath = type(Path())


class NoResolvePath(_ConcretePath):
    def resolve(self, strict: bool = False) -> NoReturn:
        raise AssertionError("a missing checkpoint must not resolve the output base")


@dataclass
class TrainingObservation:
    runner: cpu._CPU
    error: Exception | None = None
    invocations: list[tuple[str, int]] = field(default_factory=list)
    manifests: list[Path] = field(default_factory=list)
    resumed: list[Path] = field(default_factory=list)
    development: list[str] = field(default_factory=list)
    closed: list[str] = field(default_factory=list)


def inert_training(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    forbidden: Callable[..., NoReturn],
    *,
    output_kind: str,
    role: str,
    checkpoint_mode: str = "owned",
) -> TrainingObservation:
    """Run the changed CPU boundary, with canonical manifest values and zero learned updates."""
    protocol, implementations, host, calls = synthetic_fixture(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cpu, "perf_counter", SyntheticClock())
    output = Path("run") if output_kind == "relative" else tmp_path / "run"
    if checkpoint_mode == "none":
        output = NoResolvePath("run")
    payload = b"inert initialization; never deserialized"
    directories: list[Path] = []

    class InertBackend:
        generate = optimizer_step = forbidden

        def load_checkpoint_bytes(self, value: bytes) -> None:
            assert value is payload

        def policy_parameter_checksum(self) -> str:
            return "b" * 64

        def close(self) -> None:
            observed.closed.append("closed")

    def backend_factory(config: Any) -> InertBackend:
        return InertBackend()

    host = replace(host, backend_factory=backend_factory)
    runner = cpu._CPU(cpu._plan(protocol, implementations, host), host, output, 0.0)
    observed = TrainingObservation(runner)
    spec = next(item for item in runner.plan.trial_roster if item[2] == role)
    runner.initial[spec[3]] = (payload, hashlib.sha256(payload).hexdigest(), "b" * 64)

    def directory(selected: cpu._CPU) -> Path:
        assert selected is runner
        path = output / "native" / f"invocation-{len(directories) + 1:04d}"
        directories.append(path)
        return path

    def development(selected: cpu._CPU, backend: Any, seed: int, phase: str) -> tuple:
        assert selected is runner and isinstance(backend, InertBackend) and seed == spec[3]
        observed.development.append(phase)
        return ()

    class InertEngine:
        def __init__(self, config: Any, *, backend_factory: Callable[[Any], Any]) -> None:
            self.config, self.backend_factory = config, backend_factory
            self.batch_preparer_factory = forbidden

        def result(self, mode: str, steps: int) -> SimpleNamespace:
            observed.invocations.append((mode, steps))
            backend = self.backend_factory(self.config)
            try:
                manifest = None
                if checkpoint_mode != "none":
                    path = Path(self.config.checkpoint.output_dir).resolve() / "checkpoint-00000000"
                    if checkpoint_mode == "foreign":
                        path = tmp_path / "run-foreign" / "checkpoints" / "checkpoint-00000000"
                    observed.manifests.append(path)
                    manifest = checkpointing.CheckpointManifest(
                        path=path,
                        checkpoint_id="checkpoint-00000000",
                        global_step=0,
                        backend_step=0,
                        backend_format_version=1,
                        dataset_hash=host.dataset_digest,
                        config_hash="c" * 64,
                        parent_checkpoint=None,
                        artifact_hashes={"backend.pt": "d" * 64, "training_state.pt": "e" * 64},
                    )
                return SimpleNamespace(checkpoint=manifest, log_directory=None)
            finally:
                backend.close()

        def train(self, *, max_steps: int) -> SimpleNamespace:
            return self.result("train", max_steps)

        def resume(self, checkpoint: Path, *, max_steps: int) -> SimpleNamespace:
            observed.resumed.append(checkpoint)
            assert checkpoint.resolve() == observed.manifests[0]
            assert not checkpoint.exists()
            return self.result("resume", max_steps)

    monkeypatch.setattr(cpu._CPU, "directory", directory)
    monkeypatch.setattr(cpu._CPU, "development", development)
    monkeypatch.setattr(engine, "RLTrainingEngine", InertEngine)
    try:
        runner.training(spec)
    except Exception as error:
        observed.error = error
    assert calls == [] and not output.exists()
    assert len(runner.run.trials) == 1 and len(runner.plan.trial_roster) == 24
    trial = runner.run.trials[0]
    assert trial.status == "incomplete" and trial.applied_updates == trial.optimizer_calls == 0
    assert runner.run.status != "completed" and not runner.run.private_cells
    return observed


@pytest.mark.parametrize(
    "output_kind,role",
    (
        ("relative", "anchor"),
        ("relative", "resume"),
        ("absolute", "anchor"),
        ("absolute", "resume"),
    ),
    ids=("relative-anchor", "relative-resume", "absolute-anchor", "absolute-resume"),
)
def test_training_retains_relative_checkpoint_suffix(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    no_native_effects: Callable[..., NoReturn],
    output_kind: str,
    role: str,
) -> None:
    observed = inert_training(
        tmp_path, monkeypatch, no_native_effects, output_kind=output_kind, role=role
    )
    assert isinstance(observed.error, ValueError)
    assert str(observed.error) == "requested CPU updates were not applied", repr(observed.error)
    ordinal = "0002" if role == "resume" else "0001"
    suffix = f"native/invocation-{ordinal}/checkpoints/checkpoint-00000000"
    assert observed.runner.run.trials[0].checkpoint_relative == suffix
    assert not Path(suffix).is_absolute()
    assert observed.development == ["before", "after"]
    if role == "resume":
        assert observed.invocations == [("train", 1), ("resume", 1)]
        assert observed.resumed == [
            observed.runner.output / "native/invocation-0001/checkpoints/checkpoint-00000000"
        ]
        assert observed.resumed[0].resolve() == observed.manifests[0]
        assert observed.closed == ["closed", "closed"]
    else:
        assert observed.invocations == [("train", 2)] and observed.resumed == []
        assert observed.closed == ["closed"]
    assert (observed.runner.output / suffix).resolve() == observed.manifests[-1]


@pytest.mark.parametrize("role", ("anchor", "resume"))
def test_training_without_checkpoint_preserves_absence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    no_native_effects: Callable[..., NoReturn],
    role: str,
) -> None:
    observed = inert_training(
        tmp_path,
        monkeypatch,
        no_native_effects,
        output_kind="relative",
        role=role,
        checkpoint_mode="none",
    )
    assert isinstance(observed.error, ValueError)
    expected = (
        "native resume requires its committed prior checkpoint"
        if role == "resume"
        else "requested CPU updates were not applied"
    )
    assert str(observed.error) == expected
    assert observed.runner.run.trials[0].checkpoint_relative is None
    assert observed.invocations == [("train", 1 if role == "resume" else 2)]
    assert observed.resumed == observed.manifests == [] and observed.closed == ["closed"]


@pytest.mark.parametrize("output_kind", ("relative", "absolute"))
def test_training_rejects_checkpoint_outside_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    no_native_effects: Callable[..., NoReturn],
    output_kind: str,
) -> None:
    observed = inert_training(
        tmp_path,
        monkeypatch,
        no_native_effects,
        output_kind=output_kind,
        role="resume",
        checkpoint_mode="foreign",
    )
    assert isinstance(observed.error, ValueError)
    assert observed.runner.run.trials[0].checkpoint_relative is None
    assert observed.invocations == [("train", 1)] and observed.resumed == []
    assert observed.development == ["before"] and observed.closed == ["closed"]
    assert observed.manifests == [tmp_path / "run-foreign/checkpoints/checkpoint-00000000"]
    assert not observed.manifests[0].exists()
