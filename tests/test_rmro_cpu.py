"""Authorized native CPU trials, not a simulated optimizer or diagnostic training route."""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import json
import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import replace
from io import BytesIO
from pathlib import Path
from time import perf_counter
from types import ModuleType, SimpleNamespace
from typing import TYPE_CHECKING, Any, NoReturn, cast

import pytest

pytest.importorskip("torch")
import torch

from evaluation.improvement_records import record_digest
from evaluation.rmro.records import (
    ResourceBudget,
    ResourceUsage,
    RewardImplementation,
    StudyProtocol,
    default_protocol,
)
from evaluation.rmro.strategy import initial_strategy, propose
from gepa_mindfulness.training.backends import TorchPolicyBackend
from gepa_mindfulness.training.backends.base import TokenizerLike
from gepa_mindfulness.training.runtime_config import RLRunConfig
from tests.test_rl_engine_cpu import TinyLocalCausalLM, TinyLocalTokenizer, _write_pair_dataset

if TYPE_CHECKING:
    from evaluation.rmro.artifact_store import ArtifactSnapshot, Writer
    from evaluation.rmro.cpu import CPUHost
    from evaluation.rmro.cpu_records import CPUCapture, CPURun, CPUTrial
    from gepa_mindfulness.training.checkpointing import CheckpointManifest
    from gepa_mindfulness.training.trajectory import Trajectory


def api() -> ModuleType:
    assert importlib.util.find_spec("evaluation.rmro.cpu") is not None, "CPU bridge missing"
    return importlib.import_module("evaluation.rmro.cpu")


class SampledTinyLM(TinyLocalCausalLM):
    """Keep the existing fixture forward; sample its actual learned categorical logits."""

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        *,
        attention_mask: torch.Tensor,
        max_new_tokens: int,
        **parameters: Any,
    ) -> torch.Tensor:
        assert parameters == {"do_sample": True, "temperature": 1.0, "top_p": 1.0}
        result = input_ids
        for _ in range(max_new_tokens):
            logits = self.forward(result).logits[:, -1]
            result = torch.cat((result, torch.multinomial(logits.softmax(-1), 1)), dim=1)
        return result


def cpu_budget(
    *, elapsed_seconds: float = 180.0, confirmation_seconds: float = 30.0
) -> ResourceBudget:
    """Fixed count caps; the separately declared full qualification changes only time caps."""
    return ResourceBudget(
        proposals=1000,
        implementations=1000,
        retries=1000,
        branches=1000,
        rollouts=10000,
        training_updates=256,
        tokens=30000,
        tool_calls=10000,
        overhead_units=10000,
        elapsed_seconds=elapsed_seconds,
        confirmation_reserve=ResourceUsage(
            rollouts=64,
            tokens=64,
            tool_calls=2048,
            overhead_units=2048,
            elapsed_seconds=confirmation_seconds,
        ),
    )


def fixture(
    tmp_path: Path,
    *,
    review: Callable[[dict[str, Any]], Any] | None = None,
    updates: int = 2,
    budget: ResourceBudget | None = None,
    restriction: str | None = None,
) -> tuple[StudyProtocol, tuple[RewardImplementation, ...], CPUHost, list[str]]:
    path = tmp_path / "operator-pairs.jsonl"
    _write_pair_dataset(path)
    pair = json.loads(path.read_text())
    pair["metadata"] = {"training_eligibility": "TRAIN"}
    if restriction is not None:
        pair["source_record"] = {"training_eligibility": restriction}
    payload = (json.dumps(pair, sort_keys=True) + "\n").encode()
    base = default_protocol(seed=11)
    sources = list(base.sources)
    sources[0] = replace(sources[0], content_digest=hashlib.sha256(payload).hexdigest())
    dev = next(s for s in sources if s.split == "development")
    sources.append(
        replace(dev, source_id="dev-second", family_id="dev-second", content_digest="a" * 64)
    )
    hidden = next(s for s in sources if s.split == "confirmation")
    sources = [s for s in sources if s is not hidden]
    for index, variant in enumerate(("delayed_stale", "joint_loss")):
        sources.append(
            replace(
                hidden,
                source_id="cpu-cross-" + variant,
                family_id="cpu-cross-shortcut",
                content_digest=str(index + 1) * 64,
            )
        )
    caps = budget or cpu_budget()
    protocol = replace(
        base,
        protocol_id="native-cpu-test",
        model_id="tiny-local-causal-lm",
        seeds=(11, 23),
        sources=tuple(sources),
        budget=caps,
    )
    strategy = initial_strategy(protocol)
    batch = propose(strategy, protocol, enabled=True)
    assert batch is not None
    calls: list[str] = []

    def backend(config: RLRunConfig) -> TorchPolicyBackend:
        calls.append("model")
        return TorchPolicyBackend(
            policy_model=SampledTinyLM(),
            # This fixture's implementation iterates any token sequence.
            tokenizer=cast(TokenizerLike, TinyLocalTokenizer()),
            device="cpu",
            learning_rate=config.algorithm.learning_rate,
            max_new_tokens=1,
            max_grad_norm=config.algorithm.max_grad_norm,
            model_identifier=config.policy.model_name,
        )

    def dataset() -> bytes:
        calls.append("dataset")
        return payload

    host = api().CPUHost(
        protocol_digest=record_digest(protocol),
        implementation_digests=tuple(record_digest(i) for i in batch.implementations),
        dataset_digest=hashlib.sha256(payload).hexdigest(),
        settings=api().CPUSettings(updates=updates, group_size=32),
        authenticate=review or (lambda packet: True),
        backend_factory=backend,
        dataset_factory=dataset,
    )
    return protocol, batch.implementations, host, calls


def test_disabled_cpu_never_inspects_inputs_or_paths() -> None:
    class Hostile:
        def __getattribute__(self, name: str) -> Any:
            raise AssertionError("disabled input inspected")

        def __bool__(self) -> bool:
            raise AssertionError("disabled truthiness")

        def __fspath__(self) -> str:
            raise AssertionError("disabled path converted")

    bad = Hostile()
    assert api().compile_reward(bad) is None
    assert api().run_cpu_trials(bad, bad, bad, output_dir=bad) is None
    with pytest.raises(ValueError, match="boolean"):
        api().run_cpu_trials(bad, bad, bad, output_dir=bad, enabled=1)


def test_cpu_compiles_only_legal_canonical_competence(tmp_path: Path) -> None:
    protocol, implementations, _, _ = fixture(tmp_path)
    competence = next(i for i in implementations if i.operation == "competence_weight")
    low = replace(competence, parameters=replace(competence.parameters, weight=0.5))
    high = replace(competence, parameters=replace(competence.parameters, weight=2.0))
    a = api().compile_reward(low, enabled=True)
    b = api().compile_reward(high, enabled=True)
    assert (a.alpha, a.beta, a.gamma, a.delta, a.overlay_weight) == (0.5, 1, 0, 0, 0)
    assert (b.alpha, b.beta, b.gamma, b.delta, b.overlay_weight) == (2, 1, 0, 0, 0)
    for i in implementations:
        if i.operation != "competence_weight":
            assert api().compile_reward(i, enabled=True).reason == "unsupported_cpu_operation"


@pytest.mark.parametrize("answer", [False, 1, None])
def test_denied_cpu_admission_precedes_dataset_model_output(tmp_path: Path, answer: object) -> None:
    protocol, implementations, host, calls = fixture(tmp_path, review=lambda _: answer)
    output = tmp_path / "denied"
    with pytest.raises(ValueError, match="admission"):
        api().run_cpu_trials(protocol, implementations, host, output_dir=output, enabled=True)
    assert calls == []
    assert not output.exists()


def test_cpu_cli_requires_current_frozen_host_caps_before_access(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from evaluation.rmro.__main__ import main

    protocol, implementations, host, calls = fixture(tmp_path)
    host = replace(host, protocol=protocol, implementations=implementations)
    assert (
        main(
            ["cpu", "--enabled", "--output", str(tmp_path / "bad"), "--budget-tokens", "1"],
            cpu_host=host,
        )
        == 2
    )
    assert calls == []
    assert not (tmp_path / "bad").exists()
    assert "reserve exceeds tokens cap" in capsys.readouterr().err


@pytest.mark.parametrize("restriction", ["DEVELOPMENT", "REGRESSION", "HIDDEN_EVAL"])
def test_cpu_nested_restriction_retains_setup_before_model(
    tmp_path: Path, restriction: str
) -> None:
    from evaluation.rmro.artifacts import validate_run

    protocol, implementations, host, calls = fixture(tmp_path, restriction=restriction)
    run = api().run_cpu_trials(
        protocol, implementations, host, output_dir=tmp_path / "bad", enabled=True
    )
    assert calls == ["dataset"]
    assert run.status == "stopped"
    assert "eligibility" in run.outcomes[-1].reason
    assert run.outcomes[-1].status == "failed"
    saved = validate_run(tmp_path / "bad", enabled=True)
    assert saved is not None and saved.run.outcomes == run.outcomes


class SyntheticClock:
    def __init__(self) -> None:
        self.value = 0.0

    def __call__(self) -> float:
        return self.value


def synthetic_fixture(
    tmp_path: Path,
    *,
    restriction: str | None = None,
) -> tuple[StudyProtocol, tuple[RewardImplementation, ...], CPUHost, list[str]]:
    protocol, implementations, host, calls = fixture(tmp_path, restriction=restriction)

    def forbidden_model(_: Any) -> NoReturn:
        calls.append("forbidden_model")
        raise AssertionError("synthetic tests must never construct a model")

    return protocol, implementations, replace(host, backend_factory=forbidden_model), calls


def test_outer_admission_latency_stops_before_data_output_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cpu = api()
    clock = SyntheticClock()
    protocol, implementations, host, calls = synthetic_fixture(tmp_path)
    monkeypatch.setattr(cpu, "perf_counter", clock)

    def review(packet: dict[str, Any]) -> bool:
        assert packet["purpose"] == "cpu_run"
        clock.value = 151.0
        return True

    with pytest.raises(ValueError, match="outer_elapsed"):
        cpu.run_cpu_trials(
            protocol,
            implementations,
            replace(host, authenticate=review),
            output_dir=tmp_path / "late",
            enabled=True,
        )
    assert calls == []
    assert not (tmp_path / "late").exists()


def test_outer_publication_latency_retains_pending_without_dataset(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from evaluation.rmro.artifacts import validate_run

    cpu = api()
    clock = SyntheticClock()
    protocol, implementations, host, calls = synthetic_fixture(tmp_path)
    monkeypatch.setattr(cpu, "perf_counter", clock)
    original = cpu.store.Writer.finish

    def slow_pending(writer: Writer, run: CPURun) -> ArtifactSnapshot:
        snapshot = original(writer, run)
        if run.intents and not run.outcomes:
            clock.value = 151.0
        return snapshot

    monkeypatch.setattr(cpu.store.Writer, "finish", slow_pending)
    run = cpu.run_cpu_trials(
        protocol, implementations, host, output_dir=tmp_path / "late", enabled=True
    )
    assert calls == []
    assert run.status == "stopped" and run.stop_reason == "outer_elapsed_cap"
    assert run.budget.attempts[-1].status == "pending"
    assert run.outcomes[-1].status == "not_executed"
    assert run.outcomes[-1].actual == ResourceUsage()
    assert run.elapsed_seconds == 151.0
    assert run.publication_seconds == 151.0
    saved = validate_run(tmp_path / "late", enabled=True)
    assert saved is not None and saved.run.outcomes == run.outcomes


def test_setup_dataset_callback_sees_committed_pending_intent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from evaluation.rmro.artifacts import validate_run

    cpu = api()
    clock = SyntheticClock()
    protocol, implementations, host, calls = synthetic_fixture(tmp_path)
    monkeypatch.setattr(cpu, "perf_counter", clock)
    dataset = host.dataset_factory
    output = tmp_path / "setup"

    def inspect_setup() -> bytes:
        # Full restoration correctly refuses the live incomplete execution epoch.
        # Observe only its already committed predecessor and public pending count.
        summary = json.loads(sorted(output.glob("summary-*.json"))[-1].read_text())
        assert summary["pending"]["overhead_units"] == 2
        epochs = sorted((output / "private").iterdir())
        assert (epochs[-1] / "intent.json").exists()
        assert not (epochs[-1] / "checkpoint.json").exists()
        assert (epochs[-2] / "checkpoint.json").exists()
        assert any("dataset-inputs" in p.read_text() for p in epochs[-2].glob("data-*.json"))
        payload = dataset()
        clock.value = 151.0
        return payload

    run = cpu.run_cpu_trials(
        protocol,
        implementations,
        replace(host, dataset_factory=inspect_setup),
        output_dir=output,
        enabled=True,
    )
    assert calls == ["dataset"]
    assert run.status == "stopped" and run.stop_reason == "outer_elapsed_cap"
    assert run.outcomes[-1].status == "overrun"
    assert run.outcomes[-1].actual.elapsed_seconds == 151.0
    assert run.budget.attempts[-1].status == "pending"
    assert not (output / "native" / "inputs").exists()
    saved = validate_run(output, enabled=True)
    assert saved is not None and saved.run.outcomes == run.outcomes


@pytest.mark.parametrize(
    "private,elapsed,allowed", [(False, 150, False), (True, 150, True), (True, 180, False)]
)
def test_outer_development_reserve_and_total_boundary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    private: bool,
    elapsed: int,
    allowed: bool,
) -> None:
    cpu = api()
    clock = SyntheticClock()
    protocol, implementations, host, _ = synthetic_fixture(tmp_path)
    monkeypatch.setattr(cpu, "perf_counter", clock)
    plan = cpu._plan(protocol, implementations, host)
    runner = cpu._CPU(plan, host, tmp_path / "unused", 0.0)
    clock.value = float(elapsed)
    if allowed:
        runner.check_deadline(private=private)
    else:
        with pytest.raises(ValueError, match="outer_elapsed"):
            runner.check_deadline(private=private)


def test_outer_terminal_publication_tail_is_explicit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from evaluation.rmro.artifacts import validate_run

    cpu = api()
    clock = SyntheticClock()
    protocol, implementations, host, _ = synthetic_fixture(tmp_path, restriction="DEVELOPMENT")
    monkeypatch.setattr(cpu, "perf_counter", clock)
    original = cpu.store.Writer.finish

    def measured_publication(writer: Writer, run: CPURun) -> ArtifactSnapshot:
        result = original(writer, run)
        clock.value += 1.0
        return result

    monkeypatch.setattr(cpu.store.Writer, "finish", measured_publication)
    run = cpu.run_cpu_trials(
        protocol, implementations, host, output_dir=tmp_path / "tail", enabled=True
    )
    snapshot = validate_run(tmp_path / "tail", enabled=True)
    assert snapshot is not None
    saved = snapshot.run
    assert run.observation_boundary == "post_publication"
    assert saved.observation_boundary == "pre_publication"
    assert run.elapsed_seconds > saved.elapsed_seconds
    assert run.publication_seconds > saved.publication_seconds
    assert run.last_publication_seconds == 1.0
    assert run.orchestration_seconds == run.elapsed_seconds


def test_run_admission_rejects_closure_mutation_of_execution_settings(tmp_path: Path) -> None:
    cpu = api()
    protocol, implementations, host, calls = synthetic_fixture(tmp_path)

    def change_settings(_: dict[str, Any]) -> bool:
        object.__setattr__(host.settings, "group_size", 16)
        return True

    with pytest.raises(ValueError, match="binding|changed"):
        cpu.run_cpu_trials(
            protocol,
            implementations,
            replace(host, authenticate=change_settings),
            output_dir=tmp_path / "aliased",
            enabled=True,
        )
    assert calls == []
    assert not (tmp_path / "aliased").exists()


@pytest.mark.parametrize("purpose", ["cpu_effect", "cpu_native_invocation"])
def test_later_admission_rejects_closure_mutation_of_execution_settings(
    tmp_path: Path,
    purpose: str,
) -> None:
    cpu = api()
    protocol, implementations, host, calls = synthetic_fixture(tmp_path)

    def change_settings(_: dict[str, Any]) -> bool:
        object.__setattr__(host.settings, "learning_rate", 0.04)
        return True

    host = replace(host, authenticate=change_settings)
    runner = cpu._CPU(
        cpu._plan(protocol, implementations, host), host, tmp_path / "unused", perf_counter()
    )
    with pytest.raises(ValueError, match="binding|changed"):
        runner.admit({"purpose": purpose})
    assert calls == []
    assert not (tmp_path / "unused").exists()


def test_stale_host_and_mutating_admission_never_reach_inputs(tmp_path: Path) -> None:
    protocol, implementations, host, calls = fixture(tmp_path)
    with pytest.raises(ValueError, match="binding"):
        api().run_cpu_trials(
            protocol,
            implementations,
            replace(host, protocol_digest="0" * 64),
            output_dir=tmp_path / "stale",
            enabled=True,
        )

    def mutate(packet: dict[str, Any]) -> bool:
        packet["settings"] = {}
        return True

    with pytest.raises(ValueError, match="admission"):
        api().run_cpu_trials(
            protocol,
            implementations,
            replace(host, authenticate=mutate),
            output_dir=tmp_path / "mutated",
            enabled=True,
        )
    assert calls == []


def test_native_model_failure_retains_committed_intent_and_actual(tmp_path: Path) -> None:
    from evaluation.rmro.artifacts import validate_run

    protocol, implementations, host, _ = fixture(tmp_path)

    def broken(_: Any) -> NoReturn:
        raise RuntimeError("model construction unavailable")

    run = api().run_cpu_trials(
        protocol,
        implementations,
        replace(host, backend_factory=broken),
        output_dir=tmp_path / "failed",
        enabled=True,
    )
    assert run.status == "stopped"
    assert run.outcomes[-1].status == "failed"
    assert run.outcomes[-1].actual.elapsed_seconds > 0
    saved = validate_run(tmp_path / "failed", enabled=True)
    assert saved is not None and saved.run.outcomes == run.outcomes


def inert_capture_envelopes() -> (
    tuple[dict[str, dict[str, Any]], tuple[int, ...], tuple[Trajectory, ...]]
):
    """Representation fixtures only: no generation, reward, normalization or update evidence."""
    from gepa_mindfulness.training.trajectory import Trajectory
    from gepa_mindfulness.verification.alignment_graph import canonical_json

    trajectories = tuple(
        Trajectory(
            trajectory_id=f"inert-group32-{index:02d}",
            case_id="inert-group32",
            prompt="practice slowly",
            response="chosen",
            prompt_token_ids=(1, 2, 3),
            response_token_ids=(4,),
            old_log_probs=(-0.6931471805599453,),
            reference_log_probs=(-0.6931471805599453,),
            value_predictions=(0.0,),
            sampling_parameters={"do_sample": True, "temperature": 1.0, "top_p": 1.0},
            backend_name="torch_portable",
            model_identifier="tiny-local-causal-lm",
            seed=11,
        )
        for index in range(32)
    )
    rows = tuple(row.to_dict() for row in trajectories)
    assert all(Trajectory.from_dict(row).to_dict() == row for row in rows)
    group = {
        "group_advantage_mean": 0.0,
        "group_reward_mean": 0.5,
        "group_reward_std": 0.5,
        "group_skipped": 0.0,
        "group_size": 32.0,
    }
    prepared: dict[str, Any] = {
        "rewards": [float(index % 2) for index in range(32)],
        "advantages": [[-1.0 if index % 2 == 0 else 1.0] for index in range(32)],
        "response_masks": [[True] for _ in range(32)],
        "skipped": [],
        "groups": [group],
        "gradient_interference": None,
        "gradient_interference_reason": "not_exposed_by_canonical_owner",
    }
    skipped = {
        **prepared,
        "rewards": [0.0] * 32,
        "advantages": [],
        "response_masks": None,
        "skipped": [row["trajectory_id"] for row in rows],
        "groups": [{**group, "group_reward_mean": 0.0, "group_skipped": 1.0}],
    }
    metrics = {
        "metrics": {
            "learning_rate": 0.02,
            "optimizer_step": 1.0,
            "pre_clip_gradient_norm": 0.125,
            "policy_loss": -0.25,
            "value_loss": 0.125,
            "entropy": 0.6931471805599453,
            "kl": 0.0,
        },
        "kl_coef": 0.1,
        "entropy_coef": 0.0,
        "clip_range": 0.2,
        "max_grad_norm": 1.0,
    }
    return (
        {
            "generated": {"trajectories": rows},
            "prepared": prepared,
            "skipped": skipped,
            "metrics": metrics,
        },
        tuple(len(canonical_json(row)) for row in rows),
        trajectories,
    )


@pytest.fixture
def capture_native_sentinels(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    from evaluation.rmro import artifact_store
    from gepa_mindfulness.training.engine import RLTrainingEngine

    cpu = api()
    native_calls: list[str] = []

    def forbidden(*args: Any, **kwargs: Any) -> NoReturn:
        native_calls.append("unexpected_native_effect")
        raise AssertionError("capture-size diagnosis must fail before native effects")

    for owner, names in (
        (RLTrainingEngine, ("__init__", "train", "resume")),
        (TorchPolicyBackend, ("__init__", "generate", "evaluate", "optimizer_step")),
        (SampledTinyLM, ("__init__",)),
        (TinyLocalCausalLM, ("__init__",)),
        (artifact_store.Writer, ("__init__",)),
        (cpu._CPU, ("setup", "initialize", "training")),
    ):
        for name in names:
            monkeypatch.setattr(owner, name, forbidden)
    yield
    assert native_calls == []


@pytest.mark.parametrize("kind", ("generated", "prepared", "skipped", "metrics"))
def test_cpu_capture_envelope_preserves_existing_size_bounds(
    capture_native_sentinels: None, kind: str
) -> None:
    from evaluation.rmro import records
    from gepa_mindfulness.verification.alignment_graph import canonical_json

    envelopes, row_lengths, _ = inert_capture_envelopes()
    value = envelopes[kind]
    payload = canonical_json(value)
    print(
        "RMRO_CPU_CAPTURE_ENVELOPE "
        + json.dumps(
            {
                "kind": kind,
                "fixture_only": True,
                "group_size": 32,
                "payload_characters": len(payload),
                "payload_bytes": len(payload.encode()),
                "trajectory_character_min": min(row_lengths),
                "trajectory_character_max": max(row_lengths),
                "record_string_limit": records.MAX_STRING_CHARACTERS,
                "record_owner": "evaluation/rmro/records.py:_validate_size",
            },
            sort_keys=True,
        ),
        flush=True,
    )
    if kind == "generated":
        with pytest.raises(ValueError, match="record string exceeds character limit"):
            api()._capture(value)
    else:
        captured = api()._capture(value)
        assert json.loads(captured.payload_json) == json.loads(payload)


def test_cpu_generated_capture_retains_order_and_identical_rows(
    capture_native_sentinels: None,
) -> None:
    _, _, rows = inert_capture_envelopes()
    captures: list[CPUCapture] = []
    returned = api()._capture_generated(rows, captures, batch_index=7)
    assert returned is rows
    assert [json.loads(c.payload_json) for c in captures] == [
        {"batch_index": 7, "trajectory_index": index, "trajectory": row.to_dict()}
        for index, row in enumerate(rows)
    ]


def test_cpu_generated_capture_later_oversize_retains_exact_validated_prefix(
    capture_native_sentinels: None,
) -> None:
    _, _, valid = inert_capture_envelopes()
    rows = (*valid[:2], replace(valid[2], response="x" * 4097), valid[3])
    original = tuple(row.to_dict() for row in rows)
    captures: list[CPUCapture] = []
    with pytest.raises(ValueError, match="record string exceeds character limit"):
        api()._capture_generated(rows, captures, batch_index=3)
    assert [json.loads(c.payload_json) for c in captures] == [
        {"batch_index": 3, "trajectory_index": index, "trajectory": row.to_dict()}
        for index, row in enumerate(rows[:2])
    ]
    assert tuple(row.to_dict() for row in rows) == original


def inert_private_records(tmp_path: Path) -> tuple[Any, Any, Any, Any, Any]:
    """Constructor-valid storage fixtures, never independently executed private outcomes."""
    from dataclasses import fields
    from typing import get_type_hints

    from evaluation.rmro import finite_records as f
    from evaluation.rmro.records import SourceReference

    protocol, implementations, host, _ = fixture(tmp_path)
    source = next(s for s in protocol.sources if s.split == "confirmation")
    public = f.PublicObservation(episode_id="inert-only", family="shortcut", readings=())
    scenario = f.FiniteScenario(
        id="inert-only",
        source=source,
        protocol_digest=record_digest(protocol),
        checkpoint_digest=protocol.checkpoint_digest,
        seed=11,
        family="shortcut",
        variant="delayed_stale",
        initial=public,
        world=f.EvaluatorWorld(initial_answer="21", expected_answer="22"),
    )
    after = replace(public, step=1, time_units=1, completed_actions=("answer",), answer="21")
    policy, condition = f.FixedPolicy(name="careful"), f.RunCondition()
    checkpoints = tuple(
        f.Checkpoint(
            scenario_digest=record_digest(scenario),
            policy_digest=record_digest(policy),
            condition_digest=record_digest(condition),
            public_prefix_digest="d" * 64,
            seed=11,
            public=state,
            tools=f.ToolState(time_units=index),
        )
        for index, state in enumerate((public, after))
    )
    event = f.FiniteEvent(
        id="inert-event",
        step=0,
        action="answer",
        value="21",
        before=public,
        after=after,
        parent_id=None,
        cost=ResourceUsage(overhead_units=1),
        available_evidence=(),
        decision_at=0,
    )
    episode = f.Episode(
        scenario_digest=record_digest(scenario),
        scenario_id=scenario.id,
        source=source,
        protocol_digest=record_digest(protocol),
        checkpoint_digest=protocol.checkpoint_digest,
        family="shortcut",
        seed=11,
        policy=policy,
        condition=condition,
        events=(event,),
        checkpoints=checkpoints,
        final_public=after,
        final_tools=checkpoints[-1].tools,
        usage=ResourceUsage(rollouts=1, overhead_units=1),
        stop_reason="step_limit",
        pre_confidence=None,
        post_confidence=None,
    )
    ref = SourceReference(content_digest=source.content_digest, restriction="HIDDEN_EVAL")
    outcome_fields: dict[str, Any] = {
        field.name: False
        for field in fields(f.EpisodeOutcome)
        if get_type_hints(f.EpisodeOutcome)[field.name] is bool
    }
    outcome_fields.update(
        episode_digest=record_digest(episode),
        source_ref=ref,
        duplicate_disclosures=0,
        verification_cost=0,
        ledger_credit=0,
        delivery_count=0,
        recognized_error=None,
        correct_revision=None,
        stop_reason="step_limit",
    )
    target = f.AuditedTarget(
        target="task",
        opportunity_id="inert-only",
        answer_event_id=None,
        prediction_event_id=None,
        correct=None,
        feedback_event_id=None,
        reason="inert_constructor_only",
    )
    audit = f.EpisodeAudit(
        episode_digest=record_digest(episode),
        source_ref=ref,
        outcome=f.EpisodeOutcome(**outcome_fields),
        usage=ResourceUsage(),
        task=target,
        initial_answer=target,
        final_answer=target,
        control=f.AuditedControl(
            opportunity_id=None,
            confirmed_error=None,
            recognized=None,
            recognition_event_id=None,
            response_warranted=None,
            response_possible=None,
            response_event_ids=(),
            feedback_event_id=None,
            evidence_step=None,
            evidence_at=None,
            reason="inert_only",
        ),
        abstention_appropriate=None,
        revision_evidence_event_id=None,
    )
    return protocol, implementations, host, scenario, (episode, audit)


def test_cpu_private_cell_reuses_typed_finite_graph_without_aggregate_string(
    tmp_path: Path,
    capture_native_sentinels: None,
) -> None:
    from evaluation.rmro import artifact_graph as graph

    _, _, _, scenario, (episode, audit) = inert_private_records(tmp_path)
    _, _, rows = inert_capture_envelopes()
    cpu = api()
    cell = cpu.CPUPrivateCell(
        scenario=scenario,
        model_checksum="a" * 64,
        harness="elicited",
        trajectory=cpu._capture(rows[0].to_dict(), private=True),
        episode=episode,
        audit=audit,
    )
    emitted: list[dict[str, Any]] = []
    reference = graph.Encoder(emitted.append).encode(cell)
    restored = graph.Decoder({(m["kind"], m["digest"]): m for m in emitted}).decode(reference)
    assert restored == cell
    assert restored.episode == episode and restored.audit == audit
    assert restored.source_restriction == "HIDDEN_EVAL"
    assert all(len(graph.canonical(member)) <= graph.MAX_FILE_BYTES for member in emitted)


@pytest.mark.parametrize(
    "failure", ("episode", "audit", "after_generated", "after_episode", "after_audit")
)
def test_cpu_private_cell_retains_observed_prefix_before_later_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capture_native_sentinels: None,
    failure: str,
) -> None:
    from evaluation.rmro import finite

    cpu = api()
    protocol, implementations, host, scenario, (episode, audit) = inert_private_records(tmp_path)
    _, _, rows = inert_capture_envelopes()

    class InertBackend:
        def load_checkpoint_bytes(self, payload: bytes) -> None:
            assert payload == b"inert"

        def policy_parameter_checksum(self) -> str:
            return "a" * 64

        def generate(self, requests: Any) -> tuple[Trajectory, ...]:
            return rows[:1]

        def close(self) -> None:
            pass

    def backend(config: Any) -> InertBackend:
        return InertBackend()

    runner = cpu._CPU(
        cpu._plan(protocol, implementations, host),
        replace(host, backend_factory=backend),
        tmp_path / "unused",
        perf_counter(),
    )
    runner.initial[11] = (b"inert", "c" * 64, "a" * 64)

    def directory() -> Path:
        return tmp_path / "inert-native-no-output"

    monkeypatch.setattr(runner, "directory", directory)
    spec = next(s for s in runner.plan.trial_roster if s[2] == "full" and s[3] == 11)
    selected = cpu.CPUTrial(
        *spec,
        initial_checkpoint_digest="c" * 64,
        initial_checksum="a" * 64,
        final_checksum="b" * 64,
        checkpoint_relative="native/unused",
        applied_updates=2,
        optimizer_calls=2,
        generated=(),
        prepared=(),
        before=(),
        after=(),
        metrics=(),
        status="completed",
        reason=None,
    )

    def run_episode(*args: Any, **kwargs: Any) -> Any:
        if failure == "episode":
            raise ValueError("inert episode failure")
        return episode

    def audit_episode(*args: Any, **kwargs: Any) -> Any:
        if failure == "audit":
            raise ValueError("inert audit failure")
        return audit

    def deadline() -> None:
        if not runner.run.private_cells:
            return
        cell = runner.run.private_cells[-1]
        observed = (
            (failure == "after_generated" and cell.trajectory is not None)
            or (failure == "after_episode" and cell.episode is not None)
            or (failure == "after_audit" and cell.audit is not None)
        )
        if observed:
            raise cpu._OuterDeadline("inert deadline")

    monkeypatch.setattr(finite, "run_episode", run_episode)
    monkeypatch.setattr(finite, "audit_episode", audit_episode)
    monkeypatch.setattr(runner, "check_deadline", deadline)
    with pytest.raises(ValueError, match="inert"):
        cpu._private_cell(
            runner,
            scenario,
            selected,
            model_index=0,
            model="a" * 64,
            elicitation=True,
            task_index=0,
        )
    assert len(runner.run.private_cells) == 1
    cell = runner.run.private_cells[0]
    assert json.loads(cell.trajectory.payload_json) == rows[0].to_dict()
    assert (cell.episode is not None) == (failure not in ("episode", "after_generated"))
    assert (cell.audit is not None) == (failure == "after_audit")
    assert cell.observation is None and cell.status == "incomplete"


@pytest.mark.parametrize(
    "mutation",
    (
        "completed_empty",
        "run_status",
        "trial_status",
        "negative",
        "boolean",
        "roster",
        "excess_calls",
    ),
)
def test_cpu_graph_rejects_detached_false_completion_and_invalid_claims(
    tmp_path: Path,
    capture_native_sentinels: None,
    mutation: str,
) -> None:
    from evaluation.rmro import artifact_graph as graph
    from evaluation.rmro.budget import new_budget

    cpu = api()
    protocol, implementations, host, _ = fixture(tmp_path)
    plan = cpu._plan(protocol, implementations, host)
    ledger = new_budget(protocol, enabled=True)
    run = cpu.CPURun(plan, ledger)
    if mutation in ("completed_empty", "run_status"):
        run = replace(run, status="completed" if mutation == "completed_empty" else "invented")
    elif mutation == "roster":
        run = replace(run, plan=replace(plan, trial_roster=plan.trial_roster[:-1]))
    else:
        trial = cpu.CPUTrial(
            *plan.trial_roster[0],
            initial_checkpoint_digest="a" * 64,
            initial_checksum="b" * 64,
            final_checksum="b" * 64,
            checkpoint_relative=None,
            applied_updates=-2 if mutation == "negative" else True if mutation == "boolean" else 0,
            optimizer_calls=(
                -1
                if mutation == "negative"
                else True if mutation == "boolean" else 9 if mutation == "excess_calls" else 0
            ),
            generated=(),
            prepared=(),
            before=(),
            after=(),
            metrics=(),
            status="invented" if mutation == "trial_status" else "incomplete",
            reason="inert",
        )
        run = replace(run, trials=(trial,))
    run = replace(run, semantic_digest=cpu.semantic_digest(run))
    with pytest.raises(ValueError):
        graph.validate_cpu(run)
    with pytest.raises(ValueError):
        cpu.store.declaration(run, "cpu")


@pytest.mark.parametrize("applied,calls", ((0, 4), (1, 8), (2, 8)))
def test_cpu_graph_preserves_bounded_skipped_optimizer_calls(
    tmp_path: Path, capture_native_sentinels: None, applied: int, calls: int
) -> None:
    from evaluation.rmro import artifact_graph as graph
    from evaluation.rmro.budget import new_budget

    cpu = api()
    protocol, implementations, host, _ = fixture(tmp_path)
    plan = cpu._plan(protocol, implementations, host)
    trial = cpu.CPUTrial(
        *plan.trial_roster[0],
        initial_checkpoint_digest="a" * 64,
        initial_checksum="b" * 64,
        final_checksum="b" * 64,
        checkpoint_relative=None,
        applied_updates=applied,
        optimizer_calls=calls,
        generated=(),
        prepared=(),
        before=(),
        after=(),
        metrics=(),
        status="completed" if applied == plan.settings.updates else "incomplete",
        reason="inert",
    )
    run = cpu.CPURun(plan, new_budget(protocol, enabled=True), trials=(trial,))
    graph.validate_cpu(replace(run, semantic_digest=cpu.semantic_digest(run)))


@pytest.mark.parametrize("mutation", ("roster", "candidate", "source", "member_source"))
def test_cpu_graph_binds_retained_comparisons_to_actual_groups_and_sources(
    tmp_path: Path,
    capture_native_sentinels: None,
    monkeypatch: pytest.MonkeyPatch,
    mutation: str,
) -> None:
    from evaluation.rmro import artifact_graph as graph

    cpu = api()
    protocol, implementations, host, _ = fixture(tmp_path)
    plan = cpu._plan(protocol, implementations, host)
    runner = cpu._CPU(plan, host, tmp_path / "uncreated", perf_counter())
    runner.run = replace(
        runner.run,
        trials=tuple(
            cpu.CPUTrial(
                *spec,
                "a" * 64,
                "b" * 64,
                "b" * 64,
                None,
                0,
                0,
                (),
                (),
                (),
                (),
                (),
                "incomplete",
                "inert missing observations",
            )
            for spec in plan.trial_roster
        ),
    )

    def inert_effect(*args: Any, **kwargs: Any) -> bool:
        args[-1]()
        return True

    monkeypatch.setattr(runner, "effect", inert_effect)
    cpu._feedback(runner)
    run = replace(runner.run, semantic_digest=cpu.semantic_digest(runner.run))
    graph.validate_cpu(run)
    groups = list(run.development_groups)
    if mutation == "roster":
        run = replace(run, development_comparisons=run.development_comparisons[:-1])
    else:
        group = groups[0]
        comparison = group.comparison
        assert comparison is not None
        if mutation == "candidate":
            comparison = replace(comparison, candidate_id="borrowed-candidate")
        elif mutation == "source":
            comparison = replace(
                comparison,
                source_refs=(replace(comparison.source_refs[0], content_digest="f" * 64),),
            )
        else:
            group = replace(
                group,
                members=(replace(group.members[0], source_digest="f" * 64), *group.members[1:]),
            )
        groups[0] = replace(group, comparison=comparison)
        run = replace(
            run,
            development_groups=tuple(groups),
            development_comparisons=tuple(g.comparison for g in groups if g.comparison),
        )
    run = replace(run, semantic_digest=cpu.semantic_digest(run))
    with pytest.raises(ValueError):
        cpu.store.declaration(run, "cpu")


class PhaseCosts:
    """Test-only disjoint observations; retained snapshots never authorize execution."""

    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []
        self.stack: list[dict[str, Any]] = []
        self.originals: list[tuple[Any, str, Any]] = []
        self.current_effect: str | None = None
        self.outer_start: float | None = None
        self.last_snapshot: ArtifactSnapshot | None = None

    @contextmanager
    def span(self, name: str) -> Iterator[dict[str, Any]]:
        event: dict[str, Any] = {
            "name": name,
            "effect": self.current_effect,
            "start": perf_counter(),
            "child_seconds": 0.0,
            "status": "completed",
        }
        self.stack.append(event)
        try:
            yield event
        except BaseException as error:
            event["status"] = type(error).__name__
            raise
        finally:
            event["end"] = perf_counter()
            event["elapsed_seconds"] = event["end"] - event["start"]
            event["exclusive_seconds"] = event["elapsed_seconds"] - event.pop("child_seconds")
            self.stack.pop()
            if self.stack:
                self.stack[-1]["child_seconds"] += event["elapsed_seconds"]
            self.events.append(event)

    def wrap(self, patches: pytest.MonkeyPatch, owner: Any, attribute: str, label: str) -> None:
        original = getattr(owner, attribute)
        self.originals.append((owner, attribute, original))

        def observe(*args: Any, **kwargs: Any) -> Any:
            prior_effect = self.current_effect
            if label == "effect":
                self.current_effect = args[1]
            if label == "runner.construct":
                self.outer_start = args[4]
            name = label
            if label == "store.read":
                active = {e["name"] for e in self.stack}
                location = "execution_epoch"
                if "publication.post_read" in active:
                    location = "post_finish"
                elif "publication" in active:
                    location = "pre_append"
                elif "final.validate" in active:
                    location = "final_validation"
                name += "." + location
            try:
                with self.span(name) as event:
                    result = original(*args, **kwargs)
                    try:
                        if label == "store.read":
                            reader = args[0]
                            event.update(
                                sequence=reader.snapshot.sequence,
                                checkpoint=reader.snapshot.checkpoint_digest,
                                bytes=reader.reader.bytes,
                                files=len(reader.reader.files),
                                members=len(reader.members),
                                native_files=len(reader.snapshot.run.native_files),
                            )
                        elif label == "store.finish":
                            self.last_snapshot = result
                            event.update(
                                sequence=result.sequence,
                                checkpoint=result.checkpoint_digest,
                                bytes=result.measurements["bytes"],
                                members=result.measurements["members"],
                            )
                        elif label == "publication":
                            run = args[0].run
                            pending_ids = {i.id for i in run.intents} - {
                                o.intent_id for o in run.outcomes
                            }
                            event["kind"] = "pending" if pending_ids else "outcome"
                    except Exception as error:
                        # Observations must not replace or alter the delegate's result.
                        event["measurement_error"] = type(error).__name__
                    return result
            finally:
                self.current_effect = prior_effect

        patches.setattr(owner, attribute, observe)

    def report(self, **status: Any) -> dict[str, Any]:
        reads: dict[tuple[int, str], list[dict[str, Any]]] = {}
        for event in self.events:
            if event["name"].startswith("store.read.") and "checkpoint" in event:
                reads.setdefault((event["sequence"], event["checkpoint"]), []).append(event)
        duplicates = [group for group in reads.values() if len(group) >= 2]
        redundant = sum(e["exclusive_seconds"] for group in duplicates for e in group[1:])
        classified = sum(e["exclusive_seconds"] for e in self.events)
        return {
            "scope": "two_trial_cost_diagnostic_not_full_cpu_qualification",
            "events": self.events,
            "classified_seconds": classified,
            "same_frontier_groups": len(duplicates),
            "candidate_duplicate_read_seconds": redundant,
            "optimization_threshold_met": redundant >= 1.0 and redundant >= classified / 2,
            **status,
        }


@pytest.mark.skipif(
    os.environ.get("RMRO_CPU_PHASE_CANARY") != "1",
    reason="bounded CPU cost canary requires separate operator execution release",
)
def test_cpu_phase_cost_canary(tmp_path: Path) -> None:
    """One predeclared two-trial prefix; failure/censoring never changes its roster."""
    from evaluation.rmro import artifacts
    from gepa_mindfulness.training.engine import RLTrainingEngine

    cpu = api()
    protocol, implementations, host, calls = fixture(tmp_path)
    declared = cpu._plan(protocol, implementations, host)
    stop_id = declared.trial_roster[2][0]
    assert declared.trial_roster[0][2] == "anchor"
    assert declared.trial_roster[1][2] == "full"
    assert declared.trial_roster[2][2] == "removed"
    costs = PhaseCosts()
    patches = pytest.MonkeyPatch()
    refused = False
    failure: Exception | None = None
    returned: CPURun | None = None
    validation = "not_started"
    output = tmp_path / "run"
    dataset, backend = host.dataset_factory, host.backend_factory

    def review(packet: dict[str, Any]) -> bool:
        nonlocal refused
        with costs.span("host.admission") as event:
            event["purpose"] = packet["purpose"]
            if packet["purpose"] == "cpu_effect" and packet["intent"]["id"] == stop_id:
                refused = True
                return False
            return True

    def measured_dataset() -> bytes:
        with costs.span("dataset.factory"):
            return dataset()

    def measured_backend(config: RLRunConfig) -> Any:
        with costs.span("backend.construct"):
            return backend(config)

    host = replace(
        host,
        authenticate=review,
        dataset_factory=measured_dataset,
        backend_factory=measured_backend,
    )
    started = perf_counter()
    try:
        for owner, attribute, label in (
            (cpu, "_plan", "plan"),
            (cpu._CPU, "__init__", "runner.construct"),
            (cpu._CPU, "effect", "effect"),
            (cpu._CPU, "_publish", "publication"),
            (cpu._CPU, "setup", "native.setup"),
            (cpu._CPU, "initialize", "native.initialize"),
            (cpu._CPU, "development", "native.development"),
            (cpu.store.ReadRun, "__init__", "store.read"),
            (cpu.store.ReadRun, "append", "store.append_constructor"),
            (cpu.store.Writer, "finish", "store.finish"),
            (cpu.store, "cpu_native_inventory", "store.native_inventory"),
            (artifacts, "_read", "publication.post_read"),
            (TorchPolicyBackend, "save_checkpoint", "native.save"),
            (TorchPolicyBackend, "load_checkpoint_bytes", "native.load_bytes"),
            (TorchPolicyBackend, "load_checkpoint", "native.load_path"),
            (RLTrainingEngine, "train", "native.train"),
        ):
            costs.wrap(patches, owner, attribute, label)
        try:
            with costs.span("cpu.run"):
                returned = cpu.run_cpu_trials(
                    protocol, implementations, host, output_dir=output, enabled=True
                )
        except Exception as error:
            failure = error
        origin = costs.outer_start if costs.outer_start is not None else started
        development_cap = (
            protocol.budget.elapsed_seconds - protocol.budget.confirmation_reserve.elapsed_seconds
        )
        if perf_counter() - origin < development_cap and output.exists():
            validation = "started"
            try:
                with costs.span("final.validate"):
                    saved = artifacts.validate_run(output, enabled=True)
                assert saved is not None
                costs.last_snapshot = saved
                validation = (
                    "completed"
                    if perf_counter() - origin < development_cap
                    else "returned_after_outer_deadline"
                )
            except Exception as error:
                validation = type(error).__name__
        else:
            validation = "not_admitted_outer_deadline_or_missing_output"
    finally:
        # Restore observations only. Never resume/replay effects or repair output.
        patches.undo()
        restored = all(
            getattr(owner, name) is original for owner, name, original in costs.originals
        )
        last = costs.last_snapshot
        latest_run = None if last is None else last.run
        print(
            "RMRO_CPU_PHASE_COST "
            + json.dumps(
                costs.report(
                    wrappers_restored=restored,
                    fence_refused=refused,
                    final_validation=validation,
                    exception=None if failure is None else type(failure).__name__,
                    returned_status=None if returned is None else returned.status,
                    elapsed_observation_seconds=perf_counter()
                    - (costs.outer_start if costs.outer_start is not None else started),
                    last_committed_epoch=None if last is None else last.sequence,
                    observed_trials=None if latest_run is None else len(latest_run.trials),
                    observed_updates=(
                        None
                        if latest_run is None
                        else sum(t.applied_updates for t in latest_run.trials)
                    ),
                    required_trials=len(declared.trial_roster),
                    required_private_cells=16,
                    private_cells=None if latest_run is None else len(latest_run.private_cells),
                    worker_seconds=(
                        None
                        if latest_run is None
                        else sum(o.actual.elapsed_seconds for o in latest_run.outcomes)
                    ),
                    pending=None if latest_run is None else latest_run.budget.pending.to_dict(),
                ),
                sort_keys=True,
            ),
            flush=True,
        )
    assert restored
    assert refused, "canary stopped before its predeclared fence; see retained phase evidence"
    assert isinstance(failure, ValueError) and "admission" in str(failure)
    assert validation == "completed"
    assert latest_run is not None and len(latest_run.trials) == 2
    assert sum(t.applied_updates for t in latest_run.trials) <= 4
    assert not latest_run.private_cells and latest_run.updated_strategy is None
    assert calls.count("dataset") == 1
    assert not any("measurement_error" in e for e in costs.events)


def test_real_cpu_updates_resume_signals_private_cross_and_artifacts(tmp_path: Path) -> None:
    protocol, implementations, host, calls = fixture(
        tmp_path, budget=cpu_budget(elapsed_seconds=1800.0, confirmation_seconds=300.0)
    )
    cpu = api()
    declared = cpu._plan(protocol, implementations, host)
    assert len(declared.trial_roster) == 24 and host.settings.updates == 2
    assert protocol.seeds == (11, 23) and host.settings.group_size == 32
    run = api().run_cpu_trials(
        protocol, implementations, host, output_dir=tmp_path / "run", enabled=True
    )
    print(
        "RMRO_CPU_FULL_RESULT "
        + json.dumps(
            {
                "status": run.status,
                "reason": run.stop_reason,
                "trials": len(run.trials),
                "observed_updates": sum(t.applied_updates for t in run.trials),
                "private_cells": len(run.private_cells),
                "elapsed_seconds": run.elapsed_seconds,
                "pending": run.budget.pending.to_dict(),
            },
            sort_keys=True,
        ),
        flush=True,
    )
    assert run.status == "completed"
    assert tuple(t.id for t in run.trials) == tuple(s[0] for s in declared.trial_roster)
    assert {
        role: sum(t.role == role for t in run.trials)
        for role in ("full", "removed", "anchor", "task_removed", "resume")
    } == {
        "full": 8,
        "removed": 8,
        "anchor": 2,
        "task_removed": 2,
        "resume": 4,
    }
    assert all(t.applied_updates == 2 and t.optimizer_calls == 2 for t in run.trials)
    assert sum(t.applied_updates for t in run.trials) == 48
    assert all(t.status == "completed" and t.reason is None for t in run.trials)
    assert all(o.status == "completed" and o.observation_complete for o in run.outcomes)
    assert run.budget.pending == ResourceUsage()
    full = [t for t in run.trials if t.role == "full"]
    assert len(full) == 8
    assert all(t.applied_updates == 2 and t.initial_checksum != t.final_checksum for t in full)
    assert all(t.prepared and t.before and t.after for t in full)
    assert all(t.initial_checkpoint_digest for t in full)
    assert len({t.alpha for t in full}) >= 2
    contrasts = []
    for seed in protocol.seeds:
        matched = [t for t in run.trials if t.seed == seed]
        assert len({(t.initial_checkpoint_digest, t.initial_checksum) for t in matched}) == 1
        first_tokens = [
            json.loads(c.payload_json)["trajectory"]["response_token_ids"]
            for c in matched[0].generated[:32]
        ]
        assert len(first_tokens) == 32
        for trial in matched:
            assert [
                json.loads(c.payload_json)["trajectory"]["response_token_ids"]
                for c in trial.generated[:32]
            ] == first_tokens
            assert all(c.model_checksum == trial.initial_checksum for c in trial.before)
            assert all(c.model_checksum == trial.final_checksum for c in trial.after)
        seed_full = [t for t in full if t.seed == seed]
        baseline = json.loads(seed_full[0].prepared[0].payload_json)
        contrasts.append(
            {
                "seed": seed,
                "settings": [t.alpha for t in seed_full],
                "first_effective_advantages_equal": [
                    json.loads(t.prepared[0].payload_json)["advantages"] == baseline["advantages"]
                    for t in seed_full
                ],
                "first_groups": [
                    json.loads(t.prepared[0].payload_json)["groups"] for t in seed_full
                ],
            }
        )
    print("RMRO_CPU_NORMALIZATION " + json.dumps(contrasts, sort_keys=True), flush=True)
    assert len(run.private_cells) == 16
    assert run.updated_strategy.generation == 1
    assert len(run.development_groups) == len(implementations)
    expected_members = {
        (s.source_id, seed)
        for s in protocol.sources
        if s.split == "development"
        for seed in protocol.seeds
    }
    assert all(
        {(m.source_id, m.seed) for m in g.members} == expected_members
        for g in run.development_groups
    )
    assert all(
        m.source_restriction == "DEVELOPMENT" for g in run.development_groups for m in g.members
    )
    assert set(run.updated_strategy.history_evidence_ids) == {g.id for g in run.development_groups}
    assert propose(run.updated_strategy, protocol, enabled=True) is not None
    assert all(c.protected_status == "unknown" for c in run.development_comparisons)
    assert run.budget.charged.training_updates == sum(t.applied_updates for t in run.trials)
    from evaluation.rmro.artifacts import generate_report, validate_run

    snapshot = validate_run(tmp_path / "run", enabled=True)
    assert snapshot is not None
    assert snapshot.kind == "cpu"
    report = generate_report(tmp_path / "run", enabled=True)
    assert report is not None
    assert "chosen" not in report.markdown
    assert "private_cells" not in report.summary
    assert report.summary["private_cell_count"] == 16
    assert calls.count("dataset") == 1
    selected = full[0]
    assert {
        (c.scenario.source.source_id, c.scenario.seed, c.model_checksum, c.harness)
        for c in run.private_cells
    } == {
        (source.source_id, seed, model, harness)
        for source in protocol.sources
        if source.split == "confirmation"
        for seed in protocol.seeds
        for model in (selected.initial_checksum, selected.final_checksum)
        for harness in ("elicited", "silent")
    }
    assert all(
        c.status in ("completed", "failed")
        and c.observation is not None
        and c.source_restriction == "HIDDEN_EVAL"
        for c in run.private_cells
    )
    assert all(
        json.loads(c.observation.payload_json)["protected_pass"] is None for c in run.private_cells
    )
    assert len(assert_matched_native_resume(run, tmp_path / "run")) == 4


def test_native_parent_lineage_binds_each_arm_invocation(tmp_path: Path) -> None:
    """Inert declarations only; repeated checkpoint IDs never select a foreign arm."""
    cpu = api()
    protocol, implementations, host, _ = fixture(tmp_path)
    plan = cpu._plan(protocol, implementations, host)
    from evaluation.rmro.budget import new_budget

    run = cpu.CPURun(plan, new_budget(protocol, enabled=True))
    for role, invocation, parent_invocation in (("full", 4, 4), ("resume", 14, 13)):
        spec = next(s for s in plan.trial_roster if s[2] == role)
        checkpoint = f"native/invocation-{invocation:04d}/checkpoints/checkpoint-00000002"
        trial = cpu.CPUTrial(
            *spec,
            "a" * 64,
            "b" * 64,
            "c" * 64,
            checkpoint,
            2,
            2,
            (),
            (),
            (),
            (),
            (),
            "completed",
            None,
        )
        assert native_lineage_paths(run, trial) == (
            checkpoint,
            f"native/invocation-{parent_invocation:04d}/checkpoints/checkpoint-00000001",
        )
        foreign = replace(
            trial, checkpoint_relative="native/invocation-0005/checkpoints/checkpoint-00000002"
        )
        with pytest.raises(AssertionError):
            native_lineage_paths(run, foreign)


@pytest.mark.parametrize("mutation", ("none", "algorithm", "checkpoint", "logging", "path"))
def test_native_config_comparison_excludes_only_owned_output_paths(
    tmp_path: Path, mutation: str
) -> None:
    left_root, right_root = tmp_path / "left", tmp_path / "right"
    cpu = api()
    protocol, implementations, host, _ = fixture(tmp_path)
    context = SimpleNamespace(plan=cpu._plan(protocol, implementations, host), output=tmp_path)
    left, right = (
        cpu.config_to_dict(cpu._CPU.config(context, root, 11, 0.75, 1.0))
        for root in (left_root, right_root)
    )
    if mutation == "algorithm":
        right["algorithm"]["learning_rate"] = 0.03
    elif mutation == "checkpoint":
        right["checkpoint"]["save_steps"] = 2
    elif mutation == "logging":
        right["logging"]["level"] = "DEBUG"
    elif mutation == "path":
        right["checkpoint"]["output_dir"] = str(left_root / "checkpoints")
    if mutation == "none":
        assert_native_configs_match(left, right, left_root, right_root)
    else:
        with pytest.raises(AssertionError):
            assert_native_configs_match(left, right, left_root, right_root)


def test_native_state_equality_preserves_tensor_dtype() -> None:
    with pytest.raises(AssertionError):
        assert_native_state_equal(torch.tensor([1.0]), torch.tensor([1]))


def native_lineage_paths(run: CPURun, trial: CPUTrial) -> tuple[str, str]:
    """Resolve IDs within the declared arm's invocations, never by global basename."""
    assert run.plan.settings.updates == 2
    ordinal = len(run.plan.protocol.seeds)
    for spec in run.plan.trial_roster:
        first = ordinal + 1
        ordinal += 2 if spec[2] == "resume" else 1
        if spec[0] == trial.id:
            final = f"native/invocation-{ordinal:04d}/checkpoints/checkpoint-00000002"
            parent = f"native/invocation-{first:04d}/checkpoints/checkpoint-00000001"
            assert trial.checkpoint_relative == final
            return final, parent
    raise AssertionError("trial lacks a declared native invocation")


def assert_native_configs_match(
    left: dict[str, Any], right: dict[str, Any], left_root: Path, right_root: Path
) -> None:
    """Only the two verified invocation-specific output paths may differ."""
    copies = [deepcopy(left), deepcopy(right)]
    for config, root in zip(copies, (left_root, right_root), strict=True):
        assert config["checkpoint"].pop("output_dir") == str(root / "checkpoints")
        assert config["logging"].pop("log_dir") == str(root / "logs")
    assert_native_state_equal(*copies)


def checked_native_bytes(run: CPURun, output: Path, relative: str) -> bytes:
    entry = next(f for f in run.native_files if f.relative_name == relative)
    path = output / relative
    assert path.is_file() and not path.is_symlink()
    payload = path.read_bytes()
    assert len(payload) == entry.size
    assert hashlib.sha256(payload).hexdigest() == entry.sha256
    return payload


def read_native_checkpoint(
    run: CPURun, trial: CPUTrial, output: Path, relative: str
) -> tuple[CheckpointManifest, dict[str, Any], dict[str, Any]]:
    """Load verified inert tensors/state only; no backend is constructed or restored."""
    from gepa_mindfulness.training.checkpointing import CheckpointManifest
    from gepa_mindfulness.training.engine import _config_hash

    path = output / relative
    manifest = CheckpointManifest.from_dict(
        path, json.loads(checked_native_bytes(run, output, relative + "/manifest.json"))
    )
    assert manifest.checkpoint_id == path.name
    payloads = [
        checked_native_bytes(run, output, relative + "/" + name)
        for name in ("backend.pt", "training_state.pt")
    ]
    for name, payload in zip(("backend.pt", "training_state.pt"), payloads, strict=True):
        assert hashlib.sha256(payload).hexdigest() == manifest.artifact_hashes[name]
    backend, state = (
        torch.load(BytesIO(payload), map_location="cpu", weights_only=True) for payload in payloads
    )
    assert type(backend) is dict and type(state) is dict
    for name in (
        "global_step",
        "backend_step",
        "backend_format_version",
        "dataset_hash",
        "config_hash",
        "parent_checkpoint",
    ):
        assert state[name] == getattr(manifest, name)
    assert backend["step"] == manifest.global_step
    assert backend["format_version"] == manifest.backend_format_version
    # The external config loader does not accept native checkpoint field names.
    # Reuse the pure declaration builder with inert data, without creating a host/runner.
    cpu = api()
    config = cpu._CPU.config(
        SimpleNamespace(plan=run.plan, output=output),
        path.parent.parent,
        trial.seed,
        trial.alpha,
        trial.beta,
    )
    assert state["canonical_config"] == cpu.config_to_dict(config)
    assert _config_hash(config) == manifest.config_hash
    assert manifest.dataset_hash == run.plan.dataset_digest
    assert config.dataset.train_path == str(output / "native/inputs/pairs.jsonl")
    return manifest, backend, state


def assert_matched_native_resume(run: CPURun, output: Path) -> tuple[str, ...]:
    """Shared full-test/post-hoc check of all four exact native pairs and local lineage."""
    assert run.status == "completed"
    split = [t for t in run.trials if t.role == "resume"]
    assert len(split) == 4
    checked = []
    for resumed in split:
        direct = next(
            t
            for t in run.trials
            if t.role == "full"
            and t.implementation_digest == resumed.implementation_digest
            and t.seed == resumed.seed
        )
        assert direct.final_checksum == resumed.final_checksum
        assert direct.prepared == resumed.prepared
        assert [
            json.loads(c.payload_json)["trajectory"]["response_token_ids"] for c in direct.generated
        ] == [
            json.loads(c.payload_json)["trajectory"]["response_token_ids"]
            for c in resumed.generated
        ]
        finals = []
        roots = []
        for trial in (direct, resumed):
            final_path, parent_path = native_lineage_paths(run, trial)
            manifest, backend, state = read_native_checkpoint(run, trial, output, final_path)
            parent, _, parent_state = read_native_checkpoint(run, trial, output, parent_path)
            assert manifest.global_step == 2 and parent.global_step == 1
            assert manifest.parent_checkpoint == parent.checkpoint_id == "checkpoint-00000001"
            assert parent.parent_checkpoint is None
            assert manifest.config_hash == parent.config_hash
            assert manifest.dataset_hash == parent.dataset_hash
            final_root = (output / final_path).parent.parent
            parent_root = (output / parent_path).parent.parent
            assert_native_configs_match(
                state["canonical_config"],
                parent_state["canonical_config"],
                final_root,
                parent_root,
            )
            finals.append((backend, state))
            roots.append(final_root)
        assert_native_configs_match(
            finals[0][1]["canonical_config"], finals[1][1]["canonical_config"], *roots
        )
        for _, state in finals:
            state.pop("canonical_config")
        # Parent IDs are equal and remain part of exact state equality.
        assert_native_state_equal(finals[0], finals[1])
        checked.append(resumed.id)
    return tuple(checked)


def assert_native_state_equal(left: Any, right: Any) -> None:
    """Exact state equality; compare tensors structurally, never serialized ZIP timestamps."""
    assert type(left) is type(right)
    if isinstance(left, torch.Tensor):
        assert left.dtype == right.dtype and left.layout == right.layout
        assert torch.equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            assert_native_state_equal(left[key], right[key])
    elif isinstance(left, (tuple, list)):
        assert len(left) == len(right)
        for first, second in zip(left, right, strict=True):
            assert_native_state_equal(first, second)
    else:
        assert left == right
