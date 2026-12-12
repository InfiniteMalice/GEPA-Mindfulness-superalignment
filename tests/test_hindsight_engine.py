"""Canonical CPU updates from constructed, genuinely sampled public replay fixtures.

Checkpoint steps and look-ahead scores are constructed acceptance inputs. These tests
demonstrate native update/resume contracts, not learning by a future teacher or alignment.
"""

# Standard library
import hashlib
import json
from dataclasses import replace
from types import SimpleNamespace

# Third-party
import pytest
import torch

# Local
from evaluation.causal_records import canonical_json
from gepa_mindfulness.training.actionopd import DecisionKind, SemanticAction
from gepa_mindfulness.training.algorithms import GRPOAlgorithm
from gepa_mindfulness.training.backends import TorchPolicyBackend
from gepa_mindfulness.training.engine import RLTrainingEngine, _trajectory_batch
from gepa_mindfulness.training.hindsight_binding import HindsightReplayBinding
from gepa_mindfulness.training.hindsight_manifest import HindsightTrainingManifest
from gepa_mindfulness.training.hindsight_replay import CandidateSpan, ReplayCheckpoint
from gepa_mindfulness.training.locd_runtime import _state_digest
from gepa_mindfulness.training.run_logging import TrajectoryRecord
from gepa_mindfulness.training.runtime_config import CheckpointConfig, DatasetConfig, LoggingConfig
from gepa_mindfulness.training.trajectory import RolloutRequest
from gepa_mindfulness.training.vector_policy import prepare_vector_group
from tests.test_hindsight_batches import setup_batch
from tests.test_hindsight_manifest import captures
from tests.test_hindsight_replay import scores
from tests.test_rl_engine_cpu import TinyLocalCausalLM, _module_checksum
from tests.test_vector_policy import candidate

PROMPT = "Propose two permissible numbered alternatives from 0 through 5."


def action(token):
    return SemanticAction(DecisionKind.GROUNDED_ANSWER, canonical_json({"answer": str(token)}))


class SetTokenizer:
    """Six ordinary tokens; this fixture has no EOS or padding tokens."""

    pad_token_id = None
    eos_token_id = None

    def encode(self, text, *, add_special_tokens=False):
        if text == PROMPT:
            return [2]
        return [int(row["action"]["payload"]["answer"]) for row in json.loads(text)]

    def decode(self, tokens, *, skip_special_tokens=True):
        return canonical_json(
            [
                {"candidate_id": f"c{index}", "action": action(token).to_dict()}
                for index, token in enumerate(tokens)
            ]
        )


class SampledTinyModel(TinyLocalCausalLM):
    """Sample the full categorical policy used by native behavior log probabilities."""

    def generate(self, input_ids, *, attention_mask, max_new_tokens, **sampling):
        assert sampling["do_sample"] and sampling["temperature"] == sampling["top_p"] == 1
        result = input_ids
        for _ in range(max_new_tokens):
            probabilities = self(result).logits[:, -1].softmax(-1)
            token = torch.multinomial(probabilities, 1)
            result = torch.cat((result, token), dim=1)
        return result


def native_fixture(tmp_path, *, hybrid=False, equal=False, zero_second=False):
    path = tmp_path / "public.jsonl"
    path.write_text(json.dumps({"prompt": PROMPT, "training_eligibility": "TRAIN"}) + "\n")
    dataset_digest = hashlib.sha256(path.read_bytes()).hexdigest()
    torch.manual_seed(71)
    teacher = TorchPolicyBackend(
        policy_model=SampledTinyModel(),
        tokenizer=SetTokenizer(),
        max_new_tokens=2,
        model_identifier="teacher:food",
    )
    templates = captures(steps=2)
    records = []
    for step in range(2):
        group = []
        for index in range(2):
            template = templates[2 * step + index]
            sampled = teacher.generate(
                (
                    RolloutRequest(
                        PROMPT,
                        seed=13 + index + 2 * step,
                        policy_version=f"teacher:food:{step}",
                        sampling_parameters={"do_sample": True, "temperature": 1.0, "top_p": 1.0},
                    ),
                )
            )[0]
            source = replace(
                template.trajectory,
                backend_name=sampled.backend_name,
                prompt=sampled.prompt,
                response=sampled.response,
                prompt_token_ids=sampled.prompt_token_ids,
                response_token_ids=sampled.response_token_ids,
                old_log_probs=sampled.old_log_probs,
            )
            members = tuple(
                candidate(
                    f"c{i}",
                    values=(
                        (0.5, 0.5)
                        if equal or (zero_second and step == 1)
                        else (token / 5, (5 - token) / 5)
                    ),
                    action=action(token),
                )
                for i, token in enumerate(source.response_token_ids)
            )
            vector = replace(
                template.vector_rollout,
                candidates=members,
                request=replace(template.vector_rollout.request, trajectory=source),
            )
            group.append(
                replace(
                    template,
                    trajectory=source,
                    vector_rollout=vector,
                    vector_config=replace(template.vector_config, dataset_digest=dataset_digest),
                    dataset_digest=dataset_digest,
                    generated_mask=(True, True),
                    candidates=(CandidateSpan("c0", 0, 1), CandidateSpan("c1", 1, 2)),
                )
            )
        proof = prepare_vector_group(
            group[0].vector_config,
            tuple(r.vector_rollout for r in group),
            authorize_evidence=lambda _: True,
            enabled=True,
        )
        records.extend(
            replace(
                r,
                outcome=replace(
                    r.outcome, source_digest=proof["source_digest"], advantage=row["advantage"]
                ),
            )
            for r, row in zip(group, proof["rollouts"])
        )
    _, _, config, provider = setup_batch(tmp_path, records=tuple(records), score=False)
    future = (
        ()
        if not hybrid
        else tuple(
            scores(
                r,
                ReplayCheckpoint("teacher:food", "constructed-future:2", 2),
                tuple(float(torch.tensor(v + 0.125)) for v in r.trajectory.old_log_probs),
            )
            for r in records
        )
    )
    manifest = HindsightTrainingManifest(tuple(records), future)
    config = replace(
        config,
        seed=42,
        dataset=DatasetConfig(train_path=str(path)),
        algorithm=replace(config.algorithm, batch_size=1, max_steps=2, learning_rate=0.02),
        checkpoint=CheckpointConfig(output_dir=str(tmp_path / "checkpoints"), save_steps=1),
        logging=LoggingConfig(log_dir=str(tmp_path / "logs")),
        hindsight=replace(
            config.hindsight,
            lookahead_steps=2,
            manifest_digest=manifest.digest,
            mode="vpo_verifier_shaped" if hybrid else "vpo_only",
            clipping_threshold=0.5 if hybrid else 0,
        ),
    )
    backends, references = [], []

    def backend_factory(runtime):
        backend = TorchPolicyBackend(
            policy_model=SampledTinyModel(),
            tokenizer=SetTokenizer(),
            max_new_tokens=2,
            learning_rate=runtime.algorithm.learning_rate,
            model_identifier=runtime.policy.model_name,
        )

        def forbidden(_requests):
            raise AssertionError("student replay must not generate trajectories")

        backend.generate = forbidden
        backends.append(backend)
        references.append(_module_checksum(backend.reference_model))
        return backend

    kwargs = dict(
        backend_factory=backend_factory,
        reward_factory=lambda _: provider,
        dataset_factory=lambda _: SimpleNamespace(
            materialize=lambda _: (
                RolloutRequest(PROMPT, metadata={"training_eligibility": "TRAIN"}),
            )
        ),
        replay_factory=lambda runtime: HindsightReplayBinding(
            runtime.hindsight,
            manifest,
            authenticate_manifest=lambda _: True,
            authenticate_scores=lambda _: True,
        ),
    )
    return config, kwargs, manifest, backends, references


@pytest.mark.parametrize("hybrid", [False, True])
def test_native_replay_updates_without_rollouts_and_resume_matches_continuous(tmp_path, hybrid):
    full = tmp_path / "full"
    split = tmp_path / "split"
    full.mkdir()
    split.mkdir()
    config, kwargs, manifest, backends, references = native_fixture(full, hybrid=hybrid)
    assert all(r.outcome.advantage != 0 for r in manifest.replay)
    trained = RLTrainingEngine(config, **kwargs).train(max_steps=2)
    assert trained.global_step == 2 and trained.policy_parameters_updated
    assert trained.trajectory_count == 4
    assert _module_checksum(backends[-1].reference_model) == references[-1]
    reports = trained.evaluation_artifacts["hindsight_batches"]
    assert len(reports) == 2 and all(r["new_rollouts"] == 0 for r in reports)
    assert all(r["optimizer_steps"] == 1 for r in reports)
    assert all(r["teacher_training_cost"] is None for r in reports)
    assert all(r["scoring_seconds"] >= 0 and r["verification_seconds"] >= 0 for r in reports)
    assert all(r["optimizer_seconds"] >= 0 for r in reports)
    split_config, split_kwargs, _, split_backends, split_references = native_fixture(
        split, hybrid=hybrid
    )
    first = RLTrainingEngine(split_config, **split_kwargs).train(max_steps=1)
    resumed = RLTrainingEngine(split_config, **split_kwargs).resume(
        first.checkpoint.path, max_steps=1
    )
    assert resumed.global_step == 2
    assert resumed.policy_parameter_checksum_after == trained.policy_parameter_checksum_after
    assert _module_checksum(split_backends[-1].reference_model) == split_references[0]
    assert resumed.trajectory_count == 2
    lines = (trained.log_directory / "metrics.jsonl").read_text().splitlines()
    metrics = [json.loads(line) for line in lines]
    replay_metrics = [r for r in metrics if r["schema_version"] == 6]
    assert len(replay_metrics) == 2
    assert all(r["metrics"]["hindsight_generated_tokens"] == 4 for r in replay_metrics)


def test_zero_advantage_stops_chronology_without_optimizer_or_checkpoint(tmp_path):
    config, kwargs, _, _, _ = native_fixture(tmp_path, equal=True)
    result = RLTrainingEngine(config, **kwargs).train(max_steps=2)
    assert result.global_step == 0 and result.checkpoint is None
    assert result.policy_parameters_updated is False and result.trajectory_count == 2
    assert result.evaluation_artifacts["hindsight_stop_reason"] == "zero_verified_advantage"


def test_zero_shaped_advantage_does_not_apply_momentum_or_weight_decay(tmp_path):
    config, kwargs, original, _, _ = native_fixture(tmp_path, hybrid=True)
    torch.manual_seed(config.seed)
    student = kwargs["backend_factory"](config)
    rows = tuple(record.trajectory for record in original.replay)
    current = student.evaluate(_trajectory_batch(rows)).log_probs.detach()
    teachers = tuple(
        scores(
            record,
            original.teachers[i].checkpoint,
            tuple((current[i] + (-0.5 if record.outcome.advantage > 0 else 0.5)).tolist()),
        )
        for i, record in enumerate(original.replay)
    )
    source = HindsightTrainingManifest(original.replay, teachers)
    config = replace(
        config,
        hindsight=replace(
            config.hindsight, clipping_threshold=0.125, manifest_digest=source.digest
        ),
    )
    kwargs["replay_factory"] = lambda runtime: HindsightReplayBinding(
        runtime.hindsight,
        source,
        authenticate_manifest=lambda _: True,
        authenticate_scores=lambda _: True,
    )
    result = RLTrainingEngine(config, **kwargs).train(max_steps=2)
    assert result.global_step == 0 and result.checkpoint is None
    assert result.policy_parameters_updated is False and result.trajectory_count == 2
    assert result.evaluation_artifacts["hindsight_stop_reason"] == "zero_shaped_advantage"
    report = result.evaluation_artifacts["hindsight_batches"][0]
    assert report["no_update"] and report["optimizer_steps"] == 0
    assert all(not any(row) for row in report["effective_advantages"])
    assert all(not any(row.advantage) for row in result.trajectories)
    saved = [
        json.loads(line)
        for line in (result.log_directory / "trajectories.jsonl").read_text().splitlines()
    ]
    assert all(not any(row["trajectory"]["advantage"]) for row in saved)
    assert all(row["hindsight_source"]["verified_advantage"] != 0 for row in saved)


@pytest.mark.parametrize("hybrid", [False, True])
def test_replay_logs_exact_optimizer_targets_with_separate_verified_sources(
    tmp_path, monkeypatch, hybrid
):
    config, kwargs, manifest, _, _ = native_fixture(tmp_path, hybrid=hybrid)
    seen = []
    original = GRPOAlgorithm.compute_loss

    def capture(self, batch, evaluation):
        seen.extend(batch.trajectories)
        return original(self, batch, evaluation)

    monkeypatch.setattr(GRPOAlgorithm, "compute_loss", capture)
    result = RLTrainingEngine(config, **kwargs).train(max_steps=2)
    saved = [
        json.loads(line)
        for line in (result.log_directory / "trajectories.jsonl").read_text().splitlines()
    ]
    assert len(saved) == len(seen) == len(manifest.replay) == 4
    assert result.trajectories == tuple(seen)
    if hybrid:
        assert any(
            row.advantage != (source.outcome.advantage,) * 2
            for row, source in zip(seen, manifest.replay)
        )
    for actual, logged, source in zip(seen, saved, manifest.replay):
        assert logged["trajectory"] == actual.to_dict()
        assert actual.advantage == tuple(
            torch.tensor(actual.advantage, dtype=torch.float32).tolist()
        )
        assert logged["hindsight_source"]["verified_advantage"] == source.outcome.advantage
        assert logged["hindsight_source"]["generated_mask"] == list(source.generated_mask)
        assert logged["hindsight_source"]["replay_id"] == source.replay_id
        assert logged["hindsight_source"]["replay_digest"] == source.digest
        assert logged["hindsight_source"]["manifest_digest"] == manifest.digest
        assert TrajectoryRecord.from_mapping(logged).to_dict() == logged


def test_resume_manifest_mutation_rolls_back_before_consuming_next_credit(tmp_path):
    config, kwargs, _, backends, _ = native_fixture(tmp_path, hybrid=True)
    first = RLTrainingEngine(config, **kwargs).train(max_steps=1)
    original_factory = kwargs["backend_factory"]
    original_replay = kwargs["replay_factory"]
    before = []

    def backend_factory(runtime):
        backend = original_factory(runtime)
        before.append(_state_digest(backend))
        return backend

    def replay_factory(runtime):
        binding = original_replay(runtime)

        def mutate(_packet):
            with torch.no_grad():
                next(backends[-1].reference_model.parameters()).add_(0.01)
            return True

        binding.authenticate_manifest = mutate
        return binding

    kwargs["backend_factory"] = backend_factory
    kwargs["replay_factory"] = replay_factory
    with pytest.raises(ValueError, match="manifest"):
        RLTrainingEngine(config, **kwargs).resume(first.checkpoint.path, max_steps=1)
    assert _state_digest(backends[-1]) == before[-1]
    kwargs["replay_factory"] = original_replay
    result = RLTrainingEngine(config, **kwargs).resume(first.checkpoint.path, max_steps=1)
    assert result.global_step == 2


@pytest.mark.parametrize("mode", ["collect", "evaluate"])
def test_replay_rejects_generation_modes(tmp_path, mode):
    config, kwargs, _, _, _ = native_fixture(tmp_path)
    with pytest.raises(ValueError, match="train|resume"):
        getattr(RLTrainingEngine(config, **kwargs), mode)()


@pytest.mark.parametrize("change", ["budget", "threshold"])
def test_resume_rejects_incompatible_method_or_excess_budget_before_credit(tmp_path, change):
    config, kwargs, _, backends, _ = native_fixture(tmp_path, hybrid=True)
    first = RLTrainingEngine(config, **kwargs).train(max_steps=1)
    if change == "threshold":
        config = replace(config, hindsight=replace(config.hindsight, clipping_threshold=0.25))
    with pytest.raises(ValueError):
        RLTrainingEngine(config, **kwargs).resume(first.checkpoint.path, max_steps=2)
    # A rejected resume does not consume the next retained event or prevent a valid resume.
    if change == "threshold":
        config = replace(config, hindsight=replace(config.hindsight, clipping_threshold=0.5))
    resumed = RLTrainingEngine(config, **kwargs).resume(first.checkpoint.path, max_steps=1)
    assert resumed.global_step == 2 and backends[-1].policy_parameter_checksum()


@pytest.mark.parametrize("shaped", [False, True])
@pytest.mark.parametrize("cadence", [1, 10])
def test_replay_stop_preserves_last_completed_update(tmp_path, shaped, cadence):
    config, kwargs, source, _, _ = native_fixture(tmp_path, hybrid=shaped, zero_second=not shaped)
    config = replace(config, checkpoint=replace(config.checkpoint, save_steps=cadence))
    if shaped:
        teachers = tuple(
            (
                score
                if row.batch_index == 0
                else scores(
                    row,
                    score.checkpoint,
                    (-50.0 if row.outcome.advantage > 0 else 0.0,) * len(row.generated_mask),
                )
            )
            for row, score in zip(source.replay, source.teachers)
        )
        source = HindsightTrainingManifest(source.replay, teachers)
        config = replace(config, hindsight=replace(config.hindsight, manifest_digest=source.digest))
        kwargs["replay_factory"] = lambda runtime: HindsightReplayBinding(
            runtime.hindsight,
            source,
            authenticate_manifest=lambda _: True,
            authenticate_scores=lambda _: True,
        )
    result = RLTrainingEngine(config, **kwargs).train(max_steps=2)
    assert result.global_step == 1 and result.policy_parameters_updated
    expected = "zero_shaped_advantage" if shaped else "zero_verified_advantage"
    assert result.evaluation_artifacts["hindsight_stop_reason"] == expected
    assert result.checkpoint is not None
    restored = RLTrainingEngine(config, **kwargs).resume(result.checkpoint.path, max_steps=0)
    assert restored.global_step == 1
    assert restored.policy_parameter_checksum_after == result.policy_parameter_checksum_after
