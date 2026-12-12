"""Host replay binding prepares and shapes native batches without owning weight updates."""

# Standard library
import pickle
from dataclasses import replace

# Third-party
import pytest
import torch

# Local
from gepa_mindfulness.training.algorithms import GRPOAlgorithm
from gepa_mindfulness.training.backends import TorchPolicyBackend, TorchTensorOps
from gepa_mindfulness.training.hindsight_binding import HindsightReplayBinding
from gepa_mindfulness.training.hindsight_manifest import HindsightTrainingManifest
from gepa_mindfulness.training.hindsight_replay import ReplayCheckpoint
from tests.test_hindsight_batches import setup_batch
from tests.test_hindsight_replay import scores
from tests.test_rl_engine_cpu import TinyLocalCausalLM


class CaptureTokenizer:
    """A fixture tokenizer with exact retained public prefix/response mappings."""

    pad_token_id = 0
    eos_token_id = 1

    def __init__(self, record):
        self.source = record.trajectory

    def encode(self, text, *, add_special_tokens=False):
        if text == self.source.prompt:
            return list(self.source.prompt_token_ids)
        assert text == self.source.response
        return list(self.source.response_token_ids)

    def decode(self, tokens, *, skip_special_tokens=True):
        assert tuple(tokens) == self.source.response_token_ids
        return self.source.response


def setup_binding(tmp_path, *, hybrid=False, reviewer=lambda _: True):
    records, _, config, provider = setup_batch(tmp_path, score=False)
    teachers = (
        ()
        if not hybrid
        else tuple(
            scores(record, ReplayCheckpoint("teacher:food", "teacher:food:1", 1), (-1.5, 0, -4))
            for record in records
        )
    )
    source = HindsightTrainingManifest(records, teachers)
    method = replace(
        config.hindsight,
        manifest_digest=source.digest,
        mode="vpo_verifier_shaped" if hybrid else "vpo_only",
        clipping_threshold=0.5 if hybrid else 0,
    )
    config = replace(config, hindsight=method)
    backend = TorchPolicyBackend(
        policy_model=TinyLocalCausalLM(),
        tokenizer=CaptureTokenizer(records[0]),
        learning_rate=config.algorithm.learning_rate,
        max_new_tokens=3,
        model_identifier=config.policy.model_name,
    )
    binding = HindsightReplayBinding(
        method,
        source,
        authenticate_manifest=reviewer,
        authenticate_scores=reviewer if hybrid else None,
    )
    args = dict(
        config=config,
        backend=backend,
        provider=provider,
        algorithm=GRPOAlgorithm.from_runtime_config(TorchTensorOps(), config.algorithm),
        dataset_digest=records[0].dataset_digest,
        start_step=0,
        target_step=1,
    )
    return binding, args, source


@pytest.mark.parametrize("hybrid", [False, True])
def test_binding_uses_actual_student_scores_and_never_generates_or_updates(tmp_path, hybrid):
    binding, args, source = setup_binding(tmp_path, hybrid=hybrid)
    backend = args["backend"]
    before = backend.parameter_checksum()
    binding.start(**args)
    prepared, decisions = binding.prepare(0)
    assert len(decisions) == len(source.replay)
    with binding.evaluation_context():
        assert backend.policy_model.training is False
        evaluation = backend.evaluate(prepared.batch)
        shaped, report = binding.shape(prepared, evaluation, step=0)
    assert backend.policy_model.training is True
    assert report["new_rollouts"] == report["optimizer_steps"] == 0
    assert report["generated_tokens"] == 4
    assert report["teacher_training_cost"] is None
    assert 0 <= report["ratio_clipping_frequency"] <= 1
    assert report["effective_sample_size"] > 0
    assert backend.parameter_checksum() == before
    for original, row in zip(source.replay, shaped.trajectories):
        assert row.old_log_probs == original.trajectory.old_log_probs
        assert row.advantage[1] == 0
        if hybrid:
            assert all(
                value == 0 or value * original.outcome.advantage > 0 for value in row.advantage
            )
    with pytest.raises(ValueError, match="chronolog|consum"):
        binding.prepare(0)
    with pytest.raises(TypeError):
        pickle.dumps(binding)


@pytest.mark.parametrize("failure", ["dataset", "budget", "identity", "algorithm", "auth"])
def test_binding_rejects_incompatible_native_or_host_setup_before_credit(tmp_path, failure):
    reviewer = None if failure == "auth" else lambda _: True
    binding, args, _ = setup_binding(tmp_path, reviewer=reviewer)
    if failure == "dataset":
        args["dataset_digest"] = "e" * 64
    elif failure == "budget":
        args["target_step"] = 2
    elif failure == "identity":
        args["backend"].model_identifier = "foreign"
    elif failure == "algorithm":
        args["algorithm"] = object()
    with pytest.raises(ValueError):
        binding.start(**args)


@pytest.mark.parametrize("target", ["policy", "reference", "value"])
@pytest.mark.parametrize("buffer", [False, True])
def test_manifest_authentication_cannot_mutate_native_model_state(tmp_path, target, buffer):
    binding, args, _ = setup_binding(tmp_path)
    backend = args["backend"]
    model = getattr(
        backend,
        {"policy": "policy_model", "reference": "reference_model", "value": "value_head"}[target],
    )
    model.register_buffer("manifest_marker", torch.tensor(0.0))
    tensor = model.manifest_marker if buffer else next(model.parameters())
    before = tensor.detach().clone()

    def mutate(_packet):
        with torch.no_grad():
            tensor.add_(0.01)
        return True

    binding.authenticate_manifest = mutate
    with pytest.raises(ValueError, match="changed.*manifest|manifest.*changed"):
        binding.start(**args)
    with torch.no_grad():
        tensor.copy_(before)
    binding.authenticate_manifest = lambda _: True
    binding.start(**args)
    prepared, decisions = binding.prepare(0)
    assert prepared.batch is not None and len(decisions) == 2


@pytest.mark.parametrize("target", ["student", "reference", "buffer"])
def test_hybrid_scoring_rejects_callback_mutation_of_actual_model_state(tmp_path, target):
    binding, args, _ = setup_binding(tmp_path, hybrid=True)
    args["backend"].policy_model.register_buffer("capture_marker", torch.tensor(0.0))
    binding.start(**args)
    prepared, _ = binding.prepare(0)

    def mutate(_packet):
        with torch.no_grad():
            backend = args["backend"]
            if target == "buffer":
                backend.policy_model.capture_marker.add_(0.01)
            else:
                model = backend.reference_model if target == "reference" else backend.policy_model
                next(model.parameters()).add_(0.01)
        return True

    binding.authenticate_scores = mutate
    with binding.evaluation_context():
        evaluation = args["backend"].evaluate(prepared.batch)
        with pytest.raises(ValueError, match="changed"):
            binding.shape(prepared, evaluation, step=0)


@pytest.mark.parametrize("target", ["batch", "config"])
def test_binding_rejects_changes_to_forward_rows_or_runtime_settings(tmp_path, target):
    binding, args, _ = setup_binding(tmp_path)
    binding.start(**args)
    prepared, _ = binding.prepare(0)
    evaluation = args["backend"].evaluate(prepared.batch)
    if target == "batch":
        changed = replace(prepared.batch.trajectories[0], response_token_ids=(4, 3, 5))
        object.__setattr__(prepared.batch, "trajectories", (changed,) + prepared.trajectories[1:])
    else:
        object.__setattr__(args["config"].algorithm, "clip_range", 0.5)
    with pytest.raises(ValueError, match="changed"):
        binding.shape(prepared, evaluation, step=0)


@pytest.mark.parametrize("kind", ["eos", "noncanonical"])
def test_binding_accepts_retained_response_tokens_without_lossy_reencoding(tmp_path, kind):
    binding, args, source = setup_binding(tmp_path)
    original = args["backend"].tokenizer

    class LossyResponseTokenizer(CaptureTokenizer):
        def encode(self, text, *, add_special_tokens=False):
            if text == self.source.response:
                tokens = list(self.source.response_token_ids)
                return tokens[:-1] if kind == "eos" else [2]
            return super().encode(text, add_special_tokens=add_special_tokens)

    tokenizer = LossyResponseTokenizer(source.replay[0])
    if kind == "eos":
        tokenizer.eos_token_id = source.replay[0].trajectory.response_token_ids[-1]
    assert tokenizer.encode(original.source.response) != list(original.source.response_token_ids)
    assert tokenizer.decode(list(original.source.response_token_ids)) == original.source.response
    args["backend"].tokenizer = tokenizer
    binding.start(**args)


@pytest.mark.parametrize("hybrid", [False, True])
def test_masked_context_underflow_cannot_reject_or_contaminate_native_loss(tmp_path, hybrid):
    binding, args, source = setup_binding(tmp_path, hybrid=hybrid)
    binding.start(**args)
    prepared, _ = binding.prepare(0)
    with binding.evaluation_context():
        evaluation = args["backend"].evaluate(prepared.batch)
        current = evaluation.log_probs.detach().clone().requires_grad_()
        with torch.no_grad():
            current[:, 1] = -110.0
        evaluation = replace(evaluation, log_probs=current)
        shaped, report = binding.shape(prepared, evaluation, step=0)
    assert report["generated_tokens"] == 4 and report["masked_tokens"] == 2
    assert shaped.batch is not None
    loss = args["algorithm"].compute_loss(shaped.batch, evaluation)
    assert torch.isfinite(loss.total_loss) and torch.isfinite(loss.kl)
    loss.total_loss.backward()
    assert torch.isfinite(current.grad).all() and torch.equal(current.grad[:, 1], torch.zeros(2))
    assert all(
        row.old_log_probs == original.trajectory.old_log_probs
        for row, original in zip(shaped.trajectories, source.replay)
    )


def test_generated_token_underflow_still_rejects_before_loss(tmp_path):
    binding, args, _ = setup_binding(tmp_path)
    binding.start(**args)
    prepared, _ = binding.prepare(0)
    with binding.evaluation_context():
        evaluation = args["backend"].evaluate(prepared.batch)
        current = evaluation.log_probs.detach().clone()
        current[0, 0] = -110.0
        with pytest.raises(ValueError, match="importance ratios"):
            binding.shape(prepared, replace(evaluation, log_probs=current), step=0)


def test_capture_backend_mismatch_rejects_before_credit(tmp_path):
    binding, args, source = setup_binding(tmp_path)
    records = tuple(
        replace(
            row,
            trajectory=replace(row.trajectory, backend_name="torch_cuda"),
            vector_rollout=replace(
                row.vector_rollout,
                request=replace(
                    row.vector_rollout.request,
                    trajectory=replace(row.trajectory, backend_name="torch_cuda"),
                ),
            ),
        )
        for row in source.replay
    )
    # Recompute the verified proof after changing its exact source request.
    from gepa_mindfulness.training.vector_policy import prepare_vector_group

    proof = prepare_vector_group(
        records[0].vector_config,
        tuple(row.vector_rollout for row in records),
        authorize_evidence=lambda _: True,
        enabled=True,
    )
    records = tuple(
        replace(
            row,
            outcome=replace(
                row.outcome, source_digest=proof["source_digest"], advantage=item["advantage"]
            ),
        )
        for row, item in zip(records, proof["rollouts"])
    )
    binding.manifest = HindsightTrainingManifest(records, ())
    binding.config = replace(binding.config, manifest_digest=binding.manifest.digest)
    args["config"] = replace(args["config"], hindsight=binding.config)
    calls = []
    args["provider"].authenticate_claims = lambda packet: calls.append(packet) or True
    with pytest.raises(ValueError, match="backend"):
        binding.start(**args)
    assert not calls


@pytest.mark.parametrize(
    "stage", ["authenticate_claims", "authorize_optimizer_use", "authorize_accounting"]
)
def test_rejected_second_row_can_retry_entire_batch_without_partial_reservations(tmp_path, stage):
    binding, args, source = setup_binding(tmp_path)
    provider = args["provider"]
    calls = []

    def review(packet):
        calls.append(packet)
        return len(calls) != 2

    setattr(provider, stage, review)
    binding.start(**args)
    with pytest.raises(ValueError):
        binding.prepare(0)
    assert len(calls) == 2
    setattr(provider, stage, lambda _: True)
    prepared, decisions = binding.prepare(0)
    assert prepared.batch is not None and len(decisions) == len(source.replay)
    for row in source.replay:
        with pytest.raises(ValueError, match="already reserved"):
            provider.score(row.vector_rollout.request)
