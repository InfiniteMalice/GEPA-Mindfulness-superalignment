"""Live host binding for canonical replay; no backward, optimizer or checkpoint calls."""

# Standard library
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
from math import fsum
from typing import TYPE_CHECKING, Any, Iterator, NoReturn

# Local
from ..participatory_agency.pcd_records import _one
from ..participatory_agency.preference_records import _integer
from ..verification.diagnostic_evaluation import Authenticator, input_digest
from .hindsight import HindsightConfig, _ratio, _ratio_statistics, score_hindsight
from .hindsight_batches import _fp32_target, prepare_hindsight_batch
from .hindsight_manifest import HindsightTrainingManifest, authenticate_training_manifest
from .hindsight_replay import MAX_REPLAY_BYTES, ReplayCheckpoint, TokenScores
from .hindsight_runtime import HindsightTrainingConfig, validate_hindsight_configuration
from .locd_runtime import _state_digest
from .research_credit_runtime import ResearchRewardDecision, ResearchRewardProvider

if TYPE_CHECKING:
    from .algorithms import GRPOAlgorithm
    from .backends.torch_policy import TorchPolicyBackend
    from .engine import PreparedBatch
    from .runtime_config import RLRunConfig
    from .trajectory import PolicyEvaluation


class HindsightReplayBinding:
    """Hold an authenticated public manifest and fresh live credit owner for one engine run."""

    def __init__(
        self,
        config: HindsightTrainingConfig,
        manifest: HindsightTrainingManifest,
        *,
        authenticate_manifest: Authenticator | None,
        authenticate_scores: Authenticator | None = None,
    ) -> None:
        if type(config) is not HindsightTrainingConfig or not config.enabled:
            raise ValueError("explicit enabled hindsight configuration required")
        self.config = HindsightTrainingConfig.from_dict(config.to_dict())
        self.manifest = _one(manifest, HindsightTrainingManifest)
        self.authenticate_manifest = authenticate_manifest
        self.authenticate_scores = authenticate_scores
        self._ready = False
        self._pending: tuple[int, PreparedBatch, str, str] | None = None

    def __reduce__(self) -> NoReturn:
        raise TypeError("live replay bindings cannot be restored; authenticate original inputs")

    def start(
        self,
        *,
        config: RLRunConfig,
        backend: TorchPolicyBackend,
        algorithm: GRPOAlgorithm,
        provider: ResearchRewardProvider,
        dataset_digest: str,
        start_step: int,
        target_step: int,
    ) -> None:
        """Bind native runtime, complete custody and bounded chronological scope before credit."""
        from .algorithms import GRPOAlgorithm, GRPOAlgorithmConfig
        from .backends import TorchTensorOps
        from .engine import _config_hash
        from .locd_runtime import LoCDTrainingConfig, _tokens, _validate_backend

        if self._ready:
            raise ValueError("replay binding is already started")
        validate_hindsight_configuration(config)
        settings_digest = _config_hash(config)
        if (
            config.hindsight != self.config
            or type(provider) is not ResearchRewardProvider
            or provider.policy != config.research_credit
            or type(algorithm) is not GRPOAlgorithm
            or type(algorithm.ops) is not TorchTensorOps
            or algorithm.config != GRPOAlgorithmConfig.from_runtime_config(config.algorithm)
            or algorithm.group_size != config.algorithm.group_size
        ):
            raise ValueError("replay requires matching native algorithm, method and live provider")
        if self.config.mode == "vpo_verifier_shaped" and not callable(self.authenticate_scores):
            raise ValueError("hybrid replay requires independent score authentication")
        limits = LoCDTrainingConfig(
            max_parameters=self.config.max_parameters,
            max_tokens=8192,
            max_logit_elements=self.config.max_logit_elements,
        )
        vocab = _validate_backend(backend, limits)
        if backend.model_identifier != self.config.student_policy_id:
            raise ValueError("native student policy identity differs from replay settings")
        before = _state_digest(backend)
        captured = authenticate_training_manifest(
            self.manifest,
            config=self.config,
            dataset_digest=dataset_digest,
            authenticate=self.authenticate_manifest,
            enabled=True,
        )
        if _state_digest(backend) != before:
            raise ValueError("native model state changed during manifest authentication")
        assert captured is not None
        steps = captured.replay[-1].batch_index + 1
        _integer(start_step, "start_step", 0, steps)
        _integer(target_step, "target_step", start_step, steps)
        counts: dict[tuple[int, str], int] = {}
        logit_sizes: dict[int, int] = {}
        for record in captured.replay:
            source = record.trajectory
            if source.backend_name != backend.backend_name:
                raise ValueError("captured backend differs from the native replay backend")
            prompt, response = source.prompt_token_ids, source.response_token_ids
            assert prompt is not None and response is not None and source.old_log_probs is not None
            encoded_prompt = backend.tokenizer.encode(source.prompt, add_special_tokens=False)
            decoded_response = backend.tokenizer.decode(list(response), skip_special_tokens=True)
            if tuple(encoded_prompt) != prompt or decoded_response != source.response:
                raise ValueError("native tokenizer differs from captured prefixes or response")
            _tokens(prompt + response, vocab=vocab, config=limits)
            _exact_fp32(source.old_log_probs)
            key = record.batch_index, record.domain_id
            counts[key] = counts.get(key, 0) + 1
            logit_sizes[record.batch_index] = (
                logit_sizes.get(record.batch_index, 0) + len(prompt + response) * vocab
            )
            assert record.vector_config is not None
            if record.vector_config.epsilon != config.algorithm.group_normalization_epsilon:
                raise ValueError("runtime normalization differs from the retained VPO proof")
        if any(n != config.algorithm.group_size for n in counts.values()) or any(
            n > self.config.max_logit_elements for n in logit_sizes.values()
        ):
            raise ValueError("replay group or aggregate native logit budget mismatch")
        for teacher in captured.teachers:
            _exact_fp32(teacher.log_probs)
        self.manifest = captured
        self._runtime = config
        self._settings_digest = settings_digest
        self._check_settings()
        self._backend = backend
        self._provider = provider
        self._next_step = start_step
        self._target_step = target_step
        self._ready = True

    def prepare(self, step: int) -> tuple[PreparedBatch, tuple[ResearchRewardDecision, ...]]:
        """Consume one chronological batch through existing live source-bound credit reviews."""
        if (
            not self._ready
            or type(step) is not int
            or step != self._next_step
            or step >= self._target_step
        ):
            raise ValueError("replay must consume the next bounded chronological step exactly once")
        if self.manifest.digest != self.config.manifest_digest:
            raise ValueError("replay manifest changed after authentication")
        self._check_settings()
        source = tuple(r for r in self.manifest.replay if r.batch_index == step)
        before = _state_digest(self._backend)
        requests = []
        for record in source:
            assert record.vector_rollout is not None
            requests.append(record.vector_rollout.request)
        decisions = self._provider.score_batch(tuple(requests), enabled=True)
        assert decisions is not None
        prepared = prepare_hindsight_batch(source, decisions, config=self._runtime)
        assert prepared is not None
        if _state_digest(self._backend) != before:
            raise ValueError("native student changed during live credit review")
        self._check_settings()
        self._next_step += 1
        self._pending = step, prepared, _batch_digest(prepared), before
        return prepared, decisions

    @contextmanager
    def evaluation_context(self) -> Iterator[None]:
        """Use evaluation-mode probabilities while retaining the canonical gradient graph."""
        if not self._ready:
            raise ValueError("replay binding must be started before evaluation")
        modules = self._backend.policy_model, self._backend.value_head
        states = tuple(module.training for module in modules)
        try:
            for module in modules:
                module.eval()
            yield
        finally:
            for module, training in zip(modules, states):
                module.train(training)

    def shape(
        self,
        prepared: PreparedBatch,
        evaluation: PolicyEvaluation,
        *,
        step: int,
    ) -> tuple[PreparedBatch, dict[str, Any]]:
        """Shape detached targets from the engine's current forward pass, never a new rollout."""
        import torch

        if self._pending is None:
            raise ValueError("replay batch must be prepared before scoring")
        expected, original, digest, checksum = self._pending
        self._pending = None
        self._check_settings()
        if (
            step != expected
            or prepared is not original
            or _batch_digest(prepared) != digest
            or _state_digest(self._backend) != checksum
            or self.manifest.digest != self.config.manifest_digest
            or prepared.batch is None
        ):
            raise ValueError("prepared replay or native student changed before hindsight scoring")
        captured = tuple(r for r in self.manifest.replay if r.batch_index == step)
        width = max(len(r.generated_mask) for r in captured)
        current = evaluation.log_probs
        if (
            not isinstance(current, torch.Tensor)
            or current.dtype != torch.float32
            or current.device.type != "cpu"
            or tuple(current.shape) != (len(captured), width)
            or not bool(torch.isfinite(current).all())
            or bool((current > 0).any())
        ):
            raise ValueError("native replay requires finite aligned CPU FP32 token scores")
        teacher_by_id = {t.replay_id: t for t in self.manifest.teachers}
        rows, diagnostics = [], []
        ratios: list[float] = []
        student = ReplayCheckpoint(
            self.config.student_policy_id,
            self._backend._named_tensor_checksum("policy", self._backend.policy_model.state_dict()),
            step,
        )
        for index, (record, row) in enumerate(zip(captured, prepared.trajectories)):
            values = tuple(current[index, : len(record.generated_mask)].detach().tolist())
            old = record.trajectory.old_log_probs
            assert old is not None
            behavior = torch.tensor(old, dtype=torch.float32, device="cpu")
            generated = torch.tensor(record.generated_mask, dtype=torch.bool, device="cpu")
            delta = (current[index, : len(old)].detach() - behavior)[generated]
            native_ratios = torch.exp(delta)
            if not bool(torch.isfinite(native_ratios).all()) or bool((native_ratios == 0).any()):
                raise ValueError("importance ratios must be representable in native FP32")
            ratios.extend(
                _ratio(s - b)
                for s, b, generated in zip(values, old, record.generated_mask)
                if generated
            )
            if self.config.mode == "vpo_verifier_shaped":
                scores = TokenScores(
                    record.replay_id,
                    record.digest,
                    record.context_digest,
                    student,
                    record.tokenizer_digest,
                    record.configuration_digest,
                    values,
                )
                report = score_hindsight(
                    record,
                    teacher=teacher_by_id[record.replay_id],
                    student=scores,
                    config=HindsightConfig(
                        self.config.lookahead_steps,
                        self.config.clipping_threshold,
                        self.config.mode,
                        self._runtime.algorithm.clip_range,
                    ),
                    authenticate=self.authenticate_scores,
                    enabled=True,
                )
                assert report is not None
                advantage = tuple(
                    0.0 if v is None else _fp32_target(v) for v in report["advantages"]
                )
                row = replace(row, advantage=advantage)
                diagnostics.append(report)
            rows.append(row)
        if (
            _state_digest(self._backend) != checksum
            or _batch_digest(prepared) != digest
            or self.manifest.digest != self.config.manifest_digest
        ):
            raise ValueError("native student or replay changed during hindsight authentication")
        self._check_settings()
        trained = tuple(rows)
        batch = replace(prepared.batch, trajectories=trained)
        zero = not any(any(row.advantage or ()) for row in trained)
        shaped = replace(
            prepared,
            batch=None if zero else batch,
            trajectories=trained,
            skipped=trained if zero else (),
        )
        count = len(ratios)
        report = {
            "schema_version": "hindsight-native-batch-v1",
            "training_eligibility": "DEVELOPMENT",
            "step": step,
            "mode": self.config.mode,
            "replay_ids": tuple(r.replay_id for r in captured),
            "generated_tokens": count,
            "masked_tokens": sum(len(r.generated_mask) for r in captured) - count,
            "new_rollouts": 0,
            "optimizer_steps": 0,
            "teacher_training_cost": None,
            "no_update": zero,
            "token_diagnostics": tuple(diagnostics),
            "effective_advantages": tuple(row.advantage for row in trained),
            **_ratio_statistics(tuple(ratios), self._runtime.algorithm.clip_range),
            "mean_absolute_teacher_student_log_gap": (
                fsum(
                    d["mean_absolute_teacher_student_log_gap"] * d["generated_tokens"]
                    for d in diagnostics
                )
                / count
                if diagnostics
                else None
            ),
        }
        return shaped, report

    def _check_settings(self) -> None:
        from .engine import _config_hash

        if (
            self.config != self._runtime.hindsight
            or _config_hash(self._runtime) != self._settings_digest
        ):
            raise ValueError("replay runtime settings changed after binding")


def _exact_fp32(values: tuple[float, ...]) -> None:
    """The native lane accepts probabilities actually captured in FP32 without new rounding."""
    import torch

    tensor = torch.tensor(values, dtype=torch.float32)
    if not bool(torch.isfinite(tensor).all()) or tuple(tensor.tolist()) != values:
        raise ValueError("native replay probabilities must be exactly representable in FP32")


def _batch_digest(prepared: PreparedBatch) -> str:
    return input_digest(
        {
            "trajectories": [row.to_dict() for row in prepared.trajectories],
            "forward_rows": (
                None
                if prepared.batch is None
                else [row.to_dict() for row in prepared.batch.trajectories]
            ),
            "mask": None if prepared.batch is None else prepared.batch.response_token_masks,
            "groups": [dict(row) for row in prepared.group_metrics],
        },
        max_bytes=MAX_REPLAY_BYTES,
    )
