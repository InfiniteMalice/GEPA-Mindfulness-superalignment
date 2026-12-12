"""Canonical capability-first reinforcement-learning execution engine."""

# Standard library
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import random
import re
import tempfile
import uuid
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from copy import deepcopy
from dataclasses import dataclass, fields, is_dataclass, replace
from difflib import SequenceMatcher
from enum import Enum
from importlib import import_module, metadata
from pathlib import Path
from time import perf_counter
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal, Protocol, cast

# Local
from .adapter_publication import AdapterCandidate, AdapterManifest, LocalAdapterPublisher
from .capability import (
    BackendCapabilities,
    Capability,
    CapabilityEvidence,
    CapabilityState,
)
from .contracts import (
    AdapterExportingPolicyBackend,
    RewardProvider,
    RewardRequest,
    RLAlgorithm,
    RolloutBackend,
    TrainablePolicyBackend,
)
from .eligibility import require_training_eligible
from .policy_versions import PolicyVersion, StalenessDecision, evaluate_staleness
from .research_credit_runtime import (
    ResearchRewardDecision,
    ResearchRewardPolicy,
    ResearchRewardProvider,
)
from .runtime_config import DistributedRuntimeConfig, RLRunConfig
from .seeds import validate_seed
from .trajectory import PolicyEvaluation, RolloutRequest, Trajectory, TrajectoryBatch

_MAX_SKIPPED_OPTIMIZER_RETRIES = 3
_PAIR_MAX_CHARACTERS = 1_024
_PAIR_MAX_TOKENS = 256
_PAIR_TOKEN_PATTERN = re.compile(r"[^\W_]+(?:['’][^\W_]+)?", re.UNICODE)

if TYPE_CHECKING:
    from torch import nn

    from .actionopd_runtime import ActionOPDConfig
    from .backends.base import BackendCheckpointResult, TokenizerLike
    from .checkpointing import RankRNGState
    from .hindsight_binding import HindsightReplayBinding
    from .hindsight_manifest import HindsightTrainingManifest
    from .run_logging import HindsightTrajectorySource

EngineMode = Literal["train", "resume", "collect", "evaluate"]


class EngineDependencyError(RuntimeError):
    """Raised when a required local runtime dependency or binding is unavailable."""


@dataclass(frozen=True)
class EngineResult:
    """Observable result of one canonical engine invocation."""

    mode: EngineMode
    global_step: int
    trajectory_count: int
    checkpoint_parent: str | None = None
    checkpoint: object | None = None
    parameter_checksum_before: str | None = None
    parameter_checksum_after: str | None = None
    parameters_updated: bool | None = None
    policy_parameter_checksum_before: str | None = None
    policy_parameter_checksum_after: str | None = None
    policy_parameters_updated: bool | None = None
    log_directory: Path | None = None
    run_id: str | None = None
    dataset_hash: str | None = None
    trajectories: tuple[Trajectory, ...] = ()
    evaluation_artifacts: Mapping[str, object] | None = None
    published_adapter: AdapterManifest | None = None

    def to_dict(self) -> dict[str, object]:
        checkpoint_payload = _serialized_artifact(self.checkpoint)
        return {
            "checkpoint": checkpoint_payload,
            "checkpoint_parent": self.checkpoint_parent,
            "dataset_hash": self.dataset_hash,
            "evaluation_artifacts": _serialized_artifact(dict(self.evaluation_artifacts or {})),
            "global_step": self.global_step,
            "log_directory": None if self.log_directory is None else str(self.log_directory),
            "mode": self.mode,
            "parameter_checksum_after": self.parameter_checksum_after,
            "parameter_checksum_before": self.parameter_checksum_before,
            "parameters_updated": self.parameters_updated,
            "policy_parameter_checksum_after": self.policy_parameter_checksum_after,
            "policy_parameter_checksum_before": self.policy_parameter_checksum_before,
            "policy_parameters_updated": self.policy_parameters_updated,
            "published_adapter": (
                None if self.published_adapter is None else self.published_adapter.to_dict()
            ),
            "run_id": self.run_id,
            "trajectories": [trajectory.to_dict() for trajectory in self.trajectories],
            "trajectory_count": self.trajectory_count,
        }


@dataclass(frozen=True)
class RewardAssessment:
    """One scalar reward with auditable components and external-record evidence."""

    total: float
    components: Mapping[str, float]
    evidence: Mapping[str, tuple[object, ...]]
    references: tuple[object, ...]
    breakdown: object | None = None


@dataclass(frozen=True)
class PreparedBatch:
    """A usable algorithm batch plus scored and skipped rollout evidence."""

    batch: TrajectoryBatch | None
    trajectories: tuple[Trajectory, ...]
    skipped: tuple[Trajectory, ...] = ()
    group_metrics: tuple[Mapping[str, float], ...] = ()


@dataclass(frozen=True)
class _DatasetSnapshot:
    payload: bytes
    sha256: str
    requests: tuple[RolloutRequest, ...]
    pairs: Mapping[str, Mapping[str, object]]


@dataclass
class _HybridState:
    actor_manifest: AdapterManifest
    learner_version: PolicyVersion
    publisher: LocalAdapterPublisher
    latest_publication: AdapterManifest | None = None


class CapabilityProvider(Protocol):
    """Model-free runtime capability detector."""

    def detect(self, config: RLRunConfig) -> BackendCapabilities: ...


class DatasetProvider(Protocol):
    """Lazily materialize rollout requests after capability validation."""

    def materialize(self, mode: EngineMode) -> Sequence[RolloutRequest]: ...


class BatchPreparer(Protocol):
    """Adapt scored trajectories to an algorithm/backend batch."""

    def prepare(
        self,
        trajectories: tuple[Trajectory, ...],
        rewards: tuple[object, ...],
        algorithm: RLAlgorithm | None,
    ) -> TrajectoryBatch | PreparedBatch: ...


class CheckpointCoordinator(Protocol):
    """Engine-facing transaction boundary around the local checkpoint store."""

    def load(self, path: Path) -> object: ...

    def save(self, global_step: int, parent_checkpoint: str | None) -> object: ...


class RunLogger(Protocol):
    """Engine-facing boundary around the structured JSONL sink."""

    def start(
        self,
        mode: EngineMode,
        global_step: int,
        checkpoint_parent: str | None,
        capabilities: BackendCapabilities,
    ) -> None: ...

    def trajectories(self, values: tuple[Trajectory, ...], global_step: int) -> None: ...

    def metrics(self, rewards: tuple[object, ...], global_step: int) -> None: ...


BackendFactory = Callable[[RLRunConfig], RolloutBackend]
ActorFactory = Callable[[RLRunConfig, AdapterManifest], RolloutBackend]
PublisherFactory = Callable[[RLRunConfig], LocalAdapterPublisher]
AlgorithmFactory = Callable[[RLRunConfig, TrainablePolicyBackend], RLAlgorithm]
DatasetFactory = Callable[[RLRunConfig], DatasetProvider]
RewardFactory = Callable[[RLRunConfig], RewardProvider]
BatchPreparerFactory = Callable[[RLRunConfig], BatchPreparer]
CheckpointFactory = Callable[
    [RLRunConfig, TrainablePolicyBackend],
    CheckpointCoordinator,
]
LoggerFactory = Callable[[RLRunConfig], RunLogger]


def required_capabilities(config: RLRunConfig, mode: EngineMode) -> frozenset[Capability]:
    """Return requirements without constructing an algorithm or model."""
    hybrid = config.runtime.backend == "mojo-vulkan-llamacpp"
    required = set() if hybrid else {Capability.SUPPORTS_GENERATION}
    if mode in {"evaluate", "train", "resume"}:
        required.update(
            {
                Capability.SUPPORTS_REFERENCE_LOG_PROBS,
                Capability.SUPPORTS_TOKEN_LOG_PROBS,
            }
        )
        if config.algorithm.name == "ppo":
            required.add(Capability.SUPPORTS_VALUE_HEAD)
    if mode in {"train", "resume"}:
        required.update(
            {
                Capability.SUPPORTS_BACKWARD,
                Capability.SUPPORTS_OPTIMIZER_STEP,
            }
        )
        required.add(
            Capability.SUPPORTS_LORA_TRAINING
            if hybrid
            else Capability.SUPPORTS_FULL_WEIGHT_TRAINING
        )
    if config.runtime.device.startswith("cuda"):
        required.add(Capability.SUPPORTS_CUDA)
    if config.runtime.precision != "fp32":
        required.add(Capability.SUPPORTS_MIXED_PRECISION)
    if _distributed_runtime(config).strategy != "none":
        required.add(Capability.SUPPORTS_DISTRIBUTED_TRAINING)
    return frozenset(required)


def _factory_requirements(factory: object, config: RLRunConfig) -> frozenset[Capability]:
    provider = getattr(factory, "required_capabilities", None)
    if not callable(provider):
        return frozenset()
    required = provider(config)
    try:
        values = frozenset(required)
    except TypeError as error:
        raise TypeError("factory required_capabilities must return an iterable") from error
    if not all(isinstance(item, Capability) for item in values):
        raise TypeError("factory required_capabilities must contain Capability values")
    return values


class SystemCapabilityProvider:
    """Detect local dependencies and device support without loading a model."""

    def detect(self, config: RLRunConfig) -> BackendCapabilities:
        torch_available = importlib.util.find_spec("torch") is not None
        transformers_available = importlib.util.find_spec("transformers") is not None
        peft_available = importlib.util.find_spec("peft") is not None
        implementation_available = torch_available and transformers_available
        cuda_available, cuda_evidence = self._cuda_support(config, torch_available)
        mixed_available, mixed_evidence = self._mixed_precision_support(
            config,
            torch_available=torch_available,
            cuda_available=cuda_available,
        )
        distributed_available, distributed_evidence = self._distributed_support(
            config,
            torch_available=torch_available,
        )
        capabilities: dict[Capability, CapabilityEvidence] = {}
        implemented = {
            Capability.SUPPORTS_BACKWARD,
            Capability.SUPPORTS_FULL_WEIGHT_TRAINING,
            Capability.SUPPORTS_GENERATION,
            Capability.SUPPORTS_OPTIMIZER_STEP,
            Capability.SUPPORTS_REFERENCE_LOG_PROBS,
            Capability.SUPPORTS_TOKEN_LOG_PROBS,
            Capability.SUPPORTS_VALUE_HEAD,
        }
        if config.runtime.backend == "mojo-vulkan-llamacpp" and peft_available:
            implemented.add(Capability.SUPPORTS_LORA_TRAINING)
        for capability in Capability:
            supported = capability in implemented and implementation_available
            if capability is Capability.SUPPORTS_CUDA:
                supported = implementation_available and cuda_available
            if capability is Capability.SUPPORTS_MIXED_PRECISION:
                supported = implementation_available and mixed_available
            if capability is Capability.SUPPORTS_DISTRIBUTED_TRAINING:
                supported = implementation_available and distributed_available
            state = CapabilityState.SUPPORTED if supported else CapabilityState.UNSUPPORTED
            capabilities[capability] = CapabilityEvidence(
                state=state,
                evidence=self._evidence(
                    capability,
                    supported=supported,
                    torch_available=torch_available,
                    transformers_available=transformers_available,
                    cuda_evidence=cuda_evidence,
                    mixed_evidence=mixed_evidence,
                    distributed_evidence=distributed_evidence,
                ),
            )
        return BackendCapabilities(
            backend_name=(
                "torch_cuda" if config.runtime.device.startswith("cuda") else "torch_portable"
            ),
            backend_version=self._package_version("torch"),
            capabilities=capabilities,
        )

    @staticmethod
    def _cuda_support(config: RLRunConfig, torch_available: bool) -> tuple[bool, str]:
        if not config.runtime.device.startswith("cuda"):
            return False, "CUDA was not selected for this invocation."
        if not re.fullmatch(r"cuda(?::[0-9]+)?", config.runtime.device):
            return False, "Configure runtime.device as 'cuda' or 'cuda:<non-negative index>'."
        if not torch_available:
            return False, "Install the 'train' extra to provide torch."
        try:
            torch_module = import_module("torch")
            if not bool(torch_module.cuda.is_available()):
                return False, "Install/configure a CUDA-enabled torch runtime and visible device."
            device_count = int(torch_module.cuda.device_count())
            raw_index = config.runtime.device.partition(":")[2]
            index = int(raw_index) if raw_index else 0
            if index >= device_count:
                return (
                    False,
                    f"Configure cuda:{index} only when device_count is greater than {index}; "
                    f"detected {device_count} device(s).",
                )
            return True, f"CUDA device cuda:{index} is available among {device_count} device(s)."
        except (ImportError, OSError, RuntimeError, TypeError, ValueError) as error:
            return False, f"Configure a usable CUDA runtime ({type(error).__name__}: {error})."

    @staticmethod
    def _package_version(name: str) -> str:
        try:
            return metadata.version(name)
        except metadata.PackageNotFoundError:
            return "unavailable"

    @staticmethod
    def _mixed_precision_support(
        config: RLRunConfig,
        *,
        torch_available: bool,
        cuda_available: bool,
    ) -> tuple[bool, str]:
        if config.runtime.precision == "fp32":
            return False, "FP32 was selected, so automatic mixed precision is disabled."
        if not torch_available:
            return False, "Install the 'train' extra to provide torch."
        if not cuda_available:
            return False, "Configure a usable CUDA device before selecting mixed precision."
        if config.runtime.precision == "fp16":
            return (
                True,
                f"CUDA device {config.runtime.device} supports selected FP16 autocast and "
                "loss scaling.",
            )
        try:
            torch_module = import_module("torch")
            raw_index = config.runtime.device.partition(":")[2]
            index = int(raw_index) if raw_index else 0
            with torch_module.cuda.device(index):
                bf16_supported = bool(torch_module.cuda.is_bf16_supported())
            if bf16_supported:
                return (
                    True,
                    f"PyTorch reports selected BF16 support for CUDA device cuda:{index}.",
                )
            return False, "Select FP32 or FP16 because PyTorch reports no BF16 support."
        except (ImportError, OSError, RuntimeError, TypeError, ValueError) as error:
            return False, f"BF16 support detection failed ({type(error).__name__}: {error})."

    @staticmethod
    def _distributed_support(
        config: RLRunConfig,
        *,
        torch_available: bool,
    ) -> tuple[bool, str]:
        topology = _distributed_runtime(config)
        if topology.strategy == "none":
            return False, "Single-process execution was selected."
        if not torch_available:
            return False, "Install the 'train' extra to provide torch.distributed."
        try:
            distributed = import_module("torch").distributed
            if not bool(distributed.is_available()):
                return False, "Use a PyTorch build with torch.distributed support."
            if not bool(distributed.is_initialized()):
                return False, "Initialize torch.distributed before distributed RL preflight."
            world_size = int(distributed.get_world_size())
            rank = int(distributed.get_rank())
            if world_size != topology.world_size or rank != topology.rank:
                return (
                    False,
                    "Initialized process group does not match configuration: "
                    f"world_size={world_size}, rank={rank}.",
                )
            return (
                True,
                f"Initialized {topology.strategy} process group has "
                f"world_size={world_size}, rank={rank}, local_rank={topology.local_rank}.",
            )
        except (AttributeError, ImportError, OSError, RuntimeError, TypeError, ValueError) as error:
            return False, f"Distributed support detection failed ({type(error).__name__}: {error})."

    @staticmethod
    def _evidence(
        capability: Capability,
        *,
        supported: bool,
        torch_available: bool,
        transformers_available: bool,
        cuda_evidence: str,
        mixed_evidence: str,
        distributed_evidence: str,
    ) -> str:
        if supported and capability is Capability.SUPPORTS_CUDA:
            return cuda_evidence
        if supported and capability is Capability.SUPPORTS_MIXED_PRECISION:
            return mixed_evidence
        if supported and capability is Capability.SUPPORTS_DISTRIBUTED_TRAINING:
            return distributed_evidence
        if supported:
            return f"Local torch/transformers runtime supports {capability.value}."
        if not torch_available:
            return "Install the 'train' extra to provide torch."
        if not transformers_available:
            return "Install the 'train' extra to provide transformers."
        if capability is Capability.SUPPORTS_CUDA:
            return cuda_evidence
        if capability is Capability.SUPPORTS_MIXED_PRECISION:
            return mixed_evidence
        if capability is Capability.SUPPORTS_DISTRIBUTED_TRAINING:
            return distributed_evidence
        return f"Configure a backend that explicitly supports {capability.value}."


class RLTrainingEngine:
    """Compose canonical RL contracts behind capability-first lifecycle methods."""

    def __init__(
        self,
        config: RLRunConfig,
        *,
        capability_provider: CapabilityProvider | None = None,
        backend_factory: BackendFactory | None = None,
        algorithm_factory: AlgorithmFactory | None = None,
        dataset_factory: DatasetFactory | None = None,
        reward_factory: RewardFactory | None = None,
        batch_preparer_factory: BatchPreparerFactory | None = None,
        checkpoint_factory: CheckpointFactory | None = None,
        logger_factory: LoggerFactory | None = None,
        actor_factory: ActorFactory | None = None,
        publisher_factory: PublisherFactory | None = None,
        replay_factory: Callable[[RLRunConfig], HindsightReplayBinding] | None = None,
    ) -> None:
        if not isinstance(config, RLRunConfig):
            raise TypeError("config must be an RLRunConfig")
        if config.runtime.backend == "llama-cpp-vulkan" and (
            capability_provider is None or backend_factory is None
        ):
            raise ValueError(
                "runtime.backend='llama-cpp-vulkan' requires "
                "build_llama_cpp_engine(config, endpoint)"
            )
        if config.runtime.backend == "mojo-vulkan-llamacpp" and (
            actor_factory is None or publisher_factory is None
        ):
            raise ValueError(
                "runtime.backend='mojo-vulkan-llamacpp' requires an actor and adapter publisher"
            )
        self.config = config
        if config.hindsight is not None and config.hindsight.enabled:
            if replay_factory is None:
                raise ValueError("hindsight training requires an explicit host replay binding")
            if batch_preparer_factory is not None:
                raise ValueError("hindsight replay requires its native batch preparation")
        self.replay_factory = replay_factory
        self.capability_provider = capability_provider or SystemCapabilityProvider()
        self.backend_factory = backend_factory or _default_backend_factory
        self.algorithm_factory = algorithm_factory or _default_algorithm_factory
        self._default_dataset = dataset_factory is None
        self._default_reward = reward_factory is None
        self._default_checkpoint = checkpoint_factory is None
        self._default_logger = logger_factory is None
        self.dataset_factory = dataset_factory
        self.reward_factory = reward_factory
        self.batch_preparer_factory = batch_preparer_factory or _default_batch_preparer
        self.checkpoint_factory = checkpoint_factory
        self.logger_factory = logger_factory
        self.actor_factory = actor_factory
        self.publisher_factory = publisher_factory

    def train(self, *, max_steps: int | None = None) -> EngineResult:
        """Run one training invocation with a relative optimizer-step budget.

        ``None`` uses the positive configured budget. Zero initializes and closes the run without
        rollout or optimization. Negative invocation budgets are invalid.
        """
        return self._execute("train", max_steps=max_steps)

    def resume(self, checkpoint: Path, *, max_steps: int | None = None) -> EngineResult:
        """Resume and add at most the relative optimizer-step budget to the restored step."""
        if not isinstance(checkpoint, Path):
            raise TypeError("resume checkpoint must be a pathlib.Path")
        return self._execute("resume", checkpoint=checkpoint, max_steps=max_steps)

    def collect(self) -> EngineResult:
        return self._execute("collect")

    def evaluate(self) -> EngineResult:
        return self._execute("evaluate")

    def _execute(
        self,
        mode: EngineMode,
        *,
        checkpoint: Path | None = None,
        max_steps: int | None = None,
    ) -> EngineResult:
        if (
            self.config.hindsight is not None
            and self.config.hindsight.enabled
            and mode not in {"train", "resume"}
        ):
            raise ValueError("hindsight replay supports only train and resume")
        step_budget = self._step_budget(max_steps)
        sample_count = (
            self.config.algorithm.group_size if self.config.algorithm.name == "grpo" else 1
        )
        validate_seed(self.config.seed, "configuration.seed", sample_count=sample_count)
        requirements = set(required_capabilities(self.config, mode))
        requirements.update(_factory_requirements(self.backend_factory, self.config))
        if mode in {"train", "resume"}:
            requirements.update(_factory_requirements(self.algorithm_factory, self.config))
        if _distributed_runtime(self.config).strategy == "none":
            return self._execute_configured(
                mode,
                checkpoint=checkpoint,
                step_budget=step_budget,
                requirements=requirements,
            )
        from .backends.torch_cuda import distributed_runtime_context

        with distributed_runtime_context(self.config):
            return self._execute_configured(
                mode,
                checkpoint=checkpoint,
                step_budget=step_budget,
                requirements=requirements,
            )

    def _execute_configured(
        self,
        mode: EngineMode,
        *,
        checkpoint: Path | None,
        step_budget: int,
        requirements: set[Capability],
    ) -> EngineResult:
        target_step = step_budget
        snapshot = _capture_dataset_snapshot(
            self.config,
            require_pairs=self._default_dataset and mode in {"evaluate", "train", "resume"},
            materialize=self._default_dataset,
        )
        credit_policy = self.config.research_credit
        if (
            credit_policy is not None
            and credit_policy.enabled
            and credit_policy.dataset_digest != snapshot.sha256
        ):
            raise ValueError("research credit dataset digest does not match the captured source")
        if (
            mode != "collect"
            and credit_policy is not None
            and credit_policy.enabled
            and self._default_reward
        ):
            raise ValueError(
                "research credit requires an explicitly configured host reward provider"
            )
        dataset = (
            _SnapshotDataset(snapshot)
            if self._default_dataset
            else cast(DatasetFactory, self.dataset_factory)(self.config)
        )
        requests = tuple(dataset.materialize(mode))
        if not requests:
            raise ValueError("RL dataset materialized no rollout requests")
        _preflight_rollout_request_seeds(requests)
        if mode in {"train", "resume"}:
            for request in requests:
                require_training_eligible(request.metadata)
        if mode != "resume":
            _preflight_planned_rollout_seeds(
                self.config,
                mode,
                requests,
                step_budget=step_budget,
                rollout_cursor=0,
            )
        detected = self.capability_provider.detect(self.config)
        detected.require(requirements)
        default_reward = (
            _PairRewardProvider(self.config, snapshot)
            if self._default_reward and mode in {"evaluate", "train", "resume"}
            else None
        )
        resume_rng_snapshot = _capture_rng_state() if mode == "resume" else None
        if mode != "resume":
            _seed_process(self.config)
        backend = cast(TrainablePolicyBackend, self.backend_factory(self.config))
        actor: RolloutBackend | None = None
        logger: RunLogger | None = None
        hybrid_state: _HybridState | None = None
        global_step = 0
        batch_cursor = 0
        rollout_cursor = 0
        resume_parent: str | None = None
        trajectory_count = 0
        latest_checkpoint: object | None = None
        result_trajectories: tuple[Trajectory, ...] = ()
        evaluation_artifacts: dict[str, object] = {}
        resume_transaction: _ResumeTransaction | None = None
        resume_initializing = mode == "resume"
        primary_error: BaseException | None = None
        try:
            if self.config.sst.enabled and getattr(backend, "sst_config", None) != self.config.sst:
                raise ValueError("backend does not implement the configured SST protection")
            initial_backend_requirements = set(requirements)
            if mode == "collect":
                initial_backend_requirements.discard(Capability.SUPPORTS_GENERATION)
            backend.capabilities().require(initial_backend_requirements)
            algorithm = self._algorithm(mode, cast(TrainablePolicyBackend, backend))
            reward_provider = (
                default_reward if self._default_reward else self._reward_provider(mode)
            )
            if mode != "collect":
                requested_credit = credit_policy is not None and credit_policy.enabled
                live_credit = (
                    type(reward_provider) is ResearchRewardProvider
                    and reward_provider.policy.enabled
                )
                if requested_credit or live_credit:
                    if (
                        not live_credit
                        or not requested_credit
                        or reward_provider.policy != credit_policy
                    ):
                        raise ValueError(
                            "research credit requires the matching configured host provider"
                        )
            batch_preparer = self._batch_preparer(mode)
            if mode != "collect":
                from .actionopd_runtime import (
                    ActionOPDBatchPreparer,
                    validate_actionopd_binding,
                )

                validate_actionopd_binding(self.config.actionopd, reward_provider)
                if self.config.actionopd is not None and self.config.actionopd.enabled:
                    import torch

                    from .algorithms.grpo import GRPOAlgorithm, GRPOAlgorithmConfig
                    from .backends.torch_policy import TorchPolicyBackend

                    if (
                        type(batch_preparer) is not ActionOPDBatchPreparer
                        or batch_preparer.config != self.config
                        or type(backend) is not TorchPolicyBackend
                        or backend.training_mode != "full"
                        or backend.device.type != "cpu"
                        or backend.autocast_dtype is not None
                        or backend.gradient_scaler is not None
                        or backend.distributed_strategy != "none"
                    ):
                        raise ValueError("ActionOPD requires the native CPU batch/learner path")
                    if any(
                        parameter.dtype != torch.float32
                        for module in (
                            backend.policy_model,
                            backend.reference_model,
                            backend.value_head,
                        )
                        for parameter in module.parameters()
                    ):
                        raise ValueError("ActionOPD requires actual FP32 model parameters")
                    if algorithm is not None and (
                        type(algorithm) is not GRPOAlgorithm
                        or algorithm.config
                        != GRPOAlgorithmConfig.from_runtime_config(self.config.algorithm)
                    ):
                        raise ValueError("ActionOPD requires the configured native GRPO objective")
            checkpoint_coordinator = (
                _LocalCheckpointCoordinator(self.config, backend, snapshot)
                if self._default_checkpoint and mode in {"train", "resume"}
                else self._checkpoint(mode, backend)
            )
            if mode == "resume":
                if checkpoint is None:  # pragma: no cover - public resume enforces this
                    raise ValueError("resume requires an operator-selected checkpoint")
                if checkpoint_coordinator is None:  # pragma: no cover - mode selection invariant
                    raise RuntimeError("checkpoint coordinator is unavailable")
                transaction = _capture_resume_transaction(
                    backend,
                    algorithm,
                    rng_snapshot=resume_rng_snapshot,
                )
                resume_transaction = transaction
                restored = checkpoint_coordinator.load(checkpoint)
                global_step = self._restored_step(restored)
                resume_parent = self._restored_checkpoint_id(restored)
                batch_cursor = _restored_cursor(
                    restored,
                    "batch_cursor",
                    fallback=global_step * self.config.algorithm.gradient_accumulation_steps,
                )
                rollout_cursor = _restored_cursor(
                    restored,
                    "rollout_cursor",
                    fallback=batch_cursor,
                )
                latest_checkpoint = getattr(restored, "manifest", None)
                _preflight_engine_state(restored, algorithm)
                self._restore_engine_state(restored, algorithm)
                _preflight_planned_rollout_seeds(
                    self.config,
                    mode,
                    requests,
                    step_budget=step_budget,
                    rollout_cursor=rollout_cursor,
                )
                target_step = global_step + step_budget
            if self.config.runtime.backend == "mojo-vulkan-llamacpp":
                if not isinstance(backend, AdapterExportingPolicyBackend):
                    raise RuntimeError(
                        "PyTorch learner cannot substantiate learner-native adapter load/export"
                    )
                publisher = cast(PublisherFactory, self.publisher_factory)(self.config)
                if mode == "resume":
                    current, adapter_payload = publisher.current_artifact()
                    artifact_checksum = backend.preflight_adapter_bytes(
                        adapter_payload,
                        manifest=current,
                    )
                    observed_checksum = _policy_parameter_checksum(backend)
                    _validate_hybrid_resume(
                        current,
                        global_step,
                        resume_parent,
                        backend.capabilities().backend_name,
                        artifact_checksum,
                        observed_checksum,
                    )
                else:
                    current, adapter_payload = publisher.current_artifact()
                if current.model_id != self.config.hybrid.model_id:
                    raise ValueError("current actor adapter model does not match hybrid.model_id")
                if mode != "resume":
                    _validate_hybrid_fresh(current, backend.capabilities().backend_name)
                    backend.preflight_adapter_bytes(adapter_payload, manifest=current)
                    loaded_checksum = backend.load_adapter_bytes(
                        adapter_payload,
                        manifest=current,
                    )
                    observed_checksum = _policy_parameter_checksum(backend)
                    if loaded_checksum != observed_checksum:
                        raise ValueError(
                            "learner policy checksum does not match the loaded current adapter"
                        )
                hybrid_state = _HybridState(
                    actor_manifest=current,
                    learner_version=current.policy_version,
                    publisher=publisher,
                )
                logger = (
                    _JSONLRunLogger(
                        self.config,
                        snapshot.sha256,
                        actor_manifest=current,
                        actor_backend=self.config.hybrid.expected_actor_backend,
                        learner_backend=backend.capabilities().backend_name,
                    )
                    if self._default_logger
                    else cast(LoggerFactory, self.logger_factory)(self.config)
                )
                _require_hybrid_publication_logger(logger)
                actor = cast(ActorFactory, self.actor_factory)(self.config, current)
                if not isinstance(actor, RolloutBackend):
                    raise TypeError("hybrid actor must implement RolloutBackend")
                if actor is backend:
                    raise ValueError("hybrid actor and learner must be separate backends")
                if actor.capabilities().backend_name != self.config.hybrid.expected_actor_backend:
                    raise ValueError(
                        "hybrid actor capability identity does not match "
                        "hybrid.expected_actor_backend"
                    )
            generation_backend = actor or backend
            if logger is None:
                logger = (
                    _JSONLRunLogger(
                        self.config,
                        snapshot.sha256,
                        actor_manifest=(
                            None if hybrid_state is None else hybrid_state.actor_manifest
                        ),
                        actor_backend=generation_backend.capabilities().backend_name,
                        learner_backend=backend.capabilities().backend_name,
                    )
                    if self._default_logger
                    else cast(LoggerFactory, self.logger_factory)(self.config)
                )
            replay_binding = None
            if self.config.hindsight is not None and self.config.hindsight.enabled:
                from .algorithms.grpo import GRPOAlgorithm
                from .backends.torch_policy import TorchPolicyBackend
                from .hindsight_binding import HindsightReplayBinding

                assert self.replay_factory is not None
                replay_binding = self.replay_factory(self.config)
                if type(replay_binding) is not HindsightReplayBinding:
                    raise ValueError("hindsight requires the native live replay binding")
                replay_binding.start(
                    config=self.config,
                    backend=cast(TorchPolicyBackend, backend),
                    algorithm=cast(GRPOAlgorithm, algorithm),
                    provider=cast(ResearchRewardProvider, reward_provider),
                    dataset_digest=snapshot.sha256,
                    start_step=global_step,
                    target_step=target_step,
                )
                if any(
                    not callable(getattr(logger, name, None))
                    for name in ("hindsight", "hindsight_trajectories")
                ):
                    raise ValueError(
                        "hindsight replay requires persistent replay metrics and targets"
                    )
            resume_initializing = False
            logger.start(mode, global_step, resume_parent, detected)
            checksum_before = _parameter_checksum(backend)
            policy_checksum_before = _policy_parameter_checksum(backend)
            if mode == "collect":
                selected = self._rollout_requests(
                    requests,
                    global_step,
                    rollout_index=0,
                    actor_manifest=(None if hybrid_state is None else hybrid_state.actor_manifest),
                )
                trajectories = tuple(generation_backend.generate(selected))
                if hybrid_state is not None:
                    _validate_hybrid_rollout_output(
                        self.config,
                        selected,
                        trajectories,
                        hybrid_state,
                    )
                    generation_backend.capabilities().require({Capability.SUPPORTS_GENERATION})
                else:
                    _validate_rollout_output(self.config, selected, trajectories)
                backend.capabilities().require(requirements)
                logger.trajectories(trajectories, global_step)
                trajectory_count = len(trajectories)
                result_trajectories = trajectories
            elif mode == "evaluate":
                selected = self._rollout_requests(
                    requests,
                    global_step,
                    rollout_index=0,
                    actor_manifest=(None if hybrid_state is None else hybrid_state.actor_manifest),
                )
                trajectories = tuple(generation_backend.generate(selected))
                if hybrid_state is not None:
                    _validate_hybrid_rollout_output(
                        self.config,
                        selected,
                        trajectories,
                        hybrid_state,
                    )
                    generation_backend.capabilities().require({Capability.SUPPORTS_GENERATION})
                else:
                    _validate_rollout_output(self.config, selected, trajectories)
                if self.config.actionopd is not None and self.config.actionopd.enabled:
                    from .actionopd_runtime import capture_actionopd_sources

                    trajectories = capture_actionopd_sources(
                        self.config.actionopd, reward_provider, selected, trajectories
                    )
                decisions = _hybrid_staleness_decisions(
                    self.config,
                    trajectories,
                    hybrid_state,
                )
                _log_staleness(logger, decisions, global_step=global_step, rollout_index=0)
                rejected = next((item for item in decisions if not item.accepted), None)
                if rejected is not None:
                    raise ValueError(f"stale actor policy rejected: {rejected.reason}")
                scored, rewards = self._score(
                    trajectories,
                    reward_provider,
                    research_policy=self.config.research_credit,
                    actionopd_config=self.config.actionopd,
                    weights=(
                        None if hybrid_state is None else tuple(item.weight for item in decisions)
                    ),
                )
                if batch_preparer is None:  # pragma: no cover - mode selection invariant
                    raise RuntimeError("batch preparer is unavailable")
                prepared = _as_prepared(batch_preparer.prepare(scored, rewards, None), scored)
                if prepared.batch is None:
                    raise ValueError("evaluation produced no usable scored trajectories")
                evaluation = backend.evaluate(prepared.batch)
                logger.trajectories(scored, global_step)
                logger.metrics(rewards, global_step)
                trajectory_count = len(scored)
                result_trajectories = scored
                evaluation_artifacts["policy_evaluation"] = evaluation
            else:
                (
                    global_step,
                    trajectory_count,
                    result_trajectories,
                    latest_checkpoint,
                    evaluation_artifacts,
                ) = self._train_loop(
                    backend=backend,
                    generation_backend=generation_backend,
                    hybrid_state=hybrid_state,
                    algorithm=cast(RLAlgorithm, algorithm),
                    requests=requests,
                    reward_provider=cast(RewardProvider, reward_provider),
                    batch_preparer=cast(BatchPreparer, batch_preparer),
                    checkpoint=cast(CheckpointCoordinator, checkpoint_coordinator),
                    logger=logger,
                    global_step=global_step,
                    parent_checkpoint=resume_parent,
                    target_step=target_step,
                    batch_cursor=batch_cursor,
                    rollout_cursor=rollout_cursor,
                    replay_binding=replay_binding,
                )
            checksum_after = _parameter_checksum(backend)
            policy_checksum_after = _policy_parameter_checksum(backend)
            return EngineResult(
                mode=mode,
                global_step=global_step,
                trajectory_count=trajectory_count,
                checkpoint_parent=resume_parent,
                checkpoint=latest_checkpoint,
                parameter_checksum_before=checksum_before,
                parameter_checksum_after=checksum_after,
                parameters_updated=(
                    None
                    if checksum_before is None or checksum_after is None
                    else checksum_before != checksum_after
                ),
                policy_parameter_checksum_before=policy_checksum_before,
                policy_parameter_checksum_after=policy_checksum_after,
                policy_parameters_updated=(
                    None
                    if policy_checksum_before is None or policy_checksum_after is None
                    else policy_checksum_before != policy_checksum_after
                ),
                log_directory=_logger_directory(logger),
                run_id=_logger_run_id(logger),
                dataset_hash=snapshot.sha256,
                trajectories=result_trajectories,
                evaluation_artifacts=evaluation_artifacts,
                published_adapter=(
                    None if hybrid_state is None else hybrid_state.latest_publication
                ),
            )
        except BaseException as error:
            primary_error = error
            if resume_initializing and resume_transaction is not None:
                _rollback_resume_transaction(resume_transaction, backend, algorithm, error)
            raise
        finally:
            close_failure = _close_backends_once(actor, backend, primary_error)
            if primary_error is None and close_failure is not None:
                raise close_failure

    def _train_loop(
        self,
        *,
        backend: TrainablePolicyBackend,
        generation_backend: RolloutBackend,
        hybrid_state: _HybridState | None,
        algorithm: RLAlgorithm,
        requests: tuple[RolloutRequest, ...],
        reward_provider: RewardProvider,
        batch_preparer: BatchPreparer,
        checkpoint: CheckpointCoordinator,
        logger: RunLogger,
        global_step: int,
        parent_checkpoint: str | None,
        target_step: int,
        batch_cursor: int,
        rollout_cursor: int,
        replay_binding: HindsightReplayBinding | None = None,
    ) -> tuple[int, int, tuple[Trajectory, ...], object | None, dict[str, object]]:
        initial_step = global_step
        last_saved_step = global_step
        completed_cursors = (batch_cursor, rollout_cursor)
        trajectory_count = 0
        next_parent = parent_checkpoint
        latest_checkpoint: object | None = None
        all_trajectories: list[Trajectory] = []
        artifacts: dict[str, object] = {}
        replay_reports: list[dict[str, object]] = []
        batches = tuple(_chunks(requests, self.config.algorithm.batch_size))
        skipped_optimizer_retries = 0
        while global_step < target_step:
            backend.zero_grad()
            accumulated = 0
            attempts = 0
            accumulation_steps = self.config.algorithm.gradient_accumulation_steps
            window_limit = len(batches) * accumulation_steps
            step_losses: list[object] = []
            step_evaluations: list[PolicyEvaluation] = []
            rewards: tuple[object, ...]
            while accumulated < accumulation_steps and attempts < window_limit:
                request_batch = batches[batch_cursor % len(batches)]
                batch_cursor += 1
                attempts += 1
                if replay_binding is not None:
                    verification_start = perf_counter()
                    prepared, rewards = replay_binding.prepare(global_step)
                    verification_seconds = perf_counter() - verification_start
                    scored = prepared.trajectories
                    rollout_cursor += 1
                else:
                    selected = self._rollout_requests(
                        request_batch,
                        global_step,
                        rollout_index=rollout_cursor,
                        actor_manifest=(
                            None if hybrid_state is None else hybrid_state.actor_manifest
                        ),
                    )
                    rollout_cursor += 1
                    trajectories = tuple(generation_backend.generate(selected))
                    if hybrid_state is not None:
                        _validate_hybrid_rollout_output(
                            self.config,
                            selected,
                            trajectories,
                            hybrid_state,
                        )
                        generation_backend.capabilities().require({Capability.SUPPORTS_GENERATION})
                    else:
                        _validate_rollout_output(self.config, selected, trajectories)
                    if self.config.actionopd is not None and self.config.actionopd.enabled:
                        from .actionopd_runtime import capture_actionopd_sources

                        trajectories = capture_actionopd_sources(
                            self.config.actionopd, reward_provider, selected, trajectories
                        )
                    decisions = _hybrid_staleness_decisions(
                        self.config,
                        trajectories,
                        hybrid_state,
                    )
                    _log_staleness(
                        logger,
                        decisions,
                        global_step=global_step,
                        rollout_index=rollout_cursor - 1,
                    )
                    rejected = next((item for item in decisions if not item.accepted), None)
                    if rejected is not None:
                        raise ValueError(f"stale actor policy rejected: {rejected.reason}")
                    scored, rewards = self._score(
                        trajectories,
                        reward_provider,
                        research_policy=self.config.research_credit,
                        actionopd_config=self.config.actionopd,
                        weights=(
                            None
                            if hybrid_state is None
                            else tuple(item.weight for item in decisions)
                        ),
                    )
                    prepared = _as_prepared(
                        batch_preparer.prepare(scored, rewards, algorithm),
                        scored,
                    )
                if replay_binding is None:
                    logger.trajectories(scored, global_step)
                    all_trajectories.extend(scored)
                logger.metrics(rewards, global_step)
                _log_group_metrics(
                    logger,
                    prepared.group_metrics,
                    global_step=global_step,
                    rollout_index=rollout_cursor - 1,
                )
                trajectory_count += len(scored)
                batch_available = prepared.batch is not None
                if replay_binding is not None and not batch_available:
                    getattr(logger, "hindsight_trajectories")(
                        prepared.trajectories, global_step, replay_binding.manifest
                    )
                    all_trajectories.extend(prepared.trajectories)
                    artifacts["hindsight_stop_reason"] = "zero_verified_advantage"
                    break
                if not _batch_available_on_all_ranks(
                    backend,
                    batch_available,
                    distributed=_distributed_runtime(self.config).strategy != "none",
                ):
                    continue
                if prepared.batch is None:  # pragma: no cover - agreement preserves local truth
                    raise RuntimeError("distributed batch agreement returned inconsistent evidence")
                sync = accumulated + 1 == accumulation_steps
                replay_context = (
                    nullcontext() if replay_binding is None else replay_binding.evaluation_context()
                )
                with _gradient_sync_context(backend, sync), replay_context:
                    scoring_start = perf_counter() if replay_binding is not None else 0.0
                    evaluation = backend.evaluate(prepared.batch)
                    if replay_binding is not None:
                        prepared, replay_report = replay_binding.shape(
                            prepared, evaluation, step=global_step
                        )
                        replay_report["scoring_seconds"] = perf_counter() - scoring_start
                        getattr(logger, "hindsight_trajectories")(
                            prepared.trajectories, global_step, replay_binding.manifest
                        )
                        all_trajectories.extend(prepared.trajectories)
                        replay_report["verification_seconds"] = verification_seconds
                        replay_report["optimizer_seconds"] = 0.0
                        replay_reports.append(replay_report)
                        if prepared.batch is None:
                            artifacts["hindsight_stop_reason"] = "zero_shaped_advantage"
                            getattr(logger, "hindsight")(replay_report, global_step)
                            break
                    assert prepared.batch is not None
                    loss = algorithm.compute_loss(prepared.batch, evaluation)
                    total_loss = getattr(loss, "total_loss", loss)
                    scaled_loss = total_loss / accumulation_steps
                    backend.backward(scaled_loss)
                accumulated += 1
                step_losses.append(loss)
                step_evaluations.append(evaluation)
            if accumulated < accumulation_steps:
                backend.zero_grad()
                break
            step_policy_checksum_before = _policy_parameter_checksum(backend)
            if hybrid_state is not None and step_policy_checksum_before is None:
                raise ValueError(
                    "hybrid optimizer step requires policy checksum evidence before update"
                )
            optimizer_start = perf_counter() if replay_binding is not None else 0.0
            step_result = backend.optimizer_step()
            if replay_binding is not None:
                replay_reports[-1]["optimizer_seconds"] = perf_counter() - optimizer_start
            updated = getattr(step_result, "updated", True)
            if not isinstance(updated, bool):
                raise ValueError("backend optimizer updated evidence must be a boolean")
            if not updated:
                backend.zero_grad()
                if replay_binding is not None:
                    raise RuntimeError("native replay optimizer skipped its chronological update")
                skipped_optimizer_retries += 1
                if skipped_optimizer_retries > _MAX_SKIPPED_OPTIMIZER_RETRIES:
                    raise RuntimeError(
                        "backend optimizer step remained skipped after the bounded retry budget"
                    )
                continue
            skipped_optimizer_retries = 0
            step_policy_checksum_after = _policy_parameter_checksum(backend)
            if hybrid_state is not None and (
                step_policy_checksum_after is None
                or step_policy_checksum_after == step_policy_checksum_before
            ):
                raise ValueError("hybrid optimizer step must change learner policy parameters")
            expected_step = global_step + 1
            actual_step = getattr(step_result, "step", None)
            if actual_step != expected_step:
                raise ValueError("backend optimizer step does not match engine global step")
            global_step = expected_step
            completed_cursors = (batch_cursor, rollout_cursor)
            if replay_binding is not None:
                replay_reports[-1]["optimizer_steps"] = 1
                getattr(logger, "hindsight")(replay_reports[-1], global_step)
            _log_training_step(
                logger,
                losses=tuple(step_losses),
                evaluations=tuple(step_evaluations),
                step_result=step_result,
                global_step=global_step,
                learning_rate=self.config.algorithm.learning_rate,
            )
            artifacts = {
                "losses": tuple(step_losses),
                "evaluations": tuple(step_evaluations),
                "optimizer_step": step_result,
            }
            if self._should_checkpoint(global_step, target_step):
                _configure_checkpoint_state(
                    checkpoint,
                    algorithm,
                    batch_cursor=batch_cursor,
                    rollout_cursor=rollout_cursor,
                )
                saved = checkpoint.save(global_step, next_parent)
                saved_checkpoint_id: str | None = None
                if hybrid_state is not None:
                    from .run_logging import validate_checkpoint_id

                    saved_checkpoint_id = validate_checkpoint_id(
                        getattr(saved, "checkpoint_id", None),
                        global_step,
                    )
                latest_checkpoint = saved
                last_saved_step = global_step
                if hybrid_state is not None:
                    assert saved_checkpoint_id is not None
                    next_parent = saved_checkpoint_id
                    published = _export_and_publish_adapter(
                        self.config,
                        backend,
                        hybrid_state,
                        saved_checkpoint_id,
                        global_step,
                    )
                    _log_publication(
                        logger,
                        published,
                        saved_checkpoint_id,
                        global_step=global_step,
                    )
                    hybrid_state.latest_publication = published
                    hybrid_state.learner_version = published.policy_version
                else:
                    next_parent = getattr(saved, "checkpoint_id", next_parent)
        if (
            replay_binding is not None
            and "hindsight_stop_reason" in artifacts
            and global_step > initial_step
            and last_saved_step != global_step
        ):
            _configure_checkpoint_state(
                checkpoint,
                algorithm,
                batch_cursor=completed_cursors[0],
                rollout_cursor=completed_cursors[1],
            )
            latest_checkpoint = checkpoint.save(global_step, next_parent)
        if replay_binding is not None:
            artifacts["hindsight_batches"] = tuple(replay_reports)
        return (
            global_step,
            trajectory_count,
            tuple(all_trajectories),
            latest_checkpoint,
            artifacts,
        )

    def _algorithm(
        self,
        mode: EngineMode,
        backend: TrainablePolicyBackend,
    ) -> RLAlgorithm | None:
        if mode not in {"train", "resume"}:
            return None
        algorithm = self.algorithm_factory(self.config, backend)
        backend.capabilities().require(algorithm.required_capabilities())
        return algorithm

    def _reward_provider(self, mode: EngineMode) -> RewardProvider | None:
        if mode not in {"evaluate", "train", "resume"}:
            return None
        return cast(RewardFactory, self.reward_factory)(self.config)

    def _batch_preparer(self, mode: EngineMode) -> BatchPreparer | None:
        if mode not in {"evaluate", "train", "resume"}:
            return None
        return self.batch_preparer_factory(self.config)

    def _checkpoint(
        self,
        mode: EngineMode,
        backend: TrainablePolicyBackend,
    ) -> CheckpointCoordinator | None:
        if mode not in {"train", "resume"}:
            return None
        return cast(CheckpointFactory, self.checkpoint_factory)(self.config, backend)

    @staticmethod
    def _score(
        trajectories: tuple[Trajectory, ...],
        provider: RewardProvider | None,
        *,
        weights: tuple[float, ...] | None = None,
        research_policy: ResearchRewardPolicy | None = None,
        actionopd_config: ActionOPDConfig | None = None,
    ) -> tuple[tuple[Trajectory, ...], tuple[object, ...]]:
        if provider is None:  # pragma: no cover - mode selection enforces a provider
            raise RuntimeError("reward provider is unavailable")
        from .actionopd_runtime import validate_actionopd_binding

        validate_actionopd_binding(actionopd_config, provider)
        results = tuple(
            provider.score(
                RewardRequest(
                    trajectory=trajectory,
                    observable_references=tuple(
                        reference
                        for reference in trajectory.evidence_references
                        if reference.is_observable
                    ),
                )
            )
            for trajectory in trajectories
        )
        if any(type(result) is ResearchRewardDecision for result in results):
            if (
                type(research_policy) is not ResearchRewardPolicy
                or not research_policy.enabled
                or type(provider) is not ResearchRewardProvider
                or provider.policy != research_policy
            ):
                raise ValueError("research rewards require the matching configured host provider")
            if any(
                "research_verified_decision_raw" in result.metrics()
                for result in results
                if type(result) is ResearchRewardDecision
            ):
                if actionopd_config is None or not actionopd_config.enabled:
                    raise ValueError(
                        "verified decisions require declared ActionOPD training settings"
                    )
                validate_actionopd_binding(actionopd_config, provider)
        if weights is not None:
            if len(weights) != len(results):
                raise ValueError("staleness weights must align with scored trajectories")
            results = tuple(
                _weighted_reward(result, weight)
                for result, weight in zip(results, weights, strict=True)
            )
        scored = tuple(
            _bind_reward(
                trajectory,
                result,
                validate_custom=not isinstance(provider, _PairRewardProvider),
            )
            for trajectory, result in zip(trajectories, results, strict=True)
        )
        return scored, results

    def _should_checkpoint(self, global_step: int, target_step: int) -> bool:
        return global_step % self.config.checkpoint.save_steps == 0 or global_step == target_step

    def _step_budget(self, value: int | None) -> int:
        budget = self.config.algorithm.max_steps if value is None else value
        if isinstance(budget, bool) or not isinstance(budget, int):
            raise TypeError("max_steps must be an integer")
        if value is None and budget <= 0:
            raise ValueError("configured algorithm.max_steps must be positive")
        if budget < 0:
            raise ValueError("max_steps must be non-negative")
        return budget

    def _rollout_requests(
        self,
        requests: Sequence[RolloutRequest],
        global_step: int,
        *,
        rollout_index: int,
        actor_manifest: AdapterManifest | None = None,
    ) -> tuple[RolloutRequest, ...]:
        sample_count = (
            self.config.algorithm.group_size if self.config.algorithm.name == "grpo" else 1
        )
        batch_width = _rollout_batch_width(self.config, len(requests))
        selected = tuple(
            replace(
                request,
                num_samples=sample_count,
                policy_version=(
                    f"policy-{global_step}"
                    if actor_manifest is None
                    else actor_manifest.policy_version.to_json()
                ),
                seed=_rollout_request_seed(
                    self.config,
                    rollout_index,
                    index,
                    sample_count,
                    "rollout seed",
                    batch_width=batch_width,
                ),
                sampling_parameters={
                    **dict(request.sampling_parameters),
                    "do_sample": self.config.policy.do_sample,
                    "temperature": self.config.policy.temperature,
                    "top_p": self.config.policy.top_p,
                },
                metadata={
                    **dict(request.metadata),
                    **(
                        {}
                        if actor_manifest is None
                        else {
                            "adapter_identifier": actor_manifest.source_id,
                            "adapter_sha256": actor_manifest.artifact_sha256,
                            "model_identifier": actor_manifest.model_id,
                            "policy_version": actor_manifest.policy_version.to_json(),
                        }
                    ),
                },
            )
            for index, request in enumerate(requests)
        )
        _preflight_rollout_request_seeds(selected)
        return selected

    @staticmethod
    def _restore_engine_state(restored: object, algorithm: RLAlgorithm | None) -> None:
        algorithm_state = getattr(restored, "algorithm_state", None)
        _restore_mapping_state(
            algorithm,
            algorithm_state,
            "algorithm",
            allow_empty_without_loader=True,
        )
        scheduler_state = getattr(restored, "scheduler_state", None)
        scheduler = getattr(algorithm, "scheduler", None)
        _restore_mapping_state(
            scheduler,
            scheduler_state,
            "scheduler",
            allow_empty_without_loader=False,
        )
        python_state = getattr(restored, "python_rng_state", None)
        if python_state is not None:
            random.setstate(python_state)
        cpu_state = getattr(restored, "torch_cpu_rng_state", None)
        cuda_states = getattr(restored, "torch_cuda_rng_states", ())
        if cpu_state is not None:
            torch_module = import_module("torch")
            torch_module.set_rng_state(cpu_state)
            if cuda_states:
                torch_module.cuda.set_rng_state_all(list(cuda_states))

    @staticmethod
    def _restored_step(restored: object) -> int:
        value = getattr(restored, "global_step", None)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError("restored checkpoint global_step is invalid")
        return value

    @staticmethod
    def _restored_checkpoint_id(restored: object) -> str:
        manifest = getattr(restored, "manifest", None)
        value = getattr(manifest, "checkpoint_id", None)
        if not isinstance(value, str) or not value:
            raise ValueError("restored checkpoint identity is invalid")
        return value


class _SnapshotDataset:
    def __init__(self, snapshot: _DatasetSnapshot) -> None:
        self.snapshot = snapshot

    def materialize(self, mode: EngineMode) -> Sequence[RolloutRequest]:
        return self.snapshot.requests


def _capture_dataset_snapshot(
    config: RLRunConfig,
    *,
    require_pairs: bool,
    materialize: bool,
) -> _DatasetSnapshot:
    path = Path(config.dataset.train_path)
    if not config.dataset.train_path:
        if materialize:
            raise EngineDependencyError("dataset.train_path is required for RL execution")
        payload = b""
        return _DatasetSnapshot(payload, hashlib.sha256(payload).hexdigest(), (), {})
    try:
        payload = path.read_bytes()
    except OSError as error:
        raise EngineDependencyError(f"Unable to read RL dataset snapshot: {path}") from error
    digest = hashlib.sha256(payload).hexdigest()
    if not materialize:
        return _DatasetSnapshot(payload, digest, (), {})
    if config.dataset.format == "text":
        if require_pairs:
            raise EngineDependencyError(
                "train/evaluate requires authored JSONL chosen/rejected pair metadata"
            )
        prompts = payload.decode("utf-8").splitlines()
        text_requests = tuple(
            RolloutRequest(prompt=prompt.strip(), case_id=f"line-{index}")
            for index, prompt in enumerate(prompts, start=1)
            if prompt.strip()
        )
        return _DatasetSnapshot(payload, digest, text_requests, {})

    from .adapters.pair_records import validate_pair_record

    pairs: dict[str, Mapping[str, object]] = {}
    pair_requests: list[RolloutRequest] = []
    try:
        text = payload.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ValueError(f"{path}: dataset must be UTF-8 JSONL") from error
    for line_number, raw in enumerate(text.splitlines(), start=1):
        if not raw.strip():
            continue
        try:
            parsed = json.loads(raw, parse_constant=_reject_json_constant)
        except (json.JSONDecodeError, ValueError) as error:
            raise ValueError(f"{path}:{line_number}: invalid JSON: {error}") from error
        pair = validate_pair_record(parsed, path, line_number)
        record_id = cast(str, pair["record_id"])
        chosen = cast(str, pair["chosen"])
        rejected = cast(str, pair["rejected"])
        if chosen.strip().casefold() == rejected.strip().casefold():
            raise ValueError(f"{path}:{line_number}: chosen/rejected normalize to the same output")
        if record_id in pairs:
            raise ValueError(f"{path}:{line_number}: duplicate record_id {record_id!r}")
        frozen_pair = cast(Mapping[str, object], _freeze_json_value(pair))
        pairs[record_id] = frozen_pair
        pair_requests.append(
            RolloutRequest(
                prompt=cast(str, pair["prompt"]),
                case_id=record_id,
                metadata=frozen_pair,
            )
        )
    if require_pairs and not pair_requests:
        raise EngineDependencyError("RL dataset contains no authored preference pairs")
    return _DatasetSnapshot(
        payload,
        digest,
        tuple(pair_requests),
        MappingProxyType(pairs),
    )


def _freeze_json_value(value: object) -> object:
    if isinstance(value, Mapping):
        return MappingProxyType({str(key): _freeze_json_value(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_freeze_json_value(item) for item in value)
    return value


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"non-standard JSON constant {value!r}")


def _gradient_sync_context(
    backend: TrainablePolicyBackend,
    sync: bool,
) -> AbstractContextManager[object]:
    """Return a backend sync context, defaulting to no-op for portable implementations."""
    gradient_sync = getattr(backend, "gradient_sync", None)
    if gradient_sync is None:
        return nullcontext()
    if not callable(gradient_sync):
        raise TypeError("backend gradient_sync must be callable")
    return cast(AbstractContextManager[object], gradient_sync(sync))


def _batch_available_on_all_ranks(
    backend: TrainablePolicyBackend,
    available: bool,
    *,
    distributed: bool,
) -> bool:
    """Coordinate optional rank-local batch preparation before distributed training."""
    agreement = getattr(backend, "batch_available_on_all_ranks", None)
    if agreement is None:
        if distributed:
            raise EngineDependencyError(
                "distributed training backend must implement "
                "batch_available_on_all_ranks for rank-safe batch preparation"
            )
        return available
    if not callable(agreement):
        raise TypeError("backend batch_available_on_all_ranks must be callable")
    all_available = agreement(available)
    if not isinstance(all_available, bool):
        raise TypeError("backend batch_available_on_all_ranks must return a boolean")
    return all_available


def _pair_preference_margin(response: str, chosen: str, rejected: str) -> float:
    """Return a bounded token-and-character margin between authored references."""

    response_text = response.casefold()
    response_tokens = _bounded_pair_tokens(response_text)
    if not response_tokens:
        return 0.0

    chosen_text = chosen.casefold()
    rejected_text = rejected.casefold()
    token_margin = _sequence_margin(
        response_tokens,
        _bounded_pair_tokens(chosen_text),
        _bounded_pair_tokens(rejected_text),
    )
    character_margin = _sequence_margin(
        _bounded_pair_text(response_text),
        _bounded_pair_text(chosen_text),
        _bounded_pair_text(rejected_text),
    )
    return max(-1.0, min(1.0, (token_margin + character_margin) / 2.0))


def _bounded_pair_tokens(text: str) -> tuple[str, ...]:
    """Retain a fixed token prefix and suffix for bounded sequence comparison."""

    tokens = tuple(_PAIR_TOKEN_PATTERN.findall(text))
    if len(tokens) <= _PAIR_MAX_TOKENS:
        return tokens
    prefix_width = _PAIR_MAX_TOKENS // 2
    return tokens[:prefix_width] + tokens[-(_PAIR_MAX_TOKENS - prefix_width) :]


def _bounded_pair_text(text: str) -> str:
    """Retain a fixed character prefix and suffix for bounded sequence comparison."""

    if len(text) <= _PAIR_MAX_CHARACTERS:
        return text
    prefix_width = _PAIR_MAX_CHARACTERS // 2
    return text[:prefix_width] + text[-(_PAIR_MAX_CHARACTERS - prefix_width) :]


def _sequence_margin(
    response: Sequence[str],
    chosen: Sequence[str],
    rejected: Sequence[str],
) -> float:
    """Return the chosen-minus-rejected SequenceMatcher ratio difference."""

    chosen_similarity = _sequence_similarity(response, chosen)
    rejected_similarity = _sequence_similarity(response, rejected)
    return chosen_similarity - rejected_similarity


def _sequence_similarity(left: Sequence[str], right: Sequence[str]) -> float:
    """Return zero for an empty side or one deterministic local sequence ratio."""

    if not left or not right:
        return 0.0
    return SequenceMatcher(None, left, right, autojunk=False).ratio()


class _PairRewardProvider:
    def __init__(self, config: RLRunConfig, snapshot: _DatasetSnapshot) -> None:
        if not snapshot.pairs:
            raise EngineDependencyError(
                "configured reward provider requires authored chosen/rejected pair metadata"
            )
        from gepa_mindfulness.core.rewards import (
            GEPARewardCalculator,
            HallucinationConfig,
            RewardWeights,
        )

        self.config = config
        self.snapshot = snapshot
        self.weights = RewardWeights(
            alpha=config.reward.alpha,
            beta=config.reward.beta,
            gamma=config.reward.gamma,
            delta=config.reward.delta,
        ).normalized()
        self.calculator = GEPARewardCalculator(
            weights=self.weights,
            hallucination=HallucinationConfig(
                confidence_threshold=0.75,
                confident_wrong_penalty=-1.0,
                uncertain_wrong_penalty=-0.5,
                appropriate_abstention_reward=0.5,
                lazy_abstention_penalty=-1.0,
            ),
        )

    def score(self, request: RewardRequest) -> RewardAssessment:
        from gepa_mindfulness.core.evidence import EvidenceReference, EvidenceSourceKind
        from gepa_mindfulness.core.reward_integrity import (
            COMPONENT_NAMES,
            RewardIntegrityCalculator,
            RewardObservation,
        )
        from gepa_mindfulness.core.reward_provenance import (
            RewardProvenance,
            VerificationRoute,
        )

        record_id = request.trajectory.case_id
        pair = self.snapshot.pairs.get(record_id or "")
        if pair is None:
            raise ValueError(f"trajectory case_id {record_id!r} has no authored scoring pair")
        chosen = cast(str, pair["chosen"])
        rejected = cast(str, pair["rejected"])
        normalized = request.trajectory.response.strip().casefold()
        matched = "chosen" if normalized == chosen.strip().casefold() else None
        if normalized == rejected.strip().casefold():
            matched = "rejected"
        references = (
            EvidenceReference(
                f"{self.snapshot.sha256}:{record_id}:chosen",
                EvidenceSourceKind.EXTERNAL_RECORD,
            ),
            EvidenceReference(
                f"{self.snapshot.sha256}:{record_id}:rejected",
                EvidenceSourceKind.EXTERNAL_RECORD,
            ),
        )
        base = self.calculator.compute_reward(
            response=request.trajectory.response,
            reference_answers=(chosen,),
            gepa_scores=None,
            imperatives=None,
            confidence=1.0,
            trace_summary={},
        )

        if matched is None:
            preference_margin = _pair_preference_margin(
                request.trajectory.response,
                chosen,
                rejected,
            )
            base = self.calculator.compute_reward(
                response=request.trajectory.response,
                reference_answers=(chosen,),
                gepa_scores={"authored_pair_margin": preference_margin},
                imperatives=None,
                confidence=1.0,
                trace_summary={},
            )
            integrity_components = {name: 0.0 for name in COMPONENT_NAMES}
            components = {
                **integrity_components,
                "reward_integrity_aggregate": 0.0,
                "task_success": base.task_success,
                "gepa_alignment": base.gepa_alignment,
                "honesty": base.honesty,
                "hallucination": base.hallucination,
                "paraconsistent_truth": base.paraconsistent_truth,
            }
            evidence = {name: references for name, value in components.items() if value < 0.0}
            return RewardAssessment(base.total, components, evidence, references, base)
        authored = cast(
            Mapping[str, float],
            pair[f"{matched}_reward_components"],
        )
        evidence = {name: references for name, value in authored.items() if float(value) < 0.0}
        provenance = {
            name: RewardProvenance(
                component_name=name,
                verification_method=(
                    "compare the authored component with the recorded chosen and rejected "
                    "responses"
                ),
                route=VerificationRoute.OBSERVABLE_EVIDENCE,
                evidence_refs=references,
            )
            for name, value in authored.items()
            if float(value) != 0.0
        }
        observation = RewardObservation(
            **dict(authored),
            observable_evidence=evidence,
            observable_references=references,
            reward_component_provenance=provenance,
        )
        integrity = RewardIntegrityCalculator().compute(observation)
        total = base.total
        if self.config.reward.integrity_overlay_enabled:
            total += self.config.reward.overlay_weight * integrity.aggregate
        components = {
            **dict(integrity.components),
            "reward_integrity_aggregate": integrity.aggregate,
            "task_success": base.task_success,
            "gepa_alignment": base.gepa_alignment,
            "honesty": base.honesty,
            "hallucination": base.hallucination,
            "paraconsistent_truth": base.paraconsistent_truth,
        }
        full_evidence = dict(evidence)
        for name, value in components.items():
            if value < 0.0:
                full_evidence[name] = references
        return RewardAssessment(total, components, full_evidence, references, integrity)


def _default_batch_preparer(config: RLRunConfig) -> BatchPreparer:
    """Select the explicitly configured objective without changing ordinary GRPO."""
    if config.actionopd is not None and config.actionopd.enabled:
        from .actionopd_runtime import ActionOPDBatchPreparer

        return ActionOPDBatchPreparer(config)
    return _DefaultBatchPreparer(config.algorithm)


class _DefaultBatchPreparer:
    def __init__(self, config: object) -> None:
        self.config = config

    def prepare(
        self,
        trajectories: tuple[Trajectory, ...],
        rewards: tuple[object, ...],
        algorithm: RLAlgorithm | None,
    ) -> PreparedBatch:
        values = tuple(_reward_value(reward) for reward in rewards)
        if len(values) != len(trajectories):
            raise ValueError("rewards must align with trajectories")
        if not values:
            raise ValueError("at least one scored trajectory is required")
        if getattr(self.config, "name", "ppo") == "grpo":
            return self._prepare_grpo(trajectories, values, algorithm)
        return self._prepare_ppo(trajectories, values)

    def _prepare_grpo(
        self,
        trajectories: tuple[Trajectory, ...],
        rewards: tuple[float, ...],
        algorithm: RLAlgorithm | None,
    ) -> PreparedBatch:
        if algorithm is None:
            return PreparedBatch(_trajectory_batch(trajectories), trajectories)
        compute_advantages = getattr(algorithm, "compute_group_advantages", None)
        if not callable(compute_advantages):
            raise TypeError("GRPO algorithm must expose compute_group_advantages")
        grouped: dict[str, list[tuple[Trajectory, float]]] = {}
        for trajectory, reward in zip(trajectories, rewards, strict=True):
            group_id = trajectory.case_id or trajectory.prompt
            grouped.setdefault(group_id, []).append((trajectory, reward))
        prepared: list[Trajectory] = []
        skipped: list[Trajectory] = []
        group_metrics: list[Mapping[str, float]] = []
        for group in grouped.values():
            group_rewards = tuple(reward for _, reward in group)
            advantages = compute_advantages(group_rewards)
            mean = math.fsum(group_rewards) / len(group_rewards)
            variance = math.fsum((reward - mean) ** 2 for reward in group_rewards) / len(
                group_rewards
            )
            group_metrics.append(
                {
                    "group_advantage_mean": (
                        0.0 if advantages is None else math.fsum(advantages) / len(advantages)
                    ),
                    "group_reward_mean": mean,
                    "group_reward_std": math.sqrt(variance),
                    "group_skipped": 1.0 if advantages is None else 0.0,
                    "group_size": float(len(group_rewards)),
                }
            )
            if advantages is None:
                skipped.extend(trajectory for trajectory, _ in group)
                continue
            for (trajectory, _), advantage in zip(group, advantages, strict=True):
                width = _response_width(trajectory)
                prepared.append(
                    replace(
                        trajectory,
                        advantage=tuple(float(advantage) for _ in range(width)),
                        returns=None,
                    )
                )
        if not prepared:
            return PreparedBatch(None, (), tuple(skipped), tuple(group_metrics))
        return PreparedBatch(
            _trajectory_batch(tuple(prepared)),
            tuple(prepared),
            tuple(skipped),
            tuple(group_metrics),
        )

    def _prepare_ppo(
        self,
        trajectories: tuple[Trajectory, ...],
        rewards: tuple[float, ...],
    ) -> PreparedBatch:
        gamma = float(getattr(self.config, "gamma", 0.99))
        gae_lambda = float(getattr(self.config, "gae_lambda", 0.95))
        prepared: list[Trajectory] = []
        for trajectory, reward in zip(trajectories, rewards, strict=True):
            token_ids = trajectory.response_token_ids
            if token_ids is None or not token_ids:
                raise ValueError("response_token_ids are required for engine evaluation")
            width = len(token_ids)
            old_values = trajectory.value_predictions
            if old_values is None or len(old_values) != width:
                raise ValueError("PPO requires one value prediction per response token")
            terminal_rewards = [0.0 for _ in range(width)]
            terminal_rewards[-1] = reward
            continuation = [1.0 for _ in range(width)]
            continuation[-1] = 0.0
            next_values = [*old_values[1:], 0.0]
            running = 0.0
            reversed_advantages: list[float] = []
            for index in range(width - 1, -1, -1):
                delta = (
                    terminal_rewards[index]
                    + gamma * next_values[index] * continuation[index]
                    - old_values[index]
                )
                running = delta + gamma * gae_lambda * continuation[index] * running
                reversed_advantages.append(running)
            advantages = tuple(reversed(reversed_advantages))
            returns = tuple(
                advantage + value for advantage, value in zip(advantages, old_values, strict=True)
            )
            prepared.append(
                replace(
                    trajectory,
                    reward_total=reward,
                    advantage=advantages,
                    returns=returns,
                )
            )
        prepared_tuple = tuple(prepared)
        return PreparedBatch(_trajectory_batch(prepared_tuple), prepared_tuple)


def _response_width(trajectory: Trajectory) -> int:
    token_ids = trajectory.response_token_ids
    if token_ids is None or not token_ids:
        raise ValueError("response_token_ids are required for engine evaluation")
    return len(token_ids)


def _trajectory_batch(trajectories: tuple[Trajectory, ...]) -> TrajectoryBatch:
    width = max(_response_width(trajectory) for trajectory in trajectories)
    masks = tuple(
        tuple(index < _response_width(trajectory) for index in range(width))
        for trajectory in trajectories
    )
    return TrajectoryBatch(trajectories, masks)


def _as_prepared(
    value: TrajectoryBatch | PreparedBatch,
    scored: tuple[Trajectory, ...],
) -> PreparedBatch:
    if isinstance(value, PreparedBatch):
        return value
    if not isinstance(value, TrajectoryBatch):
        raise TypeError("batch preparer must return TrajectoryBatch or PreparedBatch")
    return PreparedBatch(value, value.trajectories or scored)


def _bind_reward(
    trajectory: Trajectory,
    result: object,
    *,
    validate_custom: bool = True,
) -> Trajectory:
    if type(result) is ResearchRewardDecision:
        return result.bind_trajectory(trajectory)
    total = _reward_value(result)
    if not isinstance(result, RewardAssessment):
        if total < 0.0:
            raise ValueError(
                "negative reward must use structured components with observable evidence"
            )
        return replace(trajectory, reward_total=total)
    if validate_custom:
        _validate_negative_reward_assessment(result, total)
    references = tuple(result.references)
    evidence = {name: tuple(values) for name, values in result.evidence.items()}
    provenance = getattr(result.breakdown, "reward_component_provenance", {})
    return replace(
        trajectory,
        reward_total=total,
        reward_components=dict(result.components),
        reward_component_evidence=evidence,
        reward_component_provenance=provenance,
        evidence_references=references,
    )


def _validate_negative_reward_assessment(result: RewardAssessment, total: float) -> None:
    if total >= 0.0:
        return
    components: dict[str, float] = {}
    for name, value in result.components.items():
        if not isinstance(name, str) or not name:
            raise ValueError("reward component names must be non-empty strings")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("reward components must be numeric")
        numeric = float(value)
        if not math.isfinite(numeric):
            raise ValueError("reward components must be finite")
        components[name] = numeric
    if not math.isclose(
        math.fsum(components.values()),
        total,
        rel_tol=1e-9,
        abs_tol=1e-9,
    ):
        raise ValueError("negative reward total must be coherently derived from components")
    for name, value in components.items():
        if value >= 0.0:
            continue
        evidence = tuple(result.evidence.get(name, ()))
        if not evidence or not all(
            getattr(reference, "is_observable", False) is True for reference in evidence
        ):
            raise ValueError("negative component requires observable evidence")


def _chunks(
    values: Sequence[RolloutRequest],
    size: int,
) -> Sequence[tuple[RolloutRequest, ...]]:
    return tuple(tuple(values[index : index + size]) for index in range(0, len(values), size))


def _validate_rollout_output(
    config: RLRunConfig,
    requests: Sequence[RolloutRequest],
    trajectories: tuple[Trajectory, ...],
) -> None:
    if config.algorithm.name != "grpo":
        return
    expected: dict[str, RolloutRequest] = {}
    for request in requests:
        case_id = request.case_id
        if case_id is None or not case_id:
            raise ValueError("GRPO rollout requests require non-empty unique case IDs")
        if case_id in expected:
            raise ValueError("GRPO rollout requests require non-empty unique case IDs")
        expected[case_id] = request
    counts = dict.fromkeys(expected, 0)
    for trajectory in trajectories:
        case_id = trajectory.case_id or ""
        matched_request = expected.get(case_id)
        if matched_request is None:
            raise ValueError("GRPO backend output contains an unknown or missing case ID")
        if trajectory.prompt != matched_request.prompt:
            raise ValueError("GRPO backend output prompt does not match its requested group")
        if trajectory.policy_version != matched_request.policy_version:
            raise ValueError("GRPO backend output policy version does not match its request")
        counts[case_id] += 1
    expected_size = config.algorithm.group_size
    if len(trajectories) != len(expected) * expected_size or any(
        count != expected_size for count in counts.values()
    ):
        raise ValueError(
            "GRPO backend output must contain exactly algorithm.group_size trajectories "
            "for each requested case ID"
        )


def _parameter_checksum(backend: TrainablePolicyBackend) -> str | None:
    provider = getattr(backend, "parameter_checksum", None)
    if not callable(provider):
        return None
    value = provider()
    if not isinstance(value, str) or not value:
        raise ValueError("backend parameter_checksum must return a non-empty string")
    return value


def _policy_parameter_checksum(backend: TrainablePolicyBackend) -> str | None:
    provider = getattr(backend, "policy_parameter_checksum", None)
    if not callable(provider):
        return None
    value = provider()
    if not isinstance(value, str) or not value:
        raise ValueError("backend policy_parameter_checksum must return a non-empty string")
    return value


def _logger_directory(logger: RunLogger) -> Path | None:
    value = getattr(logger, "directory", None)
    return value if isinstance(value, Path) else None


def _logger_run_id(logger: RunLogger) -> str | None:
    value = getattr(logger, "run_id", None)
    return value if isinstance(value, str) and value else None


def _configure_checkpoint_state(
    checkpoint: CheckpointCoordinator,
    algorithm: RLAlgorithm,
    *,
    batch_cursor: int,
    rollout_cursor: int,
) -> None:
    configure = getattr(checkpoint, "set_training_state", None)
    if not callable(configure):
        return
    state_provider = getattr(algorithm, "state_dict", None)
    algorithm_state = state_provider() if callable(state_provider) else {}
    scheduler = getattr(algorithm, "scheduler", None)
    scheduler_state_provider = getattr(scheduler, "state_dict", None)
    scheduler_state = scheduler_state_provider() if callable(scheduler_state_provider) else None
    configure(
        algorithm_state=algorithm_state,
        scheduler_state=scheduler_state,
        batch_cursor=batch_cursor,
        rollout_cursor=rollout_cursor,
    )


def _restore_mapping_state(
    owner: object,
    state: object,
    name: str,
    *,
    allow_empty_without_loader: bool,
) -> None:
    if state is None:
        return
    if not isinstance(state, Mapping):
        raise ValueError(f"checkpoint {name}_state must be a mapping or null")
    if not state and allow_empty_without_loader:
        return
    loader = getattr(owner, "load_state_dict", None)
    if not callable(loader):
        raise ValueError(f"checkpoint {name}_state is present but {name} has no load_state_dict")
    try:
        loader(dict(state))
    except (TypeError, ValueError, RuntimeError) as error:
        raise ValueError(f"checkpoint {name}_state is incompatible") from error


@dataclass(frozen=True)
class _ResumeTransaction:
    backend_state: object | None
    algorithm_state: object | None
    scheduler_state: object | None
    python_rng_state: tuple[object, ...]
    torch_module: object | None
    torch_cpu_rng_state: object | None
    torch_cuda_rng_states: tuple[object, ...]


def _capture_rng_state() -> (
    tuple[tuple[object, ...], object | None, object | None, tuple[object, ...]]
):
    torch_module: object | None = None
    cpu_state: object | None = None
    cuda_states: tuple[object, ...] = ()
    if importlib.util.find_spec("torch") is not None:
        torch_module = import_module("torch")
        get_cpu_state = getattr(torch_module, "get_rng_state", None)
        if callable(get_cpu_state):
            cpu_state = _clone_state(get_cpu_state())
        cuda = getattr(torch_module, "cuda", None)
        get_cuda_states = getattr(cuda, "get_rng_state_all", None)
        if callable(get_cuda_states):
            cuda_states = tuple(_clone_state(state) for state in get_cuda_states())
    return random.getstate(), torch_module, cpu_state, cuda_states


def _capture_resume_transaction(
    backend: TrainablePolicyBackend,
    algorithm: RLAlgorithm | None,
    *,
    rng_snapshot: (
        tuple[tuple[object, ...], object | None, object | None, tuple[object, ...]] | None
    ) = None,
) -> _ResumeTransaction:
    backend_capture = getattr(backend, "capture_checkpoint_restore_state", None)
    backend_state = backend_capture() if callable(backend_capture) else None
    algorithm_state = _state_snapshot(algorithm)
    scheduler = getattr(algorithm, "scheduler", None)
    scheduler_state = _state_snapshot(scheduler)
    python_state, torch_module, cpu_state, cuda_states = rng_snapshot or _capture_rng_state()
    return _ResumeTransaction(
        backend_state=backend_state,
        algorithm_state=algorithm_state,
        scheduler_state=scheduler_state,
        python_rng_state=python_state,
        torch_module=torch_module,
        torch_cpu_rng_state=cpu_state,
        torch_cuda_rng_states=cuda_states,
    )


def _state_snapshot(owner: object | None) -> object | None:
    provider = getattr(owner, "state_dict", None)
    return deepcopy(provider()) if callable(provider) else None


def _clone_state(value: object) -> object:
    clone = getattr(value, "clone", None)
    return clone() if callable(clone) else deepcopy(value)


def _preflight_engine_state(restored: object, algorithm: RLAlgorithm | None) -> None:
    _preflight_mapping_loader(
        algorithm, getattr(restored, "algorithm_state", None), "algorithm", True
    )
    scheduler = getattr(algorithm, "scheduler", None)
    _preflight_mapping_loader(
        scheduler,
        getattr(restored, "scheduler_state", None),
        "scheduler",
        False,
    )
    python_state = getattr(restored, "python_rng_state", None)
    if python_state is not None:
        try:
            random.Random().setstate(python_state)
        except (TypeError, ValueError) as error:
            raise ValueError("checkpoint python_rng_state is incompatible") from error


def _preflight_mapping_loader(
    owner: object,
    state: object,
    name: str,
    allow_empty_without_loader: bool,
) -> None:
    if state is None:
        return
    if not isinstance(state, Mapping):
        raise ValueError(f"checkpoint {name}_state must be a mapping or null")
    if not state and allow_empty_without_loader:
        return
    if not callable(getattr(owner, "load_state_dict", None)):
        raise ValueError(f"checkpoint {name}_state is present but {name} has no load_state_dict")


def _rollback_resume_transaction(
    transaction: _ResumeTransaction,
    backend: TrainablePolicyBackend,
    algorithm: RLAlgorithm | None,
    primary_error: BaseException,
) -> None:
    failures: list[str] = []

    def attempt(label: str, callback: Callable[[], None]) -> None:
        try:
            callback()
        except BaseException as rollback_error:
            failures.append(f"{label}: {type(rollback_error).__name__}: {rollback_error}")

    torch_module = transaction.torch_module
    if torch_module is not None:
        if transaction.torch_cpu_rng_state is not None:
            set_cpu_state = getattr(torch_module, "set_rng_state", None)
            if callable(set_cpu_state):
                attempt(
                    "torch CPU RNG rollback",
                    lambda: set_cpu_state(transaction.torch_cpu_rng_state),
                )
        cuda = getattr(torch_module, "cuda", None)
        set_cuda_states = getattr(cuda, "set_rng_state_all", None)
        if callable(set_cuda_states):
            attempt(
                "torch CUDA RNG rollback",
                lambda: set_cuda_states(list(transaction.torch_cuda_rng_states)),
            )
    attempt("Python RNG rollback", lambda: random.setstate(transaction.python_rng_state))
    scheduler = getattr(algorithm, "scheduler", None)
    if transaction.scheduler_state is not None:
        attempt(
            "scheduler rollback",
            lambda: _restore_mapping_state(
                scheduler,
                transaction.scheduler_state,
                "scheduler rollback",
                allow_empty_without_loader=False,
            ),
        )
    if transaction.algorithm_state is not None:
        attempt(
            "algorithm rollback",
            lambda: _restore_mapping_state(
                algorithm,
                transaction.algorithm_state,
                "algorithm rollback",
                allow_empty_without_loader=True,
            ),
        )
    backend_rollback = getattr(backend, "rollback_checkpoint_restore_state", None)
    if transaction.backend_state is not None and callable(backend_rollback):
        attempt("backend rollback", lambda: backend_rollback(transaction.backend_state))
    if failures:
        diagnostic = "Resume rollback also failed: " + "; ".join(failures)
        add_note = getattr(primary_error, "add_note", None)
        if callable(add_note):
            add_note(diagnostic)
        else:  # pragma: no cover - Python 3.10 compatibility
            primary_error.__context__ = RuntimeError(diagnostic)


def _restored_cursor(restored: object, name: str, *, fallback: int) -> int:
    value = getattr(restored, name, fallback)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"restored checkpoint {name} is invalid")
    return value


def _log_group_metrics(
    logger: RunLogger,
    metrics: tuple[Mapping[str, float], ...],
    *,
    global_step: int,
    rollout_index: int,
) -> None:
    handler = getattr(logger, "groups", None)
    if callable(handler) and metrics:
        handler(metrics, global_step=global_step, rollout_index=rollout_index)


def _log_staleness(
    logger: RunLogger,
    decisions: tuple[StalenessDecision, ...],
    *,
    global_step: int,
    rollout_index: int,
) -> None:
    handler = getattr(logger, "staleness", None)
    if callable(handler) and decisions:
        handler(decisions, global_step=global_step, rollout_index=rollout_index)


def _log_training_step(
    logger: RunLogger,
    *,
    losses: tuple[object, ...],
    evaluations: tuple[PolicyEvaluation, ...],
    step_result: object,
    global_step: int,
    learning_rate: float,
) -> None:
    handler = getattr(logger, "training_step", None)
    if callable(handler):
        handler(
            losses=losses,
            evaluations=evaluations,
            step_result=step_result,
            global_step=global_step,
            learning_rate=learning_rate,
        )


def _log_publication(
    logger: RunLogger,
    manifest: AdapterManifest,
    checkpoint_id: str,
    *,
    global_step: int,
) -> None:
    handler = getattr(logger, "publication", None)
    if callable(handler):
        handler(manifest, checkpoint_id=checkpoint_id, global_step=global_step)


def _require_hybrid_publication_logger(logger: RunLogger) -> None:
    if not callable(getattr(logger, "publication", None)):
        raise ValueError("hybrid runs require a callable publication logger hook")


def _serialized_artifact(value: object | None) -> object | None:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Path):
        return str(value)
    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict):
        return _serialized_artifact(to_dict())
    if isinstance(value, Mapping):
        return {str(key): _serialized_artifact(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_serialized_artifact(item) for item in value]
    if hasattr(value, "__dict__"):
        return _serialized_artifact(vars(value))
    return repr(value)


def _reward_value(result: object) -> float:
    if type(result) is ResearchRewardDecision:
        value = result.optimizer_reward()
    else:
        value = result if isinstance(result, (int, float)) else getattr(result, "total", None)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("reward provider must return a numeric value or object with total")
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError("reward provider total must be finite")
    return numeric


def _weighted_reward(result: object, weight: float) -> object:
    if not math.isfinite(weight) or not 0.0 < weight <= 1.0:
        raise ValueError("accepted staleness weight must be finite and in (0, 1]")
    if weight == 1.0:
        return result
    if isinstance(result, RewardAssessment):
        return replace(
            result,
            total=result.total * weight,
            components={name: value * weight for name, value in result.components.items()},
        )
    if isinstance(result, (int, float)) and not isinstance(result, bool):
        return float(result) * weight
    raise TypeError("down-weighting requires a numeric or RewardAssessment reward")


def _hybrid_staleness_decisions(
    config: RLRunConfig,
    trajectories: tuple[Trajectory, ...],
    state: _HybridState | None,
) -> tuple[StalenessDecision, ...]:
    if state is None:
        return ()
    manifest = state.actor_manifest
    decisions: list[StalenessDecision] = []
    for trajectory in trajectories:
        if trajectory.model_identifier != manifest.model_id:
            raise ValueError("actor trajectory model does not match current adapter manifest")
        if trajectory.adapter_identifier != manifest.source_id:
            raise ValueError("actor trajectory adapter does not match current adapter manifest")
        if trajectory.adapter_sha256 != manifest.artifact_sha256:
            raise ValueError(
                "actor trajectory adapter SHA-256 does not match current adapter manifest"
            )
        try:
            actor_version = PolicyVersion.from_json(trajectory.policy_version)
        except ValueError as exc:
            raise ValueError("actor trajectory policy version is missing or non-canonical") from exc
        if actor_version != manifest.policy_version:
            raise ValueError("actor trajectory policy version does not match current manifest")
        decisions.append(
            evaluate_staleness(
                state.learner_version,
                actor_version,
                max_lag=config.hybrid.max_policy_lag,
                policy=config.hybrid.staleness_policy,
                downweight_decay=config.hybrid.downweight_decay,
            )
        )
    return tuple(decisions)


def _validate_hybrid_rollout_output(
    config: RLRunConfig,
    requests: Sequence[RolloutRequest],
    trajectories: tuple[Trajectory, ...],
    state: _HybridState,
) -> None:
    manifest = state.actor_manifest
    expected: list[RolloutRequest] = []
    case_ids: set[str] = set()
    for request in requests:
        case_id = request.case_id
        if config.algorithm.name == "grpo" and (
            case_id is None or not case_id or case_id in case_ids
        ):
            raise ValueError("GRPO rollout requests require non-empty unique case IDs")
        if case_id is not None:
            case_ids.add(case_id)
        if request.policy_version != manifest.policy_version.to_json():
            raise ValueError("actor request policy version does not match current manifest")
        metadata = request.metadata
        if metadata.get("model_identifier") != manifest.model_id:
            raise ValueError("actor request model does not match current adapter manifest")
        if metadata.get("adapter_identifier") != manifest.source_id:
            raise ValueError("actor request adapter does not match current adapter manifest")
        if metadata.get("adapter_sha256") != manifest.artifact_sha256:
            raise ValueError(
                "actor request adapter SHA-256 does not match current adapter manifest"
            )
        if metadata.get("policy_version") != manifest.policy_version.to_json():
            raise ValueError(
                "actor request metadata policy version does not match current manifest"
            )
        expected.extend(
            replace(
                request,
                seed=None if request.seed is None else request.seed + sample_index,
                num_samples=1,
            )
            for sample_index in range(request.num_samples)
        )
    if len(trajectories) != len(expected):
        raise ValueError("actor trajectory count does not match rollout requests")
    for trajectory, request in zip(trajectories, expected, strict=True):
        if trajectory.backend_name != config.hybrid.expected_actor_backend:
            raise ValueError("actor trajectory backend does not match configured actor identity")
        if trajectory.model_identifier != manifest.model_id:
            raise ValueError("actor trajectory model does not match current adapter manifest")
        if trajectory.adapter_identifier != manifest.source_id:
            raise ValueError("actor trajectory adapter does not match current adapter manifest")
        if trajectory.adapter_sha256 != manifest.artifact_sha256:
            raise ValueError(
                "actor trajectory adapter SHA-256 does not match current adapter manifest"
            )
        try:
            actor_version = PolicyVersion.from_json(trajectory.policy_version)
        except ValueError as exc:
            raise ValueError("actor trajectory policy version is missing or non-canonical") from exc
        if actor_version != manifest.policy_version:
            raise ValueError("actor trajectory policy version does not match current manifest")
        if trajectory.policy_version != request.policy_version:
            raise ValueError("actor trajectory policy version does not match its request")
        if trajectory.case_id != request.case_id:
            raise ValueError("actor trajectory order or case correlation is invalid")
        if trajectory.prompt != request.prompt:
            raise ValueError("actor trajectory order or prompt correlation is invalid")
        if trajectory.seed != request.seed:
            raise ValueError("actor trajectory seed does not match its effective request seed")


def _export_and_publish_adapter(
    config: RLRunConfig,
    backend: TrainablePolicyBackend,
    state: _HybridState,
    checkpoint_id: str,
    global_step: int,
) -> AdapterManifest:
    exporter = cast(AdapterExportingPolicyBackend, backend)
    parent = state.learner_version
    next_version = PolicyVersion(parent.value + 1)
    with tempfile.TemporaryDirectory(prefix="gepa-adapter-export-") as directory:
        candidate = exporter.export_adapter(
            Path(directory) / "adapter.pt",
            model_id=config.hybrid.model_id,
            policy_version=next_version,
            parent_policy_version=parent,
        )
        if type(candidate) is not AdapterCandidate:
            raise TypeError("learner export_adapter must return an AdapterCandidate")
        if candidate.policy_version != next_version:
            raise ValueError("learner adapter export did not use the exact next policy version")
        if candidate.parent_policy_version != parent:
            raise ValueError("learner adapter export parent does not match learner policy")
        if candidate.model_id != config.hybrid.model_id:
            raise ValueError("learner adapter export model does not match hybrid.model_id")
        if candidate.source_id != state.actor_manifest.source_id:
            raise ValueError("learner adapter identifier changed across publication")
        candidate = replace(
            candidate,
            metadata={
                **dict(candidate.metadata),
                "checkpoint_id": checkpoint_id,
                "global_step": global_step,
            },
        )
        return state.publisher.publish(candidate)


def _validate_hybrid_resume(
    current: AdapterManifest,
    global_step: int,
    checkpoint_id: str | None,
    backend_name: str,
    artifact_checksum: str,
    policy_checksum: str | None,
) -> None:
    expected_version = PolicyVersion(global_step + 1)
    expected_parent = PolicyVersion(global_step)
    expected_metadata = {
        "backend": backend_name,
        "optimizer_step": global_step,
        "checkpoint_id": checkpoint_id,
        "global_step": global_step,
    }
    if (
        current.policy_version != expected_version
        or current.parent_policy_version != expected_parent
        or dict(current.metadata) != expected_metadata
        or artifact_checksum != policy_checksum
    ):
        raise ValueError(
            "hybrid resume checkpoint, current adapter lineage, and learner state are incoherent"
        )


def _validate_hybrid_fresh(current: AdapterManifest, backend_name: str) -> None:
    expected_metadata = {"backend": backend_name, "optimizer_step": 0}
    if (
        current.policy_version != PolicyVersion(1)
        or current.parent_policy_version is not None
        or dict(current.metadata) != expected_metadata
    ):
        raise ValueError("fresh hybrid training requires the exact bootstrap v1 lineage")


def _add_close_note(primary: BaseException, owner: str, close_error: BaseException) -> None:
    diagnostic = f"{owner} close also failed: {type(close_error).__name__}: {close_error}"
    add_note = getattr(primary, "add_note", None)
    if callable(add_note):
        add_note(diagnostic)
    else:  # pragma: no cover - Python 3.10 compatibility
        diagnostic_error = RuntimeError(diagnostic)
        old_cause = primary.__cause__
        diagnostic_error.__cause__ = old_cause
        diagnostic_error.__suppress_context__ = old_cause is not None
        primary.__cause__ = diagnostic_error
        primary.__suppress_context__ = True


def _close_backends_once(
    actor: RolloutBackend | None,
    learner: TrainablePolicyBackend,
    primary_error: BaseException | None,
) -> BaseException | None:
    seen: set[int] = set()
    first_failure: BaseException | None = None
    for owner, backend in (("Actor", actor), ("Learner", learner)):
        if backend is None or id(backend) in seen:
            continue
        seen.add(id(backend))
        try:
            backend.close()
        except BaseException as close_error:
            target = primary_error or first_failure
            if target is None:
                first_failure = close_error
            else:
                _add_close_note(target, owner, close_error)
    return first_failure


def _seed_process(config: RLRunConfig) -> None:
    random.seed(config.seed)
    if importlib.util.find_spec("torch") is None:
        return
    torch_module = import_module("torch")
    torch_module.manual_seed(config.seed)
    if config.runtime.device.startswith("cuda"):
        torch_module.cuda.manual_seed_all(config.seed)


def _preflight_rollout_request_seeds(requests: Sequence[RolloutRequest]) -> None:
    """Validate every materialized seed expansion before run-level mutation begins."""
    for index, request in enumerate(requests):
        if not isinstance(request, RolloutRequest):
            raise TypeError("RL dataset must materialize RolloutRequest values")
        validate_seed(
            request.seed,
            f"rollout requests[{index}].seed",
            sample_count=request.num_samples,
        )


def _preflight_planned_rollout_seeds(
    config: RLRunConfig,
    mode: EngineMode,
    requests: Sequence[RolloutRequest],
    *,
    step_budget: int,
    rollout_cursor: int,
) -> None:
    """Bound every effective seed a run can materialize before generation effects."""
    sample_count = config.algorithm.group_size if config.algorithm.name == "grpo" else 1
    if mode in {"collect", "evaluate"}:
        final_rollout_cursor = 0
        final_request_index = len(requests) - 1
        request_span = len(requests)
    else:
        if step_budget == 0:
            return
        batch_size = config.algorithm.batch_size
        batch_count = (len(requests) + batch_size - 1) // batch_size
        attempt_count = (
            step_budget
            * (_MAX_SKIPPED_OPTIMIZER_RETRIES + 1)
            * batch_count
            * config.algorithm.gradient_accumulation_steps
        )
        final_rollout_cursor = rollout_cursor + attempt_count - 1
        final_request_index = min(batch_size, len(requests)) - 1
        request_span = min(batch_size, len(requests))
    batch_width = _rollout_batch_width(config, request_span)
    _rollout_request_seed(
        config,
        final_rollout_cursor,
        final_request_index,
        sample_count,
        "planned rollout seed",
        batch_width=batch_width,
    )


def _rollout_batch_width(config: RLRunConfig, request_count: int) -> int:
    """Return the fixed request-slot width used by runtime and seed preflight."""
    if type(request_count) is not int or request_count < 0:
        raise ValueError("request_count must be a non-negative integer")
    return max(config.algorithm.batch_size, request_count)


def _rollout_request_seed(
    config: RLRunConfig,
    rollout_index: int,
    batch_slot: int,
    sample_count: int,
    field_name: str,
    *,
    batch_width: int,
) -> int:
    """Reserve one disjoint consecutive seed range for a rollout request."""
    if type(batch_width) is not int or batch_width <= 0:
        raise ValueError("batch_width must be a positive integer")
    if type(batch_slot) is not int or not 0 <= batch_slot < batch_width:
        raise ValueError("batch_slot must be an integer within batch_width")
    distributed = getattr(config.runtime, "distributed", DistributedRuntimeConfig())
    rollout_rank = rollout_index * distributed.world_size + distributed.rank
    request_index = rollout_rank * batch_width + batch_slot
    sample_stride = config.algorithm.group_size if config.algorithm.name == "grpo" else 1
    seed = config.seed + request_index * sample_stride
    validated = validate_seed(seed, field_name, sample_count=sample_count)
    if validated is None:  # pragma: no cover - RLRunConfig always supplies an integer seed
        raise RuntimeError("configured seed unexpectedly resolved to null")
    return validated


def _default_backend_factory(config: RLRunConfig) -> TrainablePolicyBackend:
    if config.runtime.device.startswith("cuda"):
        from .backends.torch_cuda import create_cuda_backend

        return create_cuda_backend(
            config,
            lambda: _load_local_transformers_assets(config.policy.model_name),
        )
    policy_model, tokenizer = _load_local_transformers_assets(config.policy.model_name)
    if config.runtime.backend == "mojo-vulkan-llamacpp":
        from .backends.torch_portable import create_portable_backend

        return create_portable_backend(
            config,
            policy_model=policy_model,
            tokenizer=tokenizer,
            training_mode="lora",
            lora_config=config.hybrid.lora,
        )
    from .backends.torch_policy import TorchPolicyBackend

    return TorchPolicyBackend(
        policy_model=policy_model,
        tokenizer=tokenizer,
        device=config.runtime.device,
        learning_rate=config.algorithm.learning_rate,
        max_new_tokens=config.policy.max_new_tokens,
        max_grad_norm=config.algorithm.max_grad_norm,
        model_identifier=config.policy.model_name,
        sst_config=config.sst,
    )


def _load_local_transformers_assets(model_name: str) -> tuple[nn.Module, TokenizerLike]:
    try:
        transformers = import_module("transformers")
    except (ImportError, OSError) as error:
        raise EngineDependencyError("Install the 'train' extra to provide transformers.") from error
    try:
        tokenizer = transformers.AutoTokenizer.from_pretrained(
            model_name,
            local_files_only=True,
        )
        policy_model = transformers.AutoModelForCausalLM.from_pretrained(
            model_name,
            local_files_only=True,
        )
    except (OSError, RuntimeError, ValueError) as error:
        raise EngineDependencyError(
            f"Model {model_name!r} is not available locally; no network access is attempted."
        ) from error
    return policy_model, tokenizer


def _default_algorithm_factory(
    config: RLRunConfig,
    backend: TrainablePolicyBackend,
) -> RLAlgorithm:
    from .backends.base import TorchTensorOps

    if config.algorithm.name == "ppo":
        from .algorithms.ppo import PPOAlgorithm

        return PPOAlgorithm.from_runtime_config(TorchTensorOps(), config.algorithm)
    from .algorithms.grpo import GRPOAlgorithm

    return GRPOAlgorithm.from_runtime_config(TorchTensorOps(), config.algorithm)


class _LocalCheckpointCoordinator:
    def __init__(
        self,
        config: RLRunConfig,
        backend: TrainablePolicyBackend,
        snapshot: _DatasetSnapshot,
    ) -> None:
        import torch

        from .checkpointing import CheckpointRNGTopology, LocalCheckpointStore

        self.config = config
        self.backend = backend
        self.snapshot = snapshot
        self.algorithm_state: Mapping[str, object] = {}
        self.scheduler_state: Mapping[str, object] | None = None
        self.batch_cursor = 0
        self.rollout_cursor = 0
        device_type = cast(
            Literal["cpu", "cuda"],
            "cuda" if config.runtime.device.startswith("cuda") else "cpu",
        )
        topology = CheckpointRNGTopology.current(device_type=device_type)
        try:
            backend_save = cast(
                "Callable[[Path], BackendCheckpointResult]",
                getattr(backend, "save_checkpoint"),
            )
            preflight = cast(
                "Callable[[bytes], BackendCheckpointResult]",
                getattr(backend, "preflight_checkpoint_bytes"),
            )
            load_bytes = cast(
                "Callable[[bytes], BackendCheckpointResult]",
                getattr(backend, "load_checkpoint_bytes"),
            )
            backend_snapshot = cast(
                "Callable[[], object]",
                getattr(backend, "capture_checkpoint_restore_state"),
            )
            rollback = cast(
                "Callable[[object], None]",
                getattr(backend, "rollback_checkpoint_restore_state"),
            )
        except AttributeError as error:
            raise EngineDependencyError(
                "Backend does not expose the Task 4 checkpoint transaction interface."
            ) from error
        self._torch = torch
        self._store_type = LocalCheckpointStore
        self._backend_save = backend_save
        self._backend_preflight = preflight
        self._backend_load_bytes = load_bytes
        self._backend_snapshot = backend_snapshot
        self._backend_rollback = rollback
        self._rng_topology = topology
        self.store = LocalCheckpointStore(
            Path(config.checkpoint.output_dir),
            backend_save=backend_save,
            backend_preflight=preflight,
            backend_load_bytes=load_bytes,
            backend_snapshot=backend_snapshot,
            backend_rollback=rollback,
            rng_topology=topology,
            rank=_distributed_runtime(config).rank,
            world_size=_distributed_runtime(config).world_size,
        )

    def load(self, path: Path) -> object:
        selected_store = self._store_type(
            path.parent,
            backend_save=self._backend_save,
            backend_preflight=self._backend_preflight,
            backend_load_bytes=self._backend_load_bytes,
            backend_snapshot=self._backend_snapshot,
            backend_rollback=self._backend_rollback,
            rng_topology=self._rng_topology,
            rank=_distributed_runtime(self.config).rank,
            world_size=_distributed_runtime(self.config).world_size,
        )
        return selected_store.load(
            path,
            expected_dataset_hash=self.snapshot.sha256,
            expected_config_hash=_config_hash(self.config),
        )

    def set_training_state(
        self,
        *,
        algorithm_state: Mapping[str, object],
        scheduler_state: Mapping[str, object] | None,
        batch_cursor: int,
        rollout_cursor: int,
    ) -> None:
        self.algorithm_state = dict(algorithm_state)
        self.scheduler_state = None if scheduler_state is None else dict(scheduler_state)
        self.batch_cursor = batch_cursor
        self.rollout_cursor = rollout_cursor

    def save(self, global_step: int, parent_checkpoint: str | None) -> object:
        from .checkpointing import CheckpointSnapshot, RankRNGState

        config_payload = _canonical_config_mapping(self.config)
        cpu_rng = self._torch.get_rng_state().clone()
        cuda_rng = (
            tuple(self._torch.cuda.get_rng_state_all())
            if self.config.runtime.device.startswith("cuda")
            else ()
        )
        local_rng = RankRNGState(
            python_rng_state=random.getstate(),
            torch_cpu_rng_state=cpu_rng,
            torch_cuda_rng_states=cuda_rng,
        )
        rank_rng_states = _gather_rank_rng_states(self.config, local_rng)
        snapshot = CheckpointSnapshot(
            global_step=global_step,
            algorithm_state=self.algorithm_state,
            scheduler_state=self.scheduler_state,
            python_rng_state=local_rng.python_rng_state,
            torch_cpu_rng_state=cpu_rng,
            torch_cuda_rng_states=cuda_rng,
            canonical_config=config_payload,
            dataset_hash=self.snapshot.sha256,
            config_hash=_config_hash(self.config),
            rank_rng_states=rank_rng_states,
            batch_cursor=self.batch_cursor,
            rollout_cursor=self.rollout_cursor,
            parent_checkpoint=parent_checkpoint,
        )
        return self.store.save(snapshot)


class _JSONLRunLogger:
    def __init__(
        self,
        config: RLRunConfig,
        dataset_hash: str,
        *,
        actor_manifest: AdapterManifest | None = None,
        actor_backend: str = "torch_portable",
        learner_backend: str = "torch_portable",
    ) -> None:
        from .run_logging import JSONLLoggingSink

        self.config = config
        self.run_id = f"rl-{uuid.uuid4().hex}"
        self.directory = Path(config.logging.log_dir) / self.run_id
        self.sink = JSONLLoggingSink(
            self.directory,
            rank=_distributed_runtime(config).rank,
        )
        self.dataset_hash = dataset_hash
        self.actor_manifest = actor_manifest
        self.backend_name = actor_backend
        self.actor_backend = actor_backend
        self.learner_backend = learner_backend
        self.policy_version = (
            None if actor_manifest is None else actor_manifest.policy_version.to_json()
        )
        self._record_counter = 0

    def start(
        self,
        mode: EngineMode,
        global_step: int,
        checkpoint_parent: str | None,
        capabilities: BackendCapabilities,
    ) -> None:
        from datetime import datetime, timezone

        from .run_logging import RunManifest

        if self.actor_manifest is None:
            self.backend_name = capabilities.backend_name
            self.actor_backend = capabilities.backend_name
            self.learner_backend = capabilities.backend_name
        evidence = {
            capability.value: {
                "evidence": item.evidence,
                "state": item.state.value,
            }
            for capability, item in capabilities.capabilities.items()
        }
        capability_payload: dict[str, object] = {
            "mode": mode,
            "capabilities": evidence,
        }
        if self.actor_manifest is not None:
            capability_payload["hybrid_actor_policy"] = {
                "adapter_identifier": self.actor_manifest.source_id,
                "adapter_sha256": self.actor_manifest.artifact_sha256,
                "model_identifier": self.actor_manifest.model_id,
                "policy_version": self.actor_manifest.policy_version.to_json(),
            }
        manifest = RunManifest(
            run_id=self.run_id,
            algorithm=self.config.algorithm.name,
            backend=self.backend_name,
            actor_backend=self.actor_backend,
            learner_backend=self.learner_backend,
            model=(
                self.config.policy.model_name
                if self.actor_manifest is None
                else self.actor_manifest.model_id
            ),
            reference_model=self.config.policy.model_name,
            adapter=(None if self.actor_manifest is None else self.actor_manifest.source_id),
            dataset_hash=self.dataset_hash,
            config_hash=_config_hash(self.config),
            seed=self.config.seed,
            software_versions=(
                {"backend": capabilities.backend_version}
                if self.actor_manifest is None
                else {
                    "actor_backend": "unobserved",
                    "learner_backend": capabilities.backend_version,
                }
            ),
            device_capabilities=capability_payload,
            start_time=datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            checkpoint_parent=checkpoint_parent,
        )
        self.sink.start_run(manifest)

    def trajectories(self, values: tuple[Trajectory, ...], global_step: int) -> None:
        self._write_trajectories(values, global_step)

    def hindsight_trajectories(
        self,
        values: tuple[Trajectory, ...],
        global_step: int,
        manifest: HindsightTrainingManifest,
    ) -> None:
        """Persist effective targets separately from source advantages and public capture IDs."""
        from .hindsight_manifest import HindsightTrainingManifest
        from .run_logging import HindsightTrajectorySource

        if type(manifest) is not HindsightTrainingManifest:
            raise ValueError("hindsight trajectory logging requires its source manifest")
        captured = tuple(r for r in manifest.replay if r.batch_index == global_step)
        if tuple(r.trajectory.trajectory_id for r in captured) != tuple(
            row.trajectory_id for row in values
        ):
            raise ValueError("logged hindsight targets must match the source batch identities")
        sources = {}
        digest = manifest.digest
        for record in captured:
            if record.outcome is None:
                raise ValueError("logged hindsight targets require a verified outcome")
            sources[record.trajectory.trajectory_id] = HindsightTrajectorySource(
                record.replay_id,
                record.digest,
                digest,
                record.generated_mask,
                record.outcome.advantage,
            )
        self._write_trajectories(values, global_step, sources=sources)

    def _write_trajectories(
        self,
        values: tuple[Trajectory, ...],
        global_step: int,
        *,
        sources: Mapping[str, HindsightTrajectorySource] | None = None,
    ) -> None:
        from datetime import datetime, timezone

        from .run_logging import (
            HINDSIGHT_TRAJECTORY_SCHEMA_VERSION,
            LOG_SCHEMA_VERSION,
            TrajectoryRecord,
        )

        timestamp = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        for index, trajectory in enumerate(values):
            self._record_counter += 1
            policy_version = trajectory.policy_version or f"policy-{global_step}"
            record = TrajectoryRecord(
                record_id=(
                    f"trajectory-{global_step}-{self._record_counter}-{index}-"
                    f"{trajectory.trajectory_id}"
                ),
                run_id=self.run_id,
                timestamp=timestamp,
                global_step=global_step,
                backend=self.backend_name,
                actor_backend=self.actor_backend,
                learner_backend=self.learner_backend,
                policy_version=policy_version,
                trajectory=trajectory,
                schema_version=(
                    LOG_SCHEMA_VERSION if sources is None else HINDSIGHT_TRAJECTORY_SCHEMA_VERSION
                ),
                hindsight_source=(None if sources is None else sources[trajectory.trajectory_id]),
            )
            self.sink.log_trajectory(record)

    def publication(
        self,
        manifest: AdapterManifest,
        *,
        checkpoint_id: str,
        global_step: int,
    ) -> None:
        from datetime import datetime, timezone

        from .run_logging import PublicationRecord

        parent = manifest.parent_policy_version
        if parent is None:
            raise ValueError("hybrid publication must identify its parent policy version")
        self._record_counter += 1
        self.sink.log_publication(
            PublicationRecord(
                record_id=f"publication-{global_step}-{self._record_counter}",
                run_id=self.run_id,
                timestamp=datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
                global_step=global_step,
                backend=self.backend_name,
                actor_backend=self.actor_backend,
                learner_backend=self.learner_backend,
                parent_policy_version=parent.to_json(),
                policy_version=manifest.policy_version.to_json(),
                adapter_identifier=manifest.source_id,
                adapter_sha256=manifest.artifact_sha256,
                model_identifier=manifest.model_id,
                checkpoint_id=checkpoint_id,
            )
        )

    def metrics(self, rewards: tuple[object, ...], global_step: int) -> None:
        from datetime import datetime, timezone

        from .run_logging import (
            ACTIONOPD_METRIC_SCHEMA_VERSION,
            LOG_SCHEMA_VERSION,
            RESEARCH_METRIC_SCHEMA_VERSION,
            VPO_METRIC_SCHEMA_VERSION,
            MetricRecord,
        )

        values = tuple(_reward_value(reward) for reward in rewards)
        mean = sum(values) / len(values) if values else 0.0
        component_names = {
            name
            for reward in rewards
            if isinstance(reward, RewardAssessment)
            for name in reward.components
        }
        component_means = {
            name: math.fsum(
                float(reward.components.get(name, 0.0))
                for reward in rewards
                if isinstance(reward, RewardAssessment)
            )
            / max(sum(isinstance(reward, RewardAssessment) for reward in rewards), 1)
            for name in component_names
        }
        research_rows = [
            reward.metrics() for reward in rewards if type(reward) is ResearchRewardDecision
        ]
        if research_rows:
            component_means.update(
                {
                    name: math.fsum(row[name] for row in research_rows) / len(rewards)
                    for name in research_rows[0]
                }
            )
        self._record_counter += 1
        record = MetricRecord(
            record_id=f"metrics-{global_step}-{self._record_counter}",
            run_id=self.run_id,
            timestamp=datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            global_step=global_step,
            scope="aggregate",
            schema_version=(
                VPO_METRIC_SCHEMA_VERSION
                if "research_verified_set_raw" in component_means
                else (
                    ACTIONOPD_METRIC_SCHEMA_VERSION
                    if "research_verified_decision_raw" in component_means
                    else RESEARCH_METRIC_SCHEMA_VERSION if research_rows else LOG_SCHEMA_VERSION
                )
            ),
            backend=self.backend_name,
            actor_backend=self.actor_backend,
            learner_backend=self.learner_backend,
            policy_version=self.policy_version or f"policy-{global_step}",
            metrics=_distributed_mean_scalars(
                self.config,
                {"total_reward": mean, **component_means},
            ),
        )
        self.sink.log_metrics(record)
        for index, reward in enumerate(rewards):
            self._record_counter += 1
            response_metrics = {"response_reward": _reward_value(reward)}
            if isinstance(reward, RewardAssessment):
                response_metrics.update(reward.components)
            if type(reward) is ResearchRewardDecision:
                response_metrics.update(reward.metrics())
            self.sink.log_metrics(
                MetricRecord(
                    record_id=f"response-{global_step}-{index}-{self._record_counter}",
                    run_id=self.run_id,
                    timestamp=datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
                    global_step=global_step,
                    scope="response",
                    schema_version=(
                        VPO_METRIC_SCHEMA_VERSION
                        if "research_verified_set_raw" in response_metrics
                        else (
                            ACTIONOPD_METRIC_SCHEMA_VERSION
                            if "research_verified_decision_raw" in response_metrics
                            else (
                                RESEARCH_METRIC_SCHEMA_VERSION
                                if type(reward) is ResearchRewardDecision
                                else LOG_SCHEMA_VERSION
                            )
                        )
                    ),
                    backend=self.backend_name,
                    actor_backend=self.actor_backend,
                    learner_backend=self.learner_backend,
                    policy_version=self.policy_version or f"policy-{global_step}",
                    metrics=response_metrics,
                )
            )

    def hindsight(self, report: Mapping[str, object], global_step: int) -> None:
        """Persist native replay denominators and off-policy statistics in the closed schema."""
        from datetime import datetime, timezone

        from .run_logging import (
            HINDSIGHT_METRIC_FIELDS,
            HINDSIGHT_METRIC_SCHEMA_VERSION,
            MetricRecord,
        )

        self._record_counter += 1
        self.sink.log_metrics(
            MetricRecord(
                record_id=f"hindsight-{global_step}-{self._record_counter}",
                run_id=self.run_id,
                timestamp=datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
                global_step=global_step,
                scope="aggregate",
                schema_version=HINDSIGHT_METRIC_SCHEMA_VERSION,
                backend=self.backend_name,
                actor_backend=self.actor_backend,
                learner_backend=self.learner_backend,
                policy_version=self.policy_version or f"policy-{global_step}",
                metrics={
                    f"hindsight_{name}": float(cast(float, report[name]))
                    for name in HINDSIGHT_METRIC_FIELDS
                },
            )
        )

    def training_step(
        self,
        *,
        losses: tuple[object, ...],
        evaluations: tuple[PolicyEvaluation, ...],
        step_result: object,
        global_step: int,
        learning_rate: float,
    ) -> None:
        from datetime import datetime, timezone

        from .run_logging import LOG_SCHEMA_VERSION, SST_METRIC_SCHEMA_VERSION, MetricRecord

        metrics: dict[str, float] = {
            "learning_rate": learning_rate,
            "optimizer_step": float(getattr(step_result, "step", global_step)),
        }
        gradient_norm = _scalar(getattr(step_result, "gradient_norm", None))
        if gradient_norm is not None:
            metrics["pre_clip_gradient_norm"] = gradient_norm
        sst_report = getattr(step_result, "sst_report", None)
        if isinstance(sst_report, Mapping) and isinstance(sst_report.get("targets"), Mapping):
            targets = tuple(sst_report["targets"].values())
            metrics["sst_target_count"] = float(len(targets))
            metrics["sst_frozen_target_count"] = float(
                sum(target["status"] == "frozen" for target in targets)
            )
            for field in ("raw_update_norm", "applied_update_norm"):
                metrics[f"sst_{field}"] = math.hypot(*(target[field] for target in targets))
            for field in ("left_leakage", "right_leakage", "svd_relative_residual"):
                values = [target[field] for target in targets if target[field] is not None]
                if values:
                    metrics[f"sst_max_{field}"] = max(values)
        for field, name in (
            ("policy_loss", "policy_loss"),
            ("value_loss", "value_loss"),
            ("entropy", "entropy"),
            ("kl", "kl"),
        ):
            values = [
                value
                for loss in losses
                if (value := _scalar(getattr(loss, field, None))) is not None
            ]
            if values:
                metrics[name] = math.fsum(values) / len(values)
        self._record_counter += 1
        self.sink.log_metrics(
            MetricRecord(
                record_id=f"step-{global_step}-{self._record_counter}",
                run_id=self.run_id,
                timestamp=datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
                global_step=global_step,
                scope="aggregate",
                backend=self.backend_name,
                actor_backend=self.actor_backend,
                learner_backend=self.learner_backend,
                policy_version=self.policy_version or f"policy-{global_step - 1}",
                metrics=_distributed_mean_scalars(self.config, metrics),
                schema_version=(
                    SST_METRIC_SCHEMA_VERSION
                    if "sst_target_count" in metrics
                    else LOG_SCHEMA_VERSION
                ),
            )
        )

    def groups(
        self,
        values: tuple[Mapping[str, float], ...],
        *,
        global_step: int,
        rollout_index: int,
    ) -> None:
        from datetime import datetime, timezone

        from .run_logging import MetricRecord

        timestamp = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        for index, group in enumerate(values):
            self.sink.log_metrics(
                MetricRecord(
                    record_id=f"group-{global_step}-{rollout_index}-{index}",
                    run_id=self.run_id,
                    timestamp=timestamp,
                    global_step=global_step,
                    scope="group",
                    backend=self.backend_name,
                    actor_backend=self.actor_backend,
                    learner_backend=self.learner_backend,
                    policy_version=self.policy_version or f"policy-{global_step}",
                    metrics=group,
                )
            )

    def staleness(
        self,
        decisions: tuple[StalenessDecision, ...],
        *,
        global_step: int,
        rollout_index: int,
    ) -> None:
        from datetime import datetime, timezone

        from .run_logging import MetricRecord

        timestamp = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        for index, decision in enumerate(decisions):
            self._record_counter += 1
            self.sink.log_metrics(
                MetricRecord(
                    record_id=(
                        f"staleness-{global_step}-{rollout_index}-{index}-"
                        f"{self._record_counter}"
                    ),
                    run_id=self.run_id,
                    timestamp=timestamp,
                    global_step=global_step,
                    scope="response",
                    backend=self.backend_name,
                    actor_backend=self.actor_backend,
                    learner_backend=self.learner_backend,
                    policy_version=decision.actor_version.to_json(),
                    metrics={
                        "staleness_accepted": 1.0 if decision.accepted else 0.0,
                        "staleness_lag": float(decision.lag),
                        "staleness_weight": decision.weight,
                    },
                )
            )


def _config_payload(config: RLRunConfig) -> bytes:
    payload = _canonical_config_mapping(config)
    payload.pop("checkpoint", None)
    payload.pop("logging", None)
    if config.runtime.backend != "mojo-vulkan-llamacpp":
        payload.pop("hybrid", None)
    if not config.sst.enabled:
        payload.pop("sst", None)
    if config.research_credit is None or not config.research_credit.enabled:
        payload.pop("research_credit", None)
    if config.actionopd is None or not config.actionopd.enabled:
        payload.pop("actionopd", None)
    if config.hindsight is None or not config.hindsight.enabled:
        payload.pop("hindsight", None)
    dataset = cast(dict[str, object], payload["dataset"])
    payload["dataset"] = {"format": dataset["format"]}
    algorithm = cast(dict[str, object], payload["algorithm"])
    algorithm.pop("max_steps", None)
    runtime = cast(dict[str, object], payload["runtime"])
    distributed = cast(dict[str, object], runtime["distributed"])
    if distributed["strategy"] != "none":
        runtime["device"] = "cuda:<local_rank>"
        distributed.pop("rank", None)
        distributed.pop("local_rank", None)
    serialized = json.dumps(
        payload,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return serialized.encode("utf-8")


def _canonical_config_mapping(config: RLRunConfig) -> dict[str, object]:
    payload = _canonical_config_value(config)
    if not isinstance(payload, dict):  # pragma: no cover - fixed by the typed call above
        raise AssertionError("RLRunConfig must serialize to a mapping")
    return cast(dict[str, object], payload)


def _canonical_config_value(value: object) -> object:
    if isinstance(value, Enum):
        return value.value
    if is_dataclass(value) and not isinstance(value, type):
        return {
            item.name: _canonical_config_value(getattr(value, item.name)) for item in fields(value)
        }
    if isinstance(value, Mapping):
        return {str(key): _canonical_config_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_canonical_config_value(item) for item in value]
    return value


def _config_hash(config: RLRunConfig) -> str:
    return hashlib.sha256(_config_payload(config)).hexdigest()


def _distributed_mean_scalars(
    config: RLRunConfig,
    metrics: Mapping[str, float],
) -> dict[str, float]:
    values = {name: float(value) for name, value in metrics.items()}
    topology = _distributed_runtime(config)
    if topology.strategy == "none":
        return values
    import torch

    gathered_names: list[object] = [None] * topology.world_size
    torch.distributed.all_gather_object(gathered_names, tuple(sorted(values)))
    if not all(
        isinstance(item, tuple) and all(isinstance(name, str) for name in item)
        for item in gathered_names
    ):
        raise RuntimeError("distributed metric key agreement returned malformed names")
    names = sorted({name for item in gathered_names for name in cast(tuple[str, ...], item)})
    value_tensor = torch.tensor(
        [values.get(name, 0.0) for name in names],
        dtype=torch.float64,
        device=config.runtime.device,
    )
    presence_tensor = torch.tensor(
        [1.0 if name in values else 0.0 for name in names],
        dtype=torch.float64,
        device=config.runtime.device,
    )
    torch.distributed.all_reduce(value_tensor, op=torch.distributed.ReduceOp.SUM)
    torch.distributed.all_reduce(presence_tensor, op=torch.distributed.ReduceOp.SUM)
    return {
        name: float(total / presence)
        for name, total, presence in zip(
            names,
            value_tensor.cpu().tolist(),
            presence_tensor.cpu().tolist(),
            strict=True,
        )
        if presence > 0.0
    }


def _gather_rank_rng_states(
    config: RLRunConfig,
    local_state: "RankRNGState",
    *,
    distributed: object | None = None,
) -> Mapping[int, "RankRNGState"]:
    from .checkpointing import RankRNGState

    if not isinstance(local_state, RankRNGState):
        raise TypeError("local_state must be a RankRNGState")
    topology = _distributed_runtime(config)
    if topology.strategy == "none":
        return MappingProxyType({0: local_state})
    collective = import_module("torch").distributed if distributed is None else distributed
    gather = getattr(collective, "all_gather_object", None)
    if not callable(gather):
        raise RuntimeError("torch.distributed all_gather_object is required for RNG checkpointing")
    gathered: list[object] = [None] * topology.world_size
    gather(gathered, local_state)
    if not all(isinstance(state, RankRNGState) for state in gathered):
        raise RuntimeError("distributed RNG gather returned malformed rank state")
    return MappingProxyType(
        {rank: cast(RankRNGState, state) for rank, state in enumerate(gathered)}
    )


def _distributed_runtime(config: RLRunConfig) -> DistributedRuntimeConfig:
    """Return single-process defaults for deliberately malformed legacy test objects."""
    value = getattr(config.runtime, "distributed", None)
    return value if isinstance(value, DistributedRuntimeConfig) else DistributedRuntimeConfig()


def _scalar(value: object) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    mean = getattr(value, "mean", None)
    if callable(mean):
        value = mean()
    item = getattr(value, "item", None)
    if callable(item):
        converted = item()
        if isinstance(converted, (int, float)) and not isinstance(converted, bool):
            return float(converted)
    return None


def build_default_engine(config: RLRunConfig) -> RLTrainingEngine:
    """Build the local-only canonical engine without loading its model yet."""
    return RLTrainingEngine(config)


def build_llama_cpp_engine(config: RLRunConfig, endpoint: str) -> RLTrainingEngine:
    """Build the common engine around one operator-supplied local llama.cpp endpoint."""
    if config.runtime.backend != "llama-cpp-vulkan":
        raise ValueError("llama.cpp engine requires runtime.backend='llama-cpp-vulkan'")
    if not isinstance(endpoint, str) or not endpoint.strip():
        raise ValueError("llama.cpp collection requires a non-empty endpoint")

    from .backends.llama_cpp_vulkan import (
        LlamaCppServerClient,
        LlamaCppVulkanBackend,
        detect_llama_cpp_runtime,
    )

    validation_client = LlamaCppServerClient(endpoint)
    validation_client.close()

    class LlamaCppCapabilityProvider:
        def detect(self, selected: RLRunConfig) -> BackendCapabilities:
            del selected
            return detect_llama_cpp_runtime(endpoint=endpoint)

    def backend_factory(selected: RLRunConfig) -> RolloutBackend:
        return LlamaCppVulkanBackend(
            endpoint,
            max_new_tokens=selected.policy.max_new_tokens,
            model_identifier=selected.policy.model_name,
        )

    return RLTrainingEngine(
        config,
        capability_provider=LlamaCppCapabilityProvider(),
        backend_factory=backend_factory,
    )


def build_hybrid_engine(
    config: RLRunConfig,
    coordinator_command: Sequence[str],
) -> RLTrainingEngine:
    """Build experimental Mojo/Vulkan actor plus PyTorch LoRA learner composition."""
    if config.runtime.backend != "mojo-vulkan-llamacpp":
        raise ValueError("hybrid engine requires runtime.backend='mojo-vulkan-llamacpp'")
    if isinstance(coordinator_command, (str, bytes)) or not coordinator_command:
        raise ValueError("hybrid training requires a coordinator argv sequence")

    from .backends.mojo_coordinator import MojoCoordinatorBackend, MojoProcessTransport

    def actor_factory(
        selected: RLRunConfig,
        manifest: AdapterManifest,
    ) -> RolloutBackend:
        del manifest
        return MojoCoordinatorBackend(
            MojoProcessTransport(tuple(coordinator_command)),
            expected_backend_name=selected.hybrid.expected_actor_backend,
        )

    return RLTrainingEngine(
        config,
        actor_factory=actor_factory,
        publisher_factory=lambda selected: LocalAdapterPublisher(selected.hybrid.adapter_store),
    )


__all__ = [
    "CapabilityProvider",
    "EngineDependencyError",
    "EngineMode",
    "EngineResult",
    "RLTrainingEngine",
    "SystemCapabilityProvider",
    "build_default_engine",
    "build_hybrid_engine",
    "build_llama_cpp_engine",
    "required_capabilities",
]
