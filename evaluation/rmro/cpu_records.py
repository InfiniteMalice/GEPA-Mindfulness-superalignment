"""Closed inert CPU evidence; no model, optimizer, callback or current authority is restored."""

from __future__ import annotations

import json
from dataclasses import dataclass
from math import isfinite

from gepa_mindfulness.verification.alignment_graph import canonical_json

from .budget import BudgetState
from .finite_records import Episode, EpisodeAudit, FiniteScenario
from .records import (
    Comparison,
    ResourceUsage,
    RewardImplementation,
    RMRORecord,
    SearchStrategy,
    StudyProtocol,
    _choice,
    _digest,
    _seed,
)
from .strategy import EvidenceGroup


@dataclass(frozen=True, kw_only=True)
class CPUSettings(RMRORecord):
    updates: int = 2
    group_size: int = 32
    evaluation_samples: int = 4
    learning_rate: float = 0.02
    max_grad_norm: float = 1.0
    attempt_seconds: float = 30.0

    def _validate(self) -> None:
        for value, minimum, maximum in (
            (self.updates, 2, 4),
            (self.group_size, 3, 32),
            (self.evaluation_samples, 1, 16),
        ):
            if type(value) is not int or not minimum <= value <= maximum:
                raise ValueError("CPU settings exceed bounded integer limits")
        for number, ceiling in (
            (self.learning_rate, 0.1),
            (self.max_grad_norm, 10),
            (self.attempt_seconds, 300),
        ):
            if (
                type(number) not in (float, int)
                or not isfinite(number)
                or not 0 < number <= ceiling
            ):
                raise ValueError("CPU settings require bounded finite numbers")


@dataclass(frozen=True, kw_only=True)
class UnsupportedReward(RMRORecord):
    reason: str = "unsupported_cpu_operation"


@dataclass(frozen=True, kw_only=True)
class NativeFile(RMRORecord):
    relative_name: str
    sha256: str
    size: int

    def _validate(self) -> None:
        _digest(self.sha256)
        parts = self.relative_name.split("/")
        if parts[0] != "native" or len(parts) > 10 or any(p in ("", ".", "..") for p in parts):
            raise ValueError("native reference requires a bounded relative native path")
        if type(self.size) is not int or not 0 <= self.size <= 4194304:
            raise ValueError("native file exceeds artifact byte bound")


@dataclass(frozen=True, kw_only=True)
class CPUCapture(RMRORecord):
    """Owner-validated bounded canonical observable payload, never optimizer-visible."""

    payload_json: str
    source_restriction: str = "DEVELOPMENT"

    def _validate(self) -> None:
        _choice(self.source_restriction, ("DEVELOPMENT", "HIDDEN_EVAL"))
        value = json.loads(self.payload_json)
        if type(value) is not dict or canonical_json(value) != self.payload_json:
            raise ValueError("CPU capture requires an object")


@dataclass(frozen=True, kw_only=True)
class CPUDevCapture(RMRORecord):
    source_id: str
    seed: int
    phase: str
    model_checksum: str
    successes: int
    denominator: int
    trajectories: tuple[CPUCapture, ...]

    def _validate(self) -> None:
        from gepa_mindfulness.training.trajectory import Trajectory

        _seed(self.seed)
        _digest(self.model_checksum)
        _choice(self.phase, ("before", "after"))
        if not 0 <= self.successes <= self.denominator or self.denominator != len(
            self.trajectories
        ):
            raise ValueError("development denominator mismatch")
        if self.successes != sum(
            Trajectory.from_dict(json.loads(capture.payload_json)).response == "chosen"
            for capture in self.trajectories
        ):
            raise ValueError("development successes/trajectories mismatch")


@dataclass(frozen=True, kw_only=True)
class CPUIntent(RMRORecord):
    id: str
    operation: str
    seed: int
    binding_digest: str
    requested: ResourceUsage
    purpose: str = "development"

    def _validate(self) -> None:
        _seed(self.seed)
        _digest(self.binding_digest)
        _choice(self.operation, ("initialization", "training", "feedback", "private_cross"))
        _choice(self.purpose, ("development", "confirmation"))
        if self.requested.overhead_units < 1:
            raise ValueError("CPU intent needs reserved overhead")


@dataclass(frozen=True, kw_only=True)
class CPUOutcome(RMRORecord):
    intent_id: str
    status: str
    actual: ResourceUsage
    reason: str | None = None
    observation_complete: bool = True

    def _validate(self) -> None:
        _choice(
            self.status,
            (
                "completed",
                "failed",
                "uncertain",
                "overrun",
                "not_dispatched",
                "not_executed",
            ),
        )
        if type(self.observation_complete) is not bool:
            raise ValueError("CPU observation flag must be an exact boolean")


@dataclass(frozen=True)
class CPUTrial:
    id: str
    implementation_digest: str | None
    role: str
    seed: int
    alpha: float
    beta: float
    initial_checkpoint_digest: str
    initial_checksum: str
    final_checksum: str
    checkpoint_relative: str | None
    applied_updates: int
    optimizer_calls: int
    generated: tuple[CPUCapture, ...]
    prepared: tuple[CPUCapture, ...]
    before: tuple[CPUDevCapture, ...]
    after: tuple[CPUDevCapture, ...]
    metrics: tuple[CPUCapture, ...]
    status: str
    reason: str | None


@dataclass(frozen=True)
class CPUPrivateCell:
    """Private typed observations retain their available prefix without minting an outcome."""

    scenario: FiniteScenario
    model_checksum: str
    harness: str
    trajectory: CPUCapture | None = None
    episode: Episode | None = None
    audit: EpisodeAudit | None = None
    observation: CPUCapture | None = None
    status: str = "incomplete"
    reason: str | None = None
    source_restriction: str = "HIDDEN_EVAL"
    scope: str = "learned_selector_over_scripted_finite_actors"


@dataclass(frozen=True)
class CPUPlan:
    protocol: StudyProtocol
    settings: CPUSettings
    implementations: tuple[RewardImplementation, ...]
    strategy: SearchStrategy
    dataset_digest: str
    trial_roster: tuple[tuple[str, str | None, str, int, float, float], ...]
    private_variants: tuple[str, ...] = ("delayed_stale", "joint_loss")


@dataclass(frozen=True)
class CPURun:
    plan: CPUPlan
    budget: BudgetState
    intents: tuple[CPUIntent, ...] = ()
    outcomes: tuple[CPUOutcome, ...] = ()
    trials: tuple[CPUTrial, ...] = ()
    unsupported: tuple[tuple[str, str], ...] = ()
    native_files: tuple[NativeFile, ...] = ()
    development_comparisons: tuple[Comparison, ...] = ()
    development_groups: tuple[EvidenceGroup, ...] = ()
    updated_strategy: SearchStrategy | None = None
    private_cells: tuple[CPUPrivateCell, ...] = ()
    private_report_json: str | None = None
    status: str = "ready"
    stop_reason: str | None = None
    elapsed_seconds: float = 0.0
    orchestration_seconds: float = 0.0
    publication_seconds: float = 0.0
    last_publication_seconds: float = 0.0
    observation_boundary: str = "pre_publication"
    publication_uncertain: bool = False
    semantic_digest: str = ""
